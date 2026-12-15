// Deterministic duplicate removal for displacedMuons (kb/DECISIONS.md 2026-10-19; design in
// kb/studies/displaced-muon-duplicate-cleaner.md). Two muons are duplicates if they share an inner,
// outer or global TrackRef directly (ProductID + key; no transitive grouping). Rank: non-null
// globalTrack() first, then non-null outerTrack(), then lower original index. Visit muons best rank
// first and keep one unless it shares a track with a muon already kept.
// Products: the kept muons as copies in ascending original index (TrackRefs unchanged), their original
// indices (instance "originalIndex") and the raw collection size (instance "nRaw"). With useSlimmed the input
// is slimmedDisplacedMuons ordered by original displacedMuons key: originalIndex indexes that filtered list and
// nRaw counts it.
#include <algorithm>
#include <memory>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

#include "DataFormats/MuonReco/interface/Muon.h"
#include "DataFormats/PatCandidates/interface/Muon.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/Utilities/interface/Exception.h"
#include "FWCore/Utilities/interface/InputTag.h"

namespace {
  using RefKey = std::pair<edm::ProductID, unsigned int>;

  // Non-null component refs of a muon, compared by ProductID + key only (never dereferenced).
  std::vector<RefKey> componentKeys(const reco::Muon& mu) {
    std::vector<RefKey> keys;
    for (const reco::TrackRef& ref : {mu.innerTrack(), mu.outerTrack(), mu.globalTrack()})
      if (ref.isNonnull())
        keys.emplace_back(ref.id(), static_cast<unsigned int>(ref.key()));
    return keys;
  }

  bool share(const std::vector<RefKey>& a, const std::vector<RefKey>& b) {
    for (const auto& ka : a)
      if (std::find(b.begin(), b.end(), ka) != b.end())
        return true;
    return false;
  }

  // A study can use the RECO base of a stored PAT muon without the original muon
  // collection. Require its persistent components to point to standard products
  // and agree with the embedded tracks for quantities used by the study.
  void checkComponent(const reco::TrackRef& ref, const reco::TrackRef& embedded, edm::ProductID product) {
    if (ref.isNull() && embedded.isNull())
      return;
    if (ref.isNull() || embedded.isNull() || ref.id() != product || !ref.isAvailable() || !embedded.isAvailable())
      throw cms::Exception("DisplacedMuonDuplicateCleaner") << "Missing standard MiniAOD component reference";
    const auto& a = *ref;
    const auto& b = *embedded;
    if (a.charge() != b.charge() || a.px() != b.px() || a.py() != b.py() || a.pz() != b.pz() ||
        a.vx() != b.vx() || a.vy() != b.vy() || a.vz() != b.vz() || a.chi2() != b.chi2() || a.ndof() != b.ndof() ||
        a.hitPattern().numberOfValidMuonCSCHits() != b.hitPattern().numberOfValidMuonCSCHits() ||
        a.hitPattern().numberOfValidMuonDTHits() != b.hitPattern().numberOfValidMuonDTHits())
      throw cms::Exception("DisplacedMuonDuplicateCleaner") << "Persistent and embedded track states disagree";
    for (unsigned int i = 0; i < 5; ++i)
      for (unsigned int j = 0; j <= i; ++j)
        if (a.covariance(i, j) != b.covariance(i, j))
          throw cms::Exception("DisplacedMuonDuplicateCleaner") << "Persistent and embedded covariances disagree";
  }
}  // namespace

class DisplacedMuonDuplicateCleaner : public edm::global::EDProducer<> {
public:
  explicit DisplacedMuonDuplicateCleaner(const edm::ParameterSet& ps)
      : useSlimmed_(ps.getParameter<bool>("useSlimmed")),
        muonToken_(useSlimmed_ ? edm::EDGetTokenT<std::vector<reco::Muon>>()
                             : consumes<std::vector<reco::Muon>>(ps.getParameter<edm::InputTag>("muons"))),
        validate_(ps.getParameter<bool>("validate")),
        muonPut_(produces<std::vector<reco::Muon>>()),
        indexPut_(produces<std::vector<int>>("originalIndex")),
        nRawPut_(produces<int>("nRaw")) {
    if (useSlimmed_) {
      slimmedToken_ = consumes<std::vector<pat::Muon>>(ps.getParameter<edm::InputTag>("muons"));
      innerToken_ = consumes<reco::TrackCollection>(edm::InputTag("displacedTracks"));
      outerToken_ = consumes<reco::TrackCollection>(edm::InputTag("displacedStandAloneMuons"));
      globalToken_ = consumes<reco::TrackCollection>(edm::InputTag("displacedGlobalMuons"));
    }
  }

  static void fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
    edm::ParameterSetDescription desc;
    desc.add<edm::InputTag>("muons", edm::InputTag("displacedMuons", "", "RECO"));
    desc.add<bool>("useSlimmed", false);
    desc.add<bool>("validate", false);  // re-check the invariants per event and throw on failure
    descriptions.add("displacedMuonDuplicateCleaner", desc);
  }

  void produce(edm::StreamID, edm::Event& iEvent, const edm::EventSetup&) const override {
    // useSlimmed: the reco::Muon bases of slimmedDisplacedMuons (standard MiniAOD), checked against the kept
    // displaced-track collections. Otherwise reco::Muon displacedMuons; when that is absent (e.g. standard 2024
    // MiniAOD) put nothing, so downstream getHandle sees the products as absent. AOD-like input is cleaned as before.
    std::vector<reco::Muon> slimmed;
    const std::vector<reco::Muon>* input = nullptr;
    if (useSlimmed_) {
      slimmed = standardMuons(iEvent);
      input = &slimmed;
    } else {
      const auto handle = iEvent.getHandle(muonToken_);
      if (!handle.isValid())
        return;
      input = handle.product();
    }
    const auto& muons = *input;
    const size_t n = muons.size();

    std::vector<std::vector<RefKey>> keys(n);
    std::vector<int> rank(n);  // global presence first, then outer presence (including among globals)
    for (size_t i = 0; i < n; ++i) {
      keys[i] = componentKeys(muons[i]);
      rank[i] = 2 * muons[i].globalTrack().isNonnull() + muons[i].outerTrack().isNonnull();
    }

    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return rank[a] != rank[b] ? rank[a] > rank[b] : a < b;
    });

    std::vector<bool> kept(n, false);
    std::vector<size_t> keptSoFar;
    for (size_t i : order) {
      bool dup = false;
      for (size_t k : keptSoFar)
        if (share(keys[i], keys[k])) {
          dup = true;
          break;
        }
      if (!dup) {
        kept[i] = true;
        keptSoFar.push_back(i);
      }
    }

    if (validate_)
      check(keys, rank, kept);

    auto outMuons = std::make_unique<std::vector<reco::Muon>>();
    auto outIndex = std::make_unique<std::vector<int>>();
    for (size_t i = 0; i < n; ++i)
      if (kept[i]) {
        outMuons->push_back(muons[i]);
        outIndex->push_back(static_cast<int>(i));
      }
    iEvent.put(muonPut_, std::move(outMuons));
    iEvent.put(indexPut_, std::move(outIndex));
    iEvent.emplace(nRawPut_, static_cast<int>(n));
  }

private:
  std::vector<reco::Muon> standardMuons(const edm::Event& event) const {
    const auto& input = event.get(slimmedToken_);
    const auto inner = event.getHandle(innerToken_);
    const auto outer = event.getHandle(outerToken_);
    const auto global = event.getHandle(globalToken_);
    if (!inner.isValid() || !outer.isValid() || !global.isValid())
      throw cms::Exception("DisplacedMuonDuplicateCleaner") << "Missing standard MiniAOD displaced tracks";
    std::vector<const pat::Muon*> ordered;
    std::set<unsigned long> sourceKeys;
    edm::ProductID source;
    for (const auto& mu : input) {
      const auto original = mu.originalObjectRef();
      if (ordered.empty())
        source = original.id();
      if (original.isNull() || !source.isValid() || original.id() != source || !sourceKeys.insert(original.key()).second)
        throw cms::Exception("DisplacedMuonDuplicateCleaner") << "Invalid slimmed muon source order";
      checkComponent(mu.reco::Muon::innerTrack(), mu.innerTrack(), inner.id());
      checkComponent(mu.reco::Muon::outerTrack(), mu.outerTrack(), outer.id());
      checkComponent(mu.reco::Muon::globalTrack(), mu.globalTrack(), global.id());
      ordered.push_back(&mu);
    }
    std::sort(ordered.begin(), ordered.end(), [](const pat::Muon* a, const pat::Muon* b) {
      return a->originalObjectRef().key() < b->originalObjectRef().key();
    });
    std::vector<reco::Muon> output;
    output.reserve(ordered.size());
    for (const auto* mu : ordered)
      output.push_back(static_cast<const reco::Muon&>(*mu));
    return output;
  }

  // Invariants: no two kept muons share a track; every dropped muon shares a track with a kept muon of
  // better rank (higher type rank, or equal type rank and lower index).
  static void check(const std::vector<std::vector<RefKey>>& keys,
                    const std::vector<int>& rank,
                    const std::vector<bool>& kept) {
    const size_t n = keys.size();
    auto better = [&](size_t a, size_t b) { return rank[a] != rank[b] ? rank[a] > rank[b] : a < b; };
    for (size_t i = 0; i < n; ++i) {
      bool justified = kept[i];
      for (size_t j = 0; j < n; ++j) {
        if (j == i || !kept[j] || !share(keys[i], keys[j]))
          continue;
        if (kept[i])
          throw cms::Exception("DisplacedMuonDuplicateCleaner")
              << "kept muons " << i << " and " << j << " share a track";
        if (better(j, i))
          justified = true;
      }
      if (!justified)
        throw cms::Exception("DisplacedMuonDuplicateCleaner")
            << "muon " << i << " dropped without a better-ranked kept sharer";
    }
  }

  const bool useSlimmed_;
  const edm::EDGetTokenT<std::vector<reco::Muon>> muonToken_;
  edm::EDGetTokenT<std::vector<pat::Muon>> slimmedToken_;
  edm::EDGetTokenT<reco::TrackCollection> innerToken_, outerToken_, globalToken_;
  const bool validate_;
  const edm::EDPutTokenT<std::vector<reco::Muon>> muonPut_;
  const edm::EDPutTokenT<std::vector<int>> indexPut_;
  const edm::EDPutTokenT<int> nRawPut_;
};

DEFINE_FWK_MODULE(DisplacedMuonDuplicateCleaner);
