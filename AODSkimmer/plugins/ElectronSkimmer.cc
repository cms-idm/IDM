// -*- C++ -*-
//
// Package:    iDMe/ElectronSkimmer
// Class:      ElectronSkimmer
//
/**\class ElectronSkimmer ElectronSkimmer.cc iDMe/ElectronSkimmer/plugins/ElectronSkimmer.cc

 Description: MiniAOD skimmer for iDM analysis with electrons
*/
//
// Original Author:  Samuel Bright-Thonney
//         Created:  Tue, 21 Sep 2021 17:00:38 GMT
//
// Muon modifications by:  Alaa Adel Abdelhamid
//         Last Modified:  Wed, 16 Sep 2026 (STA and Station-1/2 reco propagation)
//

#include <algorithm>
#include "FWCore/Utilities/interface/Exception.h"
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <limits>
#include <random>
#include <vector>
#include <set>
#include <boost/format.hpp>
#include <boost/any.hpp>

// user include files
#include "CommonTools/UtilAlgos/interface/TFileService.h"

#include "CondFormats/JetMETObjects/interface/JetCorrectorParameters.h"
#include "CondFormats/JetMETObjects/interface/JetCorrectionUncertainty.h"

#include "FWCore/Framework/interface/Frameworkfwd.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/Framework/interface/ESHandle.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/MakerMacros.h"
#include "FWCore/MessageLogger/interface/MessageLogger.h"
#include "FWCore/ParameterSet/interface/ConfigurationDescriptions.h"
#include "FWCore/ParameterSet/interface/ParameterSetDescription.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/ServiceRegistry/interface/Service.h"
#include "FWCore/ServiceRegistry/interface/ServiceMaker.h"
#include "FWCore/Common/interface/TriggerNames.h"
#include "FWCore/Common/interface/Provenance.h"

#include "HLTrigger/HLTcore/interface/HLTConfigProvider.h"

#include "DataFormats/BTauReco/interface/JetTag.h"
#include "DataFormats/HLTReco/interface/TriggerObject.h"
#include "DataFormats/HLTReco/interface/TriggerEvent.h"
#include "DataFormats/TrackReco/interface/Track.h"
#include "DataFormats/TrackReco/interface/TrackFwd.h"
#include "DataFormats/PatCandidates/interface/Electron.h"
#include "DataFormats/PatCandidates/interface/MET.h"
#include "DataFormats/PatCandidates/interface/Jet.h"
#include "DataFormats/PatCandidates/interface/Muon.h"
#include "DataFormats/PatCandidates/interface/Photon.h"
#include "DataFormats/PatCandidates/interface/Conversion.h"
#include "DataFormats/PatCandidates/interface/PackedCandidate.h"
#include "DataFormats/PatCandidates/interface/PackedGenParticle.h"
#include "DataFormats/PatCandidates/interface/IsolatedTrack.h"
#include "DataFormats/PatCandidates/interface/PFIsolation.h"
#include "DataFormats/EgammaCandidates/interface/GsfElectron.h"
#include "DataFormats/EgammaCandidates/interface/Photon.h"
#include "DataFormats/EgammaCandidates/interface/Conversion.h"
#include "DataFormats/HepMCCandidate/interface/GenParticle.h"
#include "DataFormats/JetReco/interface/GenJet.h"
#include "DataFormats/JetReco/interface/PFJet.h"
#include "DataFormats/METReco/interface/PFMET.h"
#include "DataFormats/METReco/interface/PFMETCollection.h"
#include "DataFormats/METReco/interface/CaloMET.h"
#include "DataFormats/METReco/interface/GenMET.h"
#include "DataFormats/VertexReco/interface/Vertex.h"
#include "DataFormats/TrackReco/interface/HitPattern.h"
#include "DataFormats/Math/interface/deltaR.h"
#include "DataFormats/Math/interface/deltaPhi.h"
#include "DataFormats/Math/interface/LorentzVector.h"
#include "DataFormats/GeometryVector/interface/GlobalPoint.h"
#include "DataFormats/Common/interface/RefVector.h"

#include "JetMETCorrections/JetCorrector/interface/JetCorrector.h"
#include "JetMETCorrections/Objects/interface/JetCorrectionsRecord.h"
#include "JetMETCorrections/Modules/interface/JetResolution.h"

#include "TrackingTools/TransientTrack/interface/TransientTrack.h"
#include "TrackingTools/TransientTrack/interface/TransientTrackBuilder.h"
#include "TrackingTools/Records/interface/TransientTrackRecord.h"

#include "RecoVertex/VertexPrimitives/interface/TransientVertex.h"
#include "RecoVertex/KalmanVertexFit/interface/KalmanVertexFitter.h"

// stuff for kinematic vertex fit
#include "RecoVertex/KinematicFitPrimitives/interface/ParticleMass.h"
#include "RecoVertex/KinematicFitPrimitives/interface/MultiTrackKinematicConstraint.h"
#include "RecoVertex/KinematicFitPrimitives/interface/KinematicParticleFactoryFromTransientTrack.h"
#include "RecoVertex/KinematicFit/interface/KinematicConstrainedVertexFitter.h"
#include "RecoVertex/KinematicFit/interface/TwoTrackMassKinematicConstraint.h"
#include "RecoVertex/KinematicFit/interface/KinematicParticleVertexFitter.h"
#include "RecoVertex/KinematicFit/interface/KinematicParticleFitter.h"
#include "RecoVertex/KinematicFit/interface/MassKinematicConstraint.h"

#include "SimDataFormats/PileupSummaryInfo/interface/PileupSummaryInfo.h"
#include "SimDataFormats/GeneratorProducts/interface/GenEventInfoProduct.h"
#include "SimDataFormats/GeneratorProducts/interface/LHEEventProduct.h"
#include "SimDataFormats/GeneratorProducts/interface/LHERunInfoProduct.h"
#include "FWCore/Framework/interface/Run.h"

// Run3 updated paths, Run2 used RecoEgamma/EgammaTools/...
#include "CommonTools/Egamma/interface/EffectiveAreas.h"
#include "CommonTools/Egamma/interface/ConversionTools.h"

#include "iDMe/CustomTools/interface/DisplacedDileptonAOD.hh"
#include "iDMe/CustomTools/interface/JetCorrections.hh"
#include "iDMe/CustomTools/interface/NtupleContainerV2.hh"
#include "iDMe/AODSkimmer/plugins/MuMuVtx.h"
//#include "iDMe/CustomTools/interface/IsolationCalculator.hh"
#include "iDMe/CustomTools/interface/Helpers.hh"

#include "DataFormats/MuonReco/interface/Muon.h"  // for SF computation, add prompt muon channels

// Gen-muon propagation to the muon system
#include "MagneticField/Engine/interface/MagneticField.h"
#include "MagneticField/Records/interface/IdealMagneticFieldRecord.h"
#include "MuonAnalysis/MuonAssociators/interface/PropagateToMuonSetup.h"
#include "DataFormats/GeometrySurface/interface/BoundCylinder.h"
#include "DataFormats/GeometrySurface/interface/BoundDisk.h"
#include "RecoMuon/DetLayers/interface/MuonDetLayerGeometry.h"
#include "RecoMuon/Records/interface/MuonRecoGeometryRecord.h"
#include "TrackingTools/DetLayers/interface/DetLayer.h"
#include "TrackingTools/GeomPropagators/interface/Propagator.h"
#include "TrackingTools/Records/interface/TrackingComponentsRecord.h"
#include "TrackingTools/TrajectoryState/interface/FreeTrajectoryState.h"
#include "TrackingTools/TrajectoryState/interface/TrajectoryStateOnSurface.h"
#include "DataFormats/TrajectoryState/interface/TrackCharge.h"

#include "TTree.h"
#include "TFile.h"
#include "TMath.h"

class ElectronSkimmer : public edm::one::EDAnalyzer<edm::one::WatchRuns, edm::one::SharedResources>  {
   public:
      explicit ElectronSkimmer(const edm::ParameterSet&);
      ~ElectronSkimmer();

      static void fillDescriptions(edm::ConfigurationDescriptions& descriptions);


   private:
      bool getCollections(const edm::Event&);
      // Run3 added
      bool passesDisplacedID(const reco::Track&) const;
      virtual void beginJob() override;
      virtual void beginRun(edm::Run const&, edm::EventSetup const&) override;
      virtual void analyze(const edm::Event&, const edm::EventSetup&) override;
      virtual void endRun(edm::Run const&, edm::EventSetup const&) override;
      virtual void endJob() override;

      // ----------member data ---------------------------
      TTree *outT;
      NtupleContainerV2 nt;
      edm::Service<TFileService> fs;

      // Slim, all-events tree for background samples: written to its own
      // output file (not managed by TFileService) since it lives alongside,
      // not inside, the full ntuple file.
      TFile *slimTFile_;
      TTree *outT_slim;
      std::string slimOutfile_;

      std::mt19937 m_random_generator;

      bool isData;
      bool isSignal;
      // Selects the criterion gating the full-event background stream: "metThreshold" (ptmiss
      // cut) or "hlt" (OR of hltSelectionPaths_). Irrelevant for signal.
      std::string selectionMode_;
      double metThreshold_;
      std::vector<std::string> hltSelectionPaths_;
      std::string year;
      const std::string triggerProcessName_;
      // Run3 modified
      std::string metFilterName_;
      std::vector<std::string> metFilters_;
      std::vector<std::string> trigPaths_;
      // Electron isolation effective areas
      EffectiveAreas effectiveAreas_;

      // Tokens 
      const edm::EDGetTokenT<vector<pat::Electron> > recoElectronToken_;
      const edm::EDGetTokenT<vector<pat::Electron> > recoNanoElectronToken_;
      const edm::EDGetTokenT<vector<pat::Electron> >lowPtElectronToken_;
      const edm::EDGetTokenT<vector<pat::Electron> >lowPtNanoElectronToken_;
      const edm::EDGetTokenT<vector<pat::PackedCandidate> > packedPFCandToken_;
      const edm::EDGetTokenT<vector<pat::PackedCandidate> > lostTracksToken_;
      const edm::EDGetTokenT<vector<pat::Jet> > recoJetToken_;
      const edm::EDGetTokenT<GenEventInfoProduct> genEvtInfoToken_;
      const edm::EDGetTokenT<std::vector<PileupSummaryInfo> > pileupInfosToken_;
      const edm::EDGetTokenT<double> rhoToken_;
      const edm::EDGetTokenT<vector<reco::GenParticle> > genParticleToken_;
      const edm::EDGetTokenT<vector<reco::GenJet> > genJetToken_;
      const edm::EDGetTokenT<vector<reco::GenMET> > genMETToken_;
      const edm::EDGetTokenT<vector<reco::Vertex> > primaryVertexToken_;
      const edm::EDGetTokenT<reco::BeamSpot> beamspotToken_;
      const edm::EDGetTokenT<vector<reco::Conversion> > conversionsToken_;
      const edm::EDGetTokenT<vector<pat::Photon> > photonsToken_;
      const edm::EDGetTokenT<vector<pat::Photon> > ootPhotonsToken_;
      const edm::EDGetTokenT<vector<pat::MET> > METToken_;
      const edm::EDGetTokenT<vector<pat::MET> > puppiMETToken_;
      const edm::EDGetTokenT<edm::TriggerResults> trigResultsToken_;
      const edm::EDGetTokenT<edm::TriggerResults> metFilterResultsToken_;
      const edm::EDGetTokenT<vector<pat::IsolatedTrack> > isoTrackToken_;
      const edm::EDGetTokenT<vector<pat::Muon> > pfRecoMuToken_;
      // Run3 additions
      const edm::ESGetToken<TransientTrackBuilder, TransientTrackRecord> ttkToken_;

      // Real CMSSW propagation for charged gen leptons, PF muons, signal
      // gen leptons, standard standalone tracks, and DSA tracks.
      // Stations 1 and 2 use the standard PropagateToMuon helper. Stations 3
      // and 4 use the same magnetic field, stepping-helix propagator, and
      // MuonDetLayerGeometry through the generic surface helper below.
      const edm::ESGetToken<MagneticField, IdealMagneticFieldRecord> magneticFieldToken_;
      const PropagateToMuonSetup genMuonPropagatorSetupSt1_;
      const PropagateToMuonSetup genMuonPropagatorSetupSt2_;
      PropagateToMuon genMuonPropagatorSt1_;
      PropagateToMuon genMuonPropagatorSt2_;
      const edm::ESGetToken<MuonDetLayerGeometry, MuonRecoGeometryRecord> muonGeometryToken_;
      const edm::ESGetToken<Propagator, TrackingComponentsRecord> stationPropagatorAlongToken_;
      // mumuvtx PCA: original tracks to the fitted vertex, as PreselectedVertexing.
      const edm::ESGetToken<Propagator, TrackingComponentsRecord> mumuVertexPropagatorToken_;

      const edm::EDGetTokenT<vector<reco::Track> > staMuonToken_;
      const edm::EDGetTokenT<vector<reco::Track> > dsaMuonToken_;
      const edm::EDGetTokenT<vector<reco::Track> > displacedTrackToken_;
      const edm::EDGetTokenT<vector<reco::Track> > displacedGlobalTrackToken_;
      const edm::EDGetTokenT<vector<reco::Muon> > recoDisplacedMuonToken_;
      const edm::EDGetTokenT<vector<pat::Muon> > slimmedDisplacedMuonToken_;
      // DisplacedMuonDuplicateCleaner products; unset when displacedMuons is the raw collection.
      edm::EDGetTokenT<vector<int> > displacedMuonOriginalIndexToken_;
      edm::EDGetTokenT<int> displacedMuonNRawToken_;
      // Added to allow "RECO" or "PAT" tags
      edm::EDGetTokenT<vector<reco::Conversion> > conversionsAltToken_;
      edm::EDGetTokenT<edm::TriggerResults> metFilterResultsAltToken_;
      edm::EDGetTokenT<vector<pat::IsolatedTrack> > isoTrackAltToken_;

      // LHE provenance (per-event LHE_available, per-run header record) and prompt gen photons (MC), computed for
      // every event before the background gate: written to the slim tree (every background event) and to the full
      // tree (events passing the gate; every signal event). LHE products are absent for Pythia-only samples:
      // LHE_available = 0 unless requireLHE_, which makes a missing product fatal.
      bool requireLHE_;
      double genPhotonMinPt_;
      std::vector<std::string> inputFileNames_;
      edm::EDGetTokenT<LHEEventProduct> lheEventToken_;
      edm::EDGetTokenT<LHERunInfoProduct> lheRunInfoToken_;
      edm::EDGetTokenT<vector<pat::PackedGenParticle> > packedGenToken_;
      // Per-run LHE header record (ntuples/runinfo). Runs with the same number in consecutive input files are
      // merged by the framework (LHERunInfoProduct::mergeProduct keeps one copy of identical headers, tolerates
      // differing seeds, appends any other differing header), so a card that differs between files shows up as
      // a second run_card header in the same entry.
      TTree *runInfoT_;
      unsigned int runInfoRun_;
      bool runInfoLHEAvailable_;
      std::vector<std::string> runInfoHeaderTags_;
      std::vector<std::string> runInfoHeaderTexts_;
      std::vector<std::string> runInfoInputFiles_;

      // Handles
      edm::Handle<vector<pat::Electron> > recoElectronHandle_;
      edm::Handle<vector<pat::Electron> > recoNanoElectronHandle_;
      edm::Handle<vector<pat::Electron> > lowPtElectronHandle_;
      edm::Handle<vector<pat::Electron> >lowPtNanoElectronHandle_;
      edm::Handle<vector<pat::PackedCandidate> > packedPFCandHandle_;
      edm::Handle<vector<pat::PackedCandidate> > lostTracksHandle_;
      edm::Handle<vector<pat::Jet> > recoJetHandle_;
      edm::Handle<GenEventInfoProduct> genEvtInfoHandle_;
      edm::Handle<std::vector<PileupSummaryInfo> > pileupInfosHandle_;
      edm::Handle<double> rhoHandle_;
      edm::Handle<vector<reco::GenParticle> > genParticleHandle_;
      edm::Handle<vector<reco::GenJet> > genJetHandle_;
      edm::Handle<vector<reco::GenMET> > genMETHandle_;
      edm::Handle<vector<reco::Vertex> > primaryVertexHandle_;
      edm::Handle<reco::BeamSpot> beamspotHandle_;
      edm::Handle<vector<reco::Conversion> > conversionsHandle_;
      edm::Handle<vector<pat::Photon> > photonsHandle_;
      edm::Handle<vector<pat::Photon> > ootPhotonsHandle_;
      edm::Handle<vector<pat::MET> > METHandle_;
      edm::Handle<vector<pat::MET> > puppiMETHandle_;
      edm::Handle<edm::TriggerResults> trigResultsHandle_;
      edm::Handle<edm::TriggerResults> metFilterResultsHandle_;
      edm::Handle<vector<pat::IsolatedTrack> > isoTrackHandle_;
      edm::Handle<vector<pat::Muon> > pfRecoMuHandle_;
      // Run3 addition
      edm::Handle<vector<reco::Track>> staMuonHandle_;
      edm::Handle<vector<reco::Track>> dsaMuonHandle_;
      edm::Handle<vector<reco::Track>> displacedTrackHandle_;
      edm::Handle<vector<reco::Track>> displacedGlobalTrackHandle_;
      edm::Handle<vector<reco::Muon>> recoDisplacedMuonHandle_;
      edm::Handle<vector<pat::Muon>> slimmedDisplacedMuonHandle_;
  
      // Trigger variables
      std::vector<std::string> trigPathsWithVersion_;
      std::vector<bool> trigExist_;
      HLTConfigProvider hltConfig_;
      HLTConfigProvider metFilterConfig_;
};
//
// constants, enums and typedefs
//


namespace {

const reco::GenParticle* getMotherAsGenParticle(const reco::Candidate* cand) {
   if (!cand) return nullptr;
   if (cand->numberOfMothers() == 0) return nullptr;
   return dynamic_cast<const reco::GenParticle*>(cand->mother(0));
}

const reco::GenParticle* firstDifferentMotherInSamePdgChain(const reco::GenParticle& p) {
   const reco::GenParticle* cur = &p;
   std::set<const reco::GenParticle*> seen;

   while (cur) {
      if (seen.count(cur)) return nullptr;
      seen.insert(cur);

      const reco::GenParticle* mom = getMotherAsGenParticle(cur);
      if (!mom) return nullptr;

      if (mom->pdgId() != p.pdgId()) {
         return mom;
      }

      cur = mom;
   }

   return nullptr;
}

int immediateMotherID(const reco::GenParticle& p) {
   const reco::GenParticle* mom = getMotherAsGenParticle(&p);
   return mom ? mom->pdgId() : 0;
}

int firstDifferentMotherID(const reco::GenParticle& p) {
   const reco::GenParticle* mom = firstDifferentMotherInSamePdgChain(p);
   return mom ? mom->pdgId() : 0;
}

bool isFinalSignalMuonFromChi2(const reco::GenParticle& p, int chi2PdgId = 1000023) {
   if (std::abs(p.pdgId()) != 13) return false;
   if (p.status() != 1) return false;
   if (!p.isLastCopy()) return false;

   const reco::GenParticle* mom = firstDifferentMotherInSamePdgChain(p);
   if (!mom) return false;

   return std::abs(mom->pdgId()) == std::abs(chi2PdgId);
}

bool isGenLepton(const reco::GenParticle& p) {
   const int absID = std::abs(p.pdgId());
   return absID >= 11 && absID <= 16;
}

constexpr int kPropagationNotAttempted = 0;
constexpr int kPropagationFailed = 1;
constexpr int kPropagationSucceeded = 2;

constexpr int kPFMuonNoTrack = 0;
constexpr int kPFMuonGlobalTrack = 1;
constexpr int kPFMuonOuterTrack = 2;
constexpr int kPFMuonInnerTrack = 3;

struct PropagatedMuonAtStation {
   bool valid = false;

   // Position of the propagated state at the muon-station surface.
   // This matches the L1AnalysisRecoMuon2.cc convention: eta/phi from globalPosition().
   float eta = -999.0;
   float phi = -999.0;

   // Momentum direction at the same surface. Keep this as a diagnostic because
   // for truth/reco matching the momentum-direction dR may be more meaningful
   // than the position eta/phi.
   float momEta = -999.0;
   float momPhi = -999.0;

   // Cartesian momentum components are retained so the propagated momentum
   // four-vector can be written without reconstructing it from eta/phi.
   float px = 0.0;
   float py = 0.0;
   float pz = 0.0;
};

PropagatedMuonAtStation invalidPropagatedMuonAtStation() {
   return PropagatedMuonAtStation{};
}

PropagatedMuonAtStation tsosToPropagatedMuonAtStation(const TrajectoryStateOnSurface& tsos) {
   PropagatedMuonAtStation out;
   if (!tsos.isValid()) return out;

   out.valid = true;
   out.eta = tsos.globalPosition().eta();
   out.phi = tsos.globalPosition().phi();
   out.momEta = tsos.globalMomentum().eta();
   out.momPhi = tsos.globalMomentum().phi();
   out.px = tsos.globalMomentum().x();
   out.py = tsos.globalMomentum().y();
   out.pz = tsos.globalMomentum().z();
   return out;
}

math::XYZTLorentzVector propagatedMomentumP4(
   const PropagatedMuonAtStation& propagated,
   double sourceMass
) {
   if (!propagated.valid) return math::XYZTLorentzVector(0., 0., 0., 0.);

   const double mass = std::max(0.0, sourceMass);
   const double momentum2 =
      propagated.px * propagated.px +
      propagated.py * propagated.py +
      propagated.pz * propagated.pz;
   const double energy = std::sqrt(momentum2 + mass * mass);
   return math::XYZTLorentzVector(
      propagated.px,
      propagated.py,
      propagated.pz,
      energy
   );
}

PropagatedMuonAtStation propagateGenChargedParticleToStation(
   const reco::GenParticle& genParticle,
   const MagneticField* magneticField,
   const PropagateToMuon& propagator
) {
   if (!magneticField) return invalidPropagatedMuonAtStation();
   if (genParticle.charge() == 0) return invalidPropagatedMuonAtStation();

   const GlobalPoint startPos(
      genParticle.vx(),
      genParticle.vy(),
      genParticle.vz()
   );
   const GlobalVector startMom(
      genParticle.px(),
      genParticle.py(),
      genParticle.pz()
   );

   const FreeTrajectoryState startState(
      startPos,
      startMom,
      TrackCharge(genParticle.charge()),
      magneticField
   );

   return tsosToPropagatedMuonAtStation(propagator.extrapolate(startState));
}

PropagatedMuonAtStation propagateRecoTrackToStation(
   const reco::Track& track,
   const PropagateToMuon& propagator
) {
   return tsosToPropagatedMuonAtStation(propagator.extrapolate(track));
}

const reco::Track* selectPFMuonPropagationTrack(
   const pat::Muon& muon,
   int& trackType
) {
   trackType = kPFMuonNoTrack;

   const auto globalTrack = muon.globalTrack();
   if (globalTrack.isNonnull() && globalTrack.isAvailable()) {
      trackType = kPFMuonGlobalTrack;
      return globalTrack.get();
   }

   const auto outerTrack = muon.outerTrack();
   if (outerTrack.isNonnull() && outerTrack.isAvailable()) {
      trackType = kPFMuonOuterTrack;
      return outerTrack.get();
   }

   const auto innerTrack = muon.innerTrack();
   if (innerTrack.isNonnull() && innerTrack.isAvailable()) {
      trackType = kPFMuonInnerTrack;
      return innerTrack.get();
   }

   return nullptr;
}

// Propagate to the physical station-3 or station-4 surface. CMSSW's
// PropagateToMuon helper exposes only station 1/2 through useStation2, so the
// two outer stations are handled explicitly from MuonDetLayerGeometry.
//
// DT layers are ordered MB1..MB4. CSC layers contain two ME1 surfaces, so
// ME2, ME3, and ME4 have indices 2, 3, and 4, respectively.
PropagatedMuonAtStation propagateFreeStateToOuterMuonStation(
   const FreeTrajectoryState& startState,
   int station,
   const MuonDetLayerGeometry& muonGeometry,
   const Propagator& propagatorAlong
) {
   if (station < 3 || station > 4) return invalidPropagatedMuonAtStation();
   if (startState.momentum().mag() == 0.0) return invalidPropagatedMuonAtStation();

   const size_t dtIndex = static_cast<size_t>(station - 1);
   const size_t cscIndex = static_cast<size_t>(station);

   const auto& dtLayers = muonGeometry.allDTLayers();
   const auto& forwardCSCLayers = muonGeometry.forwardCSCLayers();
   const auto& backwardCSCLayers = muonGeometry.backwardCSCLayers();
   if (dtIndex >= dtLayers.size() ||
       cscIndex >= forwardCSCLayers.size() ||
       cscIndex >= backwardCSCLayers.size()) {
      return invalidPropagatedMuonAtStation();
   }

   const auto* barrelCylinder =
      dynamic_cast<const BoundCylinder*>(&dtLayers[dtIndex]->surface());
   const auto* endcapDisk = dynamic_cast<const BoundDisk*>(
      &(startState.momentum().eta() > 0.0
           ? forwardCSCLayers[cscIndex]->surface()
           : backwardCSCLayers[cscIndex]->surface())
   );
   if (!barrelCylinder || !endcapDisk) return invalidPropagatedMuonAtStation();

   // Match PropagateToMuon's simple-geometry behavior: accept the barrel
   // intersection only inside the actual DT cylinder length; otherwise test
   // the corresponding positive/negative CSC disk and its radial bounds.
   auto tsos = propagatorAlong.propagate(startState, *barrelCylinder);
   if (tsos.isValid() &&
       std::abs(tsos.globalPosition().z()) <= barrelCylinder->bounds().length() / 2.0) {
      return tsosToPropagatedMuonAtStation(tsos);
   }

   tsos = propagatorAlong.propagate(startState, *endcapDisk);
   if (tsos.isValid()) {
      const double rho = tsos.globalPosition().perp();
      if (rho >= endcapDisk->innerRadius() && rho <= endcapDisk->outerRadius()) {
         return tsosToPropagatedMuonAtStation(tsos);
      }
   }

   return invalidPropagatedMuonAtStation();
}

PropagatedMuonAtStation propagateGenMuonToOuterStation(
   const reco::GenParticle& genMuon,
   const MagneticField* magneticField,
   int station,
   const MuonDetLayerGeometry& muonGeometry,
   const Propagator& propagatorAlong
) {
   if (!magneticField) return invalidPropagatedMuonAtStation();
   if (std::abs(genMuon.pdgId()) != 13 || genMuon.charge() == 0) {
      return invalidPropagatedMuonAtStation();
   }

   const FreeTrajectoryState startState(
      GlobalPoint(genMuon.vx(), genMuon.vy(), genMuon.vz()),
      GlobalVector(genMuon.px(), genMuon.py(), genMuon.pz()),
      TrackCharge(genMuon.charge()),
      magneticField
   );
   return propagateFreeStateToOuterMuonStation(
      startState, station, muonGeometry, propagatorAlong
   );
}

PropagatedMuonAtStation propagateRecoTrackToOuterStation(
   const reco::Track& track,
   const MagneticField* magneticField,
   int station,
   const MuonDetLayerGeometry& muonGeometry,
   const Propagator& propagatorAlong
) {
   if (!magneticField || track.charge() == 0) {
      return invalidPropagatedMuonAtStation();
   }

   const FreeTrajectoryState startState(
      GlobalPoint(track.vx(), track.vy(), track.vz()),
      GlobalVector(track.px(), track.py(), track.pz()),
      TrackCharge(track.charge()),
      magneticField
   );
   return propagateFreeStateToOuterMuonStation(
      startState, station, muonGeometry, propagatorAlong
   );
}


float nearestPropagatedMatchSameSign(
   const PropagatedMuonAtStation& genProp,
   int genCharge,
   const std::vector<PropagatedMuonAtStation>& recoProps,
   const std::vector<int>& recoCharges,
   int& bestIdx,
   bool useMomentumDirection = false
) {
   float bestDR = 999.0;
   bestIdx = -1;

   if (!genProp.valid) return bestDR;
   if (recoProps.size() != recoCharges.size()) return bestDR;

   const float genEta = useMomentumDirection ? genProp.momEta : genProp.eta;
   const float genPhi = useMomentumDirection ? genProp.momPhi : genProp.phi;

   for (size_t i = 0; i < recoProps.size(); i++) {
      if (recoCharges[i] != genCharge) continue;
      if (!recoProps[i].valid) continue;

      const float recoEta = useMomentumDirection ? recoProps[i].momEta : recoProps[i].eta;
      const float recoPhi = useMomentumDirection ? recoProps[i].momPhi : recoProps[i].phi;

      const float dR = reco::deltaR(genEta, genPhi, recoEta, recoPhi);
      if (dR < bestDR) {
         bestDR = dR;
         bestIdx = static_cast<int>(i);
      }
   }

   return bestDR;
}

}  // namespace


//
// static data member definitions
//

//
// constructors and destructor
//
ElectronSkimmer::ElectronSkimmer(const edm::ParameterSet& ps)
 :
   slimTFile_(nullptr),
   outT_slim(nullptr),
   slimOutfile_(ps.getParameter<std::string>("slimOutfile")),
   isData(ps.getParameter<bool>("isData")),
   isSignal(ps.getParameter<bool>("isSignal")),
   selectionMode_(ps.getParameter<std::string>("selectionMode")),
   metThreshold_(ps.getParameter<double>("metThreshold")),
   hltSelectionPaths_(ps.getParameter<std::vector<std::string> >("hltSelectionPaths")),
   year(ps.getParameter<std::string>("year")),
   triggerProcessName_(ps.getParameter<std::string>("triggerProcessName")),
   metFilterName_(ps.getParameter<std::string>("metFilterName")),
   metFilters_(ps.getParameter<std::vector<std::string> >("metFilters")),
   trigPaths_(ps.getParameter<std::vector<std::string> >("triggerPaths")),
   effectiveAreas_((ps.getParameter<edm::FileInPath>("effAreasConfigFile")).fullPath()),
   recoElectronToken_(consumes<vector<pat::Electron> >(ps.getParameter<edm::InputTag>("recoElectron"))),
   recoNanoElectronToken_(consumes<vector<pat::Electron> >(ps.getParameter<edm::InputTag>("nanoElectron"))),
   lowPtElectronToken_(consumes<vector<pat::Electron> >(ps.getParameter<edm::InputTag>("lowPtElectron"))),
   lowPtNanoElectronToken_(consumes<vector<pat::Electron> >(ps.getParameter<edm::InputTag>("lowPtNanoElectron"))),
   packedPFCandToken_(consumes<vector<pat::PackedCandidate> >(ps.getParameter<edm::InputTag>("pfCands"))),
   lostTracksToken_(consumes<vector<pat::PackedCandidate> >(ps.getParameter<edm::InputTag>("lostTracks"))),
   recoJetToken_(consumes<vector<pat::Jet> >(ps.getParameter<edm::InputTag>("jets"))),
   genEvtInfoToken_(consumes<GenEventInfoProduct>(ps.getParameter<edm::InputTag>("genEvt"))),
   pileupInfosToken_(consumes<std::vector<PileupSummaryInfo> >(ps.getParameter<edm::InputTag>("pileups"))),
   rhoToken_(consumes<double>(ps.getParameter<edm::InputTag>("rho"))),
   genParticleToken_(consumes<vector<reco::GenParticle> >(ps.getParameter<edm::InputTag>("genParticle"))),
   genJetToken_(consumes<vector<reco::GenJet> >(ps.getParameter<edm::InputTag>("genJet"))),
   genMETToken_(consumes<vector<reco::GenMET> >(ps.getParameter<edm::InputTag>("genMET"))),
   primaryVertexToken_(consumes<vector<reco::Vertex> >(ps.getParameter<edm::InputTag>("primaryVertex"))),
   beamspotToken_(consumes<reco::BeamSpot>(ps.getParameter<edm::InputTag>("beamspot"))),
   conversionsToken_(consumes<vector<reco::Conversion> >(ps.getParameter<edm::InputTag>("conversions"))),
   photonsToken_(consumes<vector<pat::Photon> >(ps.getParameter<edm::InputTag>("photons"))),
   ootPhotonsToken_(consumes<vector<pat::Photon> >(ps.getParameter<edm::InputTag>("ootPhotons"))),
   METToken_(consumes<vector<pat::MET> >(ps.getParameter<edm::InputTag>("MET"))),
   puppiMETToken_(consumes<vector<pat::MET> >(ps.getParameter<edm::InputTag>("puppiMET"))),
   trigResultsToken_(consumes<edm::TriggerResults>(ps.getParameter<edm::InputTag>("trigResults"))),
   metFilterResultsToken_(consumes<edm::TriggerResults>(ps.getParameter<edm::InputTag>("metFilterResults"))),
   isoTrackToken_(consumes<vector<pat::IsolatedTrack> >(ps.getParameter<edm::InputTag>("isoTracks"))),
   pfRecoMuToken_(consumes<vector<pat::Muon> >(ps.getParameter<edm::InputTag>("pfRecoMu"))),
   // Run3 additions
   ttkToken_(esConsumes(edm::ESInputTag{"", "TransientTrackBuilder"})),
   magneticFieldToken_(esConsumes<MagneticField, IdealMagneticFieldRecord>()),
   genMuonPropagatorSetupSt1_(ps.getParameter<edm::ParameterSet>("genMuonPropagatorSt1"), consumesCollector()),
   genMuonPropagatorSetupSt2_(ps.getParameter<edm::ParameterSet>("genMuonPropagatorSt2"), consumesCollector()),
   muonGeometryToken_(esConsumes<MuonDetLayerGeometry, MuonRecoGeometryRecord>()),
   stationPropagatorAlongToken_(esConsumes<Propagator, TrackingComponentsRecord>(
      ps.getParameter<edm::ESInputTag>("stationPropagatorAlong"))),
   mumuVertexPropagatorToken_(esConsumes<Propagator, TrackingComponentsRecord>(
      edm::ESInputTag("", "SteppingHelixPropagatorAny"))),
   staMuonToken_(consumes<vector<reco::Track> >(ps.getParameter<edm::InputTag>("standAloneMuons"))),
   dsaMuonToken_(consumes<vector<reco::Track> >(ps.getParameter<edm::InputTag>("displacedStandAloneMuons"))),
   displacedTrackToken_(mayConsume<vector<reco::Track> >(ps.getParameter<edm::InputTag>("displacedTracks"))),
   displacedGlobalTrackToken_(mayConsume<vector<reco::Track> >(ps.getParameter<edm::InputTag>("displacedGlobalMuons"))),
   recoDisplacedMuonToken_(mayConsume<vector<reco::Muon> >(ps.getParameter<edm::InputTag>("displacedMuons"))),
   slimmedDisplacedMuonToken_(mayConsume<vector<pat::Muon> >(ps.getParameter<edm::InputTag>("slimmedDisplacedMuons"))),
   // Added to allow "RECO" or "PAT" tags
   conversionsAltToken_(mayConsume<vector<reco::Conversion> >(edm::InputTag("reducedEgamma","reducedConversions",
       ps.getParameter<edm::InputTag>("conversions").process() == "PAT" ? "RECO" : "PAT"))),
   metFilterResultsAltToken_(mayConsume<edm::TriggerResults>(edm::InputTag("TriggerResults", "",
       ps.getParameter<edm::InputTag>("metFilterResults").process() == "PAT" ? "RECO" : "PAT"))),
   isoTrackAltToken_(mayConsume<vector<pat::IsolatedTrack> >(edm::InputTag("isolatedTracks","",
       ps.getParameter<edm::InputTag>("isoTracks").process() == "PAT" ? "RECO" : "PAT")))
{
   usesResource("TFileService");
   m_random_generator = std::mt19937(37428479);
   // Set when displacedMuons is the cleaned collection; then both products are required.
   const auto& originalIndexTag = ps.getParameter<edm::InputTag>("displacedMuonsOriginalIndex");
   const auto& nRawTag = ps.getParameter<edm::InputTag>("displacedMuonsNRaw");
   if (!originalIndexTag.label().empty())
      displacedMuonOriginalIndexToken_ = consumes<vector<int> >(originalIndexTag);
   if (!nRawTag.label().empty())
      displacedMuonNRawToken_ = consumes<int>(nRawTag);

   requireLHE_ = ps.getParameter<bool>("requireLHE");
   genPhotonMinPt_ = ps.getParameter<double>("genPhotonMinPt");
   inputFileNames_ = ps.getParameter<std::vector<std::string> >("inputFileNames");
   runInfoT_ = nullptr;
   if (!isData) {
      lheEventToken_ = mayConsume<LHEEventProduct>(ps.getParameter<edm::InputTag>("lheEvent"));
      lheRunInfoToken_ = mayConsume<LHERunInfoProduct, edm::InRun>(ps.getParameter<edm::InputTag>("lheRunInfo"));
      packedGenToken_ = consumes<vector<pat::PackedGenParticle> >(ps.getParameter<edm::InputTag>("packedGen"));
   }

}


ElectronSkimmer::~ElectronSkimmer() = default;


//
// member functions
//

void
ElectronSkimmer::beginRun(edm::Run const& iRun, edm::EventSetup const& iSetup)
{
   using namespace edm;

   // Set up HLT config
   bool changed = true;
   if (hltConfig_.init(iRun, iSetup, triggerProcessName_, changed)) {
      if (changed) {
         LogInfo("HLTConfig") << "iDMAnalyzer::beginRun: " << "hltConfig init for Run" << iRun.run();
         hltConfig_.dump("ProcessName");
         hltConfig_.dump("GlobalTag");
         hltConfig_.dump("TableName");
      }
   }
   else {
      LogError("HLTConfig") << "iDMAnalyzer::beginRun: config extraction failure with triggerProcessName -> " << triggerProcessName_;
      return;
   }

   if (metFilterConfig_.init(iRun,iSetup,metFilterName_,changed)) {
      if (changed) {
         LogInfo("HLTConfig") << "iDMAnalyzer::beginRun: " << "metFilterConfig init for Run" << iRun.run();
         metFilterConfig_.dump("ProcessName");
         metFilterConfig_.dump("GlobalTag");
         metFilterConfig_.dump("TableName");
      }
   }
   else {
      // Run3 modified to allow "RECO" or "PAT" tags
      std::string altName = (metFilterName_ == "PAT") ? "RECO" : "PAT";
      if (metFilterConfig_.init(iRun,iSetup,altName,changed)) {
         metFilterName_ = altName;
         LogInfo("HLTConfig") << "iDMAnalyzer::beginRun: metFilterConfig init succeeded with alternate process name: " << altName;
      }
      else {
         LogError("HLTConfig") << "iDMAnalyzer::beginRun: config extraction failure for both PAT and RECO process names";
         return;
      }
   }

   // Add trigger paths if they exist
   trigPathsWithVersion_.clear();
   trigExist_.clear();
   
   const std::vector<std::string>& pathNames = hltConfig_.triggerNames();

   /*std::cout << " AVAILABLE TRIGGERS" << std::endl;
   for (auto s : pathNames) {
      std::cout << s << std::endl;
   }*/
   
   // All trigger paths
   for (auto trigPathNoVersion : trigPaths_) {
      auto matchedPaths(hltConfig_.restoreVersion(pathNames, trigPathNoVersion));
      if (matchedPaths.size() == 0) {
         LogWarning("TriggerNotFound") << "Could not find matched full trigger path with --> " << trigPathNoVersion;
         trigPathsWithVersion_.push_back("None");
         trigExist_.push_back(false);
      }
      else {
         trigExist_.push_back(true);
         trigPathsWithVersion_.push_back(matchedPaths[0]);
         if (hltConfig_.triggerIndex(matchedPaths[0]) >= hltConfig_.size()) {
               LogError("TriggerError") << "Cannot find trigger path --> " << matchedPaths[0];
               return;
         }
      }
   }

   // Do NOT initialize PropagateToMuonSetup here.
   // The PropagateToMuonSetup objects were constructed with consumesCollector(),
   // whose ESGetTokens are for the Event transition. Initializing them in
   // beginRun would cause ESGetTokenWrongTransition. They are initialized
   // inside analyze(), where the EventSetup transition matches those tokens.
}


// Run3 displaced muon Id as recommended by Muon POG
bool ElectronSkimmer::passesDisplacedID(const reco::Track& dsaMuon) const {
  float validHits =  dsaMuon.hitPattern().numberOfValidMuonCSCHits() + dsaMuon.hitPattern().numberOfValidMuonDTHits();
  if(validHits > 12){
    if(dsaMuon.hitPattern().numberOfValidMuonCSCHits() != 0 || (dsaMuon.hitPattern().numberOfValidMuonCSCHits() == 0 && dsaMuon.hitPattern().numberOfValidMuonDTHits() > 18)){
      if(dsaMuon.normalizedChi2() < 2.5) {
	if(dsaMuon.ptError()/dsaMuon.pt() < 1){
          return true;
        }
      }
    }
  }
  return false;
}

// ------------ method called once each job just before starting event loop  ------------
void ElectronSkimmer::beginJob()
{
   outT = fs->make<TTree>("outT", "outT");
   if (!isData) {
      runInfoT_ = fs->make<TTree>("runinfo", "runinfo");
      runInfoT_->Branch("run", &runInfoRun_);
      runInfoT_->Branch("LHE_available", &runInfoLHEAvailable_);
      runInfoT_->Branch("headerTags", &runInfoHeaderTags_);
      runInfoT_->Branch("headerTexts", &runInfoHeaderTexts_);
      runInfoT_->Branch("inputFiles", &runInfoInputFiles_);
   }
   nt.isData_ = isData;
   nt.isSignal_ = isSignal;
   nt.SetTree(outT);
   // trigFired is a 64-bit mask (one bit per path), and trigNames_/trigPassed_ hold 100 entries
   if (trigPaths_.size() > 64) {
      throw cms::Exception("Configuration") << "ElectronSkimmer: " << trigPaths_.size()
         << " triggerPaths configured, but the trigFired bitmask holds at most 64";
   }
   for (size_t i = 0; i < trigPaths_.size(); i++) {
      nt.trigNames_[i] = trigPaths_[i];
      nt.numTrigs_++;
   }
   nt.CreateTreeBranches();

   // Slim, all-events tree -- background only. Signal is exempt from the background
   // preselection (see analyze()), so a separate slim stream would be redundant.
   if (!isSignal) {
      std::string slimName = slimOutfile_;
      if (slimName.empty()) {
         std::string mainName = fs->file().GetName();
         size_t pos = mainName.rfind(".root");
         slimName = (pos != std::string::npos) ? mainName.substr(0,pos) + "_slim.root" : mainName + "_slim.root";
      }
      slimTFile_ = new TFile(slimName.c_str(), "RECREATE");
      slimTFile_->mkdir("ntuples")->cd();
      outT_slim = new TTree("outT", "outT");
      nt.SetSlimTree(outT_slim);
      nt.CreateSlimTreeBranches();
   }
}

// ------------ method called once each job just after ending the event loop  ------------
void ElectronSkimmer::endJob() {
   if (slimTFile_) {
      slimTFile_->cd("ntuples");
      outT_slim->Write();
      slimTFile_->Close();
      delete slimTFile_;
      slimTFile_ = nullptr;
   }
}

void ElectronSkimmer::endRun(edm::Run const& iRun, edm::EventSetup const& iSetup) {
   if (isData || !runInfoT_) return;
   runInfoRun_ = iRun.run();
   runInfoHeaderTags_.clear();
   runInfoHeaderTexts_.clear();
   runInfoInputFiles_ = inputFileNames_;
   edm::Handle<LHERunInfoProduct> lheRunInfo;
   iRun.getByToken(lheRunInfoToken_, lheRunInfo);
   runInfoLHEAvailable_ = lheRunInfo.isValid();
   if (!runInfoLHEAvailable_ && requireLHE_)
      throw cms::Exception("ElectronSkimmer") << "requireLHE: no LHERunInfoProduct in run " << iRun.run();
   if (runInfoLHEAvailable_) {
      for (auto h = lheRunInfo->headers_begin(); h != lheRunInfo->headers_end(); ++h) {
         std::string text;
         for (const auto& line : h->lines()) text += line;
         runInfoHeaderTags_.push_back(h->tag());
         runInfoHeaderTexts_.push_back(text);
      }
   }
   runInfoT_->Fill();
}

// ------------ method fills 'descriptions' with the allowed parameters for the module  ------------
void
ElectronSkimmer::fillDescriptions(edm::ConfigurationDescriptions& descriptions) {
   edm::ParameterSetDescription desc;

   // Inputs from the run_ntuplizer_cfg python (cmsRun inputs)
   desc.add<bool>("isData", 0);
   desc.add<bool>("isSignal",0);
   // Criterion gating the full-event background stream; irrelevant for signal.
   // "metThreshold": nt.PFMET_Pt_ >= metThreshold. "hlt": OR of hltSelectionPaths.
   desc.add<std::string>("selectionMode", "metThreshold");
   // ptmiss threshold (GeV), used when selectionMode == "metThreshold"
   desc.add<double>("metThreshold", 200.0);
   // Trigger paths ORed together when selectionMode == "hlt". An event passes if any of these
   // fired; if none of them exist in the run's trigger menu, the event fails the selection.
   desc.add<std::vector<std::string> >("hltSelectionPaths",
       {"HLT_PFMETNoMu120_PFMHTNoMu120_IDTight", "HLT_PFMETNoMu120_PFMHTNoMu120_IDTight_PFHT60"});
   // Output file for the slim, all-events background stream. If left empty, it is derived
   // by inserting "_slim" before the ".root" extension of the main TFileService output file.
   desc.add<std::string>("slimOutfile","");
   desc.add<std::string>("year","none"); // placeholder, is updated dynamically later
   desc.add<std::string>("triggerProcessName", "HLT");
   desc.add<std::string>("metFilterName","PAT");
   desc.add<std::vector<std::string> >("metFilters",{});
   desc.add<std::vector<std::string> >("triggerPaths",{});
   desc.add<edm::FileInPath>("effAreasConfigFile");
   desc.add<edm::InputTag>("recoElectron",edm::InputTag("slimmedElectrons"));
   desc.add<edm::InputTag>("nanoElectron",edm::InputTag("slimmedElectronsWithUserDataMinimal"));
   desc.add<edm::InputTag>("lowPtElectron",edm::InputTag("slimmedLowPtElectrons"));
   desc.add<edm::InputTag>("lowPtNanoElectron",edm::InputTag("updatedLowPtElectronsWithUserData"));
   desc.add<edm::InputTag>("pfCands",edm::InputTag("packedPFCandidates"));
   desc.add<edm::InputTag>("lostTracks",edm::InputTag("lostTracks"));
   desc.add<edm::InputTag>("jets",edm::InputTag("slimmedJets"));
   desc.add<edm::InputTag>("genEvt", edm::InputTag("generator"));
   desc.add<edm::InputTag>("pileups", edm::InputTag("slimmedAddPileupInfo"));
   desc.add<edm::InputTag>("rho", edm::InputTag("fixedGridRhoFastjetAll"));   
   desc.add<edm::InputTag>("genParticle",edm::InputTag("prunedGenParticles"));
   // LHE provenance and prompt gen photons (MC)
   desc.add<edm::InputTag>("lheEvent", edm::InputTag("externalLHEProducer"));
   desc.add<edm::InputTag>("lheRunInfo", edm::InputTag("externalLHEProducer"));
   desc.add<edm::InputTag>("packedGen", edm::InputTag("packedGenParticles"));
   // Fail the job if an MC event or run has no LHE product (set for samples generated from LHE).
   desc.add<bool>("requireLHE", false);
   // Prompt status-1 gen photons stored from this pT (GeV) up; below the Zgamma generator threshold of 10 GeV.
   desc.add<double>("genPhotonMinPt", 5.);
   // Input file names, recorded in ntuples/runinfo for provenance.
   desc.add<std::vector<std::string> >("inputFileNames", {});
   desc.add<edm::InputTag>("genJet",edm::InputTag("slimmedGenJets"));
   desc.add<edm::InputTag>("genMET",edm::InputTag("genMetTrue"));
   desc.add<edm::InputTag>("primaryVertex",edm::InputTag("offlineSlimmedPrimaryVertices"));
   desc.add<edm::InputTag>("beamspot",edm::InputTag("offlineBeamSpot"));
   desc.add<edm::InputTag>("conversions",edm::InputTag("reducedEgamma","reducedConversions","PAT"));
   desc.add<edm::InputTag>("photons",edm::InputTag("slimmedPhotons"));
   desc.add<edm::InputTag>("ootPhotons",edm::InputTag("slimmedOOTPhotons"));
   desc.add<edm::InputTag>("MET",edm::InputTag("slimmedMETs"));
   desc.add<edm::InputTag>("puppiMET",edm::InputTag("slimmedMETsPuppi"));
   desc.add<edm::InputTag>("trigResults",edm::InputTag("TriggerResults","","HLT"));
   desc.add<edm::InputTag>("metFilterResults",edm::InputTag("TriggerResults","","PAT"));
   desc.add<edm::InputTag>("isoTracks",edm::InputTag("isolatedTracks","","PAT"));
   desc.add<edm::InputTag>("pfRecoMu", edm::InputTag("slimmedMuons"));
   
   // Run3 additions
   desc.add<edm::InputTag>(
      "standAloneMuons",
      edm::InputTag("standAloneMuons", "UpdatedAtVtx")
   );
   desc.add<edm::InputTag>("displacedStandAloneMuons",edm::InputTag("displacedStandAloneMuons"));
   desc.add<edm::InputTag>("displacedTracks", edm::InputTag("displacedTracks", "", "RECO"));
   desc.add<edm::InputTag>("displacedGlobalMuons", edm::InputTag("displacedGlobalMuons", "", "RECO"));
   desc.add<edm::InputTag>("displacedMuons", edm::InputTag("displacedMuons", "", "RECO"));
   // Cleaner products (cleanedDisplacedMuons_cff); empty = displacedMuons is raw, branches left empty.
   desc.add<edm::InputTag>("displacedMuonsOriginalIndex", edm::InputTag(""));
   desc.add<edm::InputTag>("displacedMuonsNRaw", edm::InputTag(""));
   // No process name: take the latest producer (PAT in our iDMmu MiniAOD, RECO in standard 2024 MiniAOD).
   desc.add<edm::InputTag>("slimmedDisplacedMuons", edm::InputTag("slimmedDisplacedMuons"));

   // Propagators used for gen/reco muon matching at the muon stations.
   // genMuonPropagatorSt1 should use useStation2 = false.
   // genMuonPropagatorSt2 should use useStation2 = true.
   edm::ParameterSetDescription genMuonPropagatorSt1Desc;
   PropagateToMuonSetup::fillPSetDescription(genMuonPropagatorSt1Desc);
   desc.add<edm::ParameterSetDescription>("genMuonPropagatorSt1", genMuonPropagatorSt1Desc);

   edm::ParameterSetDescription genMuonPropagatorSt2Desc;
   PropagateToMuonSetup::fillPSetDescription(genMuonPropagatorSt2Desc);
   desc.add<edm::ParameterSetDescription>("genMuonPropagatorSt2", genMuonPropagatorSt2Desc);

   desc.add<edm::ESInputTag>(
      "stationPropagatorAlong",
      edm::ESInputTag("", "SteppingHelixPropagatorAlong")
   );

   descriptions.add("ElectronSkimmer", desc);
}

// ------------ method called for each event  ------------
void
ElectronSkimmer::analyze(const edm::Event& iEvent, const edm::EventSetup& iSetup)
{
   using std::cout, std::endl;

   // Retrieving event data and assigning to handles
   iEvent.getByToken(recoElectronToken_,recoElectronHandle_);
   iEvent.getByToken(recoNanoElectronToken_,recoNanoElectronHandle_);
   iEvent.getByToken(lowPtElectronToken_,lowPtElectronHandle_);
   iEvent.getByToken(lowPtNanoElectronToken_,lowPtNanoElectronHandle_);
   iEvent.getByToken(packedPFCandToken_,packedPFCandHandle_);
   iEvent.getByToken(lostTracksToken_,lostTracksHandle_);
   iEvent.getByToken(recoJetToken_,recoJetHandle_);
   iEvent.getByToken(pileupInfosToken_,pileupInfosHandle_);
   iEvent.getByToken(rhoToken_,rhoHandle_);
   iEvent.getByToken(primaryVertexToken_,primaryVertexHandle_);
   iEvent.getByToken(beamspotToken_,beamspotHandle_);
   iEvent.getByToken(conversionsToken_,conversionsHandle_);
   iEvent.getByToken(photonsToken_,photonsHandle_);
   iEvent.getByToken(ootPhotonsToken_,ootPhotonsHandle_);
   iEvent.getByToken(METToken_,METHandle_);
   iEvent.getByToken(puppiMETToken_,puppiMETHandle_);
   iEvent.getByToken(trigResultsToken_,trigResultsHandle_);
   iEvent.getByToken(metFilterResultsToken_,metFilterResultsHandle_);
   iEvent.getByToken(isoTrackToken_,isoTrackHandle_);
   iEvent.getByToken(pfRecoMuToken_,pfRecoMuHandle_);
   // Run3 additions
   iEvent.getByToken(staMuonToken_,staMuonHandle_);
   iEvent.getByToken(dsaMuonToken_,dsaMuonHandle_);
   iEvent.getByToken(displacedTrackToken_,displacedTrackHandle_);
   iEvent.getByToken(displacedGlobalTrackToken_,displacedGlobalTrackHandle_);
   iEvent.getByToken(recoDisplacedMuonToken_,recoDisplacedMuonHandle_);
   iEvent.getByToken(slimmedDisplacedMuonToken_,slimmedDisplacedMuonHandle_);
   // Added to allow "RECO" or "PAT" tags
   if (!conversionsHandle_.isValid())
      iEvent.getByToken(conversionsAltToken_,conversionsHandle_);
   if (!metFilterResultsHandle_.isValid())
      iEvent.getByToken(metFilterResultsAltToken_,metFilterResultsHandle_);
   if (!isoTrackHandle_.isValid())
      iEvent.getByToken(isoTrackAltToken_,isoTrackHandle_);
   
   if (!isData) { 
      iEvent.getByToken(genEvtInfoToken_,genEvtInfoHandle_);
      iEvent.getByToken(genParticleToken_,genParticleHandle_);
      iEvent.getByToken(genJetToken_,genJetHandle_);
      iEvent.getByToken(genMETToken_,genMETHandle_);
   }

   // Clear tree branches before filling
   nt.ClearTreeBranches();

   /////////////////////////////////////////////////////////////
   // Computing derived quantities and filling the trees ///////
   /////////////////////////////////////////////////////////////

   // Creating helper function object
   Helper helper;

   // Prearing basic info
   nt.eventNum_ = iEvent.id().event();
   nt.lumiSec_ = iEvent.luminosityBlock();
   nt.runNum_ = iEvent.id().run();

   // Pileup density (event-level, always filled regardless of the background preselection below)
   nt.fixedGridRhoFastjetAll_ = rhoHandle_.isValid() ? *(rhoHandle_.product()) : -999;

   // Gen weight & gen pileup truth (event-level, always filled for MC regardless of the background preselection below)
   if (!isData) {
      nt.genwgt_ = genEvtInfoHandle_->weight();

      // LHE provenance: whether the event has an LHE product (externalLHEProducer); requireLHE makes its absence fatal.
      edm::Handle<LHEEventProduct> lheEvent;
      iEvent.getByToken(lheEventToken_, lheEvent);
      nt.lheAvailable_ = lheEvent.isValid();
      if (!nt.lheAvailable_ && requireLHE_)
         throw cms::Exception("ElectronSkimmer") << "requireLHE: no LHEEventProduct in event " << iEvent.id();

      // Prompt status-1 gen photons (prunedGenParticles keeps all prompt final-state photons) with pT >=
      // genPhotonMinPt_, and the scalar pT sum of stable hadrons (packedGenParticles without leptons, neutrinos and
      // photons) in cones of 0.05, 0.1, 0.2, 0.3, 0.4 around each, for a Frixione-type isolation profile.
      edm::Handle<vector<pat::PackedGenParticle> > packedGen;
      iEvent.getByToken(packedGenToken_, packedGen);
      for (size_t ig = 0; ig < genParticleHandle_->size(); ig++) {
         const auto& g = genParticleHandle_->at(ig);
         if (g.pdgId() != 22 || g.status() != 1 || !g.isPromptFinalState() || g.pt() < genPhotonMinPt_) continue;
         std::array<double, 5> iso = {{0., 0., 0., 0., 0.}};
         constexpr std::array<double, 5> cones = {{0.05, 0.1, 0.2, 0.3, 0.4}};
         for (const auto& pg : *packedGen) {
            const int a = std::abs(pg.pdgId());
            if (a == 22 || (a >= 11 && a <= 16)) continue;
            const double dr = reco::deltaR(g.eta(), g.phi(), pg.eta(), pg.phi());
            for (size_t k = 0; k < cones.size(); k++)
               if (dr < cones[k]) iso[k] += pg.pt();
         }
         nt.genPromptPhotonGenParticleIdx_.push_back(ig);
         nt.genPromptPhotonPt_.push_back(g.pt());
         nt.genPromptPhotonEta_.push_back(g.eta());
         nt.genPromptPhotonPhi_.push_back(g.phi());
         nt.genPromptPhotonFromHardProcess_.push_back(g.fromHardProcessFinalState());
         nt.genPromptPhotonHadIso005_.push_back(iso[0]);
         nt.genPromptPhotonHadIso01_.push_back(iso[1]);
         nt.genPromptPhotonHadIso02_.push_back(iso[2]);
         nt.genPromptPhotonHadIso03_.push_back(iso[3]);
         nt.genPromptPhotonHadIso04_.push_back(iso[4]);
      }
      nt.nGenPromptPhoton_ = nt.genPromptPhotonPt_.size();
      for (const auto & pileupInfo : *pileupInfosHandle_) {
         if (pileupInfo.getBunchCrossing() == 0) {
            nt.genpuobs_ = pileupInfo.getPU_NumInteractions();
            nt.genputrue_ = pileupInfo.getTrueNumInteractions();
            break;
         }
      }

      // Gen MET (genMetTrue), filled before the background preselection so the slim tree has it too
      if (genMETHandle_->size() > 0) {
         auto genMet = (*genMETHandle_).at(0);
         nt.genLeadMETPt_ = genMet.pt();
         nt.genLeadMETPhi_ = genMet.phi();
         nt.genLeadMETET_ = genMet.sumEt();
         nt.genLeadMETPx_ = genMet.px();
         nt.genLeadMETPy_ = genMet.py();
      }

      // Prompt gen-lepton counts, no pT/eta cuts. e/mu: isPromptFinalState() -- status 1, not from
      // hadron/muon/tau decays, so each lepton counted once and tau decay products excluded.
      // tau: isPrompt() && isLastCopy() -- one entry per prompt tau, after FSR.
      for (const auto & genParticle : *genParticleHandle_) {
         const int absId = std::abs(genParticle.pdgId());
         if (absId == 11 && genParticle.isPromptFinalState()) nt.nGenPromptEle_++;
         else if (absId == 13 && genParticle.isPromptFinalState()) nt.nGenPromptMu_++;
         else if (absId == 15 && genParticle.statusFlags().isPrompt() && genParticle.isLastCopy()) nt.nGenPromptTau_++;
      }
   }

   // MET Filters (as recommended here https://twiki.cern.ch/twiki/bin/view/CMS/MissingETOptionalFiltersRun2#UL_data)
   for (size_t i = 0; i < metFilters_.size(); i++) {
      //std::cout << "MET filter " << metFilters_[i] << " is at index " << hltConfig_.triggerIndex(metFilters_[i]) << std::endl;
      nt.METFiltersFailBits_ |= ((!(metFilterResultsHandle_->accept(metFilterConfig_.triggerIndex(metFilters_[i])))) << i);
   }

   // All triggers
   nt.fired_ = 0;
   for (size_t i = 0; i < trigPathsWithVersion_.size(); i++) {
      if (trigExist_.at(i)) {
         std::string trigPath = trigPathsWithVersion_[i];
         const bool passed = trigResultsHandle_->accept(hltConfig_.triggerIndex(trigPath));
         // cast before shifting: a bool promotes to a 32-bit int, and shifting that by >= 32 is undefined
         nt.fired_ |= (static_cast<unsigned long long>(passed) << i);
         nt.trigPassed_[i] = passed;
      }
      else {
         nt.trigPassed_[i] = false;
      }
   }

   // Handling MET //
   if (METHandle_->size() > 0) {
      auto met = (*METHandle_).at(0);
      // Current recommendation from JetMET is Type 1 : https://twiki.cern.ch/twiki/bin/view/CMS/MissingET#Recommendations_and_important_li
      auto metType = pat::MET::Type1;
      // PF MET
      nt.PFMET_Pt_ = met.corPt(metType);
      nt.PFMET_Phi_ = met.corPhi(metType);
      nt.PFMET_ET_ = met.corSumEt(metType);
      nt.PFMETJESUpPt_ = met.shiftedPt(pat::MET::JetEnUp,metType);
      nt.PFMETJESUpPhi_ = met.shiftedPhi(pat::MET::JetEnUp,metType);
      nt.PFMETJESDownPt_ = met.shiftedPt(pat::MET::JetEnDown,metType);
      nt.PFMETJESDownPhi_ = met.shiftedPhi(pat::MET::JetEnDown,metType);
      nt.PFMETJERUpPt_ = met.shiftedPt(pat::MET::JetResUp,metType);
      nt.PFMETJERUpPhi_ = met.shiftedPhi(pat::MET::JetResUp,metType);
      nt.PFMETJERDownPt_ = met.shiftedPt(pat::MET::JetResDown,metType);
      nt.PFMETJERDownPhi_ = met.shiftedPhi(pat::MET::JetResDown,metType);
      nt.PFMETUnclusteredUpPt_ = met.shiftedPt(pat::MET::UnclusteredEnUp,metType);
      nt.PFMETUnclusteredUpPhi_ = met.shiftedPhi(pat::MET::UnclusteredEnUp,metType);
      nt.PFMETUnclusteredDownPt_ = met.shiftedPt(pat::MET::UnclusteredEnDown,metType);
      nt.PFMETUnclusteredDownPhi_ = met.shiftedPhi(pat::MET::UnclusteredEnDown,metType);
      
      // Calo MET
      nt.CaloMET_Pt_ = met.caloMETPt();
      nt.CaloMET_Phi_ = met.caloMETPhi();
      nt.CaloMET_ET_ = met.caloMETSumEt();

      // Raw (uncorrected) PF MET and MET significance
      nt.PFMETRaw_Pt_ = met.uncorPt();
      nt.PFMETRaw_Phi_ = met.uncorPhi();
      nt.PFMET_significance_ = met.metSignificance();

      // Offline analogue of HLT PFMETNoMu: Type-1 PF MET with all PF muons removed, i.e.
      // the MET vector plus the pT vectors of every isPFMuon() muon (no pT cut, as at HLT)
      double noMuPx = met.corPx(metType);
      double noMuPy = met.corPy(metType);
      for (const auto & mu : *pfRecoMuHandle_) {
         if (!mu.isPFMuon()) continue;
         noMuPx += mu.px();
         noMuPy += mu.py();
      }
      nt.PFMETNoMu_Pt_ = std::hypot(noMuPx, noMuPy);
      nt.PFMETNoMu_Phi_ = std::atan2(noMuPy, noMuPx);
   }

   // Puppi MET (Type 1)
   if (puppiMETHandle_.isValid() && puppiMETHandle_->size() > 0) {
      nt.PuppiMET_Pt_ = (*puppiMETHandle_).at(0).corPt(pat::MET::Type1);
      nt.PuppiMET_Phi_ = (*puppiMETHandle_).at(0).corPhi(pat::MET::Type1);
   }

   // Offline analogue of HLT PFMHTNoMu (tight ID): |-sum of jet pT| over jets passing JetID with
   // pT > 20 GeV and |eta| < 5, with each jet's muon energy fraction removed
   {
      double mhtPx = 0, mhtPy = 0;
      for (const auto & jet : *recoJetHandle_) {
         if (jet.pt() <= 20 || std::abs(jet.eta()) >= 5.0 || !helper.JetID(jet,year)) continue;
         const double noMuFrac = 1.0 - jet.muonEnergyFraction();
         mhtPx -= jet.px() * noMuFrac;
         mhtPy -= jet.py() * noMuFrac;
      }
      nt.PFMHTNoMu_Pt_ = std::hypot(mhtPx, mhtPy);
      nt.PFMHTNoMu_Phi_ = std::atan2(mhtPy, mhtPx);
   }

   // Number of primary vertices (before the preselection so the slim tree has it too)
   nt.numPV_ = primaryVertexHandle_->size();

   // Only reconstruct electrons/jets/muons/photons/vertices (and everything derived from them)
   // for events passing the background preselection (metThreshold or hlt, see selectionMode_);
   // for background, events failing it are instead recorded (event-level info only) in the
   // slim tree below. Signal samples are exempt from this preselection and always get every
   // branch filled, regardless of the preselection outcome.
   bool passesBkgSelection;
   if (selectionMode_ == "hlt") {
      passesBkgSelection = false;
      for (const auto& path : hltSelectionPaths_) {
         for (size_t idx = 0; idx < trigPaths_.size(); idx++) {
            if (trigPaths_[idx] == path && trigExist_.at(idx) && nt.trigPassed_[idx]) {
               passesBkgSelection = true;
            }
         }
      }
   }
   else {
      passesBkgSelection = (nt.PFMET_Pt_ >= metThreshold_);
   }
   // Full readout also requires passing all MET filters, regardless of selectionMode.
   passesBkgSelection = passesBkgSelection && (nt.METFiltersFailBits_ == 0);
   bool passesPtMiss = isSignal || passesBkgSelection;
   if (passesPtMiss) {

   reco::Vertex pv = (*primaryVertexHandle_).at(0);
   nt.PV_x_ = pv.x();
   nt.PV_y_ = pv.y();
   nt.PV_z_ = pv.z();
   // (numPV_ is filled before the background preselection, see above)

   auto beamspot = *beamspotHandle_;
   // Set up objects for vertex reco - different for Run3
   const TransientTrackBuilder* theB = &iSetup.getData(ttkToken_);
   KalmanVertexFitter kvf(true);

   // Initialize before filling the displaced-track Station-1/2 states.
   // These ES tokens use the Event transition.
   genMuonPropagatorSt1_ = genMuonPropagatorSetupSt1_.init(iSetup);
   genMuonPropagatorSt2_ = genMuonPropagatorSetupSt2_.init(iSetup);

   // Keep each input product separate: the PAT displaced collection is a
   // filtered view, while the retained RECO collection contains all objects.
   const MagneticField* magneticField = &iSetup.getData(magneticFieldToken_);
   const auto& muonGeometry = iSetup.getData(muonGeometryToken_);
   const auto& stationPropagatorAlong = iSetup.getData(stationPropagatorAlongToken_);

   auto fillMuonTrack = [this, &pv, magneticField, &muonGeometry, &stationPropagatorAlong](
      const reco::Track* track, NtupleContainerV2::DisplacedTrackFields& fields,
      bool propagate) {
      if (track) {
         ++fields.n;
         constexpr float muonMass = 0.10566;
         const float p = track->p();
         fields.p4.emplace_back(track->px(), track->py(), track->pz(),
                                std::sqrt(p * p + muonMass * muonMass));
         fields.valid.push_back(1);
         fields.charge.push_back(track->charge());
         fields.extraAvailable.push_back(track->extra().isNonnull() &&
                                         track->extra().isAvailable());
         fields.ptError.push_back(track->ptError());
         fields.vxy.push_back(std::hypot(track->vx(), track->vy()));
         fields.vz.push_back(track->vz());
         fields.dxy.push_back(track->dxy(pv.position()));
         fields.dz.push_back(track->dz(pv.position()));
         fields.normalizedChi2.push_back(track->normalizedChi2());
         const auto& hits = track->hitPattern();
         fields.nMuonHits.push_back(hits.numberOfValidMuonHits());
         fields.nCSCHits.push_back(hits.numberOfValidMuonCSCHits());
         fields.nDTHits.push_back(hits.numberOfValidMuonDTHits());
         fields.nTrackerHits.push_back(hits.numberOfValidTrackerHits());
         fields.nPixelHits.push_back(hits.numberOfValidPixelHits());
         fields.nStripHits.push_back(hits.numberOfValidStripHits());
      } else {
         fields.p4.emplace_back(0., 0., 0., 0.);
         fields.valid.push_back(0);
         fields.charge.push_back(0);
         fields.extraAvailable.push_back(0);
         fields.ptError.push_back(-999.);
         fields.vxy.push_back(-999.);
         fields.vz.push_back(-999.);
         fields.dxy.push_back(-999.);
         fields.dz.push_back(-999.);
         fields.normalizedChi2.push_back(-999.);
         fields.nMuonHits.push_back(-1);
         fields.nCSCHits.push_back(-1);
         fields.nDTHits.push_back(-1);
         fields.nTrackerHits.push_back(-1);
         fields.nPixelHits.push_back(-1);
         fields.nStripHits.push_back(-1);
      }
      if (propagate) {
         auto fillStation = [track](const PropagatedMuonAtStation& state,
                                    NtupleContainerV2::DisplacedTrackPropagationFields& station) {
            station.status.push_back(!track ? kPropagationNotAttempted :
               (state.valid ? kPropagationSucceeded : kPropagationFailed));
            station.p4.push_back(propagatedMomentumP4(state, 0.10566));
            station.positionEta.push_back(state.eta);
            station.positionPhi.push_back(state.phi);
         };
         // The configured atVertex state does not require TrackExtra.
         fillStation(track ? propagateRecoTrackToStation(*track, genMuonPropagatorSt1_)
                           : invalidPropagatedMuonAtStation(), fields.propSt1);
         fillStation(track ? propagateRecoTrackToStation(*track, genMuonPropagatorSt2_)
                           : invalidPropagatedMuonAtStation(), fields.propSt2);
         fillStation(track ? propagateRecoTrackToOuterStation(
                        *track, magneticField, 3, muonGeometry, stationPropagatorAlong)
                           : invalidPropagatedMuonAtStation(), fields.propSt3);
         fillStation(track ? propagateRecoTrackToOuterStation(
                        *track, magneticField, 4, muonGeometry, stationPropagatorAlong)
                           : invalidPropagatedMuonAtStation(), fields.propSt4);
      }
   };
   auto fillRawTracks = [&fillMuonTrack](const auto& handle,
                                         NtupleContainerV2::DisplacedTrackFields& fields) {
      fields.available = handle.isValid();
      if (handle.isValid())
         for (const auto& track : *handle)
            fillMuonTrack(&track, fields, true);
   };
   fillRawTracks(displacedTrackHandle_, nt.displacedTrack_);
   fillRawTracks(displacedGlobalTrackHandle_, nt.displacedGlobalTrack_);

   auto fillMuonCollection = [&fillMuonTrack](const auto& handle,
                                              NtupleContainerV2::DisplacedMuonFields& fields,
                                              bool propagate) {
      fields.available = handle.isValid();
      if (!handle.isValid()) return;
      fields.outer.available = 1;
      fields.inner.available = 1;
      fields.global.available = 1;
      for (const auto& mu : *handle) {
         ++fields.n;
         fields.p4.emplace_back(mu.px(), mu.py(), mu.pz(), mu.energy());
         fields.charge.push_back(mu.charge());
         fields.isStandAlone.push_back(mu.isStandAloneMuon());
         fields.isTracker.push_back(mu.isTrackerMuon());
         fields.isGlobal.push_back(mu.isGlobalMuon());
         fields.isPF.push_back(mu.isPFMuon());
         fields.nMatchedStations.push_back(mu.numberOfMatchedStations());
         const auto& timing = mu.time();
         fields.timeValid.push_back(timing.nDof > 0);
         fields.timeAtIpInOut.push_back(timing.nDof > 0 ? timing.timeAtIpInOut : -999.);
         const auto& outer = mu.outerTrack();
         const auto& inner = mu.innerTrack();
         const auto& global = mu.globalTrack();
         fillMuonTrack(outer.isNonnull() && outer.isAvailable() ? outer.get() : nullptr,
                       fields.outer, propagate);
         fillMuonTrack(inner.isNonnull() && inner.isAvailable() ? inner.get() : nullptr,
                       fields.inner, propagate);
         fillMuonTrack(global.isNonnull() && global.isAvailable() ? global.get() : nullptr,
                       fields.global, propagate);
      }
   };
   fillMuonCollection(pfRecoMuHandle_, nt.slimmedMuon_, true);
   fillMuonCollection(recoDisplacedMuonHandle_, nt.recoDisplacedMuon_, true);
   // Cleaner products are absent when the input has no displacedMuons (the cleaner then puts nothing):
   // leave originalIndex empty and nRaw at -1, as RecoDisplacedMuonAvailable = 0.
   edm::Handle<vector<int>> originalIndexHandle;
   if (!displacedMuonOriginalIndexToken_.isUninitialized()) {
      originalIndexHandle = iEvent.getHandle(displacedMuonOriginalIndexToken_);
      if (originalIndexHandle.isValid()) {
         nt.recoDisplacedMuonOriginalIndex_ = *originalIndexHandle;
         if (nt.recoDisplacedMuonOriginalIndex_.size() != static_cast<size_t>(nt.recoDisplacedMuon_.n))
            throw cms::Exception("ElectronSkimmer") << "displacedMuonsOriginalIndex size "
               << nt.recoDisplacedMuonOriginalIndex_.size() << " != displacedMuons size " << nt.recoDisplacedMuon_.n;
      }
   }
   if (!displacedMuonNRawToken_.isUninitialized()) {
      const auto nRaw = iEvent.getHandle(displacedMuonNRawToken_);
      if (nRaw.isValid())
         nt.nRecoDisplacedMuonRaw_ = *nRaw;
   }
   // Dimuon pairs, fixed components and signal truth labels on the cleaned collection (needs its originalIndex;
   // skipped, with mumuvtxAvailable = 0, when either is absent). Hierarchy G > I > DSA (kb DECISIONS 2026-10-30).
   {
      const auto* vertexPropagator =
         dynamic_cast<const SteppingHelixPropagator*>(&iSetup.getData(mumuVertexPropagatorToken_));
      if (!vertexPropagator) throw cms::Exception("ElectronSkimmer") << "Expected SteppingHelixPropagatorAny";
      const bool cleaned = recoDisplacedMuonHandle_.isValid() && originalIndexHandle.isValid();
      mumuvtx::fill(nt, cleaned ? recoDisplacedMuonHandle_.product() : nullptr,
                    cleaned ? originalIndexHandle.product() : nullptr,
                    !isData && genParticleHandle_.isValid() ? genParticleHandle_.product() : nullptr,
                    beamspot, magneticField, *theB, *vertexPropagator, genMuonPropagatorSt2_, {{2, 0, 1}});
   }
   fillMuonCollection(slimmedDisplacedMuonHandle_, nt.slimmedDisplacedMuon_, true);

   // Handling Jets
   for (auto & jet : *recoJetHandle_) {
      nt.PFNJetAll_++;
      if (helper.JetID(jet,year) && jet.pt() > 30) {
         nt.PFNJet_++;
         nt.PFHT_ += jet.pt();
         if (jet.pt() > nt.PFJetPtLeading_) nt.PFJetPtLeading_ = jet.pt();
         nt.PFJetPt_.push_back(jet.pt());
         nt.PFJetEta_.push_back(jet.eta());
         nt.PFJetPhi_.push_back(jet.phi());
         auto bTag = jet.bDiscriminator("pfDeepFlavourJetTags:probb") + 

                     jet.bDiscriminator("pfDeepFlavourJetTags:probbb") + 
                     jet.bDiscriminator("pfDeepFlavourJetTags:problepb");
         nt.PFJetBTag_.push_back(bTag);
         // btagging efficiencies
         if (!isData) {
 	   nt.PFJetTruth_.push_back(jet.hadronFlavour());
           if (jet.hadronFlavour() == 5) { 
             nt.PFNbJetTrue_++; 
             nt.PFJetEffDenomPt_.push_back(jet.pt());
 
             float pt_btagEff_num = -999;
 
             if ((year == "2018") && (bTag > 0.2783)) { nt.PFNbJetTagged_++; pt_btagEff_num = jet.pt(); } 
             else if ((year == "2017") && (bTag > 0.3040)) { nt.PFNbJetTagged_++; pt_btagEff_num = jet.pt(); } 
             else if ((year == "2016") && (bTag > 0.2489)) { nt.PFNbJetTagged_++; pt_btagEff_num = jet.pt(); } 
             else if ((year == "2016APV") && (bTag > 0.2598)) { nt.PFNbJetTagged_++; pt_btagEff_num = jet.pt(); }
             nt.PFJetEffNumPt_.push_back(pt_btagEff_num); 
           }
         } 

         // For JEC
         nt.PFJetRawFactor_.push_back(jet.jecFactor("Uncorrected"));
         nt.PFJetMass_.push_back(jet.mass());
         nt.PFJetEnergy_.push_back(jet.energy());
 
         nt.PFJetArea_.push_back(jet.jetArea());
         nt.PFJetPtRaw_.push_back((1 - jet.jecFactor("Uncorrected"))*jet.pt());
         nt.PFJetEnergyRaw_.push_back((1 - jet.jecFactor("Uncorrected"))*jet.energy());
         nt.PFJetMassRaw_.push_back((1 - jet.jecFactor("Uncorrected"))*jet.mass());

         // For JER
         if (!isData) {
           double min_deltaR = 999;
           double matched_jet_pT = -999;
           double matched_jet_eta = -999;
           double matched_jet_phi = -999;
           for (const auto & genJet : *genJetHandle_) {
             double deltaR = reco::deltaR( genJet.p4(), jet.p4() );
             double deltaPt = fabs( genJet.pt() - jet.pt() );
 
             if (deltaR < min_deltaR) {
               min_deltaR = deltaR;

               if (deltaR < 0.2){
                 matched_jet_pT = genJet.pt();
                 matched_jet_eta = genJet.eta();
                 matched_jet_phi = genJet.phi();
               }
             }
           }
           nt.PFJet_matchedGenJetPt_.push_back(matched_jet_pT);
           nt.PFJet_matchedGenJetEta_.push_back(matched_jet_eta);
           nt.PFJet_matchedGenJetPhi_.push_back(matched_jet_phi);
         } 

         // METdPhi
         nt.PFJetMETdPhi_.push_back(reco::deltaPhi(jet.phi(),nt.PFMET_Phi_));
         if ((jet.pt() > 30) && (jet.eta() > -3.0) && (jet.eta() < -1.3) && (jet.phi() > -1.57) && (jet.phi() < -0.87)) {
            nt.PFHEMFlag_ = true;
         }
      }
   }

   // Record all electrons that are not part of PF -- either regulars that don't pass PF ID
   // or low-pT that aren't reconstructed as PF
   vector<math::XYZTLorentzVector> nonPF_ele_p4s;
  
   // Handling muons: used only for SF measurement with Z/gamma events
   // Keep p4s and charges so signal gen muons can be matched to same-sign prompt/PF muons downstream.
   std::vector<math::XYZTLorentzVector> pf_muon_p4s;
   std::vector<int> pf_muon_charges;

   for (size_t iMuon = 0; iMuon < pfRecoMuHandle_->size(); ++iMuon) {
      const auto& mu = pfRecoMuHandle_->at(iMuon);

      // Dedicated PF-muon collection: every slimmedMuon with isPFMuon(),
      // without the legacy pT > 3 GeV requirement used by Muon_* below.
      if (mu.isPFMuon()) {
         const int pfMuonIdx = nt.nPFMuon_;
         nt.nPFMuon_++;

         int propagationTrackType = kPFMuonNoTrack;
         const reco::Track* propagationTrack =
            selectPFMuonPropagationTrack(mu, propagationTrackType);

         nt.pfMuonPatIdx_.push_back(static_cast<int>(iMuon));
         nt.pfMuonP4_.push_back(mu.p4());
         nt.pfMuonCharge_.push_back(mu.charge());
         nt.pfMuonIDcutBasedLoose_.push_back(
            mu.passed(reco::Muon::CutBasedIdLoose)
         );
         nt.pfMuonIDcutBasedMedium_.push_back(
            mu.passed(reco::Muon::CutBasedIdMedium)
         );
         nt.pfMuonIDcutBasedMediumPrompt_.push_back(
            mu.passed(reco::Muon::CutBasedIdMediumPrompt)
         );
         nt.pfMuonIDcutBasedTight_.push_back(
            mu.passed(reco::Muon::CutBasedIdTight)
         );
         nt.pfMuonIsGlobalMuon_.push_back(mu.isGlobalMuon());
         nt.pfMuonIsStandAloneMuon_.push_back(mu.isStandAloneMuon());
         nt.pfMuonPropagationTrackType_.push_back(propagationTrackType);
         nt.pfMuonNumMatchedStations_.push_back(mu.numberOfMatchedStations());

         if (propagationTrack) {
            const auto& hitPattern = propagationTrack->hitPattern();
            nt.pfMuonTrkNumValidMuonHits_.push_back(
               hitPattern.numberOfValidMuonHits()
            );
            nt.pfMuonTrkNumValidTrackerHits_.push_back(
               hitPattern.numberOfValidTrackerHits()
            );
            nt.pfMuonTrkNumValidPixelHits_.push_back(
               hitPattern.numberOfValidPixelHits()
            );
            nt.pfMuonTrkNumValidStripHits_.push_back(
               hitPattern.numberOfValidStripHits()
            );
            nt.pfMuonTrkNumMuonStations_.push_back(
               hitPattern.muonStationsWithValidHits()
            );
            nt.pfMuonTrkNumCSCHits_.push_back(
               hitPattern.numberOfValidMuonCSCHits()
            );
            nt.pfMuonTrkNumDTHits_.push_back(
               hitPattern.numberOfValidMuonDTHits()
            );
            nt.pfMuonTrkPt_.push_back(propagationTrack->pt());
            nt.pfMuonTrkEta_.push_back(propagationTrack->eta());
            nt.pfMuonTrkEtaError_.push_back(propagationTrack->etaError());
            nt.pfMuonTrkPhi_.push_back(propagationTrack->phi());
            nt.pfMuonTrkPhiError_.push_back(propagationTrack->phiError());
            const bool hasTrackExtra = propagationTrack->extra().isNonnull() &&
               propagationTrack->extra().isAvailable();
            nt.pfMuonTrkOuterEta_.push_back(
               hasTrackExtra ? propagationTrack->outerEta() : -999.0
            );
            nt.pfMuonTrkOuterPhi_.push_back(
               hasTrackExtra ? propagationTrack->outerPhi() : -999.0
            );
            nt.pfMuonTrkNormalizedChi2_.push_back(
               propagationTrack->normalizedChi2()
            );
            nt.pfMuonTrkPtError_.push_back(propagationTrack->ptError());
            nt.pfMuonTrkVxy_.push_back(propagationTrack->vertex().rho());
            nt.pfMuonTrkVz_.push_back(propagationTrack->vertex().z());
            nt.pfMuonTrkDxy_.push_back(propagationTrack->dxy(pv.position()));
            nt.pfMuonTrkDxyError_.push_back(propagationTrack->dxyError());
            nt.pfMuonTrkDz_.push_back(propagationTrack->dz(pv.position()));
            nt.pfMuonTrkDzError_.push_back(propagationTrack->dzError());
            nt.pfMuonTrkProb_.push_back(TMath::Prob(
               propagationTrack->chi2(), static_cast<int>(propagationTrack->ndof())
            ));

            const auto propSt1 = propagateRecoTrackToStation(
               *propagationTrack,
               genMuonPropagatorSt1_
            );
            if (propSt1.valid) {
               const int propPFMuonIdx = nt.nPropPFMuonSt1_;
               nt.nPropPFMuonSt1_++;

               nt.pfMuonPropSt1Status_.push_back(kPropagationSucceeded);
               nt.pfMuonPropSt1Idx_.push_back(propPFMuonIdx);

               nt.propPFMuonSt1PFMuonIdx_.push_back(pfMuonIdx);
               nt.propPFMuonSt1P4_.push_back(
                  propagatedMomentumP4(propSt1, mu.mass())
               );
               nt.propPFMuonSt1PositionEta_.push_back(propSt1.eta);
               nt.propPFMuonSt1PositionPhi_.push_back(propSt1.phi);
            }
            else {
               nt.pfMuonPropSt1Status_.push_back(kPropagationFailed);
               nt.pfMuonPropSt1Idx_.push_back(-1);
            }

            const auto propSt2 = propagateRecoTrackToStation(
               *propagationTrack,
               genMuonPropagatorSt2_
            );
            if (propSt2.valid) {
               const int propPFMuonIdx = nt.nPropPFMuonSt2_;
               nt.nPropPFMuonSt2_++;

               nt.pfMuonPropSt2Status_.push_back(kPropagationSucceeded);
               nt.pfMuonPropSt2Idx_.push_back(propPFMuonIdx);

               nt.propPFMuonSt2PFMuonIdx_.push_back(pfMuonIdx);
               nt.propPFMuonSt2P4_.push_back(
                  propagatedMomentumP4(propSt2, mu.mass())
               );
               nt.propPFMuonSt2PositionEta_.push_back(propSt2.eta);
               nt.propPFMuonSt2PositionPhi_.push_back(propSt2.phi);
            }
            else {
               nt.pfMuonPropSt2Status_.push_back(kPropagationFailed);
               nt.pfMuonPropSt2Idx_.push_back(-1);
            }

            const auto propSt3 = propagateRecoTrackToOuterStation(
               *propagationTrack, magneticField, 3, muonGeometry, stationPropagatorAlong
            );
            if (propSt3.valid) {
               const int propPFMuonIdx = nt.nPropPFMuonSt3_;
               nt.nPropPFMuonSt3_++;

               nt.pfMuonPropSt3Status_.push_back(kPropagationSucceeded);
               nt.pfMuonPropSt3Idx_.push_back(propPFMuonIdx);

               nt.propPFMuonSt3PFMuonIdx_.push_back(pfMuonIdx);
               nt.propPFMuonSt3P4_.push_back(
                  propagatedMomentumP4(propSt3, mu.mass())
               );
               nt.propPFMuonSt3PositionEta_.push_back(propSt3.eta);
               nt.propPFMuonSt3PositionPhi_.push_back(propSt3.phi);
            }
            else {
               nt.pfMuonPropSt3Status_.push_back(kPropagationFailed);
               nt.pfMuonPropSt3Idx_.push_back(-1);
            }

            const auto propSt4 = propagateRecoTrackToOuterStation(
               *propagationTrack, magneticField, 4, muonGeometry, stationPropagatorAlong
            );
            if (propSt4.valid) {
               const int propPFMuonIdx = nt.nPropPFMuonSt4_;
               nt.nPropPFMuonSt4_++;

               nt.pfMuonPropSt4Status_.push_back(kPropagationSucceeded);
               nt.pfMuonPropSt4Idx_.push_back(propPFMuonIdx);

               nt.propPFMuonSt4PFMuonIdx_.push_back(pfMuonIdx);
               nt.propPFMuonSt4P4_.push_back(
                  propagatedMomentumP4(propSt4, mu.mass())
               );
               nt.propPFMuonSt4PositionEta_.push_back(propSt4.eta);
               nt.propPFMuonSt4PositionPhi_.push_back(propSt4.phi);
            }
            else {
               nt.pfMuonPropSt4Status_.push_back(kPropagationFailed);
               nt.pfMuonPropSt4Idx_.push_back(-1);
            }
         }
         else {
            nt.pfMuonTrkNumValidMuonHits_.push_back(-1);
            nt.pfMuonTrkNumValidTrackerHits_.push_back(-1);
            nt.pfMuonTrkNumValidPixelHits_.push_back(-1);
            nt.pfMuonTrkNumValidStripHits_.push_back(-1);
            nt.pfMuonTrkNumMuonStations_.push_back(-1);
            nt.pfMuonTrkNumCSCHits_.push_back(-1);
            nt.pfMuonTrkNumDTHits_.push_back(-1);
            nt.pfMuonTrkPt_.push_back(-999.0);
            nt.pfMuonTrkEta_.push_back(-999.0);
            nt.pfMuonTrkEtaError_.push_back(-999.0);
            nt.pfMuonTrkPhi_.push_back(-999.0);
            nt.pfMuonTrkPhiError_.push_back(-999.0);
            nt.pfMuonTrkOuterEta_.push_back(-999.0);
            nt.pfMuonTrkOuterPhi_.push_back(-999.0);
            nt.pfMuonTrkNormalizedChi2_.push_back(-999.0);
            nt.pfMuonTrkPtError_.push_back(-999.0);
            nt.pfMuonTrkVxy_.push_back(-999.0);
            nt.pfMuonTrkVz_.push_back(-999.0);
            nt.pfMuonTrkDxy_.push_back(-999.0);
            nt.pfMuonTrkDxyError_.push_back(-999.0);
            nt.pfMuonTrkDz_.push_back(-999.0);
            nt.pfMuonTrkDzError_.push_back(-999.0);
            nt.pfMuonTrkProb_.push_back(-999.0);
            nt.pfMuonPropSt1Status_.push_back(kPropagationNotAttempted);
            nt.pfMuonPropSt1Idx_.push_back(-1);
            nt.pfMuonPropSt2Status_.push_back(kPropagationNotAttempted);
            nt.pfMuonPropSt2Idx_.push_back(-1);
            nt.pfMuonPropSt3Status_.push_back(kPropagationNotAttempted);
            nt.pfMuonPropSt3Idx_.push_back(-1);
            nt.pfMuonPropSt4Status_.push_back(kPropagationNotAttempted);
            nt.pfMuonPropSt4Idx_.push_back(-1);
         }
      }

      // Legacy Muon_* collection retained unchanged for existing analyses.
      if (mu.pt() < 3) continue;

      pf_muon_p4s.push_back(mu.p4());
      pf_muon_charges.push_back(mu.charge());

         nt.nMuon_++;
      nt.recoMuonPatIdx_.push_back(static_cast<int>(iMuon));
         nt.recoMuonPt_.push_back(mu.pt());     
         nt.recoMuonEta_.push_back(mu.eta());     
         nt.recoMuonPhi_.push_back(mu.phi());     
         nt.recoMuonEnergy_.push_back(mu.energy());
         nt.recoMuonCharge_.push_back(mu.charge());     
         nt.recoMuonIDcutBasedLoose_.push_back(mu.passed(reco::Muon::CutBasedIdLoose));
         nt.recoMuonIDcutBasedMedium_.push_back(mu.passed(reco::Muon::CutBasedIdMedium));
         nt.recoMuonIDcutBasedMediumPrompt_.push_back(mu.passed(reco::Muon::CutBasedIdMediumPrompt));
         nt.recoMuonIDcutBasedTight_.push_back(mu.passed(reco::Muon::CutBasedIdTight));
         nt.recoMuonIsPFMuon_.push_back(mu.isPFMuon());
         nt.recoMuonIsGlobalMuon_.push_back(mu.isGlobalMuon());
         nt.recoMuonIsStandAloneMuon_.push_back(mu.isStandAloneMuon());
   } 
   
   ////////////////////////////////
   // Handling default electrons // 
   ////////////////////////////////
   vector<math::XYZTLorentzVector> reg_ele_p4s;
   vector<const pat::Electron*> reg_good_eles;
   vector<int> iSaved_ele; // record indices of saved electrons for later veto during isolation correction calculations
   int iele = 0;
   for (const auto & ele : *recoNanoElectronHandle_) {
      // require pT > 5 & pass loose ID to consider GED electron
      //if (ele.pt() < 5 || !ele.electronID("cutBasedElectronID-Fall17-94X-V2-loose")) {
      //if (ele.pt() < 2 || !ele.electronID("mvaEleID-Fall17-noIso-V2-wp90")) {
      // Run3 - no pt cut; will change later with ID studies. for now, equivalent of Run2 choice
      //if (!ele.electronID("mvaEleID-RunIIIWinter22-noIso-V1-wp90")) {
      //   iele++;
      //   continue;
      //}
      iSaved_ele.push_back(iele);
      iele++;
      nt.nElectronDefault_++;
      reco::GsfTrackRef track = ele.gsfTrack();
      reg_ele_p4s.push_back(ele.p4());
      reg_good_eles.push_back(&ele);
      // Filling basic info
      nt.recoElectronPt_.push_back(ele.pt());
      nt.recoElectronEta_.push_back(ele.eta());
      nt.recoElectronEtaError_.push_back(track->etaError());
      nt.recoElectronPhi_.push_back(ele.phi());
      nt.recoElectronPhiError_.push_back(track->phiError());
      nt.recoElectronIsPF_.push_back(ele.isPF());
      nt.recoElectronGenMatched_.push_back(false);
      nt.recoElectronMatchType_.push_back(0);

      // Run3 cut tags updated
      nt.recoElectronID_cutVeto_.push_back(ele.electronID("cutBasedElectronID-RunIIIWinter22-V1-veto"));
      nt.recoElectronID_cutLoose_.push_back(ele.electronID("cutBasedElectronID-RunIIIWinter22-V1-loose"));
      nt.recoElectronID_cutMed_.push_back(ele.electronID("cutBasedElectronID-RunIIIWinter22-V1-medium"));
      nt.recoElectronID_cutTight_.push_back(ele.electronID("cutBasedElectronID-RunIIIWinter22-V1-tight"));
      nt.recoElectronID_cutVetoInt_.push_back(ele.userInt("cutBasedElectronID-RunIIIWinter22-V1-veto"));
      nt.recoElectronID_cutLooseInt_.push_back(ele.userInt("cutBasedElectronID-RunIIIWinter22-V1-loose"));
      nt.recoElectronID_cutMedInt_.push_back(ele.userInt("cutBasedElectronID-RunIIIWinter22-V1-medium"));
      nt.recoElectronID_cutTightInt_.push_back(ele.userInt("cutBasedElectronID-RunIIIWinter22-V1-tight"));
      nt.recoElectronID_mvaIso90_.push_back(ele.electronID("mvaEleID-RunIIIWinter22-iso-V1-wp90"));
      nt.recoElectronID_mvaIso80_.push_back(ele.electronID("mvaEleID-RunIIIWinter22-iso-V1-wp80"));
      // nt.recoElectronID_mvaIsoLoose_.push_back(ele.electronID("mvaEleID-RunIIIWinter22-iso-V1-wpLoose"));
      nt.recoElectronID_mva90_.push_back(ele.electronID("mvaEleID-RunIIIWinter22-noIso-V1-wp90"));
      nt.recoElectronID_mva80_.push_back(ele.electronID("mvaEleID-RunIIIWinter22-noIso-V1-wp80"));
      // nt.recoElectronID_mvaLoose_.push_back(ele.electronID("mvaEleID-RunIIIWinter22-noIso-V1-wpLoose"));
      
      nt.recoElectronAngularRes_.push_back(sqrt(track->phiError()*track->phiError() + track->etaError()*track->etaError()));
      nt.recoElectronE_.push_back(ele.energy());
      nt.recoElectronVxy_.push_back(ele.trackPositionAtVtx().rho());
      nt.recoElectronVz_.push_back(ele.trackPositionAtVtx().z());
      auto svProxy = helper.EstimateSVProxyFromInnermostHit(*track);
      nt.recoElectronSVProxyValid_.push_back(svProxy.valid);
      nt.recoElectronSVProxyX_.push_back(svProxy.x);
      nt.recoElectronSVProxyY_.push_back(svProxy.y);
      nt.recoElectronSVProxyZ_.push_back(svProxy.z);
      nt.recoElectronSVProxyVxy_.push_back(svProxy.vxy);
      nt.recoElectronTrkIso_.push_back(ele.trackIso());
      nt.recoElectronTrkRelIso_.push_back(ele.trackIso()/ele.pt());
      nt.recoElectronCaloIso_.push_back(ele.caloIso());
      nt.recoElectronCaloRelIso_.push_back(ele.caloIso()/ele.pt());
      nt.recoElectronCharge_.push_back(ele.charge());
      // Calculating "official" dR03 PF Isolation based on https://github.com/cms-sw/cmssw/blob/CMSSW_10_6_X/RecoEgamma/ElectronIdentification/plugins/cuts/GsfEleRelPFIsoScaledCut.cc#L62
      // For Run3: https://github.com/cms-sw/cmssw/blob/CMSSW_13_0_X/RecoEgamma/ElectronIdentification/plugins/cuts/GsfEleRelPFIsoScaledCut.cc
      auto pfIso = ele.pfIsolationVariables();
      const float rho = rhoHandle_.isValid() ? (float)(*rhoHandle_) : 0.0;
      const float eA = effectiveAreas_.getEffectiveArea(std::abs(ele.superCluster()->eta()));
      float iso = pfIso.sumChargedHadronPt + std::max(0.0f,pfIso.sumNeutralHadronEt + pfIso.sumPhotonEt  - rho*eA);
      nt.recoElectronPFIso_.push_back(iso);
      nt.recoElectronPFRelIso_.push_back(iso/ele.pt());
      nt.recoElectronMiniIso_.push_back(ele.pt()*ele.userFloat("miniIsoAll"));
      nt.recoElectronMiniRelIso_.push_back(ele.userFloat("miniIsoAll"));
      // dummy values for corrected isolation
      nt.recoElectronPFIsoEleCorr_.push_back(-999.);
      nt.recoElectronPFRelIsoEleCorr_.push_back(-999.);
      nt.recoElectronMiniIsoEleCorr_.push_back(-999.);
      nt.recoElectronMiniRelIsoEleCorr_.push_back(-999.);
      // Saving individual isolation components
      nt.recoElectronChadIso_.push_back(pfIso.sumChargedHadronPt);
      nt.recoElectronNhadIso_.push_back(pfIso.sumNeutralHadronEt);
      nt.recoElectronPhoIso_.push_back(pfIso.sumPhotonEt);
      nt.recoElectronRhoEA_.push_back(rho*eA);
      // Filling track info
      nt.recoElectronDxy_.push_back((track->dxy(pv.position())));
      
      nt.recoElectronDxyError_.push_back(track->dxyError());
      nt.recoElectronDz_.push_back(track->dz(pv.position()));
      nt.recoElectronDzError_.push_back(track->dzError());
      nt.recoElectronTrkChi2_.push_back(track->normalizedChi2());
      nt.recoElectronTrkProb_.push_back(TMath::Prob(track->chi2(),(int)track->ndof()));
      nt.recoElectronTrkNumTrackerHits_.push_back(track->hitPattern().numberOfValidTrackerHits());
      nt.recoElectronTrkNumPixHits_.push_back(track->hitPattern().numberOfValidPixelHits());
      nt.recoElectronTrkNumStripHits_.push_back(track->hitPattern().numberOfValidStripHits());
      // Calculating distance to jets
      vector<float> dRtoJets; vector<float> dPhitoJets;
      for (int ij = 0; ij < nt.PFNJet_; ij++) {
         dRtoJets.push_back(sqrt(pow((ele.eta() - nt.PFJetEta_[ij]),2) + pow(reco::deltaPhi(ele.phi(),nt.PFJetPhi_[ij]),2)));
         dPhitoJets.push_back(reco::deltaPhi(ele.phi(),nt.PFJetPhi_[ij]));
      }
      nt.recoElectronDrToJets_.push_back(dRtoJets);
      nt.recoElectronDphiToJets_.push_back(dPhitoJets);
      // Electron ID variables
      nt.recoElectronFull5x5_sigmaIetaIeta_.push_back(ele.full5x5_sigmaIetaIeta());
      float dEtaInSeed = ele.superCluster().isNonnull() && ele.superCluster()->seed().isNonnull() ? ele.deltaEtaSuperClusterTrackAtVtx() - ele.superCluster()->eta() + ele.superCluster()->seed()->eta() : std::numeric_limits<float>::max();
      nt.recoElectronAbsdEtaSeed_.push_back(std::abs(dEtaInSeed));
      nt.recoElectronAbsdPhiIn_.push_back(std::abs(ele.deltaPhiSuperClusterTrackAtVtx()));
      nt.recoElectronHoverE_.push_back(ele.hadronicOverEm());
      const float ecal_energy_inverse = 1.0/ele.ecalEnergy();
      const float eSCoverP = ele.eSuperClusterOverP();
      nt.recoElectronAbs1overEm1overP_.push_back(std::abs(1.0 - eSCoverP)*ecal_energy_inverse);
      constexpr auto missingHitType =reco::HitPattern::MISSING_INNER_HITS;
      nt.recoElectronExpMissingInnerHits_.push_back(ele.gsfTrack()->hitPattern().numberOfLostHits(missingHitType));
      nt.recoElectronConversionVeto_.push_back(!ConversionTools::hasMatchedConversion(ele,*conversionsHandle_,beamspot.position()));
      nt.recoElectronIsEE_.push_back(ele.isEE());
      // supercluster and additional shower shapes
      {
         const auto & sc = ele.superCluster();
         nt.recoElectronScRawE_.push_back(sc.isNonnull() ? sc->rawEnergy() : -999.);
         nt.recoElectronScEnergy_.push_back(sc.isNonnull() ? sc->energy() : -999.);
         nt.recoElectronScEta_.push_back(sc.isNonnull() ? sc->eta() : -999.);
         nt.recoElectronScPhi_.push_back(sc.isNonnull() ? sc->phi() : -999.);
         nt.recoElectronScEtaWidth_.push_back(sc.isNonnull() ? sc->etaWidth() : -999.);
         nt.recoElectronScPhiWidth_.push_back(sc.isNonnull() ? sc->phiWidth() : -999.);
         nt.recoElectronScClustersSize_.push_back(sc.isNonnull() ? (int)sc->clustersSize() : -999);
         const bool validRawE = sc.isNonnull() && sc->rawEnergy() > 0;
         const bool validSeed = validRawE && sc->seed().isNonnull();
         nt.recoElectronSeedEoverScRawE_.push_back(validSeed ? sc->seed()->energy()/sc->rawEnergy() : -999.);
         nt.recoElectronFull5x5EMaxOverScRawE_.push_back(validRawE ? ele.full5x5_showerShape().eMax/sc->rawEnergy() : -999.);
         nt.recoElectronFull5x5E2ndOverScRawE_.push_back(validRawE ? ele.full5x5_showerShape().e2nd/sc->rawEnergy() : -999.);
      }
      nt.recoElectronFull5x5SigmaIetaIphi_.push_back(ele.full5x5_showerShape().sigmaIetaIphi);
      // x-cleaning study
      nt.recoElectronHasLptMatch_.push_back(false);
      nt.recoElectronLptMatchIdx_.push_back(-999);
      nt.recoElectronHasAllLptMatch_.push_back(false);
      nt.recoElectronAllLptMatchIdx_.push_back(-999);
   }

   /////////////////////////////////
   /// Handling low-pT electrons ///
   /////////////////////////////////
   vector<math::XYZTLorentzVector> lowpt_ele_p4s;
   vector<math::XYZTLorentzVector> allLowPt_ele_p4s;
   vector<const pat::Electron*> lowpt_good_eles;
   vector<const pat::Electron*> allLowPt_good_eles;
   int ilpt = 0; // track index (in output tree) of lpt electrons for x-cleaning purposes
   vector<int> iSaved_lpt;
   int ilpt_all = 0;
   for (auto & ele : *lowPtNanoElectronHandle_) 
   {
      // basic cut (should be applied by default in miniAOD stage, but repeating here)
      // Run3 syntax updated - below cuts are legacy sanity check from Run2, likely will change later
      if (ele.pt() < 1 || ele.electronID("ID") < -0.25) 
      {

         ilpt_all++;
         continue;
      }

      // Checking against GED electrons
      float mindR = 999;
      reco::GsfTrackRef track = ele.gsfTrack();
      float PFmatch_threshold = 0.05; // dR threshold for throwing away low-pT electron in favor of PF electron
      int iMatch_reg;
      for (size_t ireg = 0; ireg < reg_good_eles.size(); ireg++) 
      {
         float dR = reco::deltaR(ele.p4(), reg_good_eles[ireg]->p4());
         if (dR < mindR) 
         {
            mindR = dR;
            iMatch_reg = ireg;
         }
      }
      bool isXCleaned = (mindR < PFmatch_threshold);

      if (isXCleaned) 
      {
         nt.recoElectronHasAllLptMatch_[iMatch_reg] = true;
         nt.recoElectronAllLptMatchIdx_[iMatch_reg] = nt.nElectronAllLowPt_;
      }

      // Fill AllLowPt branches for every LowPt electron regardless of XC status
      nt.nElectronAllLowPt_++;
      allLowPt_ele_p4s.push_back(ele.p4());
      allLowPt_good_eles.push_back(&ele);
      nt.recoAllLowPtElectronIsXCleaned_.push_back(isXCleaned);
      nt.recoAllLowPtElectronGEDidx_.push_back(isXCleaned ? iMatch_reg : -999);
      nt.recoAllLowPtElectronMinDrToReg_.push_back(mindR);
      nt.recoAllLowPtElectronPt_.push_back(ele.pt());
      nt.recoAllLowPtElectronPhi_.push_back(ele.phi());
      nt.recoAllLowPtElectronPhiError_.push_back(track->phiError());
      nt.recoAllLowPtElectronEta_.push_back(ele.eta());
      nt.recoAllLowPtElectronEtaError_.push_back(track->etaError());
      nt.recoAllLowPtElectronIsPF_.push_back(ele.isPF());
      nt.recoAllLowPtElectronGenMatched_.push_back(false);
      nt.recoAllLowPtElectronMatchType_.push_back(0);
      nt.recoAllLowPtElectronGEDisMatched_.push_back(false);
      // Run3 syntax updated
      nt.recoAllLowPtElectronID_.push_back(ele.electronID("ID"));
      nt.recoAllLowPtElectronAngularRes_.push_back(sqrt(track->phiError()*track->phiError() + track->etaError()*track->etaError()));
      nt.recoAllLowPtElectronE_.push_back(ele.energy());
      nt.recoAllLowPtElectronVxy_.push_back(ele.trackPositionAtVtx().rho());
      nt.recoAllLowPtElectronVz_.push_back(ele.trackPositionAtVtx().z());
      {
         auto svProxy = helper.EstimateSVProxyFromInnermostHit(*track);
         nt.recoAllLowPtElectronSVProxyValid_.push_back(svProxy.valid);
         nt.recoAllLowPtElectronSVProxyX_.push_back(svProxy.x);
         nt.recoAllLowPtElectronSVProxyY_.push_back(svProxy.y);
         nt.recoAllLowPtElectronSVProxyZ_.push_back(svProxy.z);
         nt.recoAllLowPtElectronSVProxyVxy_.push_back(svProxy.vxy);
      }
      nt.recoAllLowPtElectronTrkIso_.push_back(ele.trackIso());
      nt.recoAllLowPtElectronTrkRelIso_.push_back(ele.trackIso()/ele.pt());
      nt.recoAllLowPtElectronCaloIso_.push_back(ele.caloIso());
      nt.recoAllLowPtElectronCaloRelIso_.push_back(ele.caloIso()/ele.pt());
      nt.recoAllLowPtElectronCharge_.push_back(ele.charge());
      // Calculating "official" dR03 PF Isolation based on https://github.com/cms-sw/cmssw/blob/CMSSW_10_6_X/RecoEgamma/ElectronIdentification/plugins/cuts/GsfEleRelPFIsoScaledCut.cc#L62
      {
         auto pfIso = ele.pfIsolationVariables();
         const float rho = rhoHandle_.isValid() ? (float)(*rhoHandle_) : 0.0;
         const float eA = effectiveAreas_.getEffectiveArea(std::abs(ele.superCluster()->eta()));
         float iso = pfIso.sumChargedHadronPt + std::max(0.0f,pfIso.sumNeutralHadronEt + pfIso.sumPhotonEt  - rho*eA);
         nt.recoAllLowPtElectronPFIso_.push_back(iso);
         nt.recoAllLowPtElectronPFRelIso_.push_back(iso/ele.pt());
         nt.recoAllLowPtElectronMiniIso_.push_back(ele.pt()*ele.userFloat("miniIsoAll"));
         nt.recoAllLowPtElectronMiniRelIso_.push_back(ele.userFloat("miniIsoAll"));
         // dummy values for corrected isolation
         nt.recoAllLowPtElectronPFIsoEleCorr_.push_back(-999.);
         nt.recoAllLowPtElectronPFRelIsoEleCorr_.push_back(-999.);
         nt.recoAllLowPtElectronMiniIsoEleCorr_.push_back(-999.);
         nt.recoAllLowPtElectronMiniRelIsoEleCorr_.push_back(-999.);
         // Saving individual isolation components
         nt.recoAllLowPtElectronChadIso_.push_back(pfIso.sumChargedHadronPt);
         nt.recoAllLowPtElectronNhadIso_.push_back(pfIso.sumNeutralHadronEt);
         nt.recoAllLowPtElectronPhoIso_.push_back(pfIso.sumPhotonEt);
         nt.recoAllLowPtElectronRhoEA_.push_back(rho*eA);
      }
      // Filling tracks
      nt.recoAllLowPtElectronDxy_.push_back((track->dxy(pv.position())));
      // cout<<"AllLpt track->dxy(pv.position()="<<track->dxy(pv.position())<<endl;
      nt.recoAllLowPtElectronDxyError_.push_back(track->dxyError());
      nt.recoAllLowPtElectronDz_.push_back(track->dz(pv.position()));
      nt.recoAllLowPtElectronDzError_.push_back(track->dzError());
      nt.recoAllLowPtElectronTrkChi2_.push_back(track->normalizedChi2());
      nt.recoAllLowPtElectronTrkProb_.push_back(TMath::Prob(track->chi2(),(int)track->ndof()));
      nt.recoAllLowPtElectronTrkNumTrackerHits_.push_back(track->hitPattern().numberOfValidTrackerHits());
      nt.recoAllLowPtElectronTrkNumPixHits_.push_back(track->hitPattern().numberOfValidPixelHits());
      nt.recoAllLowPtElectronTrkNumStripHits_.push_back(track->hitPattern().numberOfValidStripHits());
      // Calculating distance to jets
      {
         vector<float> dRtoJets; vector<float> dPhitoJets;
         for (int ij = 0; ij < nt.PFNJet_; ij++) 
         {
            dRtoJets.push_back(sqrt(pow(ele.eta() - nt.PFJetEta_[ij],2) + pow(reco::deltaPhi(ele.phi(),nt.PFJetPhi_[ij]),2)));
            dPhitoJets.push_back(reco::deltaPhi(ele.phi(),nt.PFJetPhi_[ij]));
         }
         nt.recoAllLowPtElectronDrToJets_.push_back(dRtoJets);
         nt.recoAllLowPtElectronDphiToJets_.push_back(dPhitoJets);
      }
      // Electron ID variables
      nt.recoAllLowPtElectronFull5x5_sigmaIetaIeta_.push_back(ele.full5x5_sigmaIetaIeta());
      {
         float dEtaInSeed = ele.superCluster().isNonnull() && ele.superCluster()->seed().isNonnull() ? ele.deltaEtaSuperClusterTrackAtVtx() - ele.superCluster()->eta() + ele.superCluster()->seed()->eta() : std::numeric_limits<float>::max();
         nt.recoAllLowPtElectronAbsdEtaSeed_.push_back(std::abs(dEtaInSeed));
      }
      nt.recoAllLowPtElectronAbsdPhiIn_.push_back(std::abs(ele.deltaPhiSuperClusterTrackAtVtx()));
      nt.recoAllLowPtElectronHoverE_.push_back(ele.hadronicOverEm());
      {
         const float ecal_energy_inverse = 1.0/ele.ecalEnergy();
         const float eSCoverP = ele.eSuperClusterOverP();
         nt.recoAllLowPtElectronAbs1overEm1overP_.push_back(std::abs(1.0 - eSCoverP)*ecal_energy_inverse);
      }
      {
         constexpr auto missingHitType = reco::HitPattern::MISSING_INNER_HITS;
         nt.recoAllLowPtElectronExpMissingInnerHits_.push_back(ele.gsfTrack()->hitPattern().numberOfLostHits(missingHitType));
      }
      nt.recoAllLowPtElectronConversionVeto_.push_back(!ConversionTools::hasMatchedConversion(ele,*conversionsHandle_,beamspot.position()));
      nt.recoAllLowPtElectronIsEE_.push_back(ele.isEE());
      // supercluster and additional shower shapes
      {
         const auto & sc = ele.superCluster();
         nt.recoAllLowPtElectronScRawE_.push_back(sc.isNonnull() ? sc->rawEnergy() : -999.);
         nt.recoAllLowPtElectronScEnergy_.push_back(sc.isNonnull() ? sc->energy() : -999.);
         nt.recoAllLowPtElectronScEta_.push_back(sc.isNonnull() ? sc->eta() : -999.);
         nt.recoAllLowPtElectronScPhi_.push_back(sc.isNonnull() ? sc->phi() : -999.);
         nt.recoAllLowPtElectronScEtaWidth_.push_back(sc.isNonnull() ? sc->etaWidth() : -999.);
         nt.recoAllLowPtElectronScPhiWidth_.push_back(sc.isNonnull() ? sc->phiWidth() : -999.);
         nt.recoAllLowPtElectronScClustersSize_.push_back(sc.isNonnull() ? (int)sc->clustersSize() : -999);
         const bool validRawE = sc.isNonnull() && sc->rawEnergy() > 0;
         const bool validSeed = validRawE && sc->seed().isNonnull();
         nt.recoAllLowPtElectronSeedEoverScRawE_.push_back(validSeed ? sc->seed()->energy()/sc->rawEnergy() : -999.);
         nt.recoAllLowPtElectronFull5x5EMaxOverScRawE_.push_back(validRawE ? ele.full5x5_showerShape().eMax/sc->rawEnergy() : -999.);
         nt.recoAllLowPtElectronFull5x5E2ndOverScRawE_.push_back(validRawE ? ele.full5x5_showerShape().e2nd/sc->rawEnergy() : -999.);
      }
      nt.recoAllLowPtElectronFull5x5SigmaIetaIphi_.push_back(ele.full5x5_showerShape().sigmaIetaIphi);
      nt.recoAllLowPtElectronFull5x5R9_.push_back(ele.full5x5_r9());
      nt.recoAllLowPtElectronFull5x5E5x5_.push_back(ele.full5x5_e5x5());
      nt.recoAllLowPtElectronFull5x5E1x5_.push_back(ele.full5x5_e1x5());
      nt.recoAllLowPtElectronFull5x5E2x5Max_.push_back(ele.full5x5_e2x5Max());
      nt.recoAllLowPtElectronFull5x5SigmaIphiIphi_.push_back(ele.full5x5_sigmaIphiIphi());
      nt.recoAllLowPtElectronFull5x5HcalDepth1OverEcal_.push_back(ele.full5x5_showerShape().hcalDepth1OverEcal);
      nt.recoAllLowPtElectronFull5x5HcalDepth2OverEcal_.push_back(ele.full5x5_showerShape().hcalDepth2OverEcal);

      if (!isXCleaned) 
      {
         // passes cross cleaning — fill surviving LowPt branches
         nt.recoLowPtElectronIsXCleaned_.push_back(false);
         nt.recoLowPtElectronGEDidx_.push_back(-999);

         ilpt++;
         iSaved_lpt.push_back(ilpt_all);

         nt.nElectronLowPt_++;
         nt.recoLowPtElectronMinDrToReg_.push_back(mindR);
         lowpt_ele_p4s.push_back(ele.p4());
         lowpt_good_eles.push_back(&ele);
         nt.recoLowPtElectronPt_.push_back(ele.pt());
         nt.recoLowPtElectronPhi_.push_back(ele.phi());
         nt.recoLowPtElectronPhiError_.push_back(track->phiError());
         nt.recoLowPtElectronEta_.push_back(ele.eta());
         nt.recoLowPtElectronEtaError_.push_back(track->etaError());
         nt.recoLowPtElectronIsPF_.push_back(ele.isPF());
         nt.recoLowPtElectronGenMatched_.push_back(false);
         nt.recoLowPtElectronMatchType_.push_back(0);
         // Run3 syntax updated
         nt.recoLowPtElectronID_.push_back(ele.electronID("ID"));
         nt.recoLowPtElectronAngularRes_.push_back(sqrt(track->phiError()*track->phiError() + track->etaError()*track->etaError()));
         nt.recoLowPtElectronE_.push_back(ele.energy());
         nt.recoLowPtElectronVxy_.push_back(ele.trackPositionAtVtx().rho());
         nt.recoLowPtElectronVz_.push_back(ele.trackPositionAtVtx().z());
         {
            auto svProxy = helper.EstimateSVProxyFromInnermostHit(*track);
            nt.recoLowPtElectronSVProxyValid_.push_back(svProxy.valid);
            nt.recoLowPtElectronSVProxyX_.push_back(svProxy.x);
            nt.recoLowPtElectronSVProxyY_.push_back(svProxy.y);
            nt.recoLowPtElectronSVProxyZ_.push_back(svProxy.z);
            nt.recoLowPtElectronSVProxyVxy_.push_back(svProxy.vxy);
         }
         nt.recoLowPtElectronTrkIso_.push_back(ele.trackIso());
         nt.recoLowPtElectronTrkRelIso_.push_back(ele.trackIso()/ele.pt());
         nt.recoLowPtElectronCaloIso_.push_back(ele.caloIso());
         nt.recoLowPtElectronCaloRelIso_.push_back(ele.caloIso()/ele.pt());
         nt.recoLowPtElectronCharge_.push_back(ele.charge());
         // Calculating "official" dR03 PF Isolation based on https://github.com/cms-sw/cmssw/blob/CMSSW_10_6_X/RecoEgamma/ElectronIdentification/plugins/cuts/GsfEleRelPFIsoScaledCut.cc#L62
         auto pfIso = ele.pfIsolationVariables();
         const float rho = rhoHandle_.isValid() ? (float)(*rhoHandle_) : 0.0;
         const float eA = effectiveAreas_.getEffectiveArea(std::abs(ele.superCluster()->eta()));
         float iso = pfIso.sumChargedHadronPt + std::max(0.0f,pfIso.sumNeutralHadronEt + pfIso.sumPhotonEt  - rho*eA);
         nt.recoLowPtElectronPFIso_.push_back(iso);
         nt.recoLowPtElectronPFRelIso_.push_back(iso/ele.pt());
         nt.recoLowPtElectronMiniIso_.push_back(ele.pt()*ele.userFloat("miniIsoAll"));
         nt.recoLowPtElectronMiniRelIso_.push_back(ele.userFloat("miniIsoAll"));
         // dummy values for corrected isolation
         nt.recoLowPtElectronPFIsoEleCorr_.push_back(-999.);
         nt.recoLowPtElectronPFRelIsoEleCorr_.push_back(-999.);
         nt.recoLowPtElectronMiniIsoEleCorr_.push_back(-999.);
         nt.recoLowPtElectronMiniRelIsoEleCorr_.push_back(-999.);
         // Saving individual isolation components
         nt.recoLowPtElectronChadIso_.push_back(pfIso.sumChargedHadronPt);
         nt.recoLowPtElectronNhadIso_.push_back(pfIso.sumNeutralHadronEt);
         nt.recoLowPtElectronPhoIso_.push_back(pfIso.sumPhotonEt);
         nt.recoLowPtElectronRhoEA_.push_back(rho*eA);
         // Filling tracks
         nt.recoLowPtElectronDxy_.push_back((track->dxy(pv.position())));
         nt.recoLowPtElectronDxyError_.push_back(track->dxyError());
         nt.recoLowPtElectronDz_.push_back(track->dz(pv.position()));
         nt.recoLowPtElectronDzError_.push_back(track->dzError());
         nt.recoLowPtElectronTrkChi2_.push_back(track->normalizedChi2());
         nt.recoLowPtElectronTrkProb_.push_back(TMath::Prob(track->chi2(),(int)track->ndof()));
         nt.recoLowPtElectronTrkNumTrackerHits_.push_back(track->hitPattern().numberOfValidTrackerHits());
         nt.recoLowPtElectronTrkNumPixHits_.push_back(track->hitPattern().numberOfValidPixelHits());
         nt.recoLowPtElectronTrkNumStripHits_.push_back(track->hitPattern().numberOfValidStripHits());
         // Calculating distance to jets
         vector<float> dRtoJets; vector<float> dPhitoJets;
         for (int ij = 0; ij < nt.PFNJet_; ij++) 
         {
            dRtoJets.push_back(sqrt(pow(ele.eta() - nt.PFJetEta_[ij],2) + pow(reco::deltaPhi(ele.phi(),nt.PFJetPhi_[ij]),2)));
            dPhitoJets.push_back(reco::deltaPhi(ele.phi(),nt.PFJetPhi_[ij]));
         }
         nt.recoLowPtElectronDrToJets_.push_back(dRtoJets);
         nt.recoLowPtElectronDphiToJets_.push_back(dPhitoJets);
         // Electron ID variables
         nt.recoLowPtElectronFull5x5_sigmaIetaIeta_.push_back(ele.full5x5_sigmaIetaIeta());
         float dEtaInSeed = ele.superCluster().isNonnull() && ele.superCluster()->seed().isNonnull() ? ele.deltaEtaSuperClusterTrackAtVtx() - ele.superCluster()->eta() + ele.superCluster()->seed()->eta() : std::numeric_limits<float>::max();
         nt.recoLowPtElectronAbsdEtaSeed_.push_back(std::abs(dEtaInSeed));
         nt.recoLowPtElectronAbsdPhiIn_.push_back(std::abs(ele.deltaPhiSuperClusterTrackAtVtx()));
         nt.recoLowPtElectronHoverE_.push_back(ele.hadronicOverEm());
         const float ecal_energy_inverse = 1.0/ele.ecalEnergy();
         const float eSCoverP = ele.eSuperClusterOverP();
         nt.recoLowPtElectronAbs1overEm1overP_.push_back(std::abs(1.0 - eSCoverP)*ecal_energy_inverse);
         constexpr auto missingHitType =reco::HitPattern::MISSING_INNER_HITS;
         nt.recoLowPtElectronExpMissingInnerHits_.push_back(ele.gsfTrack()->hitPattern().numberOfLostHits(missingHitType));
         nt.recoLowPtElectronConversionVeto_.push_back(!ConversionTools::hasMatchedConversion(ele,*conversionsHandle_,beamspot.position()));
         nt.recoLowPtElectronIsEE_.push_back(ele.isEE());
         // supercluster and additional shower shapes
         {
            const auto & sc = ele.superCluster();
            nt.recoLowPtElectronScRawE_.push_back(sc.isNonnull() ? sc->rawEnergy() : -999.);
            nt.recoLowPtElectronScEnergy_.push_back(sc.isNonnull() ? sc->energy() : -999.);
            nt.recoLowPtElectronScEta_.push_back(sc.isNonnull() ? sc->eta() : -999.);
            nt.recoLowPtElectronScPhi_.push_back(sc.isNonnull() ? sc->phi() : -999.);
            nt.recoLowPtElectronScEtaWidth_.push_back(sc.isNonnull() ? sc->etaWidth() : -999.);
            nt.recoLowPtElectronScPhiWidth_.push_back(sc.isNonnull() ? sc->phiWidth() : -999.);
            nt.recoLowPtElectronScClustersSize_.push_back(sc.isNonnull() ? (int)sc->clustersSize() : -999);
            const bool validRawE = sc.isNonnull() && sc->rawEnergy() > 0;
            const bool validSeed = validRawE && sc->seed().isNonnull();
            nt.recoLowPtElectronSeedEoverScRawE_.push_back(validSeed ? sc->seed()->energy()/sc->rawEnergy() : -999.);
            nt.recoLowPtElectronFull5x5EMaxOverScRawE_.push_back(validRawE ? ele.full5x5_showerShape().eMax/sc->rawEnergy() : -999.);
            nt.recoLowPtElectronFull5x5E2ndOverScRawE_.push_back(validRawE ? ele.full5x5_showerShape().e2nd/sc->rawEnergy() : -999.);
         }
         nt.recoLowPtElectronFull5x5SigmaIetaIphi_.push_back(ele.full5x5_showerShape().sigmaIetaIphi);
         nt.recoLowPtElectronFull5x5R9_.push_back(ele.full5x5_r9());
         nt.recoLowPtElectronFull5x5E5x5_.push_back(ele.full5x5_e5x5());
         nt.recoLowPtElectronFull5x5E1x5_.push_back(ele.full5x5_e1x5());
         nt.recoLowPtElectronFull5x5E2x5Max_.push_back(ele.full5x5_e2x5Max());
         nt.recoLowPtElectronFull5x5SigmaIphiIphi_.push_back(ele.full5x5_sigmaIphiIphi());
         nt.recoLowPtElectronFull5x5HcalDepth1OverEcal_.push_back(ele.full5x5_showerShape().hcalDepth1OverEcal);
         nt.recoLowPtElectronFull5x5HcalDepth2OverEcal_.push_back(ele.full5x5_showerShape().hcalDepth2OverEcal);
         // additional x-cleaning study variables
         nt.recoLowPtElectronGEDisMatched_.push_back(false);
      }

      ilpt_all++;
   }

   // Handling standard standalone (STA) muons. Use the independent
   // standAloneMuons:UpdatedAtVtx track collection, not the subset of PAT
   // muons for which isStandAloneMuon() happens to be true.
   std::vector<math::XYZTLorentzVector> sta_muon_p4s;
   std::vector<int> sta_muon_charges;
   std::vector<PropagatedMuonAtStation> sta_muon_prop_st1;
   std::vector<PropagatedMuonAtStation> sta_muon_prop_st2;

   const size_t nInputSTAMuons =
      staMuonHandle_.isValid() ? staMuonHandle_->size() : 0;
   nt.staMuonAvailable_ = staMuonHandle_.isValid();
   for (size_t iSTA = 0; iSTA < nInputSTAMuons; ++iSTA) {
      const auto& track = staMuonHandle_->at(iSTA);
      const int staMuonIdx = nt.nSTAMuon_;
      nt.nSTAMuon_++;

      constexpr float muonMass = 0.10566;  // GeV
      const float momentum = track.p();
      const float energy = std::sqrt(momentum * momentum + muonMass * muonMass);
      const math::XYZTLorentzVector p4(
         track.px(), track.py(), track.pz(), energy
      );

      sta_muon_p4s.push_back(p4);
      sta_muon_charges.push_back(track.charge());
      nt.recoSTAMuonP4_.push_back(p4);

      const auto staPropSt1 = propagateRecoTrackToStation(
         track, genMuonPropagatorSt1_
      );
      const auto staPropSt2 = propagateRecoTrackToStation(
         track, genMuonPropagatorSt2_
      );
      sta_muon_prop_st1.push_back(staPropSt1);
      sta_muon_prop_st2.push_back(staPropSt2);

      nt.recoSTAMuonPropSt1Valid_.push_back(staPropSt1.valid);
      nt.recoSTAMuonPropSt1Eta_.push_back(staPropSt1.eta);
      nt.recoSTAMuonPropSt1Phi_.push_back(staPropSt1.phi);
      nt.recoSTAMuonPropSt1MomEta_.push_back(staPropSt1.momEta);
      nt.recoSTAMuonPropSt1MomPhi_.push_back(staPropSt1.momPhi);
      if (staPropSt1.valid) {
         const int propSTAMuonIdx = nt.nPropSTAMuonSt1_;
         nt.nPropSTAMuonSt1_++;
         nt.recoSTAMuonPropSt1Idx_.push_back(propSTAMuonIdx);
         nt.propSTAMuonSt1STAMuonIdx_.push_back(staMuonIdx);
         nt.propSTAMuonSt1P4_.push_back(
            propagatedMomentumP4(staPropSt1, muonMass)
         );
         nt.propSTAMuonSt1PositionEta_.push_back(staPropSt1.eta);
         nt.propSTAMuonSt1PositionPhi_.push_back(staPropSt1.phi);
      }
      else {
         nt.recoSTAMuonPropSt1Idx_.push_back(-1);
      }

      nt.recoSTAMuonPropSt2Valid_.push_back(staPropSt2.valid);
      nt.recoSTAMuonPropSt2Eta_.push_back(staPropSt2.eta);
      nt.recoSTAMuonPropSt2Phi_.push_back(staPropSt2.phi);
      nt.recoSTAMuonPropSt2MomEta_.push_back(staPropSt2.momEta);
      nt.recoSTAMuonPropSt2MomPhi_.push_back(staPropSt2.momPhi);
      if (staPropSt2.valid) {
         const int propSTAMuonIdx = nt.nPropSTAMuonSt2_;
         nt.nPropSTAMuonSt2_++;
         nt.recoSTAMuonPropSt2Idx_.push_back(propSTAMuonIdx);
         nt.propSTAMuonSt2STAMuonIdx_.push_back(staMuonIdx);
         nt.propSTAMuonSt2P4_.push_back(
            propagatedMomentumP4(staPropSt2, muonMass)
         );
         nt.propSTAMuonSt2PositionEta_.push_back(staPropSt2.eta);
         nt.propSTAMuonSt2PositionPhi_.push_back(staPropSt2.phi);
      }
      else {
         nt.recoSTAMuonPropSt2Idx_.push_back(-1);
      }

      const auto staPropSt3 = propagateRecoTrackToOuterStation(
         track, magneticField, 3, muonGeometry, stationPropagatorAlong
      );

      nt.recoSTAMuonPropSt3Valid_.push_back(staPropSt3.valid);
      nt.recoSTAMuonPropSt3Eta_.push_back(staPropSt3.eta);
      nt.recoSTAMuonPropSt3Phi_.push_back(staPropSt3.phi);
      nt.recoSTAMuonPropSt3MomEta_.push_back(staPropSt3.momEta);
      nt.recoSTAMuonPropSt3MomPhi_.push_back(staPropSt3.momPhi);
      if (staPropSt3.valid) {
         const int propSTAMuonIdx = nt.nPropSTAMuonSt3_;
         nt.nPropSTAMuonSt3_++;
         nt.recoSTAMuonPropSt3Idx_.push_back(propSTAMuonIdx);
         nt.propSTAMuonSt3STAMuonIdx_.push_back(staMuonIdx);
         nt.propSTAMuonSt3P4_.push_back(
            propagatedMomentumP4(staPropSt3, muonMass)
         );
         nt.propSTAMuonSt3PositionEta_.push_back(staPropSt3.eta);
         nt.propSTAMuonSt3PositionPhi_.push_back(staPropSt3.phi);
      }
      else {
         nt.recoSTAMuonPropSt3Idx_.push_back(-1);
      }

      const auto staPropSt4 = propagateRecoTrackToOuterStation(
         track, magneticField, 4, muonGeometry, stationPropagatorAlong
      );

      nt.recoSTAMuonPropSt4Valid_.push_back(staPropSt4.valid);
      nt.recoSTAMuonPropSt4Eta_.push_back(staPropSt4.eta);
      nt.recoSTAMuonPropSt4Phi_.push_back(staPropSt4.phi);
      nt.recoSTAMuonPropSt4MomEta_.push_back(staPropSt4.momEta);
      nt.recoSTAMuonPropSt4MomPhi_.push_back(staPropSt4.momPhi);
      if (staPropSt4.valid) {
         const int propSTAMuonIdx = nt.nPropSTAMuonSt4_;
         nt.nPropSTAMuonSt4_++;
         nt.recoSTAMuonPropSt4Idx_.push_back(propSTAMuonIdx);
         nt.propSTAMuonSt4STAMuonIdx_.push_back(staMuonIdx);
         nt.propSTAMuonSt4P4_.push_back(
            propagatedMomentumP4(staPropSt4, muonMass)
         );
         nt.propSTAMuonSt4PositionEta_.push_back(staPropSt4.eta);
         nt.propSTAMuonSt4PositionPhi_.push_back(staPropSt4.phi);
      }
      else {
         nt.recoSTAMuonPropSt4Idx_.push_back(-1);
      }

      nt.recoSTAMuonIdx_.push_back(static_cast<int>(iSTA));
      nt.recoSTAMuonPt_.push_back(track.pt());
      nt.recoSTAMuonPtErr_.push_back(track.ptError());
      nt.recoSTAMuonEta_.push_back(track.eta());
      nt.recoSTAMuonEtaErr_.push_back(track.etaError());
      nt.recoSTAMuonPhi_.push_back(track.phi());
      nt.recoSTAMuonPhiErr_.push_back(track.phiError());

      const bool hasTrackExtra =
         track.extra().isNonnull() && track.extra().isAvailable();
      nt.recoSTAMuonOuterEta_.push_back(
         hasTrackExtra ? track.outerEta() : -999.0
      );
      nt.recoSTAMuonOuterPhi_.push_back(
         hasTrackExtra ? track.outerPhi() : -999.0
      );

      nt.recoSTAMuonE_.push_back(energy);
      nt.recoSTAMuonPx_.push_back(track.px());
      nt.recoSTAMuonPy_.push_back(track.py());
      nt.recoSTAMuonPz_.push_back(track.pz());
      nt.recoSTAMuonVxy_.push_back(track.vertex().rho());
      nt.recoSTAMuonVz_.push_back(track.vertex().z());
      nt.recoSTAMuonDxy_.push_back(track.dxy(pv.position()));
      nt.recoSTAMuonDxyError_.push_back(track.dxyError());
      nt.recoSTAMuonDz_.push_back(track.dz(pv.position()));
      nt.recoSTAMuonDzError_.push_back(track.dzError());
      nt.recoSTAMuonTrkChi2_.push_back(track.normalizedChi2());
      nt.recoSTAMuonTrkProb_.push_back(
         TMath::Prob(track.chi2(), static_cast<int>(track.ndof()))
      );

      const auto& hitPattern = track.hitPattern();
      nt.recoSTAMuonTrkNumTrackerHits_.push_back(
         hitPattern.numberOfValidTrackerHits()
      );
      nt.recoSTAMuonTrkNumPixHits_.push_back(
         hitPattern.numberOfValidPixelHits()
      );
      nt.recoSTAMuonTrkNumStripHits_.push_back(
         hitPattern.numberOfValidStripHits()
      );
      nt.recoSTAMuonCharge_.push_back(track.charge());
      nt.recoSTAMuonTrkNumCSCHits_.push_back(
         hitPattern.numberOfValidMuonCSCHits()
      );
      nt.recoSTAMuonTrkNumDTHits_.push_back(
         hitPattern.numberOfValidMuonDTHits()
      );
      nt.recoSTAMuonTrkNumHits_.push_back(
         hitPattern.numberOfValidMuonHits()
      );
      nt.recoSTAMuonTrkNumPlanes_.push_back(
         hitPattern.muonStationsWithValidHits()
      );
      nt.recoSTAMuonDisplacedId_.push_back(passesDisplacedID(track) ? 1 : 0);
   }

   // Handling DSA Muons
   std::vector<reco::Track> dsa_muonTracks{};
   std::vector<math::XYZTLorentzVector> dsa_muon_p4s;
   std::vector<int> dsa_muon_charges;
   std::vector<PropagatedMuonAtStation> dsa_muon_prop_st1;
   std::vector<PropagatedMuonAtStation> dsa_muon_prop_st2;
   std::vector<PropagatedMuonAtStation> dsa_muon_prop_st3;
   std::vector<PropagatedMuonAtStation> dsa_muon_prop_st4;

   const size_t nInputDSAMuons = dsaMuonHandle_.isValid() ? dsaMuonHandle_->size() : 0;
   nt.dsaMuonAvailable_ = dsaMuonHandle_.isValid();
   for (size_t iDSA = 0; iDSA < nInputDSAMuons; ++iDSA) {
      const auto& track = dsaMuonHandle_->at(iDSA);
      dsa_muonTracks.push_back(track);
      const int dsaMuonIdx = nt.nDSAMuon_;
      nt.nDSAMuon_++;
      // Construct TLorentzVector from track (muon mass assumed)
      float mass = 0.10566; // GeV
      float p = track.p();
      float energy = sqrt(p*p + mass*mass);
      math::XYZTLorentzVector p4(track.px(), track.py(), track.pz(), energy);
      dsa_muon_p4s.push_back(p4);
      dsa_muon_charges.push_back(track.charge());
      nt.recoDSAMuonP4_.push_back(p4);

      const auto dsaPropSt1 = propagateRecoTrackToStation(track, genMuonPropagatorSt1_);
      const auto dsaPropSt2 = propagateRecoTrackToStation(track, genMuonPropagatorSt2_);
      const auto dsaPropSt3 = propagateRecoTrackToOuterStation(
         track, magneticField, 3, muonGeometry, stationPropagatorAlong
      );
      const auto dsaPropSt4 = propagateRecoTrackToOuterStation(
         track, magneticField, 4, muonGeometry, stationPropagatorAlong
      );
      dsa_muon_prop_st1.push_back(dsaPropSt1);
      dsa_muon_prop_st2.push_back(dsaPropSt2);
      dsa_muon_prop_st3.push_back(dsaPropSt3);
      dsa_muon_prop_st4.push_back(dsaPropSt4);

      // Keep the legacy aligned propagation diagnostics for every DSA track.
      nt.recoDSAMuonPropSt1Valid_.push_back(dsaPropSt1.valid);
      nt.recoDSAMuonPropSt1Eta_.push_back(dsaPropSt1.eta);
      nt.recoDSAMuonPropSt1Phi_.push_back(dsaPropSt1.phi);
      nt.recoDSAMuonPropSt1MomEta_.push_back(dsaPropSt1.momEta);
      nt.recoDSAMuonPropSt1MomPhi_.push_back(dsaPropSt1.momPhi);
      if (dsaPropSt1.valid) {
         const int propDSAMuonIdx = nt.nPropDSAMuonSt1_;
         nt.nPropDSAMuonSt1_++;

         nt.recoDSAMuonPropSt1Idx_.push_back(propDSAMuonIdx);
         nt.propDSAMuonSt1DSAMuonIdx_.push_back(dsaMuonIdx);
         nt.propDSAMuonSt1P4_.push_back(
            propagatedMomentumP4(dsaPropSt1, mass)
         );
         nt.propDSAMuonSt1PositionEta_.push_back(dsaPropSt1.eta);
         nt.propDSAMuonSt1PositionPhi_.push_back(dsaPropSt1.phi);
      }
      else {
         nt.recoDSAMuonPropSt1Idx_.push_back(-1);
      }

      nt.recoDSAMuonPropSt2Valid_.push_back(dsaPropSt2.valid);
      nt.recoDSAMuonPropSt2Eta_.push_back(dsaPropSt2.eta);
      nt.recoDSAMuonPropSt2Phi_.push_back(dsaPropSt2.phi);
      nt.recoDSAMuonPropSt2MomEta_.push_back(dsaPropSt2.momEta);
      nt.recoDSAMuonPropSt2MomPhi_.push_back(dsaPropSt2.momPhi);
      if (dsaPropSt2.valid) {
         const int propDSAMuonIdx = nt.nPropDSAMuonSt2_;
         nt.nPropDSAMuonSt2_++;

         nt.recoDSAMuonPropSt2Idx_.push_back(propDSAMuonIdx);
         nt.propDSAMuonSt2DSAMuonIdx_.push_back(dsaMuonIdx);
         nt.propDSAMuonSt2P4_.push_back(
            propagatedMomentumP4(dsaPropSt2, mass)
         );
         nt.propDSAMuonSt2PositionEta_.push_back(dsaPropSt2.eta);
         nt.propDSAMuonSt2PositionPhi_.push_back(dsaPropSt2.phi);
      }
      else {
         nt.recoDSAMuonPropSt2Idx_.push_back(-1);
      }

      nt.recoDSAMuonPropSt3Valid_.push_back(dsaPropSt3.valid);
      nt.recoDSAMuonPropSt3Eta_.push_back(dsaPropSt3.eta);
      nt.recoDSAMuonPropSt3Phi_.push_back(dsaPropSt3.phi);
      nt.recoDSAMuonPropSt3MomEta_.push_back(dsaPropSt3.momEta);
      nt.recoDSAMuonPropSt3MomPhi_.push_back(dsaPropSt3.momPhi);
      if (dsaPropSt3.valid) {
         const int propDSAMuonIdx = nt.nPropDSAMuonSt3_;
         nt.nPropDSAMuonSt3_++;

         nt.recoDSAMuonPropSt3Idx_.push_back(propDSAMuonIdx);
         nt.propDSAMuonSt3DSAMuonIdx_.push_back(dsaMuonIdx);
         nt.propDSAMuonSt3P4_.push_back(
            propagatedMomentumP4(dsaPropSt3, mass)
         );
         nt.propDSAMuonSt3PositionEta_.push_back(dsaPropSt3.eta);
         nt.propDSAMuonSt3PositionPhi_.push_back(dsaPropSt3.phi);
      }
      else {
         nt.recoDSAMuonPropSt3Idx_.push_back(-1);
      }

      nt.recoDSAMuonPropSt4Valid_.push_back(dsaPropSt4.valid);
      nt.recoDSAMuonPropSt4Eta_.push_back(dsaPropSt4.eta);
      nt.recoDSAMuonPropSt4Phi_.push_back(dsaPropSt4.phi);
      nt.recoDSAMuonPropSt4MomEta_.push_back(dsaPropSt4.momEta);
      nt.recoDSAMuonPropSt4MomPhi_.push_back(dsaPropSt4.momPhi);
      if (dsaPropSt4.valid) {
         const int propDSAMuonIdx = nt.nPropDSAMuonSt4_;
         nt.nPropDSAMuonSt4_++;

         nt.recoDSAMuonPropSt4Idx_.push_back(propDSAMuonIdx);
         nt.propDSAMuonSt4DSAMuonIdx_.push_back(dsaMuonIdx);
         nt.propDSAMuonSt4P4_.push_back(
            propagatedMomentumP4(dsaPropSt4, mass)
         );
         nt.propDSAMuonSt4PositionEta_.push_back(dsaPropSt4.eta);
         nt.propDSAMuonSt4PositionPhi_.push_back(dsaPropSt4.phi);
      }
      else {
         nt.recoDSAMuonPropSt4Idx_.push_back(-1);
      }

      // Basic kinematics
      nt.recoDSAMuonIdx_.push_back(static_cast<int>(iDSA));
      nt.recoDSAMuonPt_.push_back(track.pt());
      nt.recoDSAMuonPtErr_.push_back(track.ptError());
      nt.recoDSAMuonEta_.push_back(track.eta());
      nt.recoDSAMuonEtaErr_.push_back(track.etaError());
      nt.recoDSAMuonPhi_.push_back(track.phi());
      nt.recoDSAMuonPhiErr_.push_back(track.phiError());

      // Standard reco::Track outer-state coordinates, as used by SIDM.
      // These are read from the associated TrackExtra rather than from a
      // separately defined "outermost hit" algorithm.
      const bool hasTrackExtra = track.extra().isNonnull() && track.extra().isAvailable();
      nt.recoDSAMuonOuterEta_.push_back(hasTrackExtra ? track.outerEta() : -999.0);
      nt.recoDSAMuonOuterPhi_.push_back(hasTrackExtra ? track.outerPhi() : -999.0);

      nt.recoDSAMuonE_.push_back(energy);
      nt.recoDSAMuonPx_.push_back(track.px());
      nt.recoDSAMuonPy_.push_back(track.py());
      nt.recoDSAMuonPz_.push_back(track.pz());

      // Vertex info
      nt.recoDSAMuonVxy_.push_back(track.vertex().rho());
      nt.recoDSAMuonVz_.push_back(track.vertex().z());

      // Tracking info
      nt.recoDSAMuonDxy_.push_back(track.dxy(pv.position()));
      nt.recoDSAMuonDxyError_.push_back(track.dxyError());
      nt.recoDSAMuonDz_.push_back(track.dz(pv.position()));
      nt.recoDSAMuonDzError_.push_back(track.dzError());
      nt.recoDSAMuonTrkChi2_.push_back(track.normalizedChi2());
      nt.recoDSAMuonTrkProb_.push_back(TMath::Prob(track.chi2(), (int)track.ndof()));
      nt.recoDSAMuonTrkNumTrackerHits_.push_back(track.hitPattern().numberOfValidTrackerHits());
      nt.recoDSAMuonTrkNumPixHits_.push_back(track.hitPattern().numberOfValidPixelHits());
      nt.recoDSAMuonTrkNumStripHits_.push_back(track.hitPattern().numberOfValidStripHits());

      // Charge
      nt.recoDSAMuonCharge_.push_back(track.charge());
      nt.recoDSAMuonTrkNumCSCHits_.push_back(track.hitPattern().numberOfValidMuonCSCHits());
      nt.recoDSAMuonTrkNumDTHits_.push_back(track.hitPattern().numberOfValidMuonDTHits());
      nt.recoDSAMuonTrkNumHits_.push_back(track.hitPattern().numberOfValidMuonHits());
      nt.recoDSAMuonTrkNumPlanes_.push_back(track.hitPattern().muonStationsWithValidHits());


      int passesDisplacedId = 0;
      if (passesDisplacedID(track)) {
	passesDisplacedId = 1;
      }
      nt.recoDSAMuonDisplacedId_.push_back(passesDisplacedId);
   }   
      
   // computing dR between low-pT and GED electrons for *all* electrons in each collection.
   // to be used for determining whether any lpt electron is x-cleaned (so it can be neglected when
   // computing the isolation corrections using electrons in the event)
   vector<bool> allLptEles_isXcleaned;
   for (auto & ele : *lowPtNanoElectronHandle_) {
      float mindR = 999;
      reco::GsfTrackRef track = ele.gsfTrack();
      float PFmatch_threshold = 0.05; // dR threshold for throwing away low-pT electron in favor of PF electron
      //int iMatch_reg;
      for (auto & ele2 : *recoNanoElectronHandle_) {
         float dR = reco::deltaR(ele.p4(), ele2.p4());
         if (dR < mindR) {
            mindR = dR;
         }
      }
      if (mindR < PFmatch_threshold) {
         allLptEles_isXcleaned.push_back(true);
      }
      else {
         allLptEles_isXcleaned.push_back(false);
      }
   }

   // Computing corrections to PFIso and MiniIso
   float mindr = 0.05; float maxdr = 0.2; float kt_scale = 10.0; // for miniIso
   // correcting for regular electrons
   for (size_t i = 0; i < reg_good_eles.size(); i++) {
      auto ele = *(reg_good_eles[i]);
      float R_pf = 0.3;
      float R_mini = std::max(mindr, std::min(maxdr, float(kt_scale / ele.pt())));
      float pfIsoCorrection = 0.0;
      float miniIsoCorrection = 0.0;
      for (size_t iged = 0; iged < recoNanoElectronHandle_->size(); iged++) {
         if ((ele.isEE()) && (iSaved_ele[i] == (int)iged)) continue; // have deadcone rejection in EE         
         auto cand_ele = (*recoNanoElectronHandle_)[iged];
         if (cand_ele.isPF()) continue;
         float dR = reco::deltaR(ele.p4(),cand_ele.p4());
         if (dR < R_pf) {
            pfIsoCorrection += (*cand_ele.gsfTrack()).pt();
         }
         if (dR < R_mini) {
            miniIsoCorrection += (*cand_ele.gsfTrack()).pt();
         }
      }
      for (size_t il = 0; il < lowPtNanoElectronHandle_->size(); il++) {
	 // even when the cross cleaning is removed, this still needs to be present due to overlap removal in the isolation calculation
	 if (allLptEles_isXcleaned[il]) continue;
         auto cand_ele = (*lowPtNanoElectronHandle_)[il];
         float dR = reco::deltaR(ele.p4(),cand_ele.p4());
         if (dR < R_pf) {
            pfIsoCorrection += (*cand_ele.gsfTrack()).pt();
         }
         if (dR < R_mini) {
            miniIsoCorrection += (*cand_ele.gsfTrack()).pt();
         }
      }
      float isoCutoff = 0.0;

      float pfIsoCorr = nt.recoElectronPFIso_[i] - pfIsoCorrection;
      nt.recoElectronPFIsoEleCorr_[i] = std::max(pfIsoCorr,isoCutoff);
      nt.recoElectronPFRelIsoEleCorr_[i] = nt.recoElectronPFIsoEleCorr_[i]/ele.pt();

      float miniIsoCorr = nt.recoElectronMiniIso_[i] - miniIsoCorrection;
      nt.recoElectronMiniIsoEleCorr_[i] = std::max(miniIsoCorr,isoCutoff);
      nt.recoElectronMiniRelIsoEleCorr_[i] = nt.recoElectronMiniIsoEleCorr_[i]/ele.pt();
   }

   // correcting for low-pt electrons
   for (size_t i = 0; i < lowpt_good_eles.size(); i++) {
      auto ele = *(lowpt_good_eles[i]);
      float R_pf = 0.3;
      float R_mini = std::max(mindr, std::min(maxdr, float(kt_scale / ele.pt())));
      float pfIsoCorrection = 0.0;
      float miniIsoCorrection = 0.0;
      for (size_t iged = 0; iged < recoNanoElectronHandle_->size(); iged++) {
         auto cand_ele = (*recoNanoElectronHandle_)[iged];
         if (cand_ele.isPF()) continue;
         float dR = reco::deltaR(ele.p4(),cand_ele.p4());
         if (dR < R_pf) {
            pfIsoCorrection += (*cand_ele.gsfTrack()).pt();
         }
         if (dR < R_mini) {
            miniIsoCorrection += (*cand_ele.gsfTrack()).pt();
         }
      }
      for (size_t il = 0; il < lowPtNanoElectronHandle_->size(); il++) {
         if ((ele.isEE()) && (iSaved_lpt[i] == (int)il)) continue; // have deadcone rejection in EE         
	 // even when the cross cleaning is removed, this still needs to be present due to overlap removal in the isolation calculation
         if (allLptEles_isXcleaned[il]) continue;
         auto cand_ele = (*lowPtNanoElectronHandle_)[il];
         float dR = reco::deltaR(ele.p4(),cand_ele.p4());
         if (dR < R_pf) {
            pfIsoCorrection += (*cand_ele.gsfTrack()).pt();
         }
         if (dR < R_mini) {
            miniIsoCorrection += (*cand_ele.gsfTrack()).pt();
         }
      }
      float isoCutoff = 0.0;

      float pfIsoCorr = nt.recoLowPtElectronPFIso_[i] - pfIsoCorrection;
      nt.recoLowPtElectronPFIsoEleCorr_[i] = std::max(pfIsoCorr,isoCutoff);
      nt.recoLowPtElectronPFRelIsoEleCorr_[i] = nt.recoLowPtElectronPFIsoEleCorr_[i]/ele.pt();

      float miniIsoCorr = nt.recoLowPtElectronMiniIso_[i] - miniIsoCorrection;
      nt.recoLowPtElectronMiniIsoEleCorr_[i] = std::max(miniIsoCorr,isoCutoff);
      nt.recoLowPtElectronMiniRelIsoEleCorr_[i] = nt.recoLowPtElectronMiniIsoEleCorr_[i]/ele.pt();
   }
   
   // Build electron SC positions (for photon cross-cleaning) and track
   // directions (for isolated track cross-cleaning) from the full reco
   // collections (not the nano subset) so we veto against every electron.
   std::vector<std::pair<float,float>> eleScEtaPhi, eleEtaPhi;
   for (const auto & ele : *recoNanoElectronHandle_) {
      eleEtaPhi.emplace_back(ele.eta(), ele.phi());
      if (ele.superCluster().isNonnull())
         eleScEtaPhi.emplace_back(ele.superCluster()->eta(), ele.superCluster()->phi());
   }
   for (const auto & ele : *lowPtNanoElectronHandle_) {
      eleEtaPhi.emplace_back(ele.eta(), ele.phi());
      if (ele.superCluster().isNonnull())
         eleScEtaPhi.emplace_back(ele.superCluster()->eta(), ele.superCluster()->phi());
   }

   // Returns true if a photon SC is matched to any reco electron SC (dR < 0.01).
   // Photon eta/phi already points to the SC, but comparing SC positions
   // directly avoids any ambiguity with track-seeded directions in electrons.
   auto matchesEleSC = [&](const pat::Photon & ph) {
      if (!ph.superCluster().isNonnull()) return false;
      float scEta = ph.superCluster()->eta();
      float scPhi = ph.superCluster()->phi();
      for (const auto & [eEta, ePhi] : eleScEtaPhi) {
         if (reco::deltaR2(scEta, scPhi, eEta, ePhi) < 0.01f * 0.01f) return true;
      }
      return false;
   };

   // Returns true if an isolated track direction matches any reco electron (dR < 0.01).
   // Electron eta/phi comes from the GSF track at the vertex.
   auto matchesEleTrack = [&](const pat::IsolatedTrack & trk) {
      for (const auto & [eEta, ePhi] : eleEtaPhi) {
         if (reco::deltaR2(trk.eta(), trk.phi(), eEta, ePhi) < 0.01f * 0.01f) return true;
      }
      return false;
   };

   // Generic version of the above, for any object exposing eta()/phi() (PF
   // candidates, lost tracks).
   auto matchesEleDir = [&](double eta, double phi) {
      for (const auto & [eEta, ePhi] : eleEtaPhi) {
         if (reco::deltaR2(eta, phi, eEta, ePhi) < 0.01f * 0.01f) return true;
      }
      return false;
   };

   // Handling photons
   for (const auto & ph : *photonsHandle_) {
      if (matchesEleSC(ph)) continue;
      nt.nPhotons_++;
      nt.PhotonEt_.push_back(ph.et());
      nt.PhotonEta_.push_back(ph.eta());
      nt.PhotonPhi_.push_back(ph.phi());
      nt.PhotonPt_.push_back(ph.pt());
   }

   // Handling OOT photons (signal samples only)
   if (isSignal) {
   for (const auto & ph : *ootPhotonsHandle_) {
      if (matchesEleSC(ph)) continue;
      nt.nOOTPhotons_++;
      nt.ootPhotonEt_.push_back(ph.et());
      nt.ootPhotonEta_.push_back(ph.eta());
      nt.ootPhotonPhi_.push_back(ph.phi());
      nt.ootPhotonPt_.push_back(ph.pt());
   }
   }


   // Handling isolated tracks (signal samples only)
   if (isSignal && isoTrackHandle_.isValid()) {
      for (const auto & trk : *isoTrackHandle_) {
         if (matchesEleTrack(trk)) continue;
         nt.nIsoTrack_++;
         nt.isoTrackPt_.push_back(trk.pt());
         nt.isoTrackEta_.push_back(trk.eta());
         nt.isoTrackPhi_.push_back(trk.phi());
      }
   }

   // Handling PF candidates (charged only, cross-cleaned against electrons; signal samples only).
   // Used as fallback tracking objects when searching for a second gen lepton
   // merged into one reco electron: bestTrack()/pseudoTrack() can be fed
   // straight into the KVF used for the e+e- vertex reco above.
   if (isSignal) {
   for (const auto & cand : *packedPFCandHandle_) {
      if (cand.charge() == 0) continue;
      if (matchesEleDir(cand.eta(),cand.phi())) continue;
      nt.nPFCand_++;
      nt.pfCandPt_.push_back(cand.pt());
      nt.pfCandEta_.push_back(cand.eta());
      nt.pfCandPhi_.push_back(cand.phi());
   }
   }

   // Handling lost tracks (same pat::PackedCandidate schema as PFCand above;
   // these never went through particle-flow classification, so the calo/puppi/
   // egamma fields are just the PackedCandidate defaults; signal samples only).
   if (isSignal) {
   for (const auto & cand : *lostTracksHandle_) {
      if (cand.charge() == 0) continue;
      if (matchesEleDir(cand.eta(),cand.phi())) continue;
      nt.nLostTrack_++;
      nt.lostTrackPt_.push_back(cand.pt());
      nt.lostTrackEta_.push_back(cand.eta());
      nt.lostTrackPhi_.push_back(cand.phi());
   }
   }

   // Handling conversions (signal samples only)
   if (isSignal) {
   /*std::cout << "filling conversions" << std::endl;
   for (const auto & conv : *conversionsHandle_) {
      if (conv.nTracks() < 2) continue;
      nt.nConversions_++;

      // fitted pair momentum
      auto conv_p4 = conv.refittedPair4Momentum();
      nt.conversionPt_.push_back(conv_p4.pt());
      nt.conversionEta_.push_back(conv_p4.eta());
      nt.conversionPhi_.push_back(conv_p4.phi());
      nt.conversionE_.push_back(conv_p4.E());
      nt.conversionPx_.push_back(conv_p4.px());
      nt.conversionPy_.push_back(conv_p4.py());
      nt.conversionPz_.push_back(conv_p4.py());

      // conversion vertex info
      auto conv_vtx = conv.conversionVertex();
      nt.conversionVxy_.push_back(sqrt(conv_vtx.x()*conv_vtx.x() + conv_vtx.y()*conv_vtx.y()));
      nt.conversionVz_.push_back(conv_vtx.z());
      nt.conversionX_.push_back(conv_vtx.x());
      nt.conversionY_.push_back(conv_vtx.y());
      nt.conversionZ_.push_back(conv_vtx.z());

      // conversion lxy/lz/dxy/dz
      nt.conversionLxy_.push_back(conv.lxy());
      nt.conversionLz_.push_back(conv.lz());
      nt.conversionLxyPV_.push_back(conv.lxy(pv.position()));
      nt.conversionLzPV_.push_back(conv.lz(pv.position()));
      nt.conversionDxy_.push_back(conv.dxy());
      nt.conversionDz_.push_back(conv.dz());
      nt.conversionDxyPV_.push_back(conv.dxy(pv.position()));
      nt.conversionDzPV_.push_back(conv.dz(pv.position()));

      // other conversion properties
      nt.conversionEoverP_.push_back(conv.EoverP());
      nt.conversionEoverPrefit_.push_back(conv.EoverPrefittedTracks());
      nt.conversionNSharedHits_.push_back(conv.nSharedHits());
      nt.conversionM_.push_back(conv.pairInvariantMass());
      nt.conversionChi2_.push_back(conv_vtx.normalizedChi2());

      auto t1 = *(conv.tracks().at(0));
      auto t2 = *(conv.tracks().at(1));
      nt.conversionDr_.push_back(reco::deltaR(t1,t2));

      nt.conversion_Trk1nHitsVtx_.push_back(conv.nHitsBeforeVtx().at(0));
      nt.conversion_Trk1Pt_.push_back(t1.pt());
      nt.conversion_Trk1Eta_.push_back(t1.eta());
      nt.conversion_Trk1Phi_.push_back(t1.phi());
      nt.conversion_Trk1Chi2_.push_back(t1.normalizedChi2());
      nt.conversion_Trk1NValidHits_.push_back(t1.numberOfValidHits());
      nt.conversion_Trk1numLostHits_.push_back(t1.numberOfLostHits());
      nt.conversion_Trk1dxy_.push_back(t1.dxy());
      nt.conversion_Trk1dxyPV_.push_back(t1.dxy(pv.position()));
      nt.conversion_Trk1dxyBS_.push_back(t1.dxy(beamspot));
      nt.conversion_Trk1dz_.push_back(t1.dz());
      nt.conversion_Trk1dzPV_.push_back(t1.dz(pv.position()));

      nt.conversion_Trk2nHitsVtx_.push_back(conv.nHitsBeforeVtx().at(1));
      nt.conversion_Trk2Pt_.push_back(t2.pt());
      nt.conversion_Trk2Eta_.push_back(t2.eta());
      nt.conversion_Trk2Phi_.push_back(t2.phi());
      nt.conversion_Trk2Chi2_.push_back(t2.normalizedChi2());
      nt.conversion_Trk2NValidHits_.push_back(t2.numberOfValidHits());
      nt.conversion_Trk2numLostHits_.push_back(t2.numberOfLostHits());
      nt.conversion_Trk2dxy_.push_back(t2.dxy());
      nt.conversion_Trk2dxyPV_.push_back(t2.dxy(pv.position()));
      nt.conversion_Trk2dxyBS_.push_back(t2.dxy(beamspot));
      nt.conversion_Trk2dz_.push_back(t2.dz());
      nt.conversion_Trk2dzPV_.push_back(t2.dz(pv.position()));
   }*/
   }
// >>>>>>> pr8-source

   // Define vertex reco function.
   // fillLpt=false fills vtx_* branches (mixed GED+LowPt pool).
   // fillLpt=true  fills lptvtx_* branches (AllLowPt-only pool, type "A").
   auto computeVertices = [&](vector<const pat::Electron*> coll_1, vector<const pat::Electron*> coll_2, std::string type1, std::string type2, bool fillLpt = false) {
      for (size_t i = 0; i < coll_1.size(); i++) {
         for (size_t j = 0; j < coll_2.size(); j++) {
            if ( (type1==type2) && (j <= i) ) continue; // don't vertex ele with itself or ones prior (if vertexing with same type)

	    // cannot have xcleaned electrons here, so no need to check

            pat::Electron ei = *coll_1[i];
            pat::Electron ej = *coll_2[j];
            math::XYZTLorentzVector ll = ei.p4() + ej.p4();
            reco::GsfTrackRef ele_i = ei.gsfTrack();
            reco::GsfTrackRef ele_j = ej.gsfTrack();
            if (ele_i == ele_j) continue; // skip if same ele is in reg and low-pT collections
            if (!ele_i.isNonnull() || !ele_j.isNonnull()) continue; // skip if there's a bad track
	    // disable to check cut
	    //if (reco::deltaR(ei,ej) < 0.001) continue; // skip if they're likely to be the same electron un-cross-cleaned

            TransientVertex tv;
            vector<reco::TransientTrack> transient_tracks{};
            transient_tracks.push_back(theB->build(ele_i));
            transient_tracks.push_back(theB->build(ele_j));
            tv = kvf.vertex(transient_tracks);

            if (!tv.isValid()) continue; // skip if the vertex is bad

            reco::Vertex vertex = reco::Vertex(tv);
            float vx = vertex.x();
            float vy = vertex.y();
            float vz = vertex.z();
            float vxy = sqrt(vertex.x()*vertex.x() + vertex.y()*vertex.y());
            float sigma_vxy = (1/vxy)*sqrt(vertex.x()*vertex.x()*vertex.xError()*vertex.xError() +
                     vertex.y()*vertex.y()*vertex.yError()*vertex.yError());
            float vtx_chi2 = vertex.normalizedChi2();
            float vtx_prob = TMath::Prob(vertex.chi2(),(int)vertex.ndof());
            float dr = reco::deltaR(ei,ej);
            std::string vtxType = type1+type2;
            float dxy1 = (type1 == "R") ? nt.recoElectronDxy_[i] : (type1 == "A" ? nt.recoAllLowPtElectronDxy_[i] : nt.recoLowPtElectronDxy_[i]);
            float dxy2 = (type2 == "R") ? nt.recoElectronDxy_[j] : (type2 == "A" ? nt.recoAllLowPtElectronDxy_[j] : nt.recoLowPtElectronDxy_[j]);
            float mindxy = std::min(abs(dxy1),abs(dxy2));

            // Duplicate-electron flags: shared SC / seed crystal, and track-parameter similarity
            bool sharedSC = false, sharedSeed = false;
            if (ei.superCluster().isNonnull() && ej.superCluster().isNonnull()) {
               sharedSC = (ei.superCluster() == ej.superCluster());
               if (ei.superCluster()->seed().isNonnull() && ej.superCluster()->seed().isNonnull())
                  sharedSeed = (ei.superCluster()->seed()->seed() == ej.superCluster()->seed()->seed());
            }
            float dPtRel = std::abs(ele_i->pt() - ele_j->pt()) / (ele_i->pt() + ele_j->pt());
            float dDxy = std::abs(ele_i->dxy(pv.position()) - ele_j->dxy(pv.position()));
            float dDz = std::abs(ele_i->dz(pv.position()) - ele_j->dz(pv.position()));

            // Shared closest-CTF track: in MiniAOD the track is embedded per electron, so Refs never match;
            // compare contents instead (copies of the same KF track are bitwise identical)
            bool sharedCtf = false;
            reco::TrackRef ctf_i = ei.closestCtfTrackRef();
            reco::TrackRef ctf_j = ej.closestCtfTrackRef();
            if (ctf_i.isNonnull() && ctf_j.isNonnull()) {
               sharedCtf = (ctf_i->pt() == ctf_j->pt() && ctf_i->eta() == ctf_j->eta() &&
                            ctf_i->phi() == ctf_j->phi() && ctf_i->vz() == ctf_j->vz() &&
                            ctf_i->charge() == ctf_j->charge());
            }
            float ctfOverlap_i = ctf_i.isNonnull() ? ei.ctfGsfOverlap() : -1; // -1 = no associated CTF track
            float ctfOverlap_j = ctf_j.isNonnull() ? ej.ctfGsfOverlap() : -1;

            (fillLpt ? nt.lptvtx_type_             : nt.vtx_type_            ).push_back(vtxType);
            (fillLpt ? nt.lptvtx_recoVtxReducedChi2_ : nt.vtx_recoVtxReducedChi2_).push_back(vtx_chi2);
            (fillLpt ? nt.lptvtx_prob_             : nt.vtx_prob_            ).push_back(vtx_prob);
            (fillLpt ? nt.lptvtx_recoVtxVxy_       : nt.vtx_recoVtxVxy_     ).push_back(vxy);
            (fillLpt ? nt.lptvtx_recoVtxSigmaVxy_  : nt.vtx_recoVtxSigmaVxy_).push_back(sigma_vxy);
            (fillLpt ? nt.lptvtx_recoVtxVx_        : nt.vtx_recoVtxVx_      ).push_back(vx);
            (fillLpt ? nt.lptvtx_recoVtxVy_        : nt.vtx_recoVtxVy_      ).push_back(vy);
            (fillLpt ? nt.lptvtx_recoVtxVz_        : nt.vtx_recoVtxVz_      ).push_back(vz);
            (fillLpt ? nt.lptvtx_recoVtxDr_        : nt.vtx_recoVtxDr_      ).push_back(dr);
            (fillLpt ? nt.lptvtx_recoVtxSign_      : nt.vtx_recoVtxSign_    ).push_back(ei.charge()*ej.charge());
            (fillLpt ? nt.lptvtx_minDxy_           : nt.vtx_minDxy_         ).push_back(mindxy);
            (fillLpt ? nt.lptvtx_sharedSC_         : nt.vtx_sharedSC_       ).push_back(sharedSC);
            (fillLpt ? nt.lptvtx_sharedSeed_       : nt.vtx_sharedSeed_     ).push_back(sharedSeed);
            (fillLpt ? nt.lptvtx_dPtRel_           : nt.vtx_dPtRel_         ).push_back(dPtRel);
            (fillLpt ? nt.lptvtx_dDxy_             : nt.vtx_dDxy_           ).push_back(dDxy);
            (fillLpt ? nt.lptvtx_dDz_              : nt.vtx_dDz_            ).push_back(dDz);
            (fillLpt ? nt.lptvtx_sharedCtf_        : nt.vtx_sharedCtf_      ).push_back(sharedCtf);
            (fillLpt ? nt.lptvtx_e1_ctfGsfOverlap_ : nt.vtx_e1_ctfGsfOverlap_).push_back(ctfOverlap_i);
            (fillLpt ? nt.lptvtx_e2_ctfGsfOverlap_ : nt.vtx_e2_ctfGsfOverlap_).push_back(ctfOverlap_j);
            (fillLpt ? nt.lptvtx_METdPhi_          : nt.vtx_METdPhi_        ).push_back(reco::deltaPhi(ll.phi(),nt.PFMET_Phi_));
            (fillLpt ? nt.lptvtx_ll_pt_            : nt.vtx_ll_pt_          ).push_back(ll.pt());
            (fillLpt ? nt.lptvtx_ll_eta_           : nt.vtx_ll_eta_         ).push_back(ll.eta());
            (fillLpt ? nt.lptvtx_ll_phi_           : nt.vtx_ll_phi_         ).push_back(ll.phi());
            (fillLpt ? nt.lptvtx_ll_e_             : nt.vtx_ll_e_           ).push_back(ll.e());
            (fillLpt ? nt.lptvtx_ll_m_             : nt.vtx_ll_m_           ).push_back(ll.M());
            (fillLpt ? nt.lptvtx_ll_px_            : nt.vtx_ll_px_          ).push_back(ll.px());
            (fillLpt ? nt.lptvtx_ll_py_            : nt.vtx_ll_py_          ).push_back(ll.py());
            (fillLpt ? nt.lptvtx_ll_pz_            : nt.vtx_ll_pz_          ).push_back(ll.pz());
            (fillLpt ? nt.lptvtx_isMatched_        : nt.vtx_isMatched_      ).push_back(false);
            (fillLpt ? nt.lptvtx_matchSign_        : nt.vtx_matchSign_      ).push_back(0);

            (fillLpt ? nt.lptvtx_e1_type_          : nt.vtx_e1_type_        ).push_back(type1);
            (fillLpt ? nt.lptvtx_e1_idx_           : nt.vtx_e1_idx_         ).push_back(i);
            (fillLpt ? nt.lptvtx_e1_isMatched_     : nt.vtx_e1_isMatched_   ).push_back(false);
            (fillLpt ? nt.lptvtx_e1_matchType_     : nt.vtx_e1_matchType_   ).push_back(0);
            (fillLpt ? nt.lptvtx_e2_type_          : nt.vtx_e2_type_        ).push_back(type2);
            (fillLpt ? nt.lptvtx_e2_idx_           : nt.vtx_e2_idx_         ).push_back(j);
            (fillLpt ? nt.lptvtx_e2_isMatched_     : nt.vtx_e2_isMatched_   ).push_back(false);
            (fillLpt ? nt.lptvtx_e2_matchType_     : nt.vtx_e2_matchType_   ).push_back(0);

            // Calculating distance to jets
            vector<float> dRtoJets; vector<float> dPhitoJets;
            for (int ij = 0; ij < nt.PFNJet_; ij++) {
               dRtoJets.push_back(sqrt(pow(ll.eta() - nt.PFJetEta_[ij],2) + pow(reco::deltaPhi(ll.phi(),nt.PFJetPhi_[ij]),2)));
               dPhitoJets.push_back(reco::deltaPhi(ll.phi(),nt.PFJetPhi_[ij]));
            }
            (fillLpt ? nt.lptvtx_dRtoJets_  : nt.vtx_dRtoJets_ ).push_back(dRtoJets);
            (fillLpt ? nt.lptvtx_dPhiToJets_: nt.vtx_dPhiToJets_).push_back(dPhitoJets);

            // get refitted tracks from KVF
            auto refit_tks = tv.refittedTracks();
            if (refit_tks.size() != 2) {
               cout << "Only has " << refit_tks.size() << " refitted tracks!" << endl;
            }
            GlobalPoint gp_pv(pv.position().x(),pv.position().y(),pv.position().z());
            if (refit_tks.size() == 2) {
               auto tk1 = refit_tks.at(0);
               auto tk2 = refit_tks.at(1);
               auto traj1 = tk1.trajectoryStateClosestToPoint(gp_pv);
               auto traj2 = tk2.trajectoryStateClosestToPoint(gp_pv);

               (fillLpt ? nt.lptvtx_e1_refitDxy_    : nt.vtx_e1_refitDxy_   ).push_back(traj1.perigeeParameters().transverseImpactParameter());
               (fillLpt ? nt.lptvtx_e1_refitDxyErr_ : nt.vtx_e1_refitDxyErr_).push_back(traj1.perigeeError().transverseImpactParameterError());
               (fillLpt ? nt.lptvtx_e1_refitDz_     : nt.vtx_e1_refitDz_    ).push_back(traj1.perigeeParameters().longitudinalImpactParameter());
               (fillLpt ? nt.lptvtx_e1_refitDzErr_  : nt.vtx_e1_refitDzErr_ ).push_back(traj1.perigeeError().longitudinalImpactParameterError());
               (fillLpt ? nt.lptvtx_e1_refitChi2_   : nt.vtx_e1_refitChi2_  ).push_back(tk1.normalizedChi2());

               (fillLpt ? nt.lptvtx_e2_refitDxy_    : nt.vtx_e2_refitDxy_   ).push_back(traj2.perigeeParameters().transverseImpactParameter());
               (fillLpt ? nt.lptvtx_e2_refitDxyErr_ : nt.vtx_e2_refitDxyErr_).push_back(traj2.perigeeError().transverseImpactParameterError());
               (fillLpt ? nt.lptvtx_e2_refitDz_     : nt.vtx_e2_refitDz_    ).push_back(traj2.perigeeParameters().longitudinalImpactParameter());
               (fillLpt ? nt.lptvtx_e2_refitDzErr_  : nt.vtx_e2_refitDzErr_ ).push_back(traj2.perigeeError().longitudinalImpactParameterError());
               (fillLpt ? nt.lptvtx_e2_refitChi2_   : nt.vtx_e2_refitChi2_  ).push_back(tk2.normalizedChi2());

               (fillLpt ? nt.lptvtx_refit_dr_ : nt.vtx_refit_dr_).push_back(reco::deltaR(tk1.track(),tk2.track()));
            }
            else if (refit_tks.size() == 1) {
               auto tk1 = refit_tks.at(0);
               auto traj1 = tk1.trajectoryStateClosestToPoint(gp_pv);

               (fillLpt ? nt.lptvtx_e1_refitDxy_    : nt.vtx_e1_refitDxy_   ).push_back(traj1.perigeeParameters().transverseImpactParameter());
               (fillLpt ? nt.lptvtx_e1_refitDxyErr_ : nt.vtx_e1_refitDxyErr_).push_back(traj1.perigeeError().transverseImpactParameterError());
               (fillLpt ? nt.lptvtx_e1_refitDz_     : nt.vtx_e1_refitDz_    ).push_back(traj1.perigeeParameters().longitudinalImpactParameter());
               (fillLpt ? nt.lptvtx_e1_refitDzErr_  : nt.vtx_e1_refitDzErr_ ).push_back(traj1.perigeeError().longitudinalImpactParameterError());
               (fillLpt ? nt.lptvtx_e1_refitChi2_   : nt.vtx_e1_refitChi2_  ).push_back(tk1.normalizedChi2());

               (fillLpt ? nt.lptvtx_e2_refitDxy_    : nt.vtx_e2_refitDxy_   ).push_back(-999.0);
               (fillLpt ? nt.lptvtx_e2_refitDxyErr_ : nt.vtx_e2_refitDxyErr_).push_back(-999.0);
               (fillLpt ? nt.lptvtx_e2_refitDz_     : nt.vtx_e2_refitDz_    ).push_back(-999.0);
               (fillLpt ? nt.lptvtx_e2_refitDzErr_  : nt.vtx_e2_refitDzErr_ ).push_back(-999.0);
               (fillLpt ? nt.lptvtx_e2_refitChi2_   : nt.vtx_e2_refitChi2_  ).push_back(-999.0);

               (fillLpt ? nt.lptvtx_refit_dr_ : nt.vtx_refit_dr_).push_back(-999.0);
            }
            else {
               (fillLpt ? nt.lptvtx_e1_refitDxy_    : nt.vtx_e1_refitDxy_   ).push_back(-999.0);
               (fillLpt ? nt.lptvtx_e1_refitDxyErr_ : nt.vtx_e1_refitDxyErr_).push_back(-999.0);
               (fillLpt ? nt.lptvtx_e1_refitDz_     : nt.vtx_e1_refitDz_    ).push_back(-999.0);
               (fillLpt ? nt.lptvtx_e1_refitDzErr_  : nt.vtx_e1_refitDzErr_ ).push_back(-999.0);
               (fillLpt ? nt.lptvtx_e1_refitChi2_   : nt.vtx_e1_refitChi2_  ).push_back(-999.0);

               (fillLpt ? nt.lptvtx_e2_refitDxy_    : nt.vtx_e2_refitDxy_   ).push_back(-999.0);
               (fillLpt ? nt.lptvtx_e2_refitDxyErr_ : nt.vtx_e2_refitDxyErr_).push_back(-999.0);
               (fillLpt ? nt.lptvtx_e2_refitDz_     : nt.vtx_e2_refitDz_    ).push_back(-999.0);
               (fillLpt ? nt.lptvtx_e2_refitDzErr_  : nt.vtx_e2_refitDzErr_ ).push_back(-999.0);
               (fillLpt ? nt.lptvtx_e2_refitChi2_   : nt.vtx_e2_refitChi2_  ).push_back(-999.0);

               (fillLpt ? nt.lptvtx_refit_dr_ : nt.vtx_refit_dr_).push_back(-999.0);
            }

            // Perform kinematic fit to re-compute dielectron mass, pT, dR
            KinematicParticleFactoryFromTransientTrack pFactory;
            ParticleMass e_mass = 0.000511;
            float e_sigma = 0.00000001;
            float chi = 0.;
            float ndf = 0.;
            vector<RefCountedKinematicParticle> eleParticles;
            eleParticles.push_back(pFactory.particle(transient_tracks[0],e_mass,chi,ndf,e_sigma));
            eleParticles.push_back(pFactory.particle(transient_tracks[1],e_mass,chi,ndf,e_sigma));
            KinematicParticleVertexFitter fitter;
            try {
               RefCountedKinematicTree vertexFitTree = fitter.fit(eleParticles);
               if (vertexFitTree->isValid()) {
                  vertexFitTree->movePointerToTheTop();
                  auto diele_part = vertexFitTree->currentParticle();
                  auto diele_state = diele_part->currentState();
                  auto daughters = vertexFitTree->daughterParticles();
                  (fillLpt ? nt.lptvtx_refit_m_   : nt.vtx_refit_m_  ).push_back(diele_state.mass());
                  (fillLpt ? nt.lptvtx_refit_pt_  : nt.vtx_refit_pt_ ).push_back(diele_state.globalMomentum().transverse());
                  (fillLpt ? nt.lptvtx_refit_eta_ : nt.vtx_refit_eta_).push_back(diele_state.globalMomentum().eta());
                  (fillLpt ? nt.lptvtx_refit_phi_ : nt.vtx_refit_phi_).push_back(diele_state.globalMomentum().phi());
               }
               else {
                  (fillLpt ? nt.lptvtx_refit_m_   : nt.vtx_refit_m_  ).push_back(-999.0);
                  (fillLpt ? nt.lptvtx_refit_pt_  : nt.vtx_refit_pt_ ).push_back(-999.0);
                  (fillLpt ? nt.lptvtx_refit_eta_ : nt.vtx_refit_eta_).push_back(-999.0);
                  (fillLpt ? nt.lptvtx_refit_phi_ : nt.vtx_refit_phi_).push_back(-999.0);
               }
            }
            catch (std::exception ex) {
               cout << "kinematic vertex fit failed!" << endl;
               (fillLpt ? nt.lptvtx_refit_m_   : nt.vtx_refit_m_  ).push_back(-999.0);
               (fillLpt ? nt.lptvtx_refit_pt_  : nt.vtx_refit_pt_ ).push_back(-999.0);
               (fillLpt ? nt.lptvtx_refit_eta_ : nt.vtx_refit_eta_).push_back(-999.0);
               (fillLpt ? nt.lptvtx_refit_phi_ : nt.vtx_refit_phi_).push_back(-999.0);
            }
         }
      }
   };

   // Reconstructing electron vertices (vtx_* branches)
   // regular-regular
   computeVertices(reg_good_eles, reg_good_eles, "R", "R");
   // lowpT-lowpT
   computeVertices(lowpt_good_eles, lowpt_good_eles, "L", "L");
   // lowpT-regular
   computeVertices(lowpt_good_eles, reg_good_eles, "L", "R");
   // count vertices
   nt.nvtx_ = nt.vtx_recoVtxVxy_.size();

   // LowPt-only vertices using all LowPt electrons (lptvtx_* branches)
   computeVertices(allLowPt_good_eles, allLowPt_good_eles, "A", "A", true);
   nt.nlptvtx_ = nt.lptvtx_recoVtxVxy_.size();

   
   // Computing electron & vertex PF Isolations OBSOLETE
   //IsolationCalculator isoCalc(recoElectronHandle_,lowPtElectronHandle_,packedPFCandHandle_,nt);
   //isoCalc.calcIso();

   // extra info from MC
   // (genwgt_ and gen pileup are filled earlier, unconditionally -- see top of analyze())
   if (!isData) {
      // (Gen MET is filled before the background preselection, see top of analyze())

      // Gen Jets
      nt.nGenJet_ = (int)genJetHandle_->size();
      for (const auto & jet : *genJetHandle_) {
         nt.genJetPt_.push_back(jet.pt());
         nt.genJetEta_.push_back(jet.eta());
         nt.genJetPhi_.push_back(jet.phi());
         nt.genJetMETdPhi_.push_back(reco::deltaPhi(jet.phi(),nt.genLeadMETPhi_));
      }

      // Handling gen particles.
      //
      // GenParticle_* stores the complete prunedGenParticles collection.
      // GenLepton_* stores every electron, neutrino, muon, and tau entry
      // (11 <= abs(PDG ID) <= 16), without status, copy, or acceptance cuts.
      // Charged leptons are propagated once to Station 2; neutrinos remain in
      // the source collection with propagation status 0.
      //
      // GenSigMuon/GenSigAntiMuon remain the backward-compatible scalar signal
      // objects: status-1, last-copy muons whose first non-muon ancestor is chi2.
      math::XYZTLorentzVector gen_sig_muon_p4;
      math::XYZTLorentzVector gen_sig_antimuon_p4;
      PropagatedMuonAtStation gen_sig_muon_prop_st1;
      PropagatedMuonAtStation gen_sig_muon_prop_st2;
      PropagatedMuonAtStation gen_sig_muon_prop_st3;
      PropagatedMuonAtStation gen_sig_muon_prop_st4;
      PropagatedMuonAtStation gen_sig_antimuon_prop_st1;
      PropagatedMuonAtStation gen_sig_antimuon_prop_st2;
      PropagatedMuonAtStation gen_sig_antimuon_prop_st3;
      PropagatedMuonAtStation gen_sig_antimuon_prop_st4;
      bool foundGenSigMuon = false;
      bool foundGenSigAntiMuon = false;
      std::vector<const reco::GenParticle*> sigFinalMuons;
      std::map<const reco::GenParticle*, PropagatedMuonAtStation>
         genLeptonPropSt2ByParticle;

      for (size_t genParticleIdx = 0; genParticleIdx < genParticleHandle_->size(); ++genParticleIdx) {
         const auto& genParticle = genParticleHandle_->at(genParticleIdx);
         const int motherID = immediateMotherID(genParticle);
         const int firstDiffMotherID = firstDifferentMotherID(genParticle);

         // Complete gen-particle truth record.
         nt.nGen_++;
         nt.genID_.push_back(genParticle.pdgId());
         nt.genMotherID_.push_back(motherID);
         nt.genPartFirstDifferentMotherID_.push_back(firstDiffMotherID);
         nt.genPartStatus_.push_back(genParticle.status());
         nt.genCharge_.push_back(genParticle.charge());
         nt.genPt_.push_back(genParticle.pt());
         nt.genEta_.push_back(genParticle.eta());
         nt.genPhi_.push_back(genParticle.phi());
         nt.genEn_.push_back(genParticle.energy());
         nt.genPx_.push_back(genParticle.px());
         nt.genPy_.push_back(genParticle.py());
         nt.genPz_.push_back(genParticle.pz());
         nt.genVxy_.push_back(std::sqrt(genParticle.vx()*genParticle.vx() + genParticle.vy()*genParticle.vy()));
         nt.genVx_.push_back(genParticle.vx());
         nt.genVy_.push_back(genParticle.vy());
         nt.genVz_.push_back(genParticle.vz());
         nt.genMass_.push_back(genParticle.mass());
         nt.genPartIsFirstCopy_.push_back(genParticle.statusFlags().isFirstCopy());
         nt.genPartIsLastCopy_.push_back(genParticle.isLastCopy());
         nt.genPartIsLastCopyBeforeFSR_.push_back(genParticle.isLastCopyBeforeFSR());
         nt.genPartIsHardProcess_.push_back(genParticle.isHardProcess());
         nt.genPartFromHardProcessFinalState_.push_back(genParticle.fromHardProcessFinalState());
         nt.genPartFromHardProcessBeforeFSR_.push_back(genParticle.fromHardProcessBeforeFSR());
         nt.genPartIsPromptFinalState_.push_back(genParticle.isPromptFinalState());

         if (isGenLepton(genParticle)) {
            const int genLeptonIdx = nt.nGenLepton_;
            nt.nGenLepton_++;
            const bool isSignalLepton =
               genParticle.isLastCopy() &&
               std::abs(firstDiffMotherID) == 1000023;

            nt.genLeptonGenParticleIdx_.push_back(
               static_cast<int>(genParticleIdx)
            );
            nt.genLeptonID_.push_back(genParticle.pdgId());
            nt.genLeptonMotherID_.push_back(motherID);
            nt.genLeptonFirstDifferentMotherID_.push_back(firstDiffMotherID);
            nt.genLeptonStatus_.push_back(genParticle.status());
            nt.genLeptonCharge_.push_back(genParticle.charge());
            nt.genLeptonP4_.push_back(genParticle.p4());
            nt.genLeptonVxy_.push_back(genParticle.vertex().rho());
            nt.genLeptonVx_.push_back(genParticle.vx());
            nt.genLeptonVy_.push_back(genParticle.vy());
            nt.genLeptonVz_.push_back(genParticle.vz());
            nt.genLeptonIsFirstCopy_.push_back(
               genParticle.statusFlags().isFirstCopy()
            );
            nt.genLeptonIsLastCopy_.push_back(genParticle.isLastCopy());
            nt.genLeptonIsLastCopyBeforeFSR_.push_back(
               genParticle.isLastCopyBeforeFSR()
            );
            nt.genLeptonIsHardProcess_.push_back(
               genParticle.isHardProcess()
            );
            nt.genLeptonFromHardProcessFinalState_.push_back(
               genParticle.fromHardProcessFinalState()
            );
            nt.genLeptonFromHardProcessBeforeFSR_.push_back(
               genParticle.fromHardProcessBeforeFSR()
            );
            nt.genLeptonIsPromptFinalState_.push_back(
               genParticle.isPromptFinalState()
            );
            nt.genLeptonIsSignal_.push_back(isSignalLepton);

            PropagatedMuonAtStation propSt2;
            int propagationStatus = kPropagationNotAttempted;
            int propGenLeptonIdx = -1;

            if (genParticle.charge() != 0) {
               propSt2 = propagateGenChargedParticleToStation(
                  genParticle,
                  magneticField,
                  genMuonPropagatorSt2_
               );
               genLeptonPropSt2ByParticle.emplace(&genParticle, propSt2);

               if (propSt2.valid) {
                  propagationStatus = kPropagationSucceeded;
                  propGenLeptonIdx = nt.nPropGenLeptonSt2_;
                  nt.nPropGenLeptonSt2_++;

                  nt.propGenLeptonSt2GenLeptonIdx_.push_back(genLeptonIdx);
                  nt.propGenLeptonSt2P4_.push_back(
                     propagatedMomentumP4(propSt2, genParticle.mass())
                  );
                  nt.propGenLeptonSt2PositionEta_.push_back(propSt2.eta);
                  nt.propGenLeptonSt2PositionPhi_.push_back(propSt2.phi);
               }
               else {
                  propagationStatus = kPropagationFailed;
               }
            }

            nt.genLeptonPropSt2Status_.push_back(propagationStatus);
            nt.genLeptonPropSt2Idx_.push_back(propGenLeptonIdx);

            if (isSignal && isSignalLepton) {
               const int genSigLeptonIdx = nt.nGenSigLepton_;
               nt.nGenSigLepton_++;
               nt.genSigLeptonGenLeptonIdx_.push_back(genLeptonIdx);

               if (propSt2.valid) {
                  const int propGenSigLeptonIdx =
                     nt.nPropGenSigLeptonSt2_;
                  nt.nPropGenSigLeptonSt2_++;

                  nt.genSigLeptonPropSt2Idx_.push_back(
                     propGenSigLeptonIdx
                  );
                  nt.propGenSigLeptonSt2GenSigLeptonIdx_.push_back(
                     genSigLeptonIdx
                  );
                  nt.propGenSigLeptonSt2GenLeptonIdx_.push_back(
                     genLeptonIdx
                  );
                  nt.propGenSigLeptonSt2P4_.push_back(
                     propagatedMomentumP4(propSt2, genParticle.mass())
                  );
                  nt.propGenSigLeptonSt2PositionEta_.push_back(propSt2.eta);
                  nt.propGenSigLeptonSt2PositionPhi_.push_back(propSt2.phi);
               }
               else {
                  nt.genSigLeptonPropSt2Idx_.push_back(-1);
               }
            }
         }

         if (isSignal && isFinalSignalMuonFromChi2(genParticle, 1000023)) {
            sigFinalMuons.push_back(&genParticle);
         }
      }

      nt.nGenSigMuonFinal_ = static_cast<int>(sigFinalMuons.size());

      if (sigFinalMuons.size() == 2) {
         for (const auto* p : sigFinalMuons) {
            const int immMotherID = immediateMotherID(*p);
            const int firstDiffMotherID = firstDifferentMotherID(*p);

            if (p->pdgId() == 13) {
               foundGenSigMuon = true;
               nt.genSigMuonIsValid_ = true;
               gen_sig_muon_p4 = p->p4();

               nt.genSigMuonCharge_ = p->charge();
               nt.genSigMuonMotherID_ = firstDiffMotherID;
               nt.genSigMuonImmediateMotherID_ = immMotherID;
               nt.genSigMuonFirstDifferentMotherID_ = firstDiffMotherID;
               nt.genSigMuonStatus_ = p->status();
               nt.genSigMuonPt_ = p->pt();
               nt.genSigMuonEta_ = p->eta();
               nt.genSigMuonPhi_ = p->phi();
               nt.genSigMuonEn_ = p->energy();
               nt.genSigMuonMass_ = p->mass();
               nt.genSigMuonPx_ = p->px();
               nt.genSigMuonPy_ = p->py();
               nt.genSigMuonPz_ = p->pz();
               nt.genSigMuonVxy_ = p->vertex().rho();
               nt.genSigMuonVz_ = p->vertex().z();
               nt.genSigMuonVx_ = p->vertex().x();
               nt.genSigMuonVy_ = p->vertex().y();
               nt.genSigMuonIsFirstCopy_ = p->statusFlags().isFirstCopy();
               nt.genSigMuonIsLastCopy_ = p->isLastCopy();
               nt.genSigMuonIsLastCopyBeforeFSR_ = p->isLastCopyBeforeFSR();
               nt.genSigMuonIsHardProcess_ = p->isHardProcess();
               nt.genSigMuonFromHardProcessFinalState_ = p->fromHardProcessFinalState();
               nt.genSigMuonFromHardProcessBeforeFSR_ = p->fromHardProcessBeforeFSR();
               nt.genSigMuonIsPromptFinalState_ = p->isPromptFinalState();

               gen_sig_muon_prop_st1 = propagateGenChargedParticleToStation(
                  *p,
                  magneticField,
                  genMuonPropagatorSt1_
               );
               const auto propSt2It = genLeptonPropSt2ByParticle.find(p);
               gen_sig_muon_prop_st2 =
                  propSt2It != genLeptonPropSt2ByParticle.end()
                     ? propSt2It->second
                     : invalidPropagatedMuonAtStation();
               gen_sig_muon_prop_st3 = propagateGenMuonToOuterStation(
                  *p, magneticField, 3, muonGeometry, stationPropagatorAlong
               );
               gen_sig_muon_prop_st4 = propagateGenMuonToOuterStation(
                  *p, magneticField, 4, muonGeometry, stationPropagatorAlong
               );

               // These output branches need to be added to NtupleContainerV2.
               nt.genSigMuonPropSt1P4_ = propagatedMomentumP4(gen_sig_muon_prop_st1, p->mass());
               nt.genSigMuonPropSt1Valid_ = gen_sig_muon_prop_st1.valid;
               nt.genSigMuonPropSt1Eta_ = gen_sig_muon_prop_st1.eta;
               nt.genSigMuonPropSt1Phi_ = gen_sig_muon_prop_st1.phi;
               nt.genSigMuonPropSt1MomEta_ = gen_sig_muon_prop_st1.momEta;
               nt.genSigMuonPropSt1MomPhi_ = gen_sig_muon_prop_st1.momPhi;

               nt.genSigMuonPropSt2P4_ = propagatedMomentumP4(gen_sig_muon_prop_st2, p->mass());
               nt.genSigMuonPropSt2Valid_ = gen_sig_muon_prop_st2.valid;
               nt.genSigMuonPropSt2Eta_ = gen_sig_muon_prop_st2.eta;
               nt.genSigMuonPropSt2Phi_ = gen_sig_muon_prop_st2.phi;
               nt.genSigMuonPropSt2MomEta_ = gen_sig_muon_prop_st2.momEta;
               nt.genSigMuonPropSt2MomPhi_ = gen_sig_muon_prop_st2.momPhi;

               nt.genSigMuonPropSt3P4_ = propagatedMomentumP4(gen_sig_muon_prop_st3, p->mass());
               nt.genSigMuonPropSt3Valid_ = gen_sig_muon_prop_st3.valid;
               nt.genSigMuonPropSt3Eta_ = gen_sig_muon_prop_st3.eta;
               nt.genSigMuonPropSt3Phi_ = gen_sig_muon_prop_st3.phi;
               nt.genSigMuonPropSt3MomEta_ = gen_sig_muon_prop_st3.momEta;
               nt.genSigMuonPropSt3MomPhi_ = gen_sig_muon_prop_st3.momPhi;

               nt.genSigMuonPropSt4P4_ = propagatedMomentumP4(gen_sig_muon_prop_st4, p->mass());
               nt.genSigMuonPropSt4Valid_ = gen_sig_muon_prop_st4.valid;
               nt.genSigMuonPropSt4Eta_ = gen_sig_muon_prop_st4.eta;
               nt.genSigMuonPropSt4Phi_ = gen_sig_muon_prop_st4.phi;
               nt.genSigMuonPropSt4MomEta_ = gen_sig_muon_prop_st4.momEta;
               nt.genSigMuonPropSt4MomPhi_ = gen_sig_muon_prop_st4.momPhi;
            }
            else if (p->pdgId() == -13) {
               foundGenSigAntiMuon = true;
               nt.genSigAntiMuonIsValid_ = true;
               gen_sig_antimuon_p4 = p->p4();

               nt.genSigAntiMuonCharge_ = p->charge();
               nt.genSigAntiMuonMotherID_ = firstDiffMotherID;
               nt.genSigAntiMuonImmediateMotherID_ = immMotherID;
               nt.genSigAntiMuonFirstDifferentMotherID_ = firstDiffMotherID;
               nt.genSigAntiMuonStatus_ = p->status();
               nt.genSigAntiMuonPt_ = p->pt();
               nt.genSigAntiMuonEta_ = p->eta();
               nt.genSigAntiMuonPhi_ = p->phi();
               nt.genSigAntiMuonEn_ = p->energy();
               nt.genSigAntiMuonMass_ = p->mass();
               nt.genSigAntiMuonPx_ = p->px();
               nt.genSigAntiMuonPy_ = p->py();
               nt.genSigAntiMuonPz_ = p->pz();
               nt.genSigAntiMuonVxy_ = p->vertex().rho();
               nt.genSigAntiMuonVz_ = p->vertex().z();
               nt.genSigAntiMuonVx_ = p->vertex().x();
               nt.genSigAntiMuonVy_ = p->vertex().y();
               nt.genSigAntiMuonIsFirstCopy_ = p->statusFlags().isFirstCopy();
               nt.genSigAntiMuonIsLastCopy_ = p->isLastCopy();
               nt.genSigAntiMuonIsLastCopyBeforeFSR_ = p->isLastCopyBeforeFSR();
               nt.genSigAntiMuonIsHardProcess_ = p->isHardProcess();
               nt.genSigAntiMuonFromHardProcessFinalState_ = p->fromHardProcessFinalState();
               nt.genSigAntiMuonFromHardProcessBeforeFSR_ = p->fromHardProcessBeforeFSR();
               nt.genSigAntiMuonIsPromptFinalState_ = p->isPromptFinalState();

               gen_sig_antimuon_prop_st1 =
                  propagateGenChargedParticleToStation(
                     *p,
                     magneticField,
                     genMuonPropagatorSt1_
                  );
               const auto propSt2It = genLeptonPropSt2ByParticle.find(p);
               gen_sig_antimuon_prop_st2 =
                  propSt2It != genLeptonPropSt2ByParticle.end()
                     ? propSt2It->second
                     : invalidPropagatedMuonAtStation();
               gen_sig_antimuon_prop_st3 = propagateGenMuonToOuterStation(
                  *p, magneticField, 3, muonGeometry, stationPropagatorAlong
               );
               gen_sig_antimuon_prop_st4 = propagateGenMuonToOuterStation(
                  *p, magneticField, 4, muonGeometry, stationPropagatorAlong
               );

               // These output branches need to be added to NtupleContainerV2.
               nt.genSigAntiMuonPropSt1P4_ = propagatedMomentumP4(gen_sig_antimuon_prop_st1, p->mass());
               nt.genSigAntiMuonPropSt1Valid_ = gen_sig_antimuon_prop_st1.valid;
               nt.genSigAntiMuonPropSt1Eta_ = gen_sig_antimuon_prop_st1.eta;
               nt.genSigAntiMuonPropSt1Phi_ = gen_sig_antimuon_prop_st1.phi;
               nt.genSigAntiMuonPropSt1MomEta_ = gen_sig_antimuon_prop_st1.momEta;
               nt.genSigAntiMuonPropSt1MomPhi_ = gen_sig_antimuon_prop_st1.momPhi;

               nt.genSigAntiMuonPropSt2P4_ = propagatedMomentumP4(gen_sig_antimuon_prop_st2, p->mass());
               nt.genSigAntiMuonPropSt2Valid_ = gen_sig_antimuon_prop_st2.valid;
               nt.genSigAntiMuonPropSt2Eta_ = gen_sig_antimuon_prop_st2.eta;
               nt.genSigAntiMuonPropSt2Phi_ = gen_sig_antimuon_prop_st2.phi;
               nt.genSigAntiMuonPropSt2MomEta_ = gen_sig_antimuon_prop_st2.momEta;
               nt.genSigAntiMuonPropSt2MomPhi_ = gen_sig_antimuon_prop_st2.momPhi;

               nt.genSigAntiMuonPropSt3P4_ = propagatedMomentumP4(gen_sig_antimuon_prop_st3, p->mass());
               nt.genSigAntiMuonPropSt3Valid_ = gen_sig_antimuon_prop_st3.valid;
               nt.genSigAntiMuonPropSt3Eta_ = gen_sig_antimuon_prop_st3.eta;
               nt.genSigAntiMuonPropSt3Phi_ = gen_sig_antimuon_prop_st3.phi;
               nt.genSigAntiMuonPropSt3MomEta_ = gen_sig_antimuon_prop_st3.momEta;
               nt.genSigAntiMuonPropSt3MomPhi_ = gen_sig_antimuon_prop_st3.momPhi;

               nt.genSigAntiMuonPropSt4P4_ = propagatedMomentumP4(gen_sig_antimuon_prop_st4, p->mass());
               nt.genSigAntiMuonPropSt4Valid_ = gen_sig_antimuon_prop_st4.valid;
               nt.genSigAntiMuonPropSt4Eta_ = gen_sig_antimuon_prop_st4.eta;
               nt.genSigAntiMuonPropSt4Phi_ = gen_sig_antimuon_prop_st4.phi;
               nt.genSigAntiMuonPropSt4MomEta_ = gen_sig_antimuon_prop_st4.momEta;
               nt.genSigAntiMuonPropSt4MomPhi_ = gen_sig_antimuon_prop_st4.momPhi;
            }
         }
      }

      // Second pass: electron-analysis truth calculations.
      // This keeps the original hard-process/status-1-lepton logic intact.
      math::XYZTLorentzVector gen_ele_p4, gen_pos_p4;
      for (const auto & genParticle : *genParticleHandle_) {
         int absID = std::abs(genParticle.pdgId());
         // veto anything that isn't a lepton or a hard process particle
         if ((!genParticle.isHardProcess()) && (genParticle.status() != 1 || (absID < 11) || (absID > 16))) {
            continue;
         }
         int motherID = -999;
         if (genParticle.numberOfMothers() > 0 && genParticle.mother(0) != nullptr) {
            motherID = genParticle.mother(0)->pdgId();
         }

         if (isSignal) {
	   if ((std::abs(genParticle.pdgId()) == 11) && (motherID == 1000023)) {

               // Recording basic info
               if (genParticle.pdgId() == 11) 
               {
                  gen_ele_p4 = genParticle.p4();
                  nt.genEleCharge_ = genParticle.charge();
                  nt.genEleMotherID_ = motherID;
                  nt.genElePt_ = genParticle.pt();
                  nt.genEleEta_ = genParticle.eta();
                  nt.genElePhi_ = genParticle.phi();
                  nt.genEleEn_ = genParticle.energy();
                  nt.genElePx_ = genParticle.px();
                  nt.genElePy_ = genParticle.py();
                  nt.genElePz_ = genParticle.pz();
                  nt.genEleVxy_ = genParticle.vertex().rho();
                  nt.genEleVz_ = genParticle.vertex().z();
                  nt.genEleVx_ = genParticle.vertex().x();
                  nt.genEleVy_ = genParticle.vertex().y();
               }
               else {
                  gen_pos_p4 = genParticle.p4();
                  nt.genPosCharge_ = genParticle.charge();
                  nt.genPosMotherID_ = motherID;
                  nt.genPosPt_ = genParticle.pt();
                  nt.genPosEta_ = genParticle.eta();
                  nt.genPosPhi_ = genParticle.phi();
                  nt.genPosEn_ = genParticle.energy();
                  nt.genPosPx_ = genParticle.px();
                  nt.genPosPy_ = genParticle.py();
                  nt.genPosPz_ = genParticle.pz();
                  nt.genPosVxy_ = genParticle.vertex().rho();
                  nt.genPosVz_ = genParticle.vertex().z();
                  nt.genPosVx_ = genParticle.vertex().x();
                  nt.genPosVy_ = genParticle.vertex().y();
               }
            }
         }
      }

      if (isSignal && foundGenSigMuon && foundGenSigAntiMuon) {
         nt.genSigDimuonIsValid_ = true;
         auto gen_mumu = gen_sig_muon_p4 + gen_sig_antimuon_p4;
         nt.genSigDimuonPt_ = gen_mumu.pt();
         nt.genSigDimuonEta_ = gen_mumu.eta();
         nt.genSigDimuonPhi_ = gen_mumu.phi();
         nt.genSigDimuonEn_ = gen_mumu.energy();
         nt.genSigDimuonMass_ = gen_mumu.mass();
         nt.genSigDimuonDr_ = reco::deltaR(gen_sig_muon_p4, gen_sig_antimuon_p4);
         nt.genSigDimuonMETdPhi_ = reco::deltaPhi(gen_mumu.phi(), nt.genLeadMETPhi_);
         nt.genSigDimuonVxy_ = nt.genSigMuonVxy_;
         nt.genSigDimuonVz_ = nt.genSigMuonVz_;
         nt.genSigDimuonVx_ = nt.genSigMuonVx_;
         nt.genSigDimuonVy_ = nt.genSigMuonVy_;
      }

      // Nearest same-sign reco-object matching diagnostics for signal gen muons.
      // The minDr branches below are charge-aware:
      //   GenSigMuon_minDrToRecoMuon        = closest PF/reco muon with same charge
      //   GenSigMuon_minDrToSTAMuon         = closest STA muon with same charge
      //   GenSigMuon_minDrToDSAMuon         = closest DSA muon with same charge
      //   GenSigAntiMuon_minDrToRecoMuon    = closest PF/reco muon with same charge
      //   GenSigAntiMuon_minDrToSTAMuon     = closest STA muon with same charge
      //   GenSigAntiMuon_minDrToDSAMuon     = closest DSA muon with same charge
      // If no same-sign reco object exists, bestIdx remains -1 and minDr remains 999.
      auto nearestMatchSameSign = [](
         const math::XYZTLorentzVector& gen,
         int genCharge,
         const std::vector<math::XYZTLorentzVector>& recos,
         const std::vector<int>& recoCharges,
         int& bestIdx
      ) {
         float bestDR = 999.0;
         bestIdx = -1;

         if (recos.size() != recoCharges.size()) {
            return bestDR;
         }

         for (size_t i = 0; i < recos.size(); i++) {
            if (recoCharges[i] != genCharge) continue;

            float dR = reco::deltaR(gen, recos[i]);
            if (dR < bestDR) {
               bestDR = dR;
               bestIdx = static_cast<int>(i);
            }
         }

         return bestDR;
      };

      if (foundGenSigMuon) {
         int idxPF = -1;
         int idxSTA = -1;
         int idxDSA = -1;

         nt.genSigMuonMinDrToRecoMuon_ = nearestMatchSameSign(
            gen_sig_muon_p4,
            nt.genSigMuonCharge_,
            pf_muon_p4s,
            pf_muon_charges,
            idxPF
         );
         nt.genSigMuonMatchRecoMuonIdx_ = idxPF;

         nt.genSigMuonMinDrToSTAMuon_ = nearestMatchSameSign(
            gen_sig_muon_p4,
            nt.genSigMuonCharge_,
            sta_muon_p4s,
            sta_muon_charges,
            idxSTA
         );
         nt.genSigMuonMatchSTAMuonIdx_ = idxSTA;

         nt.genSigMuonMinDrToDSAMuon_ = nearestMatchSameSign(
            gen_sig_muon_p4,
            nt.genSigMuonCharge_,
            dsa_muon_p4s,
            dsa_muon_charges,
            idxDSA
         );
         nt.genSigMuonMatchDSAMuonIdx_ = idxDSA;

         int idxSTAPropSt1 = -1;
         int idxSTAPropSt2 = -1;
         nt.genSigMuonMinDrToSTAMuonPropSt1_ = nearestPropagatedMatchSameSign(
            gen_sig_muon_prop_st1,
            nt.genSigMuonCharge_,
            sta_muon_prop_st1,
            sta_muon_charges,
            idxSTAPropSt1,
            false
         );
         nt.genSigMuonMatchSTAMuonPropSt1Idx_ = idxSTAPropSt1;

         nt.genSigMuonMinDrToSTAMuonPropSt2_ = nearestPropagatedMatchSameSign(
            gen_sig_muon_prop_st2,
            nt.genSigMuonCharge_,
            sta_muon_prop_st2,
            sta_muon_charges,
            idxSTAPropSt2,
            false
         );
         nt.genSigMuonMatchSTAMuonPropSt2Idx_ = idxSTAPropSt2;

         int idxDSAPropSt1 = -1;
         int idxDSAPropSt2 = -1;
         int idxDSAPropSt3 = -1;
         int idxDSAPropSt4 = -1;
         nt.genSigMuonMinDrToDSAMuonPropSt1_ = nearestPropagatedMatchSameSign(
            gen_sig_muon_prop_st1,
            nt.genSigMuonCharge_,
            dsa_muon_prop_st1,
            dsa_muon_charges,
            idxDSAPropSt1,
            false
         );
         nt.genSigMuonMatchDSAMuonPropSt1Idx_ = idxDSAPropSt1;

         nt.genSigMuonMinDrToDSAMuonPropSt2_ = nearestPropagatedMatchSameSign(
            gen_sig_muon_prop_st2,
            nt.genSigMuonCharge_,
            dsa_muon_prop_st2,
            dsa_muon_charges,
            idxDSAPropSt2,
            false
         );
         nt.genSigMuonMatchDSAMuonPropSt2Idx_ = idxDSAPropSt2;

         nt.genSigMuonMinDrToDSAMuonPropSt3_ = nearestPropagatedMatchSameSign(
            gen_sig_muon_prop_st3,
            nt.genSigMuonCharge_,
            dsa_muon_prop_st3,
            dsa_muon_charges,
            idxDSAPropSt3,
            false
         );
         nt.genSigMuonMatchDSAMuonPropSt3Idx_ = idxDSAPropSt3;

         nt.genSigMuonMinDrToDSAMuonPropSt4_ = nearestPropagatedMatchSameSign(
            gen_sig_muon_prop_st4,
            nt.genSigMuonCharge_,
            dsa_muon_prop_st4,
            dsa_muon_charges,
            idxDSAPropSt4,
            false
         );
         nt.genSigMuonMatchDSAMuonPropSt4Idx_ = idxDSAPropSt4;
      }

      if (foundGenSigAntiMuon) {
         int idxPF = -1;
         int idxSTA = -1;
         int idxDSA = -1;

         nt.genSigAntiMuonMinDrToRecoMuon_ = nearestMatchSameSign(
            gen_sig_antimuon_p4,
            nt.genSigAntiMuonCharge_,
            pf_muon_p4s,
            pf_muon_charges,
            idxPF
         );
         nt.genSigAntiMuonMatchRecoMuonIdx_ = idxPF;

         nt.genSigAntiMuonMinDrToSTAMuon_ = nearestMatchSameSign(
            gen_sig_antimuon_p4,
            nt.genSigAntiMuonCharge_,
            sta_muon_p4s,
            sta_muon_charges,
            idxSTA
         );
         nt.genSigAntiMuonMatchSTAMuonIdx_ = idxSTA;

         nt.genSigAntiMuonMinDrToDSAMuon_ = nearestMatchSameSign(
            gen_sig_antimuon_p4,
            nt.genSigAntiMuonCharge_,
            dsa_muon_p4s,
            dsa_muon_charges,
            idxDSA
         );
         nt.genSigAntiMuonMatchDSAMuonIdx_ = idxDSA;

         int idxSTAPropSt1 = -1;
         int idxSTAPropSt2 = -1;
         nt.genSigAntiMuonMinDrToSTAMuonPropSt1_ = nearestPropagatedMatchSameSign(
            gen_sig_antimuon_prop_st1,
            nt.genSigAntiMuonCharge_,
            sta_muon_prop_st1,
            sta_muon_charges,
            idxSTAPropSt1,
            false
         );
         nt.genSigAntiMuonMatchSTAMuonPropSt1Idx_ = idxSTAPropSt1;

         nt.genSigAntiMuonMinDrToSTAMuonPropSt2_ = nearestPropagatedMatchSameSign(
            gen_sig_antimuon_prop_st2,
            nt.genSigAntiMuonCharge_,
            sta_muon_prop_st2,
            sta_muon_charges,
            idxSTAPropSt2,
            false
         );
         nt.genSigAntiMuonMatchSTAMuonPropSt2Idx_ = idxSTAPropSt2;

         int idxDSAPropSt1 = -1;
         int idxDSAPropSt2 = -1;
         int idxDSAPropSt3 = -1;
         int idxDSAPropSt4 = -1;
         nt.genSigAntiMuonMinDrToDSAMuonPropSt1_ = nearestPropagatedMatchSameSign(
            gen_sig_antimuon_prop_st1,
            nt.genSigAntiMuonCharge_,
            dsa_muon_prop_st1,
            dsa_muon_charges,
            idxDSAPropSt1,
            false
         );
         nt.genSigAntiMuonMatchDSAMuonPropSt1Idx_ = idxDSAPropSt1;

         nt.genSigAntiMuonMinDrToDSAMuonPropSt2_ = nearestPropagatedMatchSameSign(
            gen_sig_antimuon_prop_st2,
            nt.genSigAntiMuonCharge_,
            dsa_muon_prop_st2,
            dsa_muon_charges,
            idxDSAPropSt2,
            false
         );
         nt.genSigAntiMuonMatchDSAMuonPropSt2Idx_ = idxDSAPropSt2;

         nt.genSigAntiMuonMinDrToDSAMuonPropSt3_ = nearestPropagatedMatchSameSign(
            gen_sig_antimuon_prop_st3,
            nt.genSigAntiMuonCharge_,
            dsa_muon_prop_st3,
            dsa_muon_charges,
            idxDSAPropSt3,
            false
         );
         nt.genSigAntiMuonMatchDSAMuonPropSt3Idx_ = idxDSAPropSt3;

         nt.genSigAntiMuonMinDrToDSAMuonPropSt4_ = nearestPropagatedMatchSameSign(
            gen_sig_antimuon_prop_st4,
            nt.genSigAntiMuonCharge_,
            dsa_muon_prop_st4,
            dsa_muon_charges,
            idxDSAPropSt4,
            false
         );
         nt.genSigAntiMuonMatchDSAMuonPropSt4Idx_ = idxDSAPropSt4;
      }

      if (isSignal) {

         // Gen-matching electrons to reco objects for iDM signal
         // Strategy: merge "good" electrons + low-pT electrons (i.e. the ones saved to ntuples & used in vertexing)
         vector<math::XYZTLorentzVector> all_eles(reg_ele_p4s);
         all_eles.insert(all_eles.end(),lowpt_ele_p4s.begin(),lowpt_ele_p4s.end());
         int n_reg_eles = reg_ele_p4s.size();
         
	 float min_dRe = 999.;
         float min_dRp = 999.;
         int iMatch_e = -1;
         int iMatch_p = -1;
         for (size_t icount = 0; icount < all_eles.size(); icount++) {
	    // don't try gen-matching x-cleaned low-pt electrons
            if (icount >= (size_t)n_reg_eles) {
	       // comment this out for removing cross-cleaning and doing efficiency studies (gen-matching needed)
               if (nt.recoLowPtElectronIsXCleaned_[icount - n_reg_eles]) continue;
            }
            auto ele = all_eles[icount];
            float dRe = reco::deltaR(ele,gen_ele_p4);
            float dRp = reco::deltaR(ele,gen_pos_p4);
            if (dRe > 0.1 && dRp > 0.1) continue;
            
            if (dRe < 0.1 && dRp > 0.1 && dRe < min_dRe) {
               min_dRe = dRe;
               iMatch_e = icount;
            }
            else if (dRe > 0.1 && dRp < 0.1 && dRp < min_dRp) {
               min_dRp = dRp;
               iMatch_p = icount;
            }
            else if (dRe < 0.1 && dRp < 0.1 && (dRe < min_dRe || dRp < min_dRp)) {
               if (dRe < min_dRe && dRp > min_dRp) {
                  min_dRe = dRe;
                  iMatch_e = icount;
               }
               else if (dRe > min_dRe && dRp < min_dRp) {
                  min_dRp = dRp;
                  iMatch_p = icount;
               }
	       else {
                  if (dRe < dRp) {
                     min_dRe = dRe;
                     iMatch_e = icount;
                  }
                  else {
                     min_dRp = dRp;
                     iMatch_p = icount;
                  }
               }
            }
         }
         // check if full signal reconstructed
         if (iMatch_e != -1 && iMatch_p != -1) 
         {
            nt.signalReconstructed_ = true;
         }

         // assign match flags to electrons & vertices
         int iTarg_e = -1; int iTarg_p = -1;
         std::string mType_e = "None"; std::string mType_p = "None";
         if (iMatch_e != -1) 
         {
            nt.genEleMatched_ = true;
            if (iMatch_e < n_reg_eles) 
            {
               nt.recoElectronGenMatched_[iMatch_e] = true;
               nt.recoElectronMatchType_[iMatch_e] = -1;
    	       iTarg_e = iMatch_e;
               mType_e = "R";
    	    if (nt.recoElectronHasLptMatch_[iMatch_e]) 
            {
                  nt.recoLowPtElectronGEDisMatched_[nt.recoElectronLptMatchIdx_[iMatch_e]] = true;
            }
               for (size_t k = 0; k < nt.recoAllLowPtElectronGEDidx_.size(); k++) 
               {
                  if (nt.recoAllLowPtElectronGEDidx_[k] == iMatch_e) 
                  {
                     nt.recoAllLowPtElectronGEDisMatched_[k] = true;
                  }
               }
            }
            else {
               nt.recoLowPtElectronGenMatched_[iMatch_e - n_reg_eles] = true;
               nt.recoLowPtElectronMatchType_[iMatch_e - n_reg_eles] = -1;
               iTarg_e = iMatch_e - n_reg_eles;
               mType_e = "L";
            }
            nt.genEleMatchType_ = mType_e;
            nt.genEleMatchIdxGlobal_ = iMatch_e;
            nt.genEleMatchIdxLocal_ = iTarg_e;
         }
         if (iMatch_p != -1) {
            nt.genPosMatched_ = true;
            if (iMatch_p < n_reg_eles) {
               nt.recoElectronGenMatched_[iMatch_p] = true;
               nt.recoElectronMatchType_[iMatch_p] = 1;
               iTarg_p = iMatch_p;
               mType_p = "R";
               if (nt.recoElectronHasLptMatch_[iMatch_p]) {
		  nt.recoLowPtElectronGEDisMatched_[nt.recoElectronLptMatchIdx_[iMatch_p]] = true;
               }
               for (size_t k = 0; k < nt.recoAllLowPtElectronGEDidx_.size(); k++) {
                  if (nt.recoAllLowPtElectronGEDidx_[k] == iMatch_p) {
                     nt.recoAllLowPtElectronGEDisMatched_[k] = true;
                  }
               }
            }
            else {
               nt.recoLowPtElectronGenMatched_[iMatch_p - n_reg_eles] = true;
               nt.recoLowPtElectronMatchType_[iMatch_p - n_reg_eles] = 1;
               iTarg_p = iMatch_p - n_reg_eles;
               mType_p = "L";
            }
            nt.genPosMatchType_ = mType_p;
            nt.genPosMatchIdxGlobal_ = iMatch_p;
            nt.genPosMatchIdxLocal_ = iTarg_p;
         }

         for (int iv = 0; iv < nt.nvtx_; iv++) 
         {
            if (nt.vtx_e1_type_[iv] == mType_e && nt.vtx_e1_idx_[iv] == iTarg_e) {
               nt.vtx_e1_isMatched_[iv] = true;
               nt.vtx_e1_matchType_[iv] = -1;
            }
            if (nt.vtx_e1_type_[iv] == mType_p && nt.vtx_e1_idx_[iv] == iTarg_p) {
               nt.vtx_e1_isMatched_[iv] = true;
               nt.vtx_e1_matchType_[iv] = 1;
            }

            if (nt.vtx_e2_type_[iv] == mType_e && nt.vtx_e2_idx_[iv] == iTarg_e) {
               nt.vtx_e2_isMatched_[iv] = true;
               nt.vtx_e2_matchType_[iv] = -1;
            }
            if (nt.vtx_e2_type_[iv] == mType_p && nt.vtx_e2_idx_[iv] == iTarg_p) {
               nt.vtx_e2_isMatched_[iv] = true;
               nt.vtx_e2_matchType_[iv] = 1;
            }

            if (nt.vtx_e1_isMatched_[iv] && nt.vtx_e2_isMatched_[iv]) {
               nt.vtx_isMatched_[iv] = true;
               nt.vtx_matchSign_[iv] = nt.vtx_e1_matchType_[iv]*nt.vtx_e2_matchType_[iv];
            }
         }

         // AllLowPt gen-matching (AllLowPt electrons only, no regular electrons in pool)
         float min_dRe_all = 999.;
         float min_dRp_all = 999.;
         int iMatch_e_all = -1;
         int iMatch_p_all = -1;
         for (size_t i = 0; i < allLowPt_ele_p4s.size(); i++) {
            auto alp = allLowPt_ele_p4s[i];
            float dRe = reco::deltaR(alp, gen_ele_p4);
            float dRp = reco::deltaR(alp, gen_pos_p4);
            if (dRe > 0.1 && dRp > 0.1) continue;
            if (dRe < 0.1 && dRp > 0.1 && dRe < min_dRe_all) {
               min_dRe_all = dRe; iMatch_e_all = i;
            }
            else if (dRe > 0.1 && dRp < 0.1 && dRp < min_dRp_all) {
               min_dRp_all = dRp; iMatch_p_all = i;
            }
            else if (dRe < 0.1 && dRp < 0.1 && (dRe < min_dRe_all || dRp < min_dRp_all)) {
               if (dRe < min_dRe_all && dRp > min_dRp_all) {
                  min_dRe_all = dRe; iMatch_e_all = i;
               }
               else if (dRe > min_dRe_all && dRp < min_dRp_all) {
                  min_dRp_all = dRp; iMatch_p_all = i;
               }
               else {
                  if (dRe < dRp) { min_dRe_all = dRe; iMatch_e_all = i; }
                  else           { min_dRp_all = dRp; iMatch_p_all = i; }
               }
            }
         }
         if (iMatch_e_all != -1) {
            nt.recoAllLowPtElectronGenMatched_[iMatch_e_all] = true;
            nt.recoAllLowPtElectronMatchType_[iMatch_e_all] = -1;
            nt.genEleMatchedAllLowPt_ = true;
            nt.genEleMatchIdxAllLowPt_ = iMatch_e_all;
         }
         if (iMatch_p_all != -1) {
            nt.recoAllLowPtElectronGenMatched_[iMatch_p_all] = true;
            nt.recoAllLowPtElectronMatchType_[iMatch_p_all] = 1;
            nt.genPosMatchedAllLowPt_ = true;
            nt.genPosMatchIdxAllLowPt_ = iMatch_p_all;
         }

         // Gen-matching for lptvtx_ vertices using AllLowPt match indices
         for (int iv = 0; iv < nt.nlptvtx_; iv++) {
            if (iMatch_e_all != -1 && nt.lptvtx_e1_idx_[iv] == iMatch_e_all) {
               nt.lptvtx_e1_isMatched_[iv] = true;
               nt.lptvtx_e1_matchType_[iv] = -1;
            }
            if (iMatch_p_all != -1 && nt.lptvtx_e1_idx_[iv] == iMatch_p_all) {
               nt.lptvtx_e1_isMatched_[iv] = true;
               nt.lptvtx_e1_matchType_[iv] = 1;
            }
            if (iMatch_e_all != -1 && nt.lptvtx_e2_idx_[iv] == iMatch_e_all) {
               nt.lptvtx_e2_isMatched_[iv] = true;
               nt.lptvtx_e2_matchType_[iv] = -1;
            }
            if (iMatch_p_all != -1 && nt.lptvtx_e2_idx_[iv] == iMatch_p_all) {
               nt.lptvtx_e2_isMatched_[iv] = true;
               nt.lptvtx_e2_matchType_[iv] = 1;
            }
            if (nt.lptvtx_e1_isMatched_[iv] && nt.lptvtx_e2_isMatched_[iv]) {
               nt.lptvtx_isMatched_[iv] = true;
               nt.lptvtx_matchSign_[iv] = nt.lptvtx_e1_matchType_[iv]*nt.lptvtx_e2_matchType_[iv];
            }
         }

	 // constructing gen dilepton object
         auto gen_ll = gen_ele_p4 + gen_pos_p4;
         nt.genEEPt_ = gen_ll.pt();
         nt.genEEEta_ = gen_ll.eta();
         nt.genEEPhi_ = gen_ll.phi();
         nt.genEEEn_ = gen_ll.energy();
         nt.genEEMass_ = gen_ll.mass();
         nt.genEEdR_ = reco::deltaR(gen_ele_p4,gen_pos_p4);
         nt.genEEMETdPhi_ = reco::deltaPhi(gen_ll.phi(),nt.genLeadMETPhi_);
         nt.genEEVxy_ = nt.genEleVxy_;
         nt.genEEVz_ = nt.genEleVz_;
         nt.genEEVx_ = nt.genEleVx_;
         nt.genEEVy_ = nt.genEleVy_;
      }
   }

   nt.FillFlatP4();
   outT->Fill();

   } // end if (passesPtMiss)
   else {
      // Events failing the background preselection skip the full reconstruction above,
      // but the slim tree still gets lightweight electron-count/jet-summary quantities.
      for (const auto & jet : *recoJetHandle_) {
         nt.PFNJetAll_++;
         if (helper.JetID(jet,year) && jet.pt() > 30) {
            nt.PFNJet_++;
            nt.PFHT_ += jet.pt();
            if (jet.pt() > nt.PFJetPtLeading_) nt.PFJetPtLeading_ = jet.pt();
         }
      }

      vector<math::XYZTLorentzVector> regElep4sLight;
      for (const auto & ele : *recoNanoElectronHandle_) {
         nt.nElectronDefault_++;
         regElep4sLight.push_back(ele.p4());
      }

      const float PFmatch_threshold = 0.05; // same dR threshold used for GED/LowPt cross-cleaning above
      for (const auto & ele : *lowPtNanoElectronHandle_) {
         if (ele.pt() < 1) continue;
         nt.nElectronAllLowPt_++;
         float mindR = 999;
         for (const auto & p4 : regElep4sLight) {
            mindR = std::min(mindR, (float)reco::deltaR(ele.p4(), p4));
         }
         if (mindR >= PFmatch_threshold) nt.nElectronLowPt_++;
      }

      // Muon counts, same definitions as the full tree: slimmed muons with pT > 3 GeV, all DSA muons
      for (const auto & mu : *pfRecoMuHandle_) {
         if (mu.pt() >= 3) nt.nMuon_++;
      }
      nt.nDSAMuon_ = dsaMuonHandle_->size();
   }

   if (!isSignal) outT_slim->Fill();

   return;
}

//define this as a plug-in
DEFINE_FWK_MODULE(ElectronSkimmer);
