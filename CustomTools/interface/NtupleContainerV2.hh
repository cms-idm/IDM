#ifndef NTUPLECONTAINERV2_HH
#define NTUPLECONTAINERV2_HH

#include <vector>
#include <deque>
#include <map>
#include <string>
using std::vector;
using std::map;
using std::string;
#include <iostream>

#include "DataFormats/Math/interface/LorentzVector.h"
#include <TTree.h>

class NtupleContainerV2 {

public:
    NtupleContainerV2();
    virtual ~NtupleContainerV2();
    void SetTree(TTree *tree);
    void CreateTreeBranches();
    void ClearTreeBranches();
    // Slim tree: event-level-only branches, filled for every event regardless
    // of any downstream preselection (see SetSlimTree/CreateSlimTreeBranches).
    void SetSlimTree(TTree *tree);
    void CreateSlimTreeBranches();
    // Flat pt/eta/phi/mass beside every LorentzVector branch (coffea MySchema can't read split
    // LorentzVector records). Call once per event, after all p4 are filled and before outT->Fill().
    void FillFlatP4();

    // Trigger and event-level branches
    unsigned long long fired_; // bit i = triggerPaths[i]; 64-bit, so at most 64 paths (enforced in ElectronSkimmer::beginJob)
    unsigned long long eventNum_;
    unsigned long long runNum_;
    unsigned long long lumiSec_;
    bool isData_;
    bool isSignal_;
    string trigNames_[100];
    bool trigPassed_[100];
    int numTrigs_ = 0;
    
    float fixedGridRhoFastjetAll_;
    // MET Filters
    uint32_t METFiltersFailBits_;

    //////////////////////
    //// Gen branches ////
    //////////////////////
    
    // Gen particles
    float genwgt_;
    int genpuobs_;
    int genputrue_;

    // LHE provenance flag and prompt gen photons (MC, every event: full and slim trees)
    bool lheAvailable_;
    int nGenPromptPhoton_;
    vector<int> genPromptPhotonGenParticleIdx_;
    vector<float> genPromptPhotonPt_;
    vector<float> genPromptPhotonEta_;
    vector<float> genPromptPhotonPhi_;
    vector<bool> genPromptPhotonFromHardProcess_;
    vector<float> genPromptPhotonHadIso005_;
    vector<float> genPromptPhotonHadIso01_;
    vector<float> genPromptPhotonHadIso02_;
    vector<float> genPromptPhotonHadIso03_;
    vector<float> genPromptPhotonHadIso04_;

    // All gen particles. This is the single complete gen-particle collection.
    int nGen_;
    vector<int> genID_;
    vector<int> genMotherID_;                 // immediate mother PDG ID
    vector<int> genPartFirstDifferentMotherID_;   // first mother after walking through same-PDG copies
    vector<int> genPartStatus_;
    vector<int> genCharge_;
    vector<float> genPt_;
    vector<float> genEta_;
    vector<float> genPhi_;
    vector<float> genEn_;
    vector<float> genPx_;
    vector<float> genPy_;
    vector<float> genPz_;
    vector<float> genVxy_;
    vector<float> genVz_;
    vector<float> genVx_;
    vector<float> genVy_;
    vector<float> genMass_;
    vector<int> genPartIsFirstCopy_;
    vector<int> genPartIsLastCopy_;
    vector<int> genPartIsLastCopyBeforeFSR_;
    vector<int> genPartIsHardProcess_;
    vector<int> genPartFromHardProcessFinalState_;
    vector<int> genPartFromHardProcessBeforeFSR_;
    vector<int> genPartIsPromptFinalState_;

    // All gen-lepton entries available in prunedGenParticles:
    // 11 <= abs(pdgId) <= 16.
    //
    // This includes charged leptons and neutrinos. No kinematic, geometric,
    // hard-process, status, or copy requirement is applied.
    // genLeptonGenParticleIdx_ links each entry back to the authoritative
    // GenPart_* collection.
    //
    // Station-2 propagation status:
    //   0 = not attempted because the lepton is neutral
    //   1 = charged-lepton propagation attempted but failed
    //   2 = propagation succeeded
    //
    // genLeptonPropSt2Idx_ is -1 unless status == 2; otherwise it indexes
    // PropGenLeptonSt2_*.
    int nGenLepton_;
    vector<int> genLeptonGenParticleIdx_;
    vector<int> genLeptonID_;
    vector<int> genLeptonMotherID_;
    vector<int> genLeptonFirstDifferentMotherID_;
    vector<int> genLeptonStatus_;
    vector<int> genLeptonCharge_;
    vector<math::XYZTLorentzVector> genLeptonP4_;
    vector<float> genLeptonVxy_;
    vector<float> genLeptonVz_;
    vector<float> genLeptonVx_;
    vector<float> genLeptonVy_;
    vector<int> genLeptonIsFirstCopy_;
    vector<int> genLeptonIsLastCopy_;
    vector<int> genLeptonIsLastCopyBeforeFSR_;
    vector<int> genLeptonIsHardProcess_;
    vector<int> genLeptonFromHardProcessFinalState_;
    vector<int> genLeptonFromHardProcessBeforeFSR_;
    vector<int> genLeptonIsPromptFinalState_;
    vector<int> genLeptonIsSignal_;
    vector<int> genLeptonPropSt2Status_;
    vector<int> genLeptonPropSt2Idx_;

    // Successfully propagated gen leptons at Station 2. The p4 is constructed
    // from the propagated momentum and the source gen-lepton mass.
    int nPropGenLeptonSt2_;
    vector<int> propGenLeptonSt2GenLeptonIdx_;
    vector<math::XYZTLorentzVector> propGenLeptonSt2P4_;
    vector<float> propGenLeptonSt2PositionEta_;
    vector<float> propGenLeptonSt2PositionPhi_;

    // Signal-gen-lepton view: last-copy entries in GenLepton_* whose first
    // different mother has abs(PDG ID) == 1000023. The propagated collection
    // points both to this signal view and directly to the GenLepton entry.
    int nGenSigLepton_;
    vector<int> genSigLeptonGenLeptonIdx_;
    vector<int> genSigLeptonPropSt2Idx_;

    int nPropGenSigLeptonSt2_;
    vector<int> propGenSigLeptonSt2GenSigLeptonIdx_;
    vector<int> propGenSigLeptonSt2GenLeptonIdx_;
    vector<math::XYZTLorentzVector> propGenSigLeptonSt2P4_;
    vector<float> propGenSigLeptonSt2PositionEta_;
    vector<float> propGenSigLeptonSt2PositionPhi_;

    // Gen Signal Muon from iDM signal only: status == 1 and motherID == 1000023
    int genSigMuonCharge_;
    int genSigMuonMotherID_;
    int genSigMuonStatus_;
    float genSigMuonPt_;
    float genSigMuonEta_;
    float genSigMuonPhi_;
    float genSigMuonEn_;
    float genSigMuonPx_;
    float genSigMuonPy_;
    float genSigMuonPz_;
    float genSigMuonVxy_;
    float genSigMuonVz_;
    float genSigMuonVx_;
    float genSigMuonVy_;
    bool genSigMuonMatched_;
    std::string genSigMuonMatchType_;
    int genSigMuonMatchIdxLocal_;
    int genSigMuonMatchIdxGlobal_;
    float genSigMuonMass_;
    int genSigMuonImmediateMotherID_;
    int genSigMuonFirstDifferentMotherID_;
    int genSigMuonIsFirstCopy_;
    int genSigMuonIsLastCopy_;
    int genSigMuonIsLastCopyBeforeFSR_;
    int genSigMuonIsHardProcess_;
    int genSigMuonFromHardProcessFinalState_;
    int genSigMuonFromHardProcessBeforeFSR_;
    int genSigMuonIsPromptFinalState_;

    // New nearest-reco matching diagnostics
    float genSigMuonMinDrToRecoMuon_;
    int genSigMuonMatchRecoMuonIdx_;
    float genSigMuonMinDrToSTAMuon_;
    int genSigMuonMatchSTAMuonIdx_;
    float genSigMuonMinDrToDSAMuon_;
    int genSigMuonMatchDSAMuonIdx_;

    // Propagated gen signal muon to muon-station surfaces
    int   genSigMuonPropSt1Valid_;
    float genSigMuonPropSt1Eta_;
    float genSigMuonPropSt1Phi_;
    float genSigMuonPropSt1MomEta_;
    float genSigMuonPropSt1MomPhi_;
    math::XYZTLorentzVector genSigMuonPropSt1P4_;

    int   genSigMuonPropSt2Valid_;
    float genSigMuonPropSt2Eta_;
    float genSigMuonPropSt2Phi_;
    float genSigMuonPropSt2MomEta_;
    float genSigMuonPropSt2MomPhi_;
    math::XYZTLorentzVector genSigMuonPropSt2P4_;

    int   genSigMuonPropSt3Valid_;
    float genSigMuonPropSt3Eta_;
    float genSigMuonPropSt3Phi_;
    float genSigMuonPropSt3MomEta_;
    float genSigMuonPropSt3MomPhi_;
    math::XYZTLorentzVector genSigMuonPropSt3P4_;

    int   genSigMuonPropSt4Valid_;
    float genSigMuonPropSt4Eta_;
    float genSigMuonPropSt4Phi_;
    float genSigMuonPropSt4MomEta_;
    float genSigMuonPropSt4MomPhi_;
    math::XYZTLorentzVector genSigMuonPropSt4P4_;

    // Propagated same-sign STA matching diagnostics
    float genSigMuonMinDrToSTAMuonPropSt1_;
    int   genSigMuonMatchSTAMuonPropSt1Idx_;
    float genSigMuonMinDrToSTAMuonPropSt2_;
    int   genSigMuonMatchSTAMuonPropSt2Idx_;

    // Propagated same-sign DSA matching diagnostics
    float genSigMuonMinDrToDSAMuonPropSt1_;
    int   genSigMuonMatchDSAMuonPropSt1Idx_;
    float genSigMuonMinDrToDSAMuonPropSt2_;
    int   genSigMuonMatchDSAMuonPropSt2Idx_;
    float genSigMuonMinDrToDSAMuonPropSt3_;
    int   genSigMuonMatchDSAMuonPropSt3Idx_;
    float genSigMuonMinDrToDSAMuonPropSt4_;
    int   genSigMuonMatchDSAMuonPropSt4Idx_;

    // Gen signal muon propagated to each DSA muon's actual outermost valid hit surface
    float genSigMuonMinDrToDSAMuonOuterHit_;
    int   genSigMuonMatchDSAMuonOuterHitIdx_;

    // Gen Signal Anti-Muon from iDM signal only: status == 1 and motherID == 1000023
    int genSigAntiMuonCharge_;
    int genSigAntiMuonMotherID_;
    int genSigAntiMuonStatus_;
    float genSigAntiMuonPt_;
    float genSigAntiMuonEta_;
    float genSigAntiMuonPhi_;
    float genSigAntiMuonEn_;
    float genSigAntiMuonPx_;
    float genSigAntiMuonPy_;
    float genSigAntiMuonPz_;
    float genSigAntiMuonVxy_;
    float genSigAntiMuonVz_;
    float genSigAntiMuonVx_;
    float genSigAntiMuonVy_;
    bool genSigAntiMuonMatched_;
    std::string genSigAntiMuonMatchType_;
    int genSigAntiMuonMatchIdxLocal_;
    int genSigAntiMuonMatchIdxGlobal_;
    float genSigAntiMuonMass_;
    int genSigAntiMuonImmediateMotherID_;
    int genSigAntiMuonFirstDifferentMotherID_;
    int genSigAntiMuonIsFirstCopy_;
    int genSigAntiMuonIsLastCopy_;
    int genSigAntiMuonIsLastCopyBeforeFSR_;
    int genSigAntiMuonIsHardProcess_;
    int genSigAntiMuonFromHardProcessFinalState_;
    int genSigAntiMuonFromHardProcessBeforeFSR_;
    int genSigAntiMuonIsPromptFinalState_;

    // New nearest-reco matching diagnostics
    float genSigAntiMuonMinDrToRecoMuon_;
    int genSigAntiMuonMatchRecoMuonIdx_;
    float genSigAntiMuonMinDrToSTAMuon_;
    int genSigAntiMuonMatchSTAMuonIdx_;
    float genSigAntiMuonMinDrToDSAMuon_;
    int genSigAntiMuonMatchDSAMuonIdx_;


    // Propagated gen signal anti-muon to muon-station surfaces
    int   genSigAntiMuonPropSt1Valid_;
    float genSigAntiMuonPropSt1Eta_;
    float genSigAntiMuonPropSt1Phi_;
    float genSigAntiMuonPropSt1MomEta_;
    float genSigAntiMuonPropSt1MomPhi_;
    math::XYZTLorentzVector genSigAntiMuonPropSt1P4_;

    int   genSigAntiMuonPropSt2Valid_;
    float genSigAntiMuonPropSt2Eta_;
    float genSigAntiMuonPropSt2Phi_;
    float genSigAntiMuonPropSt2MomEta_;
    float genSigAntiMuonPropSt2MomPhi_;
    math::XYZTLorentzVector genSigAntiMuonPropSt2P4_;

    int   genSigAntiMuonPropSt3Valid_;
    float genSigAntiMuonPropSt3Eta_;
    float genSigAntiMuonPropSt3Phi_;
    float genSigAntiMuonPropSt3MomEta_;
    float genSigAntiMuonPropSt3MomPhi_;
    math::XYZTLorentzVector genSigAntiMuonPropSt3P4_;

    int   genSigAntiMuonPropSt4Valid_;
    float genSigAntiMuonPropSt4Eta_;
    float genSigAntiMuonPropSt4Phi_;
    float genSigAntiMuonPropSt4MomEta_;
    float genSigAntiMuonPropSt4MomPhi_;
    math::XYZTLorentzVector genSigAntiMuonPropSt4P4_;

    // Propagated same-sign STA matching diagnostics
    float genSigAntiMuonMinDrToSTAMuonPropSt1_;
    int   genSigAntiMuonMatchSTAMuonPropSt1Idx_;
    float genSigAntiMuonMinDrToSTAMuonPropSt2_;
    int   genSigAntiMuonMatchSTAMuonPropSt2Idx_;

    // Propagated same-sign DSA matching diagnostics
    float genSigAntiMuonMinDrToDSAMuonPropSt1_;
    int   genSigAntiMuonMatchDSAMuonPropSt1Idx_;
    float genSigAntiMuonMinDrToDSAMuonPropSt2_;
    int   genSigAntiMuonMatchDSAMuonPropSt2Idx_;
    float genSigAntiMuonMinDrToDSAMuonPropSt3_;
    int   genSigAntiMuonMatchDSAMuonPropSt3Idx_;
    float genSigAntiMuonMinDrToDSAMuonPropSt4_;
    int   genSigAntiMuonMatchDSAMuonPropSt4Idx_;

    // Gen signal anti-muon propagated to each DSA muon's actual outermost valid hit surface
    float genSigAntiMuonMinDrToDSAMuonOuterHit_;
    int   genSigAntiMuonMatchDSAMuonOuterHitIdx_;

    // Gen Signal Dimuon
    float genSigDimuonPt_;
    float genSigDimuonEta_;
    float genSigDimuonPhi_;
    float genSigDimuonEn_;
    float genSigDimuonMass_;
    float genSigDimuonDr_;
    float genSigDimuonMETdPhi_;
    float genSigDimuonVxy_;
    float genSigDimuonVz_;
    float genSigDimuonVx_;
    float genSigDimuonVy_;

    int nGenSigMuonFinal_;
    bool genSigMuonIsValid_;
    bool genSigAntiMuonIsValid_;
    bool genSigDimuonIsValid_;
    bool signalDimuonReconstructed_;

    // Gen Electron & Positron from iDM signal
    int genEleCharge_;
    int genEleMotherID_;
    float genElePt_;
    float genEleEta_;
    float genElePhi_;
    float genEleEn_;
    float genElePx_;
    float genElePy_;
    float genElePz_;
    float genEleVxy_;
    float genEleVz_;
    float genEleVx_;
    float genEleVy_;
    bool genEleMatched_;
    std::string genEleMatchType_;
    int genEleMatchIdxLocal_;
    int genEleMatchIdxGlobal_;
    bool genEleMatchedAllLowPt_;
    int genEleMatchIdxAllLowPt_;

    int genPosCharge_;
    int genPosMotherID_;
    float genPosPt_;
    float genPosEta_;
    float genPosPhi_;
    float genPosEn_;
    float genPosPx_;
    float genPosPy_;
    float genPosPz_;
    float genPosVxy_;
    float genPosVz_;
    float genPosVx_;
    float genPosVy_;
    bool genPosMatched_;
    std::string genPosMatchType_;
    int genPosMatchIdxLocal_;
    int genPosMatchIdxGlobal_;
    bool genPosMatchedAllLowPt_;
    int genPosMatchIdxAllLowPt_;

    // resolution studies
    float genEleGEDPtRes_;
    float genEleGEDPtResRel_;
    float genEleLptPtRes_;
    float genEleLptPtResRel_;
    float genPosGEDPtRes_;
    float genPosGEDPtResRel_;
    float genPosLptPtRes_;
    float genPosLptPtResRel_;

    // Gen Electron + Positron info
    float genEEPt_;
    float genEEEta_;
    float genEEPhi_;
    float genEEEn_;
    float genEEMass_;
    float genEEdR_;
    float genEEMETdPhi_;
    float genEEVxy_;
    float genEEVz_;
    float genEEVx_;
    float genEEVy_;

    // Track whether full signal (e and p) are reconstructed (as well as vertex, to factor out vertexing eff)
    bool signalReconstructed_;
    bool signalVertexReconstructed_;

    // Gen jet
    int nGenJet_;
    vector<float> genJetPt_;
    vector<float> genJetEta_;
    vector<float> genJetPhi_;
    vector<float> genJetMETdPhi_;
    
    // Gen MET
    float genLeadMETPt_;
    float genLeadMETPhi_;
    float genLeadMETPx_;
    float genLeadMETPy_;
    float genLeadMETET_;

    // Prompt gen-lepton counts from prunedGenParticles, no pT/eta cuts:
    // e/mu = isPromptFinalState() (excludes tau decay products), tau = isPrompt() && isLastCopy()
    int nGenPromptEle_;
    int nGenPromptMu_;
    int nGenPromptTau_;

    ///////////////////////
    //// Reco branches ////
    ///////////////////////

    // Muons
    int nMuon_;
    vector<int> recoMuonPatIdx_;
    vector<float> recoMuonPt_;
    vector<float> recoMuonPtErr_;
    vector<float> recoMuonEta_;
    vector<float> recoMuonEtaErr_;
    vector<float> recoMuonPhi_;
    vector<float> recoMuonPhiErr_;
    vector<float> recoMuonEnergy_;
    vector<float> recoMuonE_;
    vector<float> recoMuonVxy_;
    vector<float> recoMuonVz_;
    vector<float> recoMuonVx_;
    vector<float> recoMuonVy_;
    vector<float> recoMuonDxy_;
    vector<float> recoMuonDxyError_;
    vector<float> recoMuonDz_;
    vector<float> recoMuonDzError_;
    vector<float> recoMuonTrkChi2_;
    vector<float> recoMuonTrkProb_;
    vector<int> recoMuonTrkNumTrackerHits_;
    vector<int> recoMuonTrkNumPixHits_;
    vector<int> recoMuonTrkNumStripHits_;
    vector<float> recoMuonCharge_;
    vector<int> recoMuonIDcutBasedLoose_;
    vector<int> recoMuonIDcutBasedMedium_;
    vector<int> recoMuonIDcutBasedMediumPrompt_;
    vector<int> recoMuonIDcutBasedTight_;
    vector<int> recoMuonIsPFMuon_;
    vector<int> recoMuonIsGlobalMuon_;
    vector<int> recoMuonIsStandAloneMuon_;

    // Separate MiniAOD displaced products. A missing product has available=0;
    // an available but empty collection has available=1 and n=0.
    // Embedded track arrays align with their parent muons. Missing references
    // have valid=0, zero p4, and -999 for floating track quantities.
    // Arrays align with the source tracks (or parent muons for embedded tracks).
    // Status: 0 = missing track, 1 = failed, 2 = succeeded.
    // Invalid states have zero p4 and position eta/phi = -999.
    struct DisplacedTrackPropagationFields {
        vector<int> status;
        vector<math::XYZTLorentzVector> p4;
        vector<float> positionEta, positionPhi;
    };
    struct DisplacedTrackFields {
        int available = 0;
        int n = 0;
        vector<math::XYZTLorentzVector> p4;
        vector<int> valid, charge, extraAvailable;
        vector<float> ptError, vxy, vz, dxy, dz, normalizedChi2;
        vector<int> nMuonHits, nCSCHits, nDTHits, nTrackerHits, nPixelHits, nStripHits;
        DisplacedTrackPropagationFields propSt1, propSt2, propSt3, propSt4;
        void clear() { *this = DisplacedTrackFields{}; }
    } displacedTrack_, displacedGlobalTrack_;

    struct DisplacedMuonFields {
        int available = 0;
        int n = 0;
        vector<math::XYZTLorentzVector> p4;
        vector<int> charge, isStandAlone, isTracker, isGlobal, isPF, nMatchedStations;
        vector<int> timeValid;
        vector<float> timeAtIpInOut;
        DisplacedTrackFields outer, inner, global;
        void clear() { *this = DisplacedMuonFields{}; }
    } slimmedMuon_, recoDisplacedMuon_, slimmedDisplacedMuon_;
    // Only for cleaned displacedMuons (DisplacedMuonDuplicateCleaner): raw index of each muon and the
    // raw collection size (-1 = input not cleaned).
    vector<int> recoDisplacedMuonOriginalIndex_;
    int nRecoDisplacedMuonRaw_ = -1;

    // Complete PF-muon view of slimmedMuons, with no pT or acceptance cuts.
    // pfMuonPatIdx_ is the index in the input slimmedMuons collection.
    //
    // Propagation-track type:
    //   0 = no usable track
    //   1 = globalTrack
    //   2 = outerTrack / standAloneMuon
    //   3 = innerTrack
    // Track quantities below use that selected track; dxy/dz are signed
    // relative to the primary vertex. Missing track values use -999.
    //
    // Station-1/2/3/4 status:
    //   0 = no usable propagation track
    //   1 = propagation attempted but failed
    //   2 = propagation succeeded
    int nPFMuon_;
    vector<int> pfMuonPatIdx_;
    vector<math::XYZTLorentzVector> pfMuonP4_;
    vector<int> pfMuonCharge_;
    vector<int> pfMuonIDcutBasedLoose_;
    vector<int> pfMuonIDcutBasedMedium_;
    vector<int> pfMuonIDcutBasedMediumPrompt_;
    vector<int> pfMuonIDcutBasedTight_;
    vector<int> pfMuonIsGlobalMuon_;
    vector<int> pfMuonIsStandAloneMuon_;
    vector<int> pfMuonPropagationTrackType_;
    vector<int> pfMuonTrkNumValidMuonHits_;
    vector<int> pfMuonTrkNumValidTrackerHits_;
    vector<int> pfMuonTrkNumValidPixelHits_;
    vector<int> pfMuonTrkNumValidStripHits_;
    vector<int> pfMuonNumMatchedStations_;
    vector<int> pfMuonTrkNumMuonStations_;
    vector<int> pfMuonTrkNumCSCHits_;
    vector<int> pfMuonTrkNumDTHits_;
    vector<float> pfMuonTrkPt_;
    vector<float> pfMuonTrkEta_;
    vector<float> pfMuonTrkEtaError_;
    vector<float> pfMuonTrkPhi_;
    vector<float> pfMuonTrkPhiError_;
    vector<float> pfMuonTrkOuterEta_;
    vector<float> pfMuonTrkOuterPhi_;
    vector<float> pfMuonTrkNormalizedChi2_;
    vector<float> pfMuonTrkPtError_;
    vector<float> pfMuonTrkVxy_;
    vector<float> pfMuonTrkVz_;
    vector<float> pfMuonTrkDxy_;
    vector<float> pfMuonTrkDxyError_;
    vector<float> pfMuonTrkDz_;
    vector<float> pfMuonTrkDzError_;
    vector<float> pfMuonTrkProb_;
    vector<int> pfMuonPropSt1Status_;
    vector<int> pfMuonPropSt1Idx_;
    vector<int> pfMuonPropSt2Status_;
    vector<int> pfMuonPropSt2Idx_;

    // Successfully propagated PF muons at Station 1.
    int nPropPFMuonSt1_;
    vector<int> propPFMuonSt1PFMuonIdx_;
    vector<math::XYZTLorentzVector> propPFMuonSt1P4_;
    vector<float> propPFMuonSt1PositionEta_;
    vector<float> propPFMuonSt1PositionPhi_;

    // Successfully propagated PF muons at Station 2.
    int nPropPFMuonSt2_;
    vector<int> propPFMuonSt2PFMuonIdx_;
    vector<math::XYZTLorentzVector> propPFMuonSt2P4_;
    vector<float> propPFMuonSt2PositionEta_;
    vector<float> propPFMuonSt2PositionPhi_;
    
    vector<int> pfMuonPropSt3Status_;
    vector<int> pfMuonPropSt3Idx_;
    int nPropPFMuonSt3_;
    vector<int> propPFMuonSt3PFMuonIdx_;
    vector<math::XYZTLorentzVector> propPFMuonSt3P4_;
    vector<float> propPFMuonSt3PositionEta_;
    vector<float> propPFMuonSt3PositionPhi_;
    vector<int> pfMuonPropSt4Status_;
    vector<int> pfMuonPropSt4Idx_;
    int nPropPFMuonSt4_;
    vector<int> propPFMuonSt4PFMuonIdx_;
    vector<math::XYZTLorentzVector> propPFMuonSt4P4_;
    vector<float> propPFMuonSt4PositionEta_;
    vector<float> propPFMuonSt4PositionPhi_;
    
    // Normal Electrons
    int nElectronDefault_;
    vector<float> recoElectronPt_;
    vector<float> recoElectronEta_;
    vector<float> recoElectronEtaError_;
    vector<float> recoElectronPhi_;
    vector<float> recoElectronPhiError_;
    vector<float> recoElectronID_cutVeto_;
    vector<float> recoElectronID_cutLoose_;
    vector<float> recoElectronID_cutMed_;
    vector<float> recoElectronID_cutTight_;
    vector<int> recoElectronID_cutVetoInt_;
    vector<int> recoElectronID_cutLooseInt_;
    vector<int> recoElectronID_cutMedInt_;
    vector<int> recoElectronID_cutTightInt_;
    vector<float> recoElectronID_mvaIso90_;
    vector<float> recoElectronID_mvaIso80_;
    vector<float> recoElectronID_mvaIsoLoose_;
    vector<float> recoElectronID_mva90_;
    vector<float> recoElectronID_mva80_;
    vector<float> recoElectronID_mvaLoose_;
    vector<float> recoElectronAngularRes_;
    vector<float> recoElectronE_;
    vector<float> recoElectronVxy_;
    vector<float> recoElectronVz_;
    // SV-proxy displacement estimated from the tracker layer of the innermost valid hit
    vector<bool> recoElectronSVProxyValid_;
    vector<float> recoElectronSVProxyX_;
    vector<float> recoElectronSVProxyY_;
    vector<float> recoElectronSVProxyZ_;
    vector<float> recoElectronSVProxyVxy_;
    vector<float> recoElectronDxy_;
    vector<float> recoElectronDxyError_;
    vector<float> recoElectronDz_;
    vector<float> recoElectronDzError_;
    vector<float> recoElectronTrkChi2_;
    vector<float> recoElectronTrkIso_;
    vector<float> recoElectronTrkRelIso_;
    vector<float> recoElectronCaloIso_;
    vector<float> recoElectronCaloRelIso_;
    vector<float> recoElectronPFIso_;
    vector<float> recoElectronPFRelIso_;
    vector<float> recoElectronMiniIso_;
    vector<float> recoElectronMiniRelIso_;
    vector<float> recoElectronPFIsoEleCorr_;
    vector<float> recoElectronPFRelIsoEleCorr_;
    vector<float> recoElectronMiniIsoEleCorr_;
    vector<float> recoElectronMiniRelIsoEleCorr_;
    vector<float> recoElectronChadIso_;
    vector<float> recoElectronNhadIso_;
    vector<float> recoElectronPhoIso_;
    vector<float> recoElectronRhoEA_;
    vector<float> recoElectronTrkProb_;
    vector<int> recoElectronTrkNumTrackerHits_;
    vector<int> recoElectronTrkNumPixHits_;
    vector<int> recoElectronTrkNumStripHits_;
    vector<int> recoElectronCharge_;
    vector<bool> recoElectronIsPF_;
    vector<bool> recoElectronGenMatched_;
    vector<int> recoElectronMatchType_;
    vector<vector<float> > recoElectronDrToJets_;
    vector<vector<float> > recoElectronDphiToJets_;
    vector<float> recoElectronFull5x5_sigmaIetaIeta_;
    vector<float> recoElectronAbsdEtaSeed_;
    vector<float> recoElectronAbsdPhiIn_;
    vector<float> recoElectronHoverE_;
    vector<float> recoElectronAbs1overEm1overP_;
    vector<int> recoElectronExpMissingInnerHits_;
    vector<bool> recoElectronConversionVeto_;
    vector<bool> recoElectronIsEE_;
    // supercluster
    vector<float> recoElectronScRawE_;
    vector<float> recoElectronScEnergy_;
    vector<float> recoElectronScEta_;
    vector<float> recoElectronScPhi_;
    vector<float> recoElectronScEtaWidth_;
    vector<float> recoElectronScPhiWidth_;
    vector<int> recoElectronScClustersSize_;
    // additional shower shapes (energy ratios use SC raw energy)
    vector<float> recoElectronFull5x5SigmaIetaIphi_;
    vector<float> recoElectronSeedEoverScRawE_;
    vector<float> recoElectronFull5x5EMaxOverScRawE_;
    vector<float> recoElectronFull5x5E2ndOverScRawE_;
    // special variables for the x-cleaning study
    vector<bool> recoElectronHasLptMatch_;
    vector<int> recoElectronLptMatchIdx_;
    vector<bool> recoElectronHasAllLptMatch_;
    vector<int> recoElectronAllLptMatchIdx_;

    // Low pT electrons
    int nElectronLowPt_;
    vector<float> recoLowPtElectronPt_;
    vector<float> recoLowPtElectronEta_;
    vector<float> recoLowPtElectronEtaError_;
    vector<float> recoLowPtElectronPhi_;
    vector<float> recoLowPtElectronPhiError_;
    vector<float> recoLowPtElectronID_;
    vector<float> recoLowPtElectronAngularRes_;
    vector<float> recoLowPtElectronE_;
    vector<float> recoLowPtElectronVxy_;
    vector<float> recoLowPtElectronVz_;
    // SV-proxy displacement estimated from the tracker layer of the innermost valid hit
    vector<bool> recoLowPtElectronSVProxyValid_;
    vector<float> recoLowPtElectronSVProxyX_;
    vector<float> recoLowPtElectronSVProxyY_;
    vector<float> recoLowPtElectronSVProxyZ_;
    vector<float> recoLowPtElectronSVProxyVxy_;
    vector<float> recoLowPtElectronDxy_;
    vector<float> recoLowPtElectronDxyError_;
    vector<float> recoLowPtElectronDz_;
    vector<float> recoLowPtElectronDzError_;
    vector<float> recoLowPtElectronTrkChi2_;
    vector<float> recoLowPtElectronTrkIso_;
    vector<float> recoLowPtElectronTrkRelIso_;
    vector<float> recoLowPtElectronCaloIso_;
    vector<float> recoLowPtElectronCaloRelIso_;
    vector<float> recoLowPtElectronPFIso_;
    vector<float> recoLowPtElectronPFRelIso_;
    vector<float> recoLowPtElectronMiniIso_;
    vector<float> recoLowPtElectronMiniRelIso_;
    vector<float> recoLowPtElectronPFIsoEleCorr_;
    vector<float> recoLowPtElectronPFRelIsoEleCorr_;
    vector<float> recoLowPtElectronMiniIsoEleCorr_;
    vector<float> recoLowPtElectronMiniRelIsoEleCorr_;
    vector<float> recoLowPtElectronTrkProb_;
    vector<float> recoLowPtElectronChadIso_;
    vector<float> recoLowPtElectronNhadIso_;
    vector<float> recoLowPtElectronPhoIso_;
    vector<float> recoLowPtElectronRhoEA_;
    vector<int> recoLowPtElectronTrkNumTrackerHits_;
    vector<int> recoLowPtElectronTrkNumPixHits_;
    vector<int> recoLowPtElectronTrkNumStripHits_;
    vector<int> recoLowPtElectronCharge_;
    vector<float> recoLowPtElectronMinDrToReg_;
    vector<bool> recoLowPtElectronIsPF_;
    vector<bool> recoLowPtElectronGenMatched_;
    vector<int> recoLowPtElectronMatchType_;
    vector<vector<float> > recoLowPtElectronDrToJets_;
    vector<vector<float> > recoLowPtElectronDphiToJets_;
    vector<float> recoLowPtElectronFull5x5_sigmaIetaIeta_;
    vector<float> recoLowPtElectronAbsdEtaSeed_;
    vector<float> recoLowPtElectronAbsdPhiIn_;
    vector<float> recoLowPtElectronHoverE_;
    vector<float> recoLowPtElectronAbs1overEm1overP_;
    vector<int> recoLowPtElectronExpMissingInnerHits_;
    vector<bool> recoLowPtElectronConversionVeto_;
    vector<bool> recoLowPtElectronIsEE_;
    // supercluster
    vector<float> recoLowPtElectronScRawE_;
    vector<float> recoLowPtElectronScEnergy_;
    vector<float> recoLowPtElectronScEta_;
    vector<float> recoLowPtElectronScPhi_;
    vector<float> recoLowPtElectronScEtaWidth_;
    vector<float> recoLowPtElectronScPhiWidth_;
    vector<int> recoLowPtElectronScClustersSize_;
    // additional shower shapes
    vector<float> recoLowPtElectronFull5x5R9_;
    vector<float> recoLowPtElectronFull5x5E5x5_;
    vector<float> recoLowPtElectronFull5x5E1x5_;
    vector<float> recoLowPtElectronFull5x5E2x5Max_;
    vector<float> recoLowPtElectronFull5x5SigmaIphiIphi_;
    vector<float> recoLowPtElectronFull5x5HcalDepth1OverEcal_;
    vector<float> recoLowPtElectronFull5x5HcalDepth2OverEcal_;
    vector<float> recoLowPtElectronFull5x5SigmaIetaIphi_;
    vector<float> recoLowPtElectronSeedEoverScRawE_;
    vector<float> recoLowPtElectronFull5x5EMaxOverScRawE_;
    vector<float> recoLowPtElectronFull5x5E2ndOverScRawE_;
    // special variables for the x-cleaning study
    vector<bool> recoLowPtElectronIsXCleaned_;
    vector<int> recoLowPtElectronGEDidx_;
    vector<bool> recoLowPtElectronGEDisMatched_;

    // All Low pT electrons (includes cross-cleaned)
    int nElectronAllLowPt_;
    vector<float> recoAllLowPtElectronPt_;
    vector<float> recoAllLowPtElectronEta_;
    vector<float> recoAllLowPtElectronEtaError_;
    vector<float> recoAllLowPtElectronPhi_;
    vector<float> recoAllLowPtElectronPhiError_;
    vector<float> recoAllLowPtElectronID_;
    vector<float> recoAllLowPtElectronAngularRes_;
    vector<float> recoAllLowPtElectronE_;
    vector<float> recoAllLowPtElectronVxy_;
    vector<float> recoAllLowPtElectronVz_;
    // SV-proxy displacement estimated from the tracker layer of the innermost valid hit
    vector<bool> recoAllLowPtElectronSVProxyValid_;
    vector<float> recoAllLowPtElectronSVProxyX_;
    vector<float> recoAllLowPtElectronSVProxyY_;
    vector<float> recoAllLowPtElectronSVProxyZ_;
    vector<float> recoAllLowPtElectronSVProxyVxy_;
    vector<float> recoAllLowPtElectronDxy_;
    vector<float> recoAllLowPtElectronDxyError_;
    vector<float> recoAllLowPtElectronDz_;
    vector<float> recoAllLowPtElectronDzError_;
    vector<float> recoAllLowPtElectronTrkChi2_;
    vector<float> recoAllLowPtElectronTrkIso_;
    vector<float> recoAllLowPtElectronTrkRelIso_;
    vector<float> recoAllLowPtElectronCaloIso_;
    vector<float> recoAllLowPtElectronCaloRelIso_;
    vector<float> recoAllLowPtElectronPFIso_;
    vector<float> recoAllLowPtElectronPFRelIso_;
    vector<float> recoAllLowPtElectronMiniIso_;
    vector<float> recoAllLowPtElectronMiniRelIso_;
    vector<float> recoAllLowPtElectronPFIsoEleCorr_;
    vector<float> recoAllLowPtElectronPFRelIsoEleCorr_;
    vector<float> recoAllLowPtElectronMiniIsoEleCorr_;
    vector<float> recoAllLowPtElectronMiniRelIsoEleCorr_;
    vector<float> recoAllLowPtElectronTrkProb_;
    vector<float> recoAllLowPtElectronChadIso_;
    vector<float> recoAllLowPtElectronNhadIso_;
    vector<float> recoAllLowPtElectronPhoIso_;
    vector<float> recoAllLowPtElectronRhoEA_;
    vector<int> recoAllLowPtElectronTrkNumTrackerHits_;
    vector<int> recoAllLowPtElectronTrkNumPixHits_;
    vector<int> recoAllLowPtElectronTrkNumStripHits_;
    vector<int> recoAllLowPtElectronCharge_;
    vector<float> recoAllLowPtElectronMinDrToReg_;
    vector<bool> recoAllLowPtElectronIsPF_;
    vector<bool> recoAllLowPtElectronGenMatched_;
    vector<int> recoAllLowPtElectronMatchType_;
    vector<vector<float> > recoAllLowPtElectronDrToJets_;
    vector<vector<float> > recoAllLowPtElectronDphiToJets_;
    vector<float> recoAllLowPtElectronFull5x5_sigmaIetaIeta_;
    vector<float> recoAllLowPtElectronAbsdEtaSeed_;
    vector<float> recoAllLowPtElectronAbsdPhiIn_;
    vector<float> recoAllLowPtElectronHoverE_;
    vector<float> recoAllLowPtElectronAbs1overEm1overP_;
    vector<int> recoAllLowPtElectronExpMissingInnerHits_;
    vector<bool> recoAllLowPtElectronConversionVeto_;
    vector<bool> recoAllLowPtElectronIsEE_;
    // supercluster
    vector<float> recoAllLowPtElectronScRawE_;
    vector<float> recoAllLowPtElectronScEnergy_;
    vector<float> recoAllLowPtElectronScEta_;
    vector<float> recoAllLowPtElectronScPhi_;
    vector<float> recoAllLowPtElectronScEtaWidth_;
    vector<float> recoAllLowPtElectronScPhiWidth_;
    vector<int> recoAllLowPtElectronScClustersSize_;
    // additional shower shapes
    vector<float> recoAllLowPtElectronFull5x5R9_;
    vector<float> recoAllLowPtElectronFull5x5E5x5_;
    vector<float> recoAllLowPtElectronFull5x5E1x5_;
    vector<float> recoAllLowPtElectronFull5x5E2x5Max_;
    vector<float> recoAllLowPtElectronFull5x5SigmaIphiIphi_;
    vector<float> recoAllLowPtElectronFull5x5HcalDepth1OverEcal_;
    vector<float> recoAllLowPtElectronFull5x5HcalDepth2OverEcal_;
    vector<float> recoAllLowPtElectronFull5x5SigmaIetaIphi_;
    vector<float> recoAllLowPtElectronSeedEoverScRawE_;
    vector<float> recoAllLowPtElectronFull5x5EMaxOverScRawE_;
    vector<float> recoAllLowPtElectronFull5x5E2ndOverScRawE_;
    // x-cleaning status and GED match info
    vector<bool> recoAllLowPtElectronIsXCleaned_;
    vector<int> recoAllLowPtElectronGEDidx_;
    vector<bool> recoAllLowPtElectronGEDisMatched_;

    // Standard standalone (STA) muons from standAloneMuons:UpdatedAtVtx.
    // The source collection is kept without kinematic or ID cuts.
    int staMuonAvailable_;
    int nSTAMuon_;
    std::vector<float> recoSTAMuonPt_;
    std::vector<float> recoSTAMuonPtErr_;
    std::vector<float> recoSTAMuonEta_;
    std::vector<float> recoSTAMuonEtaErr_;
    std::vector<float> recoSTAMuonPhi_;
    std::vector<float> recoSTAMuonPhiErr_;
    std::vector<float> recoSTAMuonOuterPhi_;
    std::vector<float> recoSTAMuonOuterEta_;
    std::vector<float> recoSTAMuonE_;
    std::vector<float> recoSTAMuonPx_;
    std::vector<float> recoSTAMuonPy_;
    std::vector<float> recoSTAMuonPz_;
    std::vector<float> recoSTAMuonVxy_;
    std::vector<float> recoSTAMuonVz_;
    std::vector<float> recoSTAMuonDxy_;
    std::vector<float> recoSTAMuonDxyError_;
    std::vector<float> recoSTAMuonDz_;
    std::vector<float> recoSTAMuonDzError_;
    std::vector<float> recoSTAMuonTrkChi2_;
    std::vector<float> recoSTAMuonTrkProb_;
    std::vector<int> recoSTAMuonTrkNumTrackerHits_;
    std::vector<int> recoSTAMuonTrkNumPixHits_;
    std::vector<int> recoSTAMuonTrkNumStripHits_;
    std::vector<int> recoSTAMuonCharge_;
    std::vector<int> recoSTAMuonDisplacedId_;
    std::vector<int> recoSTAMuonTrkNumCSCHits_;
    std::vector<int> recoSTAMuonTrkNumHits_;
    std::vector<int> recoSTAMuonTrkNumPlanes_;
    std::vector<int> recoSTAMuonTrkNumDTHits_;
    std::vector<int> recoSTAMuonIdx_;
    std::vector<math::XYZTLorentzVector> recoSTAMuonP4_;

    // STA tracks propagated to Stations 1 through 4. The aligned arrays
    // have one entry per STAMuon; the compact PropSTAMuon collections contain
    // only successful propagations and are linked in both directions by index.
    std::vector<int>   recoSTAMuonPropSt1Valid_;
    std::vector<float> recoSTAMuonPropSt1Eta_;
    std::vector<float> recoSTAMuonPropSt1Phi_;
    std::vector<float> recoSTAMuonPropSt1MomEta_;
    std::vector<float> recoSTAMuonPropSt1MomPhi_;
    std::vector<int>   recoSTAMuonPropSt1Idx_;

    std::vector<int>   recoSTAMuonPropSt2Valid_;
    std::vector<float> recoSTAMuonPropSt2Eta_;
    std::vector<float> recoSTAMuonPropSt2Phi_;
    std::vector<float> recoSTAMuonPropSt2MomEta_;
    std::vector<float> recoSTAMuonPropSt2MomPhi_;
    std::vector<int>   recoSTAMuonPropSt2Idx_;

    int nPropSTAMuonSt1_;
    std::vector<int> propSTAMuonSt1STAMuonIdx_;
    std::vector<math::XYZTLorentzVector> propSTAMuonSt1P4_;
    std::vector<float> propSTAMuonSt1PositionEta_;
    std::vector<float> propSTAMuonSt1PositionPhi_;

    int nPropSTAMuonSt2_;
    std::vector<int> propSTAMuonSt2STAMuonIdx_;
    std::vector<math::XYZTLorentzVector> propSTAMuonSt2P4_;
    std::vector<float> propSTAMuonSt2PositionEta_;
    std::vector<float> propSTAMuonSt2PositionPhi_;

    std::vector<int>   recoSTAMuonPropSt3Valid_;
    std::vector<float> recoSTAMuonPropSt3Eta_;
    std::vector<float> recoSTAMuonPropSt3Phi_;
    std::vector<float> recoSTAMuonPropSt3MomEta_;
    std::vector<float> recoSTAMuonPropSt3MomPhi_;
    std::vector<int>   recoSTAMuonPropSt3Idx_;
    int nPropSTAMuonSt3_;
    std::vector<int> propSTAMuonSt3STAMuonIdx_;
    std::vector<math::XYZTLorentzVector> propSTAMuonSt3P4_;
    std::vector<float> propSTAMuonSt3PositionEta_;
    std::vector<float> propSTAMuonSt3PositionPhi_;
    std::vector<int>   recoSTAMuonPropSt4Valid_;
    std::vector<float> recoSTAMuonPropSt4Eta_;
    std::vector<float> recoSTAMuonPropSt4Phi_;
    std::vector<float> recoSTAMuonPropSt4MomEta_;
    std::vector<float> recoSTAMuonPropSt4MomPhi_;
    std::vector<int>   recoSTAMuonPropSt4Idx_;
    int nPropSTAMuonSt4_;
    std::vector<int> propSTAMuonSt4STAMuonIdx_;
    std::vector<math::XYZTLorentzVector> propSTAMuonSt4P4_;
    std::vector<float> propSTAMuonSt4PositionEta_;
    std::vector<float> propSTAMuonSt4PositionPhi_;

    // DSA Muons
    int dsaMuonAvailable_;
    int nDSAMuon_;
    std::vector<float> recoDSAMuonPt_;
    std::vector<float> recoDSAMuonPtErr_;
    std::vector<float> recoDSAMuonEta_;
    std::vector<float> recoDSAMuonEtaErr_;
    std::vector<float> recoDSAMuonPhi_;
    std::vector<float> recoDSAMuonPhiErr_;
    std::vector<float> recoDSAMuonOuterPhi_;
    std::vector<float> recoDSAMuonOuterEta_;
    std::vector<float> recoDSAMuonE_;
    std::vector<float> recoDSAMuonPx_;
    std::vector<float> recoDSAMuonPy_;
    std::vector<float> recoDSAMuonPz_;
    std::vector<float> recoDSAMuonVxy_;
    std::vector<float> recoDSAMuonVz_;
    std::vector<float> recoDSAMuonDxy_;
    std::vector<float> recoDSAMuonDxyError_;
    std::vector<float> recoDSAMuonDz_;
    std::vector<float> recoDSAMuonDzError_;
    std::vector<float> recoDSAMuonTrkChi2_;
    std::vector<float> recoDSAMuonTrkProb_;
    std::vector<int>   recoDSAMuonTrkNumTrackerHits_;
    std::vector<int>   recoDSAMuonTrkNumPixHits_;
    std::vector<int>   recoDSAMuonTrkNumStripHits_;
    std::vector<int>   recoDSAMuonCharge_;
    std::vector<int>   recoDSAMuonDisplacedId_;
    std::vector<int>   recoDSAMuonTrkNumCSCHits_;
    std::vector<int>   recoDSAMuonTrkNumHits_;
    std::vector<int>   recoDSAMuonTrkNumPlanes_;
    std::vector<int>   recoDSAMuonTrkNumDTHits_;
    std::vector<int>   recoDSAMuonIdx_;
    std::vector<math::XYZTLorentzVector> recoDSAMuonP4_;
    
    // DSA reco tracks propagated to muon-station surfaces
    std::vector<int>   recoDSAMuonPropSt1Valid_;
    std::vector<float> recoDSAMuonPropSt1Eta_;
    std::vector<float> recoDSAMuonPropSt1Phi_;
    std::vector<float> recoDSAMuonPropSt1MomEta_;
    std::vector<float> recoDSAMuonPropSt1MomPhi_;
    std::vector<int>   recoDSAMuonPropSt1Idx_;

    std::vector<int>   recoDSAMuonPropSt2Valid_;
    std::vector<float> recoDSAMuonPropSt2Eta_;
    std::vector<float> recoDSAMuonPropSt2Phi_;
    std::vector<float> recoDSAMuonPropSt2MomEta_;
    std::vector<float> recoDSAMuonPropSt2MomPhi_;
    std::vector<int>   recoDSAMuonPropSt2Idx_;

    std::vector<int>   recoDSAMuonPropSt3Valid_;
    std::vector<float> recoDSAMuonPropSt3Eta_;
    std::vector<float> recoDSAMuonPropSt3Phi_;
    std::vector<float> recoDSAMuonPropSt3MomEta_;
    std::vector<float> recoDSAMuonPropSt3MomPhi_;

    std::vector<int>   recoDSAMuonPropSt4Valid_;
    std::vector<float> recoDSAMuonPropSt4Eta_;
    std::vector<float> recoDSAMuonPropSt4Phi_;
    std::vector<float> recoDSAMuonPropSt4MomEta_;
    std::vector<float> recoDSAMuonPropSt4MomPhi_;

    // Successfully propagated DSA muons at Station 1.
    int nPropDSAMuonSt1_;
    std::vector<int> propDSAMuonSt1DSAMuonIdx_;
    std::vector<math::XYZTLorentzVector> propDSAMuonSt1P4_;
    std::vector<float> propDSAMuonSt1PositionEta_;
    std::vector<float> propDSAMuonSt1PositionPhi_;

    // Successfully propagated DSA muons at Station 2.
    int nPropDSAMuonSt2_;
    std::vector<int> propDSAMuonSt2DSAMuonIdx_;
    std::vector<math::XYZTLorentzVector> propDSAMuonSt2P4_;
    std::vector<float> propDSAMuonSt2PositionEta_;
    std::vector<float> propDSAMuonSt2PositionPhi_;

    std::vector<int>   recoDSAMuonPropSt3Idx_;
    int nPropDSAMuonSt3_;
    std::vector<int> propDSAMuonSt3DSAMuonIdx_;
    std::vector<math::XYZTLorentzVector> propDSAMuonSt3P4_;
    std::vector<float> propDSAMuonSt3PositionEta_;
    std::vector<float> propDSAMuonSt3PositionPhi_;
    std::vector<int>   recoDSAMuonPropSt4Idx_;
    int nPropDSAMuonSt4_;
    std::vector<int> propDSAMuonSt4DSAMuonIdx_;
    std::vector<math::XYZTLorentzVector> propDSAMuonSt4P4_;
    std::vector<float> propDSAMuonSt4PositionEta_;
    std::vector<float> propDSAMuonSt4PositionPhi_;

    // DSA outermost valid muon-hit diagnostics
    std::vector<int> recoDSAMuonOuterHitValid_;
    std::vector<int> recoDSAMuonOuterHitTrackExtraAvailable_;
    std::vector<int> recoDSAMuonOuterHitRecHitsSize_;
    std::vector<int> recoDSAMuonOuterHitNValidMuonHits_;
    std::vector<unsigned int> recoDSAMuonOuterHitDetId_;
    std::vector<float> recoDSAMuonOuterHitX_;
    std::vector<float> recoDSAMuonOuterHitY_;
    std::vector<float> recoDSAMuonOuterHitZ_;
    std::vector<float> recoDSAMuonOuterHitR_;
    std::vector<float> recoDSAMuonOuterHitEta_;
    std::vector<float> recoDSAMuonOuterHitPhi_;

    // DSA-centric closest propagated signal-gen match at that DSA outer-hit surface
    std::vector<float> recoDSAMuonMinDrToGenSigMuonOuterHit_;
    std::vector<int> recoDSAMuonMatchGenSigMuonOuterHitIdx_;
    std::vector<int> recoDSAMuonMatchGenSigMuonOuterHitPdgId_;
    std::vector<int> recoDSAMuonMatchGenSigMuonOuterHitPropValid_;
    std::vector<float> recoDSAMuonMatchGenSigMuonOuterHitPropEta_;
    std::vector<float> recoDSAMuonMatchGenSigMuonOuterHitPropPhi_;
    std::vector<float> recoDSAMuonMatchGenSigMuonOuterHitPropMomEta_;
    std::vector<float> recoDSAMuonMatchGenSigMuonOuterHitPropMomPhi_;

    // Photons
    int nPhotons_;
    vector<float> PhotonEt_;
    vector<float> PhotonEta_;
    vector<float> PhotonPhi_;
    vector<float> PhotonPt_;

    // OOT Photons
    int nOOTPhotons_;
    vector<float> ootPhotonEt_;
    vector<float> ootPhotonEta_;
    vector<float> ootPhotonPhi_;
    vector<float> ootPhotonPt_;

    // Isolated Tracks
    int nIsoTrack_;
    vector<float> isoTrackPt_;
    vector<float> isoTrackEta_;
    vector<float> isoTrackPhi_;

    // PF Candidates (charged only, cross-cleaned against electrons)
    int nPFCand_;
    vector<float> pfCandPt_;
    vector<float> pfCandEta_;
    vector<float> pfCandPhi_;

    // Lost Tracks (charged pat::PackedCandidates not promoted to PF candidates;
    // cross-cleaned against electrons).
    int nLostTrack_;
    vector<float> lostTrackPt_;
    vector<float> lostTrackEta_;
    vector<float> lostTrackPhi_;

    // Photon conversions
    int nConversions_;
    vector<float> conversionPt_;
    vector<float> conversionEta_;
    vector<float> conversionPhi_;
    vector<float> conversionE_;
    vector<float> conversionPx_;
    vector<float> conversionPy_;
    vector<float> conversionPz_;
    vector<float> conversionX_;
    vector<float> conversionY_;
    vector<float> conversionZ_;
    vector<float> conversionVxy_;
    vector<float> conversionVz_;
    vector<float> conversionLxy_;
    vector<float> conversionLz_;
    vector<float> conversionLxyPV_;
    vector<float> conversionLzPV_;
    vector<float> conversionDxy_;
    vector<float> conversionDz_;
    vector<float> conversionDxyPV_;
    vector<float> conversionDzPV_;
    vector<float> conversionEoverP_;
    vector<float> conversionEoverPrefit_;
    vector<int> conversionNSharedHits_;
    vector<float> conversionM_;
    vector<float> conversionDr_;
    vector<float> conversionChi2_;
    vector<int> conversion_Trk1nHitsVtx_;
    vector<float> conversion_Trk1Pt_;
    vector<float> conversion_Trk1Eta_;
    vector<float> conversion_Trk1Phi_;
    vector<float> conversion_Trk1Chi2_;
    vector<int> conversion_Trk1NValidHits_;
    vector<int> conversion_Trk1numLostHits_;
    vector<float> conversion_Trk1dxy_;
    vector<float> conversion_Trk1dxyBS_;
    vector<float> conversion_Trk1dxyPV_;
    vector<float> conversion_Trk1dz_;
    vector<float> conversion_Trk1dzPV_;
    vector<int> conversion_Trk2nHitsVtx_;
    vector<float> conversion_Trk2Pt_;
    vector<float> conversion_Trk2Eta_;
    vector<float> conversion_Trk2Phi_;
    vector<float> conversion_Trk2Chi2_;
    vector<int> conversion_Trk2NValidHits_;
    vector<int> conversion_Trk2numLostHits_;
    vector<float> conversion_Trk2dxy_;
    vector<float> conversion_Trk2dxyBS_;
    vector<float> conversion_Trk2dxyPV_;
    vector<float> conversion_Trk2dz_;
    vector<float> conversion_Trk2dzPV_;

    // Jets
    int PFNJet_;
    int PFNJetAll_;
    int PFNbJetTrue_;
    int PFNbJetTagged_;
    vector<float> PFJet_matchedGenJetPt_;
    vector<float> PFJet_matchedGenJetEta_;
    vector<float> PFJet_matchedGenJetPhi_;
    vector<float> PFJetRawFactor_;
    vector<float> PFJetMass_;
    vector<float> PFJetMassRaw_;
    vector<float> PFJetPtRaw_;
    vector<float> PFJetArea_;
    vector<float> PFJetEnergy_;
    vector<float> PFJetEnergyRaw_;    
    vector<float> PFJetPt_;
    vector<float> PFJetEta_;
    vector<float> PFJetPhi_;
    vector<float> PFJetBTag_;
    vector<int> PFJetTruth_;
    vector<float> PFJetEffDenomPt_;
    vector<float> PFJetEffNumPt_;
    vector<float> PFJetMETdPhi_;
    vector<float> PFJetCorrectedCHEF_;
    vector<float> PFJetCorrectedNHEF_;
    vector<float> PFJetCorrectedCEEF_;
    vector<float> PFJetCorrectedNEEF_;
    vector<float> PFJetCorrectedNumDaughters_;
    vector<float> PFJetCorrectedChargedMultiplicity_;
    vector<float> PFJetCorrectedPt_;
    vector<float> PFJetCorrectedJESUpPt_;
    vector<float> PFJetCorrectedJESUpEta_;
    vector<float> PFJetCorrectedJESUpPhi_;
    vector<float> PFJetCorrectedJESDownPt_;
    vector<float> PFJetCorrectedJESDownEta_;
    vector<float> PFJetCorrectedJESDownPhi_;
    vector<float> PFJetCorrectedJERUpPt_;
    vector<float> PFJetCorrectedJERUpEta_;
    vector<float> PFJetCorrectedJERUpPhi_;
    vector<float> PFJetCorrectedJERDownPt_;
    vector<float> PFJetCorrectedJERDownEta_;
    vector<float> PFJetCorrectedJERDownPhi_;
    bool PFHEMFlag_;
    float PFHT_;
    float PFJetPtLeading_;

    // MET
    float PFMET_ET_;
    float PFMET_Pt_;
    float PFMET_Phi_;
    float PFMETJESUpPt_;
    float PFMETJESUpPhi_;
    float PFMETJESDownPt_;
    float PFMETJESDownPhi_;
    float PFMETJERUpPt_;
    float PFMETJERUpPhi_;
    float PFMETJERDownPt_;
    float PFMETJERDownPhi_;
    float PFMETUnclusteredUpPt_;
    float PFMETUnclusteredUpPhi_;
    float PFMETUnclusteredDownPt_;
    float PFMETUnclusteredDownPhi_;    
    float PFMETJetResUpSmearPt_;
    float PFMETJetResUpSmearPhi_;
    float PFMETJetResDownSmearPt_;
    float PFMETJetResDownSmearPhi_;
    
    float CaloMET_ET_;
    float CaloMET_Pt_;
    float CaloMET_Phi_;

    float PFMETRaw_Pt_;          // uncorrected (raw) PF ptmiss
    float PFMETRaw_Phi_;
    float PFMET_significance_;   // pat::MET::metSignificance()
    float PuppiMET_Pt_;          // Type-1 PUPPI ptmiss
    float PuppiMET_Phi_;
    float PFMETNoMu_Pt_;         // |Type-1 PF ptmiss + sum of PF-muon pT|
    float PFMETNoMu_Phi_;
    float PFMHTNoMu_Pt_;         // |-sum jet pT*(1 - muon energy fraction)|, tight-ID jets pT > 20, |eta| < 5
    float PFMHTNoMu_Phi_;
    // (the *_Phi_ members above are written to the full tree only, not the slim tree)

    // Pileup density
    float rho_;

    // PV information
    float PV_x_;
    float PV_y_;
    float PV_z_;
    int numPV_;

    // Electron-positron vertices
    int nvtx_;
    vector<std::string> vtx_type_;
    vector<float> vtx_recoVtxVxy_;
    vector<float> vtx_recoVtxSigmaVxy_;
    vector<float> vtx_recoVtxVx_;
    vector<float> vtx_recoVtxVy_;
    vector<float> vtx_recoVtxVz_;
    vector<float> vtx_recoVtxReducedChi2_;
    vector<float> vtx_prob_;
    vector<float> vtx_recoVtxDr_;
    vector<int> vtx_recoVtxSign_;
    vector<float> vtx_minDxy_;
    vector<bool> vtx_sharedSC_;
    vector<bool> vtx_sharedSeed_;
    vector<float> vtx_dPtRel_;
    vector<float> vtx_dDxy_;
    vector<float> vtx_dDz_;
    vector<bool> vtx_sharedCtf_;
    vector<float> vtx_e1_ctfGsfOverlap_;
    vector<float> vtx_e2_ctfGsfOverlap_;
    vector<float> vtx_METdPhi_;
    vector<float> vtx_ll_pt_;
    vector<float> vtx_ll_eta_;
    vector<float> vtx_ll_phi_;
    vector<float> vtx_ll_e_;
    vector<float> vtx_ll_m_;
    vector<float> vtx_ll_px_;
    vector<float> vtx_ll_py_;
    vector<float> vtx_ll_pz_;
    vector<float> vtx_refit_m_;
    vector<float> vtx_refit_pt_;
    vector<float> vtx_refit_eta_;
    vector<float> vtx_refit_phi_;
    vector<float> vtx_refit_dr_;
    vector<bool> vtx_isMatched_;
    vector<int> vtx_matchSign_;
    vector<vector<float> > vtx_dRtoJets_;
    vector<vector<float> > vtx_dPhiToJets_;

    vector<std::string> vtx_e1_type_;
    vector<int> vtx_e1_idx_;
    vector<bool> vtx_e1_isMatched_;
    vector<int> vtx_e1_matchType_;
    vector<float> vtx_e1_refitDxy_;
    vector<float> vtx_e1_refitDxyErr_;
    vector<float> vtx_e1_refitDz_;
    vector<float> vtx_e1_refitDzErr_;
    vector<float> vtx_e1_refitChi2_;

    vector<std::string> vtx_e2_type_;
    vector<int> vtx_e2_idx_;
    vector<bool> vtx_e2_isMatched_;
    vector<int> vtx_e2_matchType_;
    vector<float> vtx_e2_refitDxy_;
    vector<float> vtx_e2_refitDxyErr_;
    vector<float> vtx_e2_refitDz_;
    vector<float> vtx_e2_refitDzErr_;
    vector<float> vtx_e2_refitChi2_;

    // LowPt-only Electron-positron vertices
    int nlptvtx_;
    vector<std::string> lptvtx_type_;
    vector<float> lptvtx_recoVtxVxy_;
    vector<float> lptvtx_recoVtxSigmaVxy_;
    vector<float> lptvtx_recoVtxVx_;
    vector<float> lptvtx_recoVtxVy_;
    vector<float> lptvtx_recoVtxVz_;
    vector<float> lptvtx_recoVtxReducedChi2_;
    vector<float> lptvtx_prob_;
    vector<float> lptvtx_recoVtxDr_;
    vector<int> lptvtx_recoVtxSign_;
    vector<float> lptvtx_minDxy_;
    vector<bool> lptvtx_sharedSC_;
    vector<bool> lptvtx_sharedSeed_;
    vector<float> lptvtx_dPtRel_;
    vector<float> lptvtx_dDxy_;
    vector<float> lptvtx_dDz_;
    vector<bool> lptvtx_sharedCtf_;
    vector<float> lptvtx_e1_ctfGsfOverlap_;
    vector<float> lptvtx_e2_ctfGsfOverlap_;
    vector<float> lptvtx_METdPhi_;
    vector<float> lptvtx_ll_pt_;
    vector<float> lptvtx_ll_eta_;
    vector<float> lptvtx_ll_phi_;
    vector<float> lptvtx_ll_e_;
    vector<float> lptvtx_ll_m_;
    vector<float> lptvtx_ll_px_;
    vector<float> lptvtx_ll_py_;
    vector<float> lptvtx_ll_pz_;
    vector<float> lptvtx_refit_m_;
    vector<float> lptvtx_refit_pt_;
    vector<float> lptvtx_refit_eta_;
    vector<float> lptvtx_refit_phi_;
    vector<float> lptvtx_refit_dr_;
    vector<bool> lptvtx_isMatched_;
    vector<int> lptvtx_matchSign_;
    vector<vector<float> > lptvtx_dRtoJets_;
    vector<vector<float> > lptvtx_dPhiToJets_;

    vector<std::string> lptvtx_e1_type_;
    vector<int> lptvtx_e1_idx_;
    vector<bool> lptvtx_e1_isMatched_;
    vector<int> lptvtx_e1_matchType_;
    vector<float> lptvtx_e1_refitDxy_;
    vector<float> lptvtx_e1_refitDxyErr_;
    vector<float> lptvtx_e1_refitDz_;
    vector<float> lptvtx_e1_refitDzErr_;
    vector<float> lptvtx_e1_refitChi2_;

    vector<std::string> lptvtx_e2_type_;
    vector<int> lptvtx_e2_idx_;
    vector<bool> lptvtx_e2_isMatched_;
    vector<int> lptvtx_e2_matchType_;
    vector<float> lptvtx_e2_refitDxy_;
    vector<float> lptvtx_e2_refitDxyErr_;
    vector<float> lptvtx_e2_refitDz_;
    vector<float> lptvtx_e2_refitDzErr_;
    vector<float> lptvtx_e2_refitChi2_;

    // Dimuon pair candidates, fixed vertexing component and signal truth labels (AODSkimmer/plugins/MuMuVtx.h).
    int mumuvtxAvailable_;
    int nmumuvtx_;
    vector<int> mumuvtx_m1_idx_, mumuvtx_m2_idx_, mumuvtx_m1_typ_, mumuvtx_m2_typ_;
    vector<int> mumuvtx_m1_charge_, mumuvtx_m2_charge_, mumuvtx_status_, mumuvtx_pcaOK_;
    vector<float> mumuvtx_chi2_, mumuvtx_ndof_, mumuvtx_prob_, mumuvtx_vx_, mumuvtx_vy_, mumuvtx_vz_;
    vector<float> mumuvtx_lxyBS_, mumuvtx_mass_, mumuvtx_pcaDR_, mumuvtx_pcaMuMuPt_, mumuvtx_pcaMuMuPhi_;
    vector<float> mumuvtx_m1_pcaPt_, mumuvtx_m1_pcaEta_, mumuvtx_m1_pcaPhi_;
    vector<float> mumuvtx_m2_pcaPt_, mumuvtx_m2_pcaEta_, mumuvtx_m2_pcaPhi_;
    vector<int> recoDisplacedMuonFixedComp_, recoDisplacedMuonMumusigIdx_;
    vector<int> recoDisplacedMuonInnerTrackIdPass_, recoDisplacedMuonOuterTrackIdPass_, recoDisplacedMuonGlobalTrackIdPass_;
    vector<int> recoDisplacedMuonInnerTrackInEta_, recoDisplacedMuonOuterTrackInEta_, recoDisplacedMuonGlobalTrackInEta_;
    int nmumusig_;
    vector<int> mumusig_genIdx_, mumusig_charge_, mumusig_accepted_;
    int mumusigTwoAcc_;

protected:
    struct FlatP4Vector {
        const vector<math::XYZTLorentzVector>* p4;
        vector<float> pt, eta, phi, mass;
    };
    struct FlatP4Scalar {
        const math::XYZTLorentzVector* p4;
        float pt, eta, phi, mass;
    };
    std::deque<FlatP4Vector> flatP4Vectors_;  // deque: stable addresses for TTree branches
    std::deque<FlatP4Scalar> flatP4Scalars_;
    // Branch the p4 outside the collection prefix ("X_y_p4" -> "XYP4") and its flat components inside it:
    // "X_p4" -> X_pt, X_eta, X_phi, X_mass; "XP4" -> XPt, XEta, XPhi, XMass. flat = false: p4 only.
    void branchP4(const std::string& name, vector<math::XYZTLorentzVector>* p4, bool flat = true);
    void branchP4(const std::string& name, math::XYZTLorentzVector* p4, bool flat = true);
    TTree * outT;
    // Slim, all-events tree (background only; see CreateSlimTreeBranches)
    TTree * outT_slim;

};


#endif
