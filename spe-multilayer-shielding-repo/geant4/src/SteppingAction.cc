#include "SteppingAction.hh"
#include "EventAction.hh"
#include "RunAction.hh"

#include "G4Step.hh"
#include "G4Track.hh"
#include "G4SystemOfUnits.hh"
#include <cstdlib>

SteppingAction::SteppingAction(EventAction* eventAction)
    : fEventAction(eventAction) {}

void SteppingAction::UserSteppingAction(const G4Step* step)
{
    auto* prePV = step->GetPreStepPoint()->GetPhysicalVolume();
    auto* postPV = step->GetPostStepPoint()->GetPhysicalVolume();
    if (!prePV) return;

    // 팬텀 복합체 = "Phantom" + 전면 깊이빈 "DepthBinN" (있을 때만 생성됨)
    auto isPh = [](const G4VPhysicalVolume* pv) {
        if (!pv) return false;
        const auto& n = pv->GetName();
        return n == "Phantom" || n.rfind("DepthBin", 0) == 0;
    };

    const bool inPhantom = isPh(prePV);
    if (inPhantom) {
        // 1차입자(ParentID==0) 기여 vs 2차 생성입자 기여 분리 — Vafapour식 분석용
        bool fromPrimary = step->GetTrack()->GetParentID() == 0;
        double edep = step->GetTotalEnergyDeposit() / CLHEP::MeV;
        fEventAction->AddEdep(edep, fromPrimary);
        const auto& n = prePV->GetName();
        if (n.rfind("DepthBin", 0) == 0)
            fEventAction->AddEdepDepthBin(std::atoi(n.c_str() + 8), edep);
        return;
    }

    // 팬텀으로 진입하는 입자 tally (pre가 팬텀 밖일 때만 — DepthBin↔Phantom 내부 통과 제외)
    if (isPh(postPV)) {
        auto* track = step->GetTrack();
        const auto& pname = track->GetDefinition()->GetParticleName();
        if (pname == "proton") {
            if (track->GetParentID() == 0) {
                // 진단: 1차 양성자의 팬텀 진입 (적중) — 진입 에너지 기록
                fEventAction->MarkPrimaryHit(
                    step->GetPostStepPoint()->GetKineticEnergy()
                        / CLHEP::MeV);
            } else {
                fEventAction->GetRunAction()->AddSecondaryProton(
                    track->GetKineticEnergy() / CLHEP::MeV);
            }
        } else if (pname == "neutron" || pname == "gamma") {
            fEventAction->GetRunAction()->AddSecondary(
                pname, track->GetKineticEnergy() / CLHEP::MeV);
        }
    }
}
