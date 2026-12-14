#include "EventAction.hh"
#include "RunAction.hh"

#include "G4Event.hh"
#include "G4PrimaryVertex.hh"
#include "G4PrimaryParticle.hh"

EventAction::EventAction(RunAction* runAction) : fRunAction(runAction) {}

void EventAction::BeginOfEventAction(const G4Event* evt)
{
    fEdep = fEdepPrim = fEdepSec = 0.0;
    fEdepDepth.clear();
    fPrimHit = false;
    fPrimEntryE = 0.0;
    fLaunchCos = 0.0;

    // 진단: 1차 입자의 실제 발사 방향 z성분 (cosθ) 기록
    if (auto* pv = evt->GetPrimaryVertex()) {
        if (auto* pp = pv->GetPrimary()) {
            const G4ThreeVector& p = pp->GetMomentum();
            double mag = p.mag();
            fLaunchCos = (mag > 0.0) ? p.z() / mag : 0.0;
            fRunAction->AddLaunchCosTheta(fLaunchCos);
        }
    }
}

void EventAction::EndOfEventAction(const G4Event*)
{
    fRunAction->AddEdep(fEdep, fEdepPrim, fEdepSec);
    for (const auto& kv : fEdepDepth)
        fRunAction->AddEdepDepthBin(kv.first, kv.second);
    if (fPrimHit) {
        fRunAction->AddPrimaryHit(fPrimEntryE, fLaunchCos,
                                  fEdep, fEdepPrim);
    }
}
