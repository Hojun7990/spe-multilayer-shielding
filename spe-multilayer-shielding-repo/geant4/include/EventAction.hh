#ifndef EventAction_h
#define EventAction_h 1

#include "G4UserEventAction.hh"
#include <map>

class RunAction;

// 이벤트별 팬텀 에너지 적분량을 모아 RunAction의 통계에 전달
// + T15 진단: 발사 cosθ, 팬텀 진입 1차 양성자 여부·진입 에너지
class EventAction : public G4UserEventAction
{
  public:
    EventAction(RunAction* runAction);
    void BeginOfEventAction(const G4Event*) override;
    void EndOfEventAction(const G4Event*) override;

    void AddEdep(double e, bool fromPrimary) {
        fEdep += e;
        if (fromPrimary) fEdepPrim += e; else fEdepSec += e;
    }
    // 팬텀 전면 깊이빈(DepthBinN) 내 침적 — 깊이 선량용 (빈 번호별)
    void AddEdepDepthBin(int bin, double e) { fEdepDepth[bin] += e; }
    const std::map<int, double>& EdepDepthBins() const {
        return fEdepDepth;
    }
    // 1차 양성자가 팬텀에 처음 진입한 순간 호출 (재진입 무시)
    void MarkPrimaryHit(double ekin_MeV) {
        if (!fPrimHit) { fPrimHit = true; fPrimEntryE = ekin_MeV; }
    }
    RunAction* GetRunAction() const { return fRunAction; }

  private:
    RunAction* fRunAction;
    double fEdep = 0.0;
    double fEdepPrim = 0.0;   // 1차입자(및 그 직계)의 기여
    double fEdepSec = 0.0;    // 2차 생성입자의 기여
    bool   fPrimHit = false;  // 1차 양성자 팬텀 진입 여부
    double fPrimEntryE = 0.0; // 진입 순간 운동에너지 [MeV]
    double fLaunchCos = 0.0;  // 1차 입자 발사 방향의 z성분 (cosθ)
    std::map<int, double> fEdepDepth;  // DepthBinN 별 침적 [MeV]
};

#endif
