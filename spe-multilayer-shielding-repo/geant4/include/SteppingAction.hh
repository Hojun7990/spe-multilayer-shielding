#ifndef SteppingAction_h
#define SteppingAction_h 1

#include "G4UserSteppingAction.hh"

class EventAction;

// 1) 팬텀 내부 스텝의 에너지 적분 → 이벤트 edep
// 2) 바깥→팬텀 경계를 넘는 중성자/감마 → 2차입자 tally
class SteppingAction : public G4UserSteppingAction
{
  public:
    SteppingAction(EventAction* eventAction);
    void UserSteppingAction(const G4Step*) override;

  private:
    EventAction* fEventAction;
};

#endif
