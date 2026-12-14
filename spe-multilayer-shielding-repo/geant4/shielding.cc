// shielding.cc — 다층 차폐 slab + 물 팬텀 선량 시뮬레이션
// 사용법: ./shielding <macro.mac>   또는 인자 없이 인터랙티브
#include "G4RunManagerFactory.hh"
#include "G4PhysListFactory.hh"
#include "G4UImanager.hh"
#include "G4VisExecutive.hh"
#include "G4UIExecutive.hh"

#include "DetectorConstruction.hh"
#include "ActionInitialization.hh"

int main(int argc, char** argv)
{
    auto* runManager =
        G4RunManagerFactory::CreateRunManager(G4RunManagerType::Serial);

    runManager->SetUserInitialization(new DetectorConstruction());

    // 우주방사선 검증 문헌(Ivanchenko et al. 2017) 기준 물리 리스트.
    // 환경변수 PHYSLIST가 있으면 그 목록을 쓴다(민감도 검사용) — 없으면 QGSP_BIC_HP.
    G4PhysListFactory physFactory;
    const char* plEnv = getenv("PHYSLIST");
    const G4String plName = (plEnv && *plEnv) ? plEnv : "QGSP_BIC_HP";
    runManager->SetUserInitialization(
        physFactory.GetReferencePhysList(plName));
    G4cout << "[shielding] physics list = " << plName << G4endl;

    runManager->SetUserInitialization(new ActionInitialization());

    if (argc == 1) {
        auto* visManager = new G4VisExecutive;
        visManager->Initialize();
        auto* UIsession = new G4UIExecutive(argc, argv);
        UIsession->SessionStart();
        delete UIsession;
        delete visManager;
    } else {
        G4UImanager::GetUIpointer()->ApplyCommand(
            G4String("/control/execute ") + argv[1]);
    }

    delete runManager;
    return 0;
}
