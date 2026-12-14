#ifndef RunAction_h
#define RunAction_h 1

#include "G4UserRunAction.hh"
#include <string>
#include <map>
#include <utility>

// Run 단위 스코어링 + 결과 CSV 출력
// 출력: dose[Gy]/primary, 팬텀 진입 중성자·감마 수/에너지 (per primary)
// + T15 진단: 발사 cosθ 분포, 1차 양성자 팬텀 적중, 적중당 침적·진입 에너지
class RunAction : public G4UserRunAction
{
  public:
    RunAction();
    ~RunAction() override = default;

    void BeginOfRunAction(const G4Run*) override;
    void EndOfRunAction(const G4Run*) override;

    void AddEdep(double edep_MeV, double prim_MeV, double sec_MeV);
    void AddEdepDepthBin(int bin, double edep_MeV);  // DepthBinN 침적
    void AddSecondary(const std::string& name,  // 팬텀 진입 2차입자
                      double ekin_MeV);
    void AddSecondaryProton(double ekin_MeV);   // 팬텀 진입 2차 양성자

    // ---- T15 진단 스코어러 ----
    void AddLaunchCosTheta(double costheta);        // 1차 입자 발사 cosθ
    void AddPrimaryHit(double entryE_MeV,           // 팬텀 진입 1차 양성자
                       double launchCos,
                       double edepTot_MeV,          // 해당 이벤트 팬텀 총 edep
                       double edepPrim_MeV);        // 그 중 1차입자 기여분

    void SetTag(const std::string& t) { fTag = t; }
    void SetOutFile(const std::string& f) { fOutFile = f; }

  private:
    std::string fTag = "run";
    std::string fOutFile = "results_g4.csv";

    long fNEvents = 0;
    double fSumEdep = 0.0;    // MeV
    double fSumEdep2 = 0.0;   // MeV^2 (통계오차용)
    double fSumEdepPrim = 0.0;  // 1차입자 기여분
    double fSumEdepSec = 0.0;   // 2차 생성입자 기여분
    long fNNeutron = 0;
    long fNGamma = 0;
    double fSumNeutronE = 0.0;
    double fSumGammaE = 0.0;
    long fNSecProton = 0;
    double fSumSecProtonE = 0.0;
    // DepthBinN 별 (합, 제곱합) [MeV] — 깊이 선량 출력용
    std::map<int, std::pair<double, double>> fDepthSum;

    // ---- T15 진단 ----
    static const int kNCosBin = 40;             // cosθ ∈ [0,1] 균등 40빈
    static const int kNEnBin = 60;              // 진입E ∈ [1,1e5] MeV 로그 60빈
    long fNLaunch = 0;
    long fNBackward = 0;                        // cosθ ≤ 0 (차폐 반대 방향)
    double fSumCos = 0.0;
    long fCosHist[kNCosBin] = {};               // 전체 발사 cosθ
    long fNPrimHit = 0;                         // 팬텀 진입 1차 양성자 이벤트 수
    double fSumEntryE = 0.0;                    // Σ 진입 운동에너지 [MeV]
    double fSumEdepHit = 0.0;                   // Σ 적중 이벤트 팬텀 edep
    double fSumEdepHit2 = 0.0;                  // 표준오차용
    double fSumEdepHitPrim = 0.0;               // Σ 적중 이벤트의 1차 기여 edep
    double fSumHitCos = 0.0;                    // 적중 입자들의 발사 cosθ 합
    long fCosHitHist[kNCosBin] = {};            // 적중 입자의 발사 cosθ 분포
    long fEnHist[kNEnBin] = {};                 // 적중 입자 진입E 분포

    class G4GenericMessenger* fMessenger;
};

#endif
