#ifndef DetectorConstruction_h
#define DetectorConstruction_h 1

#include "G4VUserDetectorConstruction.hh"
#include "G4GenericMessenger.hh"
#include "G4SystemOfUnits.hh"
#include <memory>
#include <string>
#include <vector>

class G4LogicalVolume;
class G4Material;

// layers 파일: "재료이름 면밀도[g/cm2]" 한 줄씩 (바깥쪽→안쪽 순서)
// 사용 가능 재료: Al, HDPE, LiH, B4C, W, Water
// 팬텀: 차폐 뒤쪽의 물 구 (반지름 15 cm = ICRU sphere 근사)
class DetectorConstruction : public G4VUserDetectorConstruction
{
  public:
    DetectorConstruction();
    ~DetectorConstruction() override = default;

    G4VPhysicalVolume* Construct() override;

    G4LogicalVolume* GetPhantomLV() const { return fPhantomLV; }
    double GetTotalArealDensity() const { return fTotalAreal; }
    // 물 팬텀 전체 질량 [kg] (ρ=1 g/cm3). Construct에서 형상별로 계산·저장.
    double GetPhantomMassKg() const {
        if (fPhantomMassKg > 0.0) return fPhantomMassKg;
        double r_cm = fPhantomRadius / CLHEP::cm;
        return (4.0 / 3.0) * 3.14159265358979 * r_cm * r_cm * r_cm / 1000.0;
    }
    // 깊이빈(DepthBinN 볼륨) 정보 — 팬텀 전면 기준 깊이 구간별 스코어링
    int GetDepthBinCount() const { return (int)fBinMassKg.size(); }
    double GetDepthBinMassKg(int i) const {
        return (i >= 0 && i < (int)fBinMassKg.size()) ? fBinMassKg[i] : 0.0;
    }
    double GetDepthBinLoCm(int i) const { return fBinLoCm.at(i); }
    double GetDepthBinHiCm(int i) const { return fBinHiCm.at(i); }
    const std::string& GetLayerFile() const { return fLayerFile; }

  private:
    G4Material* MakeMaterial(const std::string& name);

    std::string fLayerFile = "layers.txt";
    G4double fGap = 10.0 * CLHEP::cm;      // 차폐-팬텀 간격
    G4double fPhantomRadius = 15.0 * CLHEP::cm;
    // 기하 정합 옵션: "sphere"(기본) | "slab"(30 cm 판 팬텀)
    std::string fPhantomShape = "sphere";
    G4double fSlabThickness = 30.0 * CLHEP::cm;
    G4double fSlabHalfXY = 0.5 * CLHEP::m;
    G4double fShieldHalfXY = 0.5 * CLHEP::m;  // 차폐 측면 반폭 (면적 스케일링용)
    // 깊이빈: depthEdges = 팬텀 전면 기준 경계 목록 [cm], 공백 구분
    // (예 "0.1 0.5 1 3 10 30" → DepthBin0..5). depthBin 은 단일 경계 단축키.
    std::string fDepthEdges = "";
    G4double fDepthBin = 0.0 * CLHEP::cm;
    G4LogicalVolume* fPhantomLV = nullptr;
    double fTotalAreal = 0.0;
    double fPhantomMassKg = -1.0;          // Construct에서 채움
    std::vector<double> fBinLoCm, fBinHiCm, fBinMassKg;
    std::unique_ptr<G4GenericMessenger> fMessenger;
};

#endif
