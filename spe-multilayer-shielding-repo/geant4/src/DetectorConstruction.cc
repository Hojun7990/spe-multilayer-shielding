#include "DetectorConstruction.hh"

#include "G4NistManager.hh"
#include "G4Material.hh"
#include "G4Box.hh"
#include "G4Sphere.hh"
#include "G4LogicalVolume.hh"
#include "G4PVPlacement.hh"
#include "G4SystemOfUnits.hh"

#include <fstream>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <cmath>

DetectorConstruction::DetectorConstruction()
{
    fMessenger = std::make_unique<G4GenericMessenger>(
        this, "/shielding/", "Shielding setup");
    fMessenger->DeclareProperty("layerFile", fLayerFile,
        "Layer config file: '<material> <areal g/cm2>' per line, outer->inner");
    fMessenger->DeclarePropertyWithUnit("phantomRadius", "cm",
        fPhantomRadius, "Water phantom radius");
    fMessenger->DeclarePropertyWithUnit("gap", "cm",
        fGap, "Gap between shield and phantom");
    fMessenger->DeclareProperty("phantomShape", fPhantomShape,
        "Phantom shape: sphere (default) | slab");
    fMessenger->DeclarePropertyWithUnit("slabThickness", "cm",
        fSlabThickness, "Slab phantom thickness (shape=slab)");
    fMessenger->DeclarePropertyWithUnit("slabHalfXY", "cm",
        fSlabHalfXY, "Slab phantom half width (shape=slab)");
    fMessenger->DeclarePropertyWithUnit("shieldHalfXY", "cm",
        fShieldHalfXY, "Shield lateral half width (default 50 cm = 1 m2)");
    fMessenger->DeclarePropertyWithUnit("depthBin", "cm",
        fDepthBin, "Front depth-bin thickness for depth-dose scoring (0=off)");
    fMessenger->DeclareProperty("depthEdges", fDepthEdges,
        "Depth-bin edges [cm] from phantom front, colon-separated "
        "(e.g. \"0.1:0.5:1:3:10:30\"). Creates volumes DepthBin0..N-1.");
}

G4Material* DetectorConstruction::MakeMaterial(const std::string& name)
{
    auto* nist = G4NistManager::Instance();
    if (name == "Al")    return nist->FindOrBuildMaterial("G4_Al");
    if (name == "W")     return nist->FindOrBuildMaterial("G4_W");
    if (name == "Water") return nist->FindOrBuildMaterial("G4_WATER");
    if (name == "HDPE") {
        auto* mat = new G4Material("HDPE", 0.94 * g / cm3, 2);
        mat->AddElement(nist->FindOrBuildElement("C"), 2);
        mat->AddElement(nist->FindOrBuildElement("H"), 4);
        return mat;
    }
    if (name == "LiH") {
        auto* mat = new G4Material("LiH", 0.82 * g / cm3, 2);
        mat->AddElement(nist->FindOrBuildElement("Li"), 1);
        mat->AddElement(nist->FindOrBuildElement("H"), 1);
        return mat;
    }
    if (name == "B4C") {
        auto* mat = new G4Material("B4C", 2.52 * g / cm3, 2);
        mat->AddElement(nist->FindOrBuildElement("B"), 4);
        mat->AddElement(nist->FindOrBuildElement("C"), 1);
        return mat;
    }
    G4Exception("DetectorConstruction::MakeMaterial", "MAT01",
                FatalException, ("Unknown material: " + name).c_str());
    return nullptr;
}

G4VPhysicalVolume* DetectorConstruction::Construct()
{
    auto* nist = G4NistManager::Instance();
    auto* vacuum = nist->FindOrBuildMaterial("G4_Galactic");

    // 월드 (여유 크기)
    auto* worldS = new G4Box("World", 1.5 * m, 1.5 * m, 3.0 * m);
    auto* worldLV = new G4LogicalVolume(worldS, vacuum, "World");
    auto* worldPV = new G4PVPlacement(nullptr, {}, worldLV, "World",
                                      nullptr, false, 0);

    // ---- 차폐 다층 slab (1 m x 1 m, layers.txt 순서 = 바깥→안쪽) ----
    std::ifstream in(fLayerFile);
    if (!in)
        G4Exception("DetectorConstruction::Construct", "GEO01",
                    FatalException,
                    ("Cannot open layer file: " + fLayerFile).c_str());

    double z = 0.0;
    int ilayer = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string matName;
        double areal;  // g/cm2
        if (!(ls >> matName >> areal)) continue;
        auto* mat = MakeMaterial(matName);
        double thick = (areal / (mat->GetDensity() / (g / cm3))) * cm;
        auto* s = new G4Box("Shield" + std::to_string(ilayer),
                            fShieldHalfXY, fShieldHalfXY, thick / 2);
        auto* lv = new G4LogicalVolume(s, mat, "Shield" + std::to_string(ilayer));
        new G4PVPlacement(nullptr, G4ThreeVector(0, 0, z + thick / 2), lv,
                          "Shield" + std::to_string(ilayer), worldLV,
                          false, ilayer);
        z += thick;
        fTotalAreal += areal;
        ilayer++;
    }
    if (ilayer == 0)
        G4Exception("DetectorConstruction::Construct", "GEO02",
                    FatalException, "Layer file is empty");

    G4cout << "[shielding] " << ilayer << " layers, total areal = "
           << fTotalAreal << " g/cm2, physical = " << z / cm << " cm"
           << G4endl;

    // ---- 물 팬텀 ----
    // 기본: ICRU sphere 근사 (반지름 15 cm). phantomShape=slab 이면
    // 차폐와 동일 발자취의 물 판(두께 slabThickness) — OLTARIS식 판 기하.
    // 깊이빈: depthEdges(공백 구분 cm)와 depthBin(단일 경계)을 합친 경계 목록.
    // 전면 기준 깊이 구간마다 "DepthBinN" 볼륨 생성 → <file>_depth.csv 출력.
    auto* water = MakeMaterial("Water");
    const double rhoWater = 1.0 * g / cm3;
    auto massKg = [rhoWater](double vol_mm3) {
        return vol_mm3 / cm3 * (rhoWater / (g / cm3)) / 1000.0;
    };

    // 깊이 경계 [cm] 수집·정렬·중복제거
    std::vector<double> edges;
    {
        std::string tok = fDepthEdges;
        std::replace(tok.begin(), tok.end(), ':', ' ');
        std::replace(tok.begin(), tok.end(), ',', ' ');
        std::istringstream es(tok);
        double v;
        while (es >> v) edges.push_back(v);
        if (fDepthBin > 0.0) edges.push_back(fDepthBin / cm);
    }
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end(),
                            [](double a, double b) {
                                return std::abs(a - b) < 1e-9;
                            }),
                edges.end());

    if (fPhantomShape == "slab") {
        double T = fSlabThickness / cm, H = fSlabHalfXY;
        double zFront = z + fGap;
        fPhantomMassKg = 0.0;
        double prev = 0.0;
        int ib = 0;
        for (double e : edges) {
            if (e <= prev || e >= T) continue;   // 범위 밖·역순 방지
            auto* binS = new G4Box("DepthBin" + std::to_string(ib),
                                   H, H, (e - prev) / 2 * cm);
            auto* binLV = new G4LogicalVolume(
                binS, water, "DepthBin" + std::to_string(ib));
            new G4PVPlacement(nullptr,
                              G4ThreeVector(0, 0,
                                  zFront + (prev + e) / 2 * cm),
                              binLV, "DepthBin" + std::to_string(ib),
                              worldLV, false, ib);
            double m = massKg(binS->GetCubicVolume());
            fBinLoCm.push_back(prev); fBinHiCm.push_back(e);
            fBinMassKg.push_back(m);  fPhantomMassKg += m;
            G4cout << "[shielding] DepthBin" << ib << " " << prev << "-"
                   << e << " cm, mass = " << m << " kg" << G4endl;
            prev = e;  ib++;
        }
        double dCore = T - prev;
        if (dCore > 1e-6) {
            auto* slabS = new G4Box("Phantom", H, H, dCore / 2 * cm);
            fPhantomLV = new G4LogicalVolume(slabS, water, "Phantom");
            new G4PVPlacement(nullptr,
                              G4ThreeVector(0, 0,
                                  zFront + (prev + T) / 2 * cm),
                              fPhantomLV, "Phantom", worldLV, false, 0);
            fPhantomMassKg += massKg(slabS->GetCubicVolume());
        }
        G4cout << "[shielding] slab phantom " << 2 * H / cm << "x"
               << 2 * H / cm << "x" << T << " cm3, " << ib
               << " depth bins, mass = " << fPhantomMassKg << " kg"
               << G4endl;
    } else {
        double R = fPhantomRadius / cm;
        double zc = z + fGap + fPhantomRadius;
        fPhantomMassKg = 0.0;
        double prev = 0.0;
        int ib = 0;
        for (double e : edges) {
            if (e <= prev || e >= R) continue;
            auto* binS = new G4Sphere("DepthBin" + std::to_string(ib),
                                      (R - e) * cm, (R - prev) * cm,
                                      0, 360 * deg, 0, 180 * deg);
            auto* binLV = new G4LogicalVolume(
                binS, water, "DepthBin" + std::to_string(ib));
            new G4PVPlacement(nullptr, G4ThreeVector(0, 0, zc),
                              binLV, "DepthBin" + std::to_string(ib),
                              worldLV, false, ib);
            double m = massKg(binS->GetCubicVolume());
            fBinLoCm.push_back(prev); fBinHiCm.push_back(e);
            fBinMassKg.push_back(m);  fPhantomMassKg += m;
            G4cout << "[shielding] DepthBin" << ib << " " << prev << "-"
                   << e << " cm, mass = " << m << " kg" << G4endl;
            prev = e;  ib++;
        }
        double rCore = R - prev;
        if (rCore > 1e-6) {
            auto* phantomS = new G4Sphere("Phantom", 0, rCore * cm,
                                          0, 360 * deg, 0, 180 * deg);
            fPhantomLV = new G4LogicalVolume(phantomS, water, "Phantom");
            new G4PVPlacement(nullptr, G4ThreeVector(0, 0, zc),
                              fPhantomLV, "Phantom", worldLV, false, 0);
            fPhantomMassKg += massKg(phantomS->GetCubicVolume());
        }
        if (ib > 0)
            G4cout << "[shielding] sphere phantom R=" << R
                   << " cm, " << ib << " depth bins, mass = "
                   << fPhantomMassKg << " kg" << G4endl;
        else
            fPhantomMassKg = -1.0;   // 빈 없음 → GetPhantomMassKg 기본식 사용
    }

    return worldPV;
}
