#include "RunAction.hh"
#include "DetectorConstruction.hh"

#include "G4Run.hh"
#include "G4RunManager.hh"
#include "G4GenericMessenger.hh"
#include "G4SystemOfUnits.hh"

#include <fstream>
#include <iomanip>
#include <cmath>

RunAction::RunAction()
{
    fMessenger = new G4GenericMessenger(this, "/shielding/out/",
                                      "Output control");
    fMessenger->DeclareProperty("tag", fTag, "Run tag for output row");
    fMessenger->DeclareProperty("file", fOutFile, "Output CSV path");
}

void RunAction::AddEdep(double edep_MeV, double prim_MeV, double sec_MeV)
{
    fSumEdep += edep_MeV;
    fSumEdep2 += edep_MeV * edep_MeV;
    fSumEdepPrim += prim_MeV;
    fSumEdepSec += sec_MeV;
}

void RunAction::AddEdepDepthBin(int bin, double edep_MeV)
{
    auto& s = fDepthSum[bin];
    s.first += edep_MeV;
    s.second += edep_MeV * edep_MeV;
}

void RunAction::AddSecondary(const std::string& name, double ekin_MeV)
{
    if (name == "neutron") { fNNeutron++; fSumNeutronE += ekin_MeV; }
    else if (name == "gamma") { fNGamma++; fSumGammaE += ekin_MeV; }
}

void RunAction::AddSecondaryProton(double ekin_MeV)
{
    fNSecProton++;
    fSumSecProtonE += ekin_MeV;
}

void RunAction::AddLaunchCosTheta(double c)
{
    ++fNLaunch;
    fSumCos += c;
    if (c <= 0.0) ++fNBackward;
    int b = static_cast<int>(c * kNCosBin);
    if (b < 0) b = 0; else if (b >= kNCosBin) b = kNCosBin - 1;
    ++fCosHist[b];
}

void RunAction::AddPrimaryHit(double entryE_MeV, double launchCos,
                              double edepTot_MeV, double edepPrim_MeV)
{
    ++fNPrimHit;
    fSumEntryE += entryE_MeV;
    fSumEdepHit += edepTot_MeV;
    fSumEdepHit2 += edepTot_MeV * edepTot_MeV;
    fSumEdepHitPrim += edepPrim_MeV;
    fSumHitCos += launchCos;

    int b = static_cast<int>(launchCos * kNCosBin);
    if (b < 0) b = 0; else if (b >= kNCosBin) b = kNCosBin - 1;
    ++fCosHitHist[b];

    // 진입 에너지 로그 빈: 1 MeV–100 GeV (log10 0–5)
    double le = std::log10(std::max(entryE_MeV, 1.0));
    int e = static_cast<int>(le / 5.0 * kNEnBin);
    if (e < 0) e = 0; else if (e >= kNEnBin) e = kNEnBin - 1;
    ++fEnHist[e];
}

void RunAction::BeginOfRunAction(const G4Run*)
{
    fNEvents = 0;
    fSumEdep = fSumEdep2 = fSumEdepPrim = fSumEdepSec = 0.0;
    fNNeutron = fNGamma = 0;
    fSumNeutronE = fSumGammaE = 0.0;
    fNSecProton = 0;
    fSumSecProtonE = 0.0;
    fDepthSum.clear();
    fNLaunch = fNBackward = 0;
    fSumCos = 0.0;
    fNPrimHit = 0;
    fSumEntryE = fSumEdepHit = fSumEdepHit2 = fSumEdepHitPrim = 0.0;
    fSumHitCos = 0.0;
    for (int i = 0; i < kNCosBin; ++i) { fCosHist[i] = fCosHitHist[i] = 0; }
    for (int i = 0; i < kNEnBin; ++i) fEnHist[i] = 0;
}

void RunAction::EndOfRunAction(const G4Run* run)
{
    fNEvents = run->GetNumberOfEvent();
    if (fNEvents == 0) return;

    auto* det = static_cast<const DetectorConstruction*>(
        G4RunManager::GetRunManager()->GetUserDetectorConstruction());
    double massKg = det->GetPhantomMassKg();

    double meanEdep = fSumEdep / fNEvents;                       // MeV/primary
    double var = fSumEdep2 / fNEvents - meanEdep * meanEdep;
    double sigmaEdep = (fNEvents > 1)
        ? std::sqrt(std::max(var, 0.0) / (fNEvents - 1)) : 0.0;  // 표준오차
    double doseGy = meanEdep * 1.602176634e-13 / massKg;         // Gy/primary
    double doseGyErr = sigmaEdep * 1.602176634e-13 / massKg;

    // 헤더가 없으면 작성
    std::ifstream chk(fOutFile);
    bool needHeader = !chk.good() || chk.peek() == std::ifstream::traits_type::eof();
    chk.close();

    std::ofstream out(fOutFile, std::ios::app);
    if (needHeader) {
        out << "tag,layerFile,areal_gcm2,nEvents,"
               "edep_MeV_per_primary,edep_sigma,"
               "edep_primary_MeV,edep_secondary_MeV,"
               "dose_Gy_per_primary,dose_Gy_sigma,"
               "n_neutron_per_primary,mean_neutron_E_MeV,"
               "n_gamma_per_primary,mean_gamma_E_MeV\n";
    }
    out << fTag << "," << det->GetLayerFile() << ","
        << det->GetTotalArealDensity() << "," << fNEvents << ","
        << std::setprecision(6) << std::scientific
        << meanEdep << "," << sigmaEdep << ","
        << fSumEdepPrim / fNEvents << ","
        << fSumEdepSec / fNEvents << ","
        << doseGy << "," << doseGyErr << ","
        << (double)fNNeutron / fNEvents << ","
        << (fNNeutron ? fSumNeutronE / fNNeutron : 0.0) << ","
        << (double)fNGamma / fNEvents << ","
        << (fNGamma ? fSumGammaE / fNGamma : 0.0) << "\n";

    G4cout << "[shielding] dose/primary = " << doseGy << " +- "
           << doseGyErr << " Gy ; neutrons/primary = "
           << (double)fNNeutron / fNEvents << G4endl;

    // ================= T15 진단 출력 =================
    // <file>_diag.csv: 발사각·적중 통계 한 행
    std::string diag = fOutFile;
    {
        auto dot = diag.find_last_of('.');
        if (dot == std::string::npos) diag += "_diag.csv";
        else diag = diag.substr(0, dot) + "_diag" + diag.substr(dot);
    }
    std::ifstream dchk(diag);
    bool dNeedHeader = !dchk.good() ||
        dchk.peek() == std::ifstream::traits_type::eof();
    dchk.close();
    std::ofstream dout(diag, std::ios::app);
    if (dNeedHeader) {
        dout << "tag,nEvents,mean_launch_cos,n_backward,"
                "n_prim_hit,hit_frac,mean_entryE_MeV,"
                "edep_per_hit_tot_MeV,edep_per_hit_tot_sigma,"
                "edep_per_hit_prim_MeV,mean_hit_launch_cos,"
                "n_sec_proton,mean_sec_proton_E_MeV\n";
    }
    double meanCos = fNLaunch ? fSumCos / fNLaunch : 0.0;
    double hitFrac = fNEvents ? (double)fNPrimHit / fNEvents : 0.0;
    double meanEntryE = fNPrimHit ? fSumEntryE / fNPrimHit : 0.0;
    double edepHit = fNPrimHit ? fSumEdepHit / fNPrimHit : 0.0;
    double vHit = fNPrimHit ? fSumEdepHit2 / fNPrimHit - edepHit * edepHit : 0.0;
    double sigHit = (fNPrimHit > 1)
        ? std::sqrt(std::max(vHit, 0.0) / (fNPrimHit - 1)) : 0.0;
    double edepHitPrim = fNPrimHit ? fSumEdepHitPrim / fNPrimHit : 0.0;
    double meanHitCos = fNPrimHit ? fSumHitCos / fNPrimHit : 0.0;
    dout << fTag << "," << fNEvents << ","
         << std::setprecision(6) << std::scientific
         << meanCos << "," << fNBackward << ","
         << fNPrimHit << "," << hitFrac << "," << meanEntryE << ","
         << edepHit << "," << sigHit << "," << edepHitPrim << ","
         << meanHitCos << "," << fNSecProton << ","
         << (fNSecProton ? fSumSecProtonE / fNSecProton : 0.0) << "\n";

    // ============== 깊이빈 출력 (depthEdges/depthBin 활성 시) ==============
    // <file>_depth.csv: 팬텀 전면 기준 깊이 구간별 선량 한 행씩
    int nBins = det->GetDepthBinCount();
    if (nBins > 0) {
        std::string dep = fOutFile;
        auto dot = dep.find_last_of('.');
        if (dot == std::string::npos) dep += "_depth.csv";
        else dep = dep.substr(0, dot) + "_depth" + dep.substr(dot);
        std::ifstream fchk(dep);
        bool fNeedHeader = !fchk.good() ||
            fchk.peek() == std::ifstream::traits_type::eof();
        fchk.close();
        std::ofstream fout(dep, std::ios::app);
        if (fNeedHeader) {
            fout << "tag,bin,depth_lo_cm,depth_hi_cm,mass_kg,nEvents,"
                    "edep_MeV_per_primary,edep_sigma,"
                    "dose_Gy_per_primary,dose_Gy_sigma\n";
        }
        for (int i = 0; i < nBins; ++i) {
            double mBin = det->GetDepthBinMassKg(i);
            auto it = fDepthSum.find(i);
            double s1 = (it != fDepthSum.end()) ? it->second.first : 0.0;
            double s2 = (it != fDepthSum.end()) ? it->second.second : 0.0;
            double meanD = s1 / fNEvents;
            double vD = s2 / fNEvents - meanD * meanD;
            double sigD = (fNEvents > 1)
                ? std::sqrt(std::max(vD, 0.0) / (fNEvents - 1)) : 0.0;
            fout << fTag << "," << i << ","
                 << det->GetDepthBinLoCm(i) << ","
                 << det->GetDepthBinHiCm(i) << "," << mBin << ","
                 << fNEvents << ","
                 << std::setprecision(6) << std::scientific
                 << meanD << "," << sigD << ","
                 << meanD * 1.602176634e-13 / mBin << ","
                 << sigD * 1.602176634e-13 / mBin << "\n";
        }
        G4cout << "[shielding][depth] " << nBins
               << " depth bins written" << G4endl;
    }

    // hist_<tag>.csv: launch cosθ / hit cosθ / 진입E 히스토그램
    std::ofstream hout("hist_" + fTag + ".csv");
    hout << "hist,center,count\n";
    for (int i = 0; i < kNCosBin; ++i) {
        double c = (i + 0.5) / kNCosBin;
        hout << "launch_cos," << c << "," << fCosHist[i] << "\n"
             << "hit_cos," << c << "," << fCosHitHist[i] << "\n";
    }
    for (int i = 0; i < kNEnBin; ++i) {
        double le = (i + 0.5) * 5.0 / kNEnBin;   // log10(MeV) 중심
        hout << "entryE_MeV," << std::pow(10.0, le) << ","
             << fEnHist[i] << "\n";
    }

    G4cout << "[shielding][diag] primHits = " << fNPrimHit
           << " (" << hitFrac << ") meanLaunchCos = " << meanCos
           << " meanEntryE = " << meanEntryE << " MeV"
           << " edep/hit = " << edepHit << " MeV" << G4endl;
}
