# Material-Family Selection and Layer Arrangement in Multilayer SPE Shielding

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
<!-- Replace with your Zenodo badge after creating the v1.0.0 release:
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
-->

This repository contains the Geant4 simulation application, macro generators, SHA-256 sealed pre-registration criteria, run manifests (including random seeds), simulation output summaries, OLTARIS cross-verification inputs/outputs, analysis scripts, and figure scripts accompanying the manuscript:

> **Hojun Hwang and Hongsuk Park**, *"Material-Family Selection and Layer Arrangement in Multilayer SPE Shielding — Equivalence Verification in Spectral-Hardness Space"* (태양입자사건 다층 차폐의 계열 선택과 배치 최적화 효과 – 스펙트럼 경도 공간에서의 동등성 검증 –), *Journal of Aerospace System Engineering (JASE)*, 2026.

---

## 1. Repository Structure

```text
.
├── geant4/
│   ├── CMakeLists.txt              # CMake build definition (C++17, Geant4 11.2.2)
│   ├── shielding.cc                # Main executable (PHYSLIST env var selectable)
│   ├── include/, src/              # DetectorConstruction, PrimaryGeneratorAction, Run/Event/SteppingAction
│   ├── config/layers/              # 170 multilayer areal-density definitions (Al, HDPE, LiH, B4C, W)
│   ├── macros_examples/            # Representative GPS, smoke, cos-law, slab, and stratified macros
│   ├── job_pbs_*.sh                # PBS Pro build & array job templates
│   ├── results_g4*.csv             # Geant4 dose & diagnostic outputs (T17, T17b/x, T17c, T18e/s/sm/x)
│   ├── result_T18vHLF/             # Energy-stratified independent 10-replicate outputs (T18vF/L/H)
│   └── archive-*/                  # T15/T16/T16b OLTARIS matched-depth & angular comparison outputs
├── t17/
│   ├── T17_판정기준.md             # SHA-256 sealed pre-registration criteria (exact bytes preserved)
│   ├── T17_설계.md                 # Pre-registered verification cell design
│   └── *.csv                       # Run manifests, random seeds, Stage 1/TOST/family/depth summaries
├── t18/
│   └── *.csv                       # T18 physics-list, 3-layer control, and T18v stratified manifests & cuts
├── oltaris/                        # GLE05/GLE10 Band spectra and OLTARIS comparison tables
├── config/experiment.json          # Master experiment matrix definition
├── data/                           # Historical SPE Band parameters, validation refs, NIST PSTAR tables
├── results/spectra/                # Pre-generated Band-function proton spectra (anchors & 72-point grid)
├── scripts/                        # Spectrum/macro generators, statistical analyses, and figure generator
├── CHECKSUMS.sha256                # SHA-256 checksums for sealed pre-registration files
├── CITATION.cff                    # Citation metadata (auto-parsed by Zenodo)
├── requirements.txt                # Python dependencies
└── LICENSE                         # MIT License
```

> **Note on bulk `.mac` files:** The 18,000+ auto-generated Geant4 macro files are omitted from version control to keep the repository lightweight. Every macro can be deterministically regenerated from the included scripts (`scripts/band_spectrum.py`, `scripts/spectrum2gps.py`, `scripts/gen_campaign.py`, `scripts/gen_t16.py`, `scripts/gen_t16ext.py`, `scripts/stepB30_t17_design.py`, `scripts/stepB36_t17_stage2_posthoc.py`, `scripts/stepB38_t17c.py`, `scripts/stepC02_t18_design.py`, `scripts/stepC03_t18v_stratified.py`), and representative examples are included in `geant4/macros_examples/`.

---

## 2. Pre-Registration Hash Verification

The decision criteria file `t17/T17_판정기준.md` was sealed prior to submitting the confirmatory runs. Its exact byte sequence (CRLF line endings) is preserved via `.gitattributes` (`-text`) and matches the SHA-256 hash reported in the manuscript:

```text
DA1C4CD0C736A0360CC1BE744E76D71DD2E8EB66E4EBFE2DA11E535422885239  t17/T17_판정기준.md
```

Verify locally:
- **Linux / macOS:**
  ```bash
  sha256sum -c CHECKSUMS.sha256
  ```
- **Windows (PowerShell):**
  ```powershell
  Get-FileHash t17\T17_판정기준.md -Algorithm SHA256
  ```

---

## 3. Reproducing Analysis & Manuscript Figures (Python)

### Environment Setup

Python 3.10+ is recommended:

```bash
pip install -r requirements.txt
```

### Verification & Analysis Commands

Run from the repository root:

| Study Component | Command | Key Outputs / Manuscript Claims |
|---|---|---|
| OLTARIS matched-depth verification (T16b) | `python scripts/stepB34_t16b_depth.py` | 6-condition `OLTARIS / Geant4 (0–1 mm)` ratio `+0.7%` to `+7.8%` (median `1.053`), 4 m² lateral leakage control |
| OLTARIS Protocol B summary | `python scripts/stepB33_protocolB_v3.py` | Updates `oltaris/protocolB_result_v3.csv` |
| Pre-registered 618-run screening (T17) | `python scripts/stepB31_t17_analysis.py geant4` | Cell-by-cell pre-registered criteria & diagnostics (`meanLaunchCos`, `n_backward = 0`) |
| 10-replicate TOST & family gains (T17b) | `python scripts/stepB37_t17x_analysis.py` | Family gain `13–44%` and T17b TOST sensitivity (`t17/t17b_tost.csv`) |
| High-replicate confirmation (T17c) | `python scripts/stepB39_t17c.py` | 2-replicate vs. 10-replicate standard-error comparison (`Cell 5`) |
| 3-physics-list & 3-layer control (T18x / T18s) | `python scripts/stepC04_t18x_t18s_analyze.py` | BIC / BERT / INCLXX max spread `8.76% < δ = 10%`; hydrogen-rich 3-layer penalty `+9.2%` to `+55.7%` |
| Energy-stratified independent TOST (T18v) | `python scripts/stepC05_t18v_analyze.py` | `E ≤ 49.53 MeV` contribution `< 0.3%`; 10/10 cells equivalent below `δ = 10%` (max 90% UB `7.95%`); high-Z inner penalty `+8.8%` to `+41.7%` |
| Full audit extraction | `python scripts/stepC01_audit_extract.py` | Cross-checks all T17/T17b/T17c metrics |
| Manuscript Figures 1–5 (600 DPI) | `python scripts/make_figures_v3.py` | Generates `figures/Fig1_geometry_grid_v3.png` through `Fig5_procedure_v3.png` |

---

## 4. Building & Running the Geant4 Simulation

### Requirements
- **Geant4 11.2.2** (tested on Linux with GCC 10.2.0 and CMake 3.16+)
- Reference physics lists used: `QGSP_BIC_HP` (default), `QGSP_BERT_HP`, `QGSP_INCLXX_HP`, `FTFP_BERT_HP`

### Build

```bash
cd geant4
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)
```

### Run (Single Case / Physics List Selection)

```bash
# Default physics list (QGSP_BIC_HP)
cd geant4
./build/shielding macros_examples/run_smoke.mac

# Alternative reference physics list via PHYSLIST environment variable
PHYSLIST=QGSP_INCLXX_HP ./build/shielding macros_examples/T18pB_run_T18pB-00001.mac
```

For HPC batch execution on PBS Pro clusters, see `geant4/job_pbs_single.sh` and `geant4/job_pbs_array.sh`.

---

## 5. Citation & License

- **License:** Released under the [MIT License](LICENSE).
- **Citation:** See [`CITATION.cff`](CITATION.cff). Once archived on Zenodo, please cite the specific version DOI associated with the manuscript:
  > H. Hwang and H. Park, "Geant4 simulation and analysis code for material-family selection and layer arrangement in multilayer SPE shielding (v1.0.0)," Zenodo, 2026. https://doi.org/10.5281/zenodo.XXXXXXX

---

## 요약 (Korean Summary)

본 저장소는 한국항공우주시스템공학회지(JASE) 투고 원고 *「태양입자사건 다층 차폐의 계열 선택과 배치 최적화 효과 – 스펙트럼 경도 공간에서의 동등성 검증 –」*의 재현을 위한 Geant4 11.2.2 시뮬레이션 코드, 매크로 생성기, SHA-256 봉인 사전 등록 판정 기준(`t17/T17_판정기준.md`), 런 목록(난수 시드 포함), 시뮬레이션 결과 및 진단 CSV, OLTARIS 비교 자료, 통계 분석 및 그림 생성 스크립트를 포함합니다.
