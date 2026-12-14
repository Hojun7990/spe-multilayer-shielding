# -*- coding: utf-8 -*-
"""
gen_campaign.py — 전체 실험행렬 산출물 일괄 생성

config/experiment.json 정의대로:
  1) 층 구성 파일  -> geant4/config/layers/layers_*.txt
       단일재 5 + 2층 순열 50:50 (20) + 25:75/75:25 민감도 (40) + 3층 예제 (4)
  2) 스펙트럼 -> GPS 매크로 -> geant4/macros/gps/gps_*.mac
       (spectrum2gps.py 재사용)
  3) 실행 매크로 -> geant4/macros/runs/<tier>/run_*.mac
  4) 캠페인 매니페스트 -> config/campaign_manifest.csv
       각 행 = (스펙트럼 x 층구성), OLTARIS Band 입력 파라미터(J0,g1,g2,R0)
       와 GEANT4 매크로 경로를 함께 기록 -> 두 코드가 같은 행을 공유

tier 구성:
  T1: anchors(12) x [singles 5 + pairs50 20]      = 300  — 문헌 비교용
  T2: grid(72)    x [singles 5 + pairs50 20]      = 1800 — 전이 지도 본체
  T3: grid(72)    x pairs 민감도분할(40)           = 2880 — 두께비 민감도
  T4: anchors(12) x triples(4)                    = 48   — 3층 예비

실행 순서 (슈퍼컴): manifest 행 -> run_macro -> ./shielding run_macro
"""
import os
import sys
import json
import itertools
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from band_spectrum import (BandSpectrum, load_events, energy_to_rigidity,
                           export_spectrum)
from spectrum2gps import write_gps_macro
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = json.load(open(os.path.join(ROOT, "config", "experiment.json"),
                     encoding="utf-8"))

LAYER_DIR = os.path.join(ROOT, "geant4", "config", "layers")
GPS_DIR = os.path.join(ROOT, "geant4", "macros", "gps")
RUNS_DIR = os.path.join(ROOT, "geant4", "macros", "runs")
MANIFEST = os.path.join(ROOT, "config", "campaign_manifest.csv")

MATS = list(EXP["materials"].keys())              # Al HDPE LiH B4C W
AREAL = EXP["shielding"]["primary_areal_density_g_cm2"]   # 20
AREAL_SENS = [a for a in EXP["shielding"]["total_areal_density_g_cm2"]
              if a != AREAL]                          # [10, 30]

N_PRIMARIES = {"T1": 100000, "T2": 50000, "T3": 50000, "T4": 100000,
               "T5": 50000, "T6": 100000}


# ---------------------------------------------------------------------------
# 1) 층 구성
# ---------------------------------------------------------------------------
def gen_layer_configs():
    """{layer_name: [(material, areal_gcm2), ...]} 바깥->안쪽"""
    cfgs = {}

    # 단일재 기준선
    for m in MATS:
        cfgs[f"S_{m}"] = [(m, AREAL)]

    # 2층 순열 (A != B), 50:50 + 민감도 분할
    for a, b in itertools.permutations(MATS, 2):
        cfgs[f"P_{a}-{b}_5050"] = [(a, AREAL / 2), (b, AREAL / 2)]
        cfgs[f"P_{a}-{b}_2575"] = [(a, AREAL * 0.25), (b, AREAL * 0.75)]
        cfgs[f"P_{a}-{b}_7525"] = [(a, AREAL * 0.75), (b, AREAL * 0.25)]

    # 3층 예제 (experiment.json three_layer.examples, 균등분할)
    for tri in EXP["shielding"]["three_layer"]["examples"]:
        ms = tri.split("-")
        cfgs[f"T_{tri}"] = [(m, AREAL / len(ms)) for m in ms]

    # 면밀도 민감도 층 (A10_/A30_ 접두) — 단일재 + 2층 50:50만
    for ad in AREAL_SENS:
        for m in MATS:
            cfgs[f"A{ad}_S_{m}"] = [(m, ad)]
        for a, b in itertools.permutations(MATS, 2):
            cfgs[f"A{ad}_P_{a}-{b}_5050"] = [(a, ad / 2), (b, ad / 2)]

    for name, layers in cfgs.items():
        path = os.path.join(LAYER_DIR, f"layers_{name}.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("# material areal_g_cm2 (바깥 -> 안쪽)\n")
            for m, a in layers:
                f.write(f"{m} {a:.4f}\n")
    return cfgs


def layer_desc(layers):
    return "-".join(f"{m}({a:g})" for m, a in layers)


# ---------------------------------------------------------------------------
# 2) 스펙트럼 목록 + OLTARIS Band 파라미터
# ---------------------------------------------------------------------------
def load_spectra():
    """[(name, csv_path, J0, g1, g2, R0), ...] — anchors + grid"""
    specs = []

    # anchors: data/spe_band_params.csv (J0 실측 피팅값 그대로)
    df, events = load_events()
    for s in events.values():
        specs.append(("anchor", s.name,
                      os.path.join(ROOT, "results", "spectra", "anchors",
                                   f"{s.name}.csv"),
                      s.J0, s.g1, s.g2, s.R0))

    # grid: grid_summary.csv — J0는 F(>30MeV)=1e9 정규화 기준으로 재계산
    gsum = pd.read_csv(os.path.join(ROOT, "results", "spectra",
                                    "grid_summary.csv"))
    for _, r in gsum.iterrows():
        R0 = r["Rb_GV"] / (r["g2"] - r["g1"])
        spec = BandSpectrum(1.0, r["g1"], r["g2"], R0, name=r["name"])
        spec = spec.normalized_to(30.0, 1.0e9)
        specs.append(("grid", r["name"],
                      os.path.join(ROOT, "results", "spectra", "grid",
                                   f"{r['name']}.csv"),
                      spec.J0, spec.g1, spec.g2, spec.R0))

    # gamma2 민감도 격자: g1 부분집합 x Rb 전체 x g2 in {4.5, 7.0}
    g1_sub = [0.5, 1.5, 2.5, 3.5]
    Rb_vals = np.geomspace(0.1, 3.0, 8)
    for g2v in EXP["environment"]["axis1_SPE_sweep"]["gamma2_sensitivity"]:
        d = os.path.join(ROOT, "results", "spectra", f"grid_g2{g2v:g}")
        os.makedirs(d, exist_ok=True)
        for g1 in g1_sub:
            for Rb in Rb_vals:
                spec = BandSpectrum(1.0, g1, g2v, Rb / (g2v - g1),
                                    name=f"g1={g1:+.2f}_Rb={Rb:.3f}_g2{g2v:g}")
                spec = spec.normalized_to(30.0, 1.0e9)
                csvp = os.path.join(d, f"{spec.name}.csv")
                export_spectrum(spec, csvp)
                specs.append(("grid_g2", spec.name, csvp,
                              spec.J0, spec.g1, spec.g2, spec.R0))
    return specs


# ---------------------------------------------------------------------------
# 3) 매크로/매니페스트 생성
# ---------------------------------------------------------------------------
def main():
    for d in (LAYER_DIR, GPS_DIR, RUNS_DIR):
        os.makedirs(d, exist_ok=True)

    cfgs = gen_layer_configs()
    specs = load_spectra()

    # GPS 매크로 일괄 변환
    for _, name, csv_path, *_ in specs:
        write_gps_macro(csv_path,
                        os.path.join(GPS_DIR, f"gps_{name}.mac"), tag=name)

    # tier 구성
    def tiers(kind, lname):
        areal_var = lname.startswith("A10_") or lname.startswith("A30_")
        base = not areal_var and (lname.startswith("S_")
                                  or "_5050" in lname)
        if kind == "anchor" and areal_var:
            return "T6"
        if kind == "anchor" and base:
            return "T1"
        if kind == "grid" and base:
            return "T2"
        if kind == "grid" and ("_2575" in lname or "_7525" in lname):
            return "T3"
        if kind == "anchor" and lname.startswith("T_"):
            return "T4"
        if kind == "grid_g2" and base:
            return "T5"
        return None

    rows = []
    n = 0
    for kind, sname, scsv, J0, g1, g2, R0 in specs:
        for lname, layers in cfgs.items():
            tier = tiers(kind, lname)
            if tier is None:
                continue
            n += 1
            run_id = f"{tier}-{n:05d}"
            tag = f"{sname}__{lname}"
            gps_rel = f"macros/gps/gps_{sname}.mac"
            lyr_rel = f"config/layers/layers_{lname}.txt"
            run_rel = f"macros/runs/{tier}/run_{run_id}.mac"

            os.makedirs(os.path.join(RUNS_DIR, tier), exist_ok=True)
            with open(os.path.join(ROOT, "geant4", run_rel), "w",
                      encoding="utf-8") as f:
                f.write(f"# {run_id}: {sname} x {layer_desc(layers)}\n")
                f.write(f"/shielding/layerFile {lyr_rel}\n")
                f.write(f"/shielding/out/tag {tag}\n")
                f.write("/shielding/out/file results_g4.csv\n")
                f.write(f"/control/execute {gps_rel}\n")
                f.write("/run/initialize\n")
                f.write(f"/run/beamOn {N_PRIMARIES[tier]}\n")

            rows.append({
                "run_id": run_id, "tier": tier, "spectrum": sname,
                "spec_csv": os.path.relpath(scsv, ROOT),
                "oltaris_J0": f"{J0:.4e}", "oltaris_g1": g1,
                "oltaris_g2": g2, "oltaris_R0_GV": f"{R0:.4f}",
                "layer_name": lname, "layer_desc": layer_desc(layers),
                "total_areal_gcm2": sum(a for _, a in layers),
                "n_primaries": N_PRIMARIES[tier],
                "gps_macro": gps_rel, "run_macro": run_rel,
                "out_tag": tag,
            })

    man = pd.DataFrame(rows)
    man.to_csv(MANIFEST, index=False)

    print(f"layer configs : {len(cfgs)} -> {LAYER_DIR}")
    print(f"gps macros    : {len(specs)} -> {GPS_DIR}")
    print(f"run macros    : {len(man)} -> {RUNS_DIR}")
    print(man.groupby("tier").size().to_string())
    print(f"manifest      : {MANIFEST}")


if __name__ == "__main__":
    main()
