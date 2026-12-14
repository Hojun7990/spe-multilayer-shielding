# -*- coding: utf-8 -*-
"""stepC03_t18v_stratified.py — T18v 층화 분할 재설계 (검토 승인 후 제출).

설계 (검토자 지시):
  - 기존 T18v 매크로(401-690번)는 폐기 → macros/runs/old_T18v/로 이동.
  - 기존 t18_runs.csv 시드(1-769) 불변 — 신규 시드는 idx 770+.
  - 저에너지 E<=49.5311 MeV(T18e와 동일 경계) + 고에너지 여집합 E>=49.5311
    층화 합산. 여집합 GPS = 점 인덱스 97..199(103점), inter Lin 맨끝.
  - Cell 1·2(-0.50_3.000): 미분할 전체스펙트럼 3구성×10rep×N=1e5 (T18vF).
  - Cell 3-10: (cell,cfg)쌍×10rep마다 저에너지(N_lo=5e5,T18vL) +
    고에너지(N_hi=3e5, Cell10만 5e5, T18vH) 독립 시드 쌍.
  - Cell5 = T17c 등록 1·2위 + T17b 명목1위 + 혼합 = 4구성.
  - Cell10 = T17누락분 포함 4구성(지시 명시값).
출력: geant4/macros/runs/T18v{F,L,H}/, macros/gps/*_E050·H050.mac,
      t18/t18v_runs.csv, t18/t18v_cuts.csv.
"""
import os, math, shutil
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys_path = Path(__file__).resolve().parent
sys.path.insert(0, str(sys_path))
sys.stdout.reconfigure(encoding="utf-8")
ROOT = sys_path.parent
G = ROOT / "geant4"
T18 = ROOT / "t18"

# ---------------------------------------------------------------- seeds ----
used_s1, used_s2, used_pair = set(), set(), set()
for f in ("t17_seeds.csv", "t17_runs.csv", "t17x_runs.csv", "t17c_runs.csv"):
    m = pd.read_csv(ROOT / "t17" / f)
    if {"seed1", "seed2"} <= set(m.columns):
        used_s1.update(m["seed1"].tolist())
        used_s2.update(m["seed2"].tolist())
        used_pair.update(zip(m["seed1"].tolist(), m["seed2"].tolist()))
m18 = pd.read_csv(T18 / "t18_runs.csv")
used_s1.update(m18["seed1"].tolist())
used_s2.update(m18["seed2"].tolist())
used_pair.update(zip(m18["seed1"].tolist(), m18["seed2"].tolist()))
print(f"기존 시드 차단: s1 {len(used_s1)}개, s2 {len(used_s2)}개, "
      f"쌍 {len(used_pair)}개 (t17* + t18_runs 769)")

def seeds(i):
    s1, s2 = 300_000_000 + i, 500_000_000 + i
    assert s1 < 2**31 - 1 and s2 < 2**31 - 1
    assert s1 not in used_s1 and s2 not in used_s2 and (s1, s2) not in used_pair
    return s1, s2

# ------------------------------------------------------------ 참조 데이터 ----
x = pd.read_csv(ROOT / "t17" / "t17x_runs.csv")
gx = pd.read_csv(G / "results_g4t17x.csv")
t17b = x[x.tier == "T17b"].merge(
    gx[["tag", "dose_Gy_per_primary"]], on="tag", how="inner")
runs17 = pd.read_csv(ROOT / "t17" / "t17_runs.csv")
g17 = pd.read_csv(G / "results_g4t17.csv")

CELLNO = {("g1=-0.50_Rb=3.000", 10): 1, ("g1=-0.50_Rb=3.000", 20): 2,
          ("g1=+1.50_Rb=1.845", 10): 3, ("g1=+1.50_Rb=1.845", 20): 4,
          ("g1=+2.50_Rb=3.000", 10): 5, ("g1=+2.50_Rb=3.000", 20): 6,
          ("g1=+1.00_Rb=0.430", 10): 7, ("g1=+1.00_Rb=0.698", 20): 8,
          ("g1=+2.50_Rb=1.135", 10): 9, ("g1=+2.50_Rb=1.135", 20): 10}

def layer_path(cfg, areal):
    pref = "" if areal == 20 else f"A{int(areal)}_"
    cand = G / "config" / "layers" / f"layers_{pref}{cfg}.txt"
    if not cand.exists():
        cand = G / "config" / "layers" / f"layers_{cfg}.txt"
    return cand

# --------------------------------------------- 기존 T18v 폐기(old 폴더 이동) --
oldv = G / "macros" / "runs" / "T18v"
arch = G / "macros" / "runs" / "old_T18v"
if oldv.exists():
    if arch.exists():
        shutil.rmtree(arch)
    shutil.move(str(oldv), str(arch))
    print(f"기존 T18v {len(list(arch.glob('run_*.mac')))}개 매크로 → "
          f"macros/runs/old_T18v/ 로 이동(배열 glob 미포함)")

# ------------------------------------------------------- GPS 생성 (E050·H050)
GPS_DIR = G / "macros" / "gps"
EBD_EXPECT = 49.5311
CUT_REC = []
SPECTRA = ["g1=+1.50_Rb=1.845", "g1=+2.50_Rb=3.000", "g1=+1.00_Rb=0.698",
           "g1=+1.00_Rb=0.430", "g1=+2.50_Rb=1.135"]
for spec in SPECTRA:
    src = GPS_DIR / f"gps_{spec}_cos.mac"
    lines = src.read_text(encoding="utf-8").splitlines()
    head = [l for l in lines
            if not l.startswith("/gps/hist/point")
            and not l.startswith("/gps/hist/inter")]
    inter = [l for l in lines if l.startswith("/gps/hist/inter")] \
        or ["/gps/hist/inter Lin"]
    pts = [l.split()[1:3] for l in lines if l.startswith("/gps/hist/point")]
    assert len(pts) == 200, f"{spec}: 점 수 {len(pts)}"
    ebd = float(pts[97][0])
    assert abs(ebd - EBD_EXPECT) < 1e-6, f"{spec}: idx97={ebd}≠{EBD_EXPECT}"
    # 분율: 스펙트럼 CSV 적분 [1,ebd], [ebd,3000]
    csv = ROOT / "results" / "spectra" / "grid" / f"{spec}.csv"
    d = pd.read_csv(csv)
    E, w = d["E_MeV"].values, d["dF_dE_cm-2_MeV-1"].values
    i97 = int(np.argmin(np.abs(E - ebd)))
    i_tot = np.trapezoid(w, E)
    f_lo = np.trapezoid(w[: i97 + 1], E[: i97 + 1]) / i_tot
    f_hi = np.trapezoid(w[i97:], E[i97:]) / i_tot
    assert abs(f_lo + f_hi - 1.0) < 1e-9, (spec, f_lo, f_hi)
    CUT_REC.append((spec, ebd, i97, f_lo, f_hi))
    # E050 누락분 생성 (있으면 건너뜀 — Cell7·10용은 이미 존재)
    lo_file = GPS_DIR / f"gps_{spec}_cos_E050.mac"
    if not lo_file.exists():
        keep = [f"/gps/hist/point {e} {w_}" for e, w_ in pts[:98]]
        body = (f"# 저에너지 컷오프 변형 — 원본 {src.name}\n"
                f"# E<=50 MeV: 점 0..97({len(keep)}점), "
                f"경계 E_boundary={ebd:.4f} MeV, f_lo={f_lo:.6%}\n")
        body += "\n".join(head + keep + inter) + "\n"
        lo_file.write_text(body, encoding="utf-8", newline="\n")
        print(f"  생성 {lo_file.name} ({len(keep)}점)")
    # H050 고에너지 여집합 (점 97..199, 103점)
    hi_file = GPS_DIR / f"gps_{spec}_cos_H050.mac"
    keep = [f"/gps/hist/point {e} {w_}" for e, w_ in pts[97:]]
    assert len(keep) == 103
    body = (f"# 고에너지 여집합 변형 — 원본 {src.name}\n"
            f"# E>=49.5311 MeV: 점 97..199({len(keep)}점), "
            f"경계 E_boundary={ebd:.4f} MeV, f_hi={f_hi:.6%}\n"
            f"# (E050 저에너지본과 합산 시 100.000% 정합)\n")
    body += "\n".join(head + keep + inter) + "\n"
    hi_file.write_text(body, encoding="utf-8", newline="\n")
    print(f"  생성 {hi_file.name} ({len(keep)}점, f_hi={f_hi:.4%})")

pd.DataFrame(CUT_REC, columns=["cell", "E_boundary_MeV", "idx_boundary",
                               "f_lo", "f_hi"]).to_csv(
    T18 / "t18v_cuts.csv", index=False)

# ------------------------------------------------------------ 매크로 생성 ----
def macro_lines(idx, cell, areal, cfg, rep, N, s1, s2, outcsv, tag, gps):
    lay = layer_path(cfg, areal)
    assert lay.exists(), f"layer 없음: {cfg} A{areal}"
    rel = lay.relative_to(G).as_posix()
    lines = [f"# T18v-{idx:05d}: {cell} A{int(areal)} {cfg} rep{rep}",
             f"/shielding/layerFile {rel}",
             f"/shielding/out/tag {tag}",
             f"/shielding/out/file {outcsv}",
             f"/control/execute {gps}",
             "/run/initialize",
             f"/random/setSeeds {s1} {s2}",
             f"/run/beamOn {N}"]
    return "\n".join(lines) + "\n"

manifest = []
widx = 769   # 기존 769 이후부터
def emit(tier, cell, areal, cfg, rep, N, outcsv, tag, gps, note):
    global widx
    widx += 1
    s1, s2 = seeds(widx)
    txt = macro_lines(widx, cell, areal, cfg, rep, N, s1, s2,
                      outcsv, tag, gps)
    d = G / "macros" / "runs" / tier
    d.mkdir(parents=True, exist_ok=True)
    (d / f"run_{tier}-{widx:05d}.mac").write_text(txt, encoding="utf-8",
                                                  newline="\n")
    manifest.append(dict(idx=widx, tier=tier, cell=cell, areal=areal,
                         cfg=cfg, rep=rep, N=N, seed1=s1, seed2=s2,
                         tag=tag, note=note))

# -- 구성 선정: T17b 명목 top2 + 최선 H외층+W/Al내층 (T17 전체 자료) --
top2 = {}
for (cell, areal), sub in t17b.groupby(["cell", "areal"]):
    piv = sub.pivot_table(index="cfg", columns="rep",
                          values="dose_Gy_per_primary", aggfunc="mean").dropna()
    top2[(cell, areal)] = list(piv.mean(axis=1).sort_values().index[:2])

def best_mixed(cell, areal):
    sub = runs17[(runs17.cell == cell) & (runs17.areal == areal)
                 & (runs17.src == "cos")]
    d = g17.set_index("tag").reindex(sub.tag)
    mu = pd.Series(d["dose_Gy_per_primary"].values,
                   index=sub["cfg"].values).groupby(level=0).mean()
    mix = [c for c in mu.index
           if c.startswith("P_")
           and c.split("_")[1].split("-")[0] in ("HDPE", "LiH")
           and c.split("_")[1].split("-")[1] in ("W", "Al")]
    return min(mix, key=lambda c: mu[c]) if mix else None

CFGS = {}
for cell, areal in CELLNO:
    t2 = top2[(cell, areal)]
    mix = best_mixed(cell, areal)
    CFGS[(cell, areal)] = t2 + ([mix] if mix and mix not in t2 else [])
# 지시 명시 덮어쓰기
CFGS[("g1=+2.50_Rb=3.000", 10)] = ["P_LiH-HDPE_5050", "S_LiH",
                                   "P_HDPE-LiH_5050", "P_LiH-W_7525"]
CFGS[("g1=+2.50_Rb=1.135", 20)] = ["S_HDPE", "P_HDPE-LiH_5050",
                                   "S_LiH", "P_LiH-Al_7525"]

print("\n=== T18vF (Cell1·2 — 미분할 전체스펙트럼, N=1e5) ===")
for cell, areal in [("g1=-0.50_Rb=3.000", 10), ("g1=-0.50_Rb=3.000", 20)]:
    cfgs = CFGS[(cell, areal)]
    print(f"  Cell{CELLNO[(cell,areal)]} A{areal}: {cfgs} ×10rep")
    for cfg in cfgs:
        for rep in range(1, 11):
            tag = f"{cell}__A{areal}_{cfg}__T18vFr{rep}"
            emit("T18vF", cell, areal, cfg, rep, 100_000,
                 "results_g4t18vF.csv", tag,
                 f"macros/gps/gps_{cell}_cos.mac", "fullspec")

print("\n=== T18vL/T18vH (Cell3-10 — 층화 쌍, rep별 독립 시드) ===")
STRAT = [("g1=+1.50_Rb=1.845", 10), ("g1=+1.50_Rb=1.845", 20),
         ("g1=+2.50_Rb=3.000", 10), ("g1=+2.50_Rb=3.000", 20),
         ("g1=+1.00_Rb=0.430", 10), ("g1=+1.00_Rb=0.698", 20),
         ("g1=+2.50_Rb=1.135", 10), ("g1=+2.50_Rb=1.135", 20)]
for cell, areal in STRAT:
    cellno = CELLNO[(cell, areal)]
    cfgs = CFGS[(cell, areal)]
    n_hi = 500_000 if cellno == 10 else 300_000
    print(f"  Cell{cellno:>2} {cell} A{areal}: {cfgs} "
          f"×10rep ×(lo 5e5 + hi {n_hi:,})")
    for cfg in cfgs:
        for rep in range(1, 11):
            emit("T18vL", cell, areal, cfg, rep, 500_000,
                 "results_g4t18vL.csv",
                 f"{cell}__A{areal}_{cfg}__T18vLr{rep}",
                 f"macros/gps/gps_{cell}_cos_E050.mac",
                 f"lowE<=49.5311 f_lo")
            emit("T18vH", cell, areal, cfg, rep, n_hi,
                 "results_g4t18vH.csv",
                 f"{cell}__A{areal}_{cfg}__T18vHr{rep}",
                 f"macros/gps/gps_{cell}_cos_H050.mac",
                 f"highE>=49.5311 f_hi")

# ------------------------------------------------------------ 비용·검증 ----
mf = pd.DataFrame(manifest)
mf.to_csv(T18 / "t18v_runs.csv", index=False)
print("\n=== 비용 추정 (10^6입자당 ~20 s) ===")
tot = 0
for tier, sub in mf.groupby("tier"):
    n = sub["N"].sum()
    hrs = n / 1e6 * 20 / 3600
    tot += hrs
    print(f"  {tier}: {len(sub)}런  {n/1e6:.1f}×10⁶입자  ≈{hrs:.2f} 코어시간")
print(f"  T18v 합계: {len(mf)}런 ≈ {tot:.2f} 코어시간")

print("\n=== 검증 ===")
allpairs = set(zip(mf.seed1, mf.seed2))
print(f"  seed 범위 idx 770–{widx}: s1 {mf.seed1.min()}–{mf.seed1.max()}, "
      f"s2 {mf.seed2.min()}–{mf.seed2.max()}")
print(f"  기존(t17*+t18_runs) 충돌: 쌍 {len(allpairs & used_pair)}, "
      f"s1 {len(set(mf.seed1) & used_s1)}, s2 {len(set(mf.seed2) & used_s2)}")
print(f"  매니페스트 내 중복 쌍: {len(mf) - len(allpairs)}")
assert not (allpairs & used_pair) and len(mf) == len(allpairs)

bad = []
for tier in ("T18vF", "T18vL", "T18vH"):
    for f in (G / "macros" / "runs" / tier).glob("run_*.mac"):
        b = f.read_bytes()
        if b"\r" in b or b.startswith(b"\xef\xbb\xbf"):
            bad.append(str(f))
for f in GPS_DIR.glob("*_H050.mac"):
    b = f.read_bytes()
    if b"\r" in b or b.startswith(b"\xef\xbb\xbf"):
        bad.append(str(f))
    last = b.decode("utf-8").strip().splitlines()[-1]
    assert last.startswith("/gps/hist/inter"), (f, last)
print(f"  CRLF/BOM 위반: {len(bad)}; H050 맨끝줄 inter 확인 완료")
print(f"  f_lo+f_hi=1 검증: {len(CUT_REC)}스펙트럼 전부 |합-1|<1e-9 통과")

print("\n=== 스모크 안내 (본 제출 전 1런) ===")
h1 = mf[mf.tier == "T18vH"].idx.iloc[0]
print(f"qsub -v MACRO=macros/runs/T18vH/run_T18vH-{h1:05d}.mac job_pbs_single.sh")
print("#  diag에서 mean_launch_cos≈0.667·n_backward=0 확인 후 배열 승인 요청")
print("\n끝. 매니페스트 t18/t18v_runs.csv, 분할 메타 t18/t18v_cuts.csv")
