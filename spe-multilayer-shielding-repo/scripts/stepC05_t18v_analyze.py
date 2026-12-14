# -*- coding: utf-8 -*-
"""stepC05_t18v_analyze.py — T18v 층화 결과 분석 (캠페인 종결).

자료: geant4/result_T18vHLF/results_g4t18v{F,L,H}.csv + _diag.csv
설계: Cell1·2 전체스펙트럼(F, N=1e5), Cell3-10 저·고에너지 여집합 쌍
      (L: E<=49.5311, N=5e5 / H: E>=49.5311, N=3e5, Cell10은 5e5), 각 10rep.
합산: D_strat = f_lo*D_L + f_hi*D_H  (f는 t18/t18v_cuts.csv의 스펙트럼 적분)
검증: (a) diag — cos≈0.667, n_backward=0, entryE L<49.5<H
      (b) 셀 내 순위: 저대역 vs 고대역 vs 합산 — 대역별 순위 전이 존재 여부
      (c) T17b 전체스펙트럼 측정과 합산값 대조 (층화 정합성)
"""
import re, sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "geant4" / "result_T18vHLF"
T18 = ROOT / "t18"

DOSE = "dose_Gy_per_primary"; SIG = "dose_Gy_sigma"

TAG = re.compile(r"(g1=[+-]\d\.\d+_Rb=\d\.\d+)__A(\d+)_(.+)__T18v([FLH])r(\d+)")

def load(tier):
    r = pd.read_csv(RES / f"results_g4t18v{tier}.csv")
    d = pd.read_csv(RES / f"results_g4t18v{tier}_diag.csv")
    for df in (r, d):
        m = df["tag"].str.extract(TAG)
        df["cell"], df["areal"], df["cfg"] = m[0], m[1].astype(int), m[2]
        df["rep"] = m[4].astype(int)
    return r, d

def stats(x, col=DOSE):
    return pd.Series({"mean": x[col].mean(), "sem": x[col].std(ddof=1)
                      / np.sqrt(len(x)), "n": len(x)})

def welch(a, b):
    """a,b: (mean, std, n) → t, df. 표준편차를 받는다(sem 아님)."""
    m1, s1, n1 = a; m2, s2, n2 = b
    v = s1**2 / n1 + s2**2 / n2
    t = (m1 - m2) / np.sqrt(v)
    df = v**2 / ((s1**2 / n1)**2 / (n1 - 1) + (s2**2 / n2)**2 / (n2 - 1))
    return t, df

rf, df_ = load("F"); rl, dl = load("L"); rh, dh = load("H")
print(f"[A] 행수 F/L/H = {len(rf)}/{len(rl)}/{len(rh)} (기대 60/260/260)")
assert (len(rf), len(rl), len(rh)) == (60, 260, 260)

cuts = pd.read_csv(T18 / "t18v_cuts.csv").set_index("cell")

# ---------------- [B] diag 검증 ----------------
print("\n[B] diag — cos·backward·입사에너지")
for nm, dd in [("F", df_), ("L", dl), ("H", dh)]:
    print(f"  {nm}: cos {dd['mean_launch_cos'].min():.4f}–"
          f"{dd['mean_launch_cos'].max():.4f}, "
          f"n_backward 합 {int(dd['n_backward'].sum())}, "
          f"entryE {dd['mean_entryE_MeV'].min():.1f}–"
          f"{dd['mean_entryE_MeV'].max():.1f} MeV")

# ---------------- [C] 층화 합산 (rep별) ----------------
key = ["cell", "areal", "cfg", "rep"]
L = rl[key + [DOSE]].rename(columns={DOSE: "d_lo"})
H = rh[key + [DOSE]].rename(columns={DOSE: "d_hi"})
pr = L.merge(H, on=key, how="outer", indicator=True)
assert (pr["_merge"] == "both").all(), pr[pr["_merge"] != "both"]
pr["f_lo"] = pr["cell"].map(cuts["f_lo"])
pr["f_hi"] = pr["cell"].map(cuts["f_hi"])
pr["d_strat"] = pr["f_lo"] * pr["d_lo"] + pr["f_hi"] * pr["d_hi"]

print("\n[C] 층화 합산 선량 (rep 쌍별 f_lo·D_L + f_hi·D_H → 10rep 평균)")
gs = pr.groupby(["cell", "areal", "cfg"]).apply(stats, "d_strat")
print("  rep쌍 수:", len(pr), " (기대 260)")

# ---------------- [D] 대역별 vs 합산 순위 ----------------
print("\n[D] 대역별 순위 — 저대역만 / 고대역만 / 합산 (낮은 선량=좋음)")
glo = rl.groupby(["cell", "areal", "cfg"])[DOSE].mean().rename("d_lo")
ghi = rh.groupby(["cell", "areal", "cfg"])[DOSE].mean().rename("d_hi")
band = pd.concat([glo, ghi, gs["mean"].rename("d_strat")], axis=1).reset_index()
for (cell, areal), sub in band.groupby(["cell", "areal"]):
    rl_ = sub.sort_values("d_lo")["cfg"].tolist()
    rh_ = sub.sort_values("d_hi")["cfg"].tolist()
    rs_ = sub.sort_values("d_strat")["cfg"].tolist()
    flip = "" if rl_ == rh_ == rs_ else "  <== 대역별 순위 불일치"
    print(f"  {cell} A{areal}:")
    print(f"    lo   : {' < '.join(rl_)}")
    print(f"    hi   : {' < '.join(rh_)}")
    print(f"    strat: {' < '.join(rs_)}{flip}")

# ---------------- [E] T17b 전체스펙트럼 대조 ----------------
print("\n[E] 층화 합산 vs T17b 전체스펙트럼 직접측정 (ratio, Welch t)")
x = pd.read_csv(ROOT / "t17" / "t17x_runs.csv")
gx = pd.read_csv(ROOT / "geant4" / "results_g4t17x.csv")
b = x[x.tier == "T17b"].merge(gx[["tag", DOSE]], on="tag")
b = b.rename(columns={"arealdens_gcm2": "areal"})
rows = []
for (cell, areal, cfg), sub in pr.groupby(["cell", "areal", "cfg"]):
    st_m, st_s, st_n = sub["d_strat"].mean(), sub["d_strat"].std(ddof=1), len(sub)
    ref = b[(b.cell == cell) & (b.areal == areal) & (b.cfg == cfg)]
    if len(ref) < 2:
        rows.append((cell, areal, cfg, st_m, np.nan, np.nan, np.nan))
        continue
    rf_m, rf_s, rf_n = ref[DOSE].mean(), ref[DOSE].std(ddof=1), len(ref)
    t, dfv = welch((st_m, st_s, st_n), (rf_m, rf_s, rf_n))
    rows.append((cell, areal, cfg, st_m, st_m / rf_m, t, rf_n))
e = pd.DataFrame(rows, columns=["cell", "areal", "cfg", "d_strat",
                                "ratio_T17b", "t", "n_ref"])
for (cell, areal), sub in e.groupby(["cell", "areal"]):
    for _, r in sub.iterrows():
        flag = "  <== |t|>2" if pd.notna(r["t"]) and abs(r["t"]) > 2 else ""
        rt = f"{r['ratio_T17b']:.3f}" if pd.notna(r["ratio_T17b"]) else "  n/a"
        tt = f"t={r['t']:+.2f}" if pd.notna(r["t"]) else "T17b 없음"
        print(f"  {cell} A{areal} {r['cfg']:20s} {r['d_strat']:.3e}  "
              f"비 {rt}  {tt}{flag}")
sig = e[e["t"].abs() > 2]
print(f"  |t|>2: {len(sig)}/{e['t'].notna().sum()}개 조합")

# ---------------- [F] Cell1·2 F-tier vs T17b ----------------
print("\n[F] T18vF (Cell1·2, 전체스펙트럼 N=1e5) vs T17b")
gf = rf.groupby(["cell", "areal", "cfg"]).apply(stats)
for (cell, areal, cfg), r in gf.iterrows():
    ref = b[(b.cell == cell) & (b.areal == areal) & (b.cfg == cfg)]
    if len(ref) < 2:
        print(f"  {cell} A{areal} {cfg}: T17b 참조 없음"); continue
    rf_m, rf_s, rf_n = ref[DOSE].mean(), ref[DOSE].std(ddof=1), len(ref)
    st_s = r["mean"] * 0  # placeholder
    n10 = int(r["n"])
    sd = rf[ (rf.cell==cell)&(rf.areal==areal)&(rf.cfg==cfg) ][DOSE].std(ddof=1)
    t, dfv = welch((r["mean"], sd, n10), (rf_m, rf_s, rf_n))
    flag = "  <== |t|>2" if abs(t) > 2 else ""
    print(f"  {cell} A{areal} {cfg:20s} {r['mean']:.3e}  "
          f"비 {r['mean']/rf_m:.3f}  t={t:+.2f}{flag}")

# ---------------- [G] 셀별 최종 순위 (층화 합산 기준) ----------------
print("\n[G] 셀별 등록 순위 — 층화 합산 선량 (낮을수록 좋음)")
for (cell, areal), sub in gs.reset_index().groupby(["cell", "areal"]):
    sub = sub.sort_values("mean")
    best = sub.iloc[0]["mean"]
    txt = " < ".join(f"{r['cfg']}({r['mean']/best:.2f})"
                     for _, r in sub.iterrows())
    print(f"  {cell} A{areal}: {txt}")
print("\n끝.")
