#!/usr/bin/env python3
"""stepC04 — T18pB/T18pI 물리목록 계통차 + T18s 3층 대조 분석.

입력: geant4/results_g4t18x.csv (BERT 200 + INCLXX 200),
      geant4/results_g4t17x.csv (BIC 10rep + BERT 3rep + FTFP 3rep — Cell4/8)
      geant4/results_g4t18s.csv (3층 후보 + GLE 기준선)
      geant4/results_g4t18x_diag.csv, results_g4t18s_diag.csv
출력: 콘솔 요약 — 표는 콘솔/파일 출력용(보고서 본문엔 문장 서술).
"""
import re
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
G4 = ROOT / "geant4"

DOSE = "dose_Gy_per_primary"
EDEP = "edep_MeV_per_primary"
SIG = "dose_Gy_sigma"
NN = "n_neutron_per_primary"
NE = "mean_neutron_E_MeV"


def load(fp):
    d = pd.read_csv(fp)
    d.columns = [c.strip() for c in d.columns]
    return d


def key_of(tag):
    """태그에서 반복/티어 접미사를 떼고 (cell,cfg) 조합 키로 환원."""
    return re.sub(r"__(T17x|T17pQB|T17pFB|T18pB|T18pI|T18s|T18sb|T18sm)[r_]?.*$", "", tag)


def phys_of(tag):
    # T18pB=BERT(10rep 순수)와 T17pQB=BERT_T17(3rep 구자료)는 분리한다
    if "__T18pB" in tag:
        return "BERT"
    if "T17pQB" in tag:
        return "BERT_T17"
    if "__T18pI" in tag:
        return "INCLXX"
    if "T17pFB" in tag:
        return "FTFP"
    if "__T17x" in tag:
        return "BIC"
    return "?"


def group_stats(d, val=DOSE):
    """(key, phys)별 n, mean, std, SEM."""
    g = d.groupby(["key", "phys"])[val]
    s = g.agg(["count", "mean", "std"]).reset_index()
    s["sem"] = s["std"] / np.sqrt(s["count"])
    return s


def welch(m1, s1, n1, m2, s2, n2):
    """Welch t와 자유도."""
    v = s1**2 / n1 + s2**2 / n2
    t = (m1 - m2) / np.sqrt(v)
    dof = v**2 / ((s1**2 / n1) ** 2 / (n1 - 1) + (s2**2 / n2) ** 2 / (n2 - 1))
    return t, dof


def main():
    x = load(G4 / "results_g4t18x.csv")
    t17 = load(G4 / "results_g4t17x.csv")
    s = load(G4 / "results_g4t18s.csv")
    xd = load(G4 / "results_g4t18x_diag.csv")
    sd = load(G4 / "results_g4t18s_diag.csv")

    for d in (x, t17):
        d["key"] = d["tag"].map(key_of)
        d["phys"] = d["tag"].map(phys_of)
    x18 = x[x.phys.isin(["BERT", "INCLXX"])]
    ref = t17[t17.phys.isin(["BIC", "BERT_T17", "FTFP"])]
    allp = pd.concat([x18.assign(src="T18"), ref.assign(src="T17")],
                     ignore_index=True)

    st = group_stats(allp)
    pv = st.pivot(index="key", columns="phys",
                  values=["mean", "sem", "std", "count"])
    keys = pv.index[pv[("count", "BERT")].fillna(0) >= 10]
    pv = pv.loc[keys]

    print("=" * 88)
    print("[A] 물리 목록별 조합 수 (T18: BERT·INCLXX 10rep / T17: BIC 10rep, BERT·FTFP 3rep)")
    print("    조합 수:", len(pv), "| 물리 목록:", sorted(set(allp.phys)))

    # ---------- 1) T18pB vs T18pI : 쌍별 비율·유의성 ----------
    rows = []
    for k in pv.index:
        b = pv.loc[k, ("mean", "BERT")]
        i = pv.loc[k, ("mean", "INCLXX")]
        sb_ = pv.loc[k, ("std", "BERT")]
        si = pv.loc[k, ("std", "INCLXX")]
        nb = pv.loc[k, ("count", "BERT")]
        ni = pv.loc[k, ("count", "INCLXX")]
        t, dof = welch(b, sb_, nb, i, si, ni)
        rows.append(dict(key=k, BERT=b, INCL=i, ratio=i / b,
                         d_pct=(i / b - 1) * 100, t=abs(t)))
    R = pd.DataFrame(rows).set_index("key")
    cell = R.index.str.extract(r"g1=([+-]\d\.\d+_Rb=\d\.\d+)")[0]
    R["cell"] = cell
    print("\n[B] INCLXX/BERT 선량비 — 셀별 요약 (10rep 각)")
    for c, g in R.groupby("cell"):
        print(f"    {c}: n={len(g)}, 비율 중앙 {g.ratio.median():.4f}, "
              f"범위 [{g.ratio.min():.4f},{g.ratio.max():.4f}], "
              f"|t|>2 개수 {int((g.t > 2).sum())}/{len(g)}")
    print("    전체: |t|>2 =", int((R.t > 2).sum()), "/", len(R),
          "| 비율 중앙 %.4f | 최대 편차 %.2f%%" %
          (R.ratio.median(), R.d_pct.abs().max()))
    print("\n    조합별 (비율, |t|) — |t|>2 굵게 표시:")
    for k, r in R.sort_values("d_pct").iterrows():
        mark = "  <==" if r.t > 2 else ""
        print(f"      {k:44s} {r.ratio:7.4f}  t={r.t:5.2f}{mark}")

    # ---------- 2) BERT 재현성: T17pQB(3rep,CRN) vs T18pB(10rep,독립) ----------
    stB = allp[(allp.phys.isin(["BERT", "BERT_T17"]))]
    gb = stB.groupby(["key", "phys"])[DOSE].agg(["count", "mean", "std"])
    u = gb.unstack("phys")
    print("\n[C] BERT 재현성 — T17pQB(3rep,공통시드) vs T18pB(10rep,독립시드)")
    diffs = []
    for k in u.index:
        if not all(u.loc[k, ("count", s)] > 0 for s in ("BERT_T17", "BERT")):
            continue
        m17, s17, n17 = (u.loc[k, ("mean", "BERT_T17")],
                         u.loc[k, ("std", "BERT_T17")],
                         u.loc[k, ("count", "BERT_T17")])
        m18, s18, n18 = (u.loc[k, ("mean", "BERT")],
                         u.loc[k, ("std", "BERT")],
                         u.loc[k, ("count", "BERT")])
        t, _ = welch(m17, s17, n17, m18, s18, n18)
        diffs.append((k, m18 / m17, abs(t)))
    for k, r_, t in diffs:
        flag = "  <== |t|>2" if t > 2 else ""
        print(f"      {k:44s} T18/T17={r_:6.3f}  t={t:5.2f}{flag}")

    # ---------- 3) 물리목록 계통 산포 ----------
    # 정본: 10반복 3목록(BIC·BERT·INCLXX). T17 3반복 목록은 참고로만 병기.
    L3 = ["BIC", "BERT", "INCLXX"]
    L4 = L3 + ["BERT_T17", "FTFP"]
    means = pv["mean"]
    print("\n[D] 물리 목록 계통 산포 — 10반복 3목록 기준")
    for k in pv.index:
        row3 = means.loc[k, L3]
        sp3 = row3.max() / row3.min() - 1.0
        row4 = means.loc[k, L4].dropna()
        sp4 = row4.max() / row4.min() - 1.0
        # 가중 카이제곱 (3목록, df=2)
        m = pv["sem"].loc[k, L3]
        mu = (row3 / m**2).sum() / (1 / m**2).sum()
        chi2 = (((row3 - mu) / m) ** 2).sum()
        flag = " <== p<0.05" if chi2 > 5.99 else ""
        print(f"      {k:44s} 3목록 {sp3*100:5.2f}%  chi2={chi2:6.1f}{flag}"
              f"  | 4목록(3rep포함) {sp4*100:5.1f}%")
        print(f"          " + "  ".join(f"{p}:{v:.3e}" for p, v in row3.items()))
    sp3s = means[L3].max(axis=1) / means[L3].min(axis=1) - 1.0
    print(f"    3목록 산포 중앙 {sp3s.median()*100:.2f}%  "
          f"최대 {sp3s.max()*100:.2f}%")

    # ---------- 4) 순위 보존: 셀 내 구성 순위가 목록마다 다른가 ----------
    print("\n[E] 셀 내 구성 순위 보존 (낮은 선량=좋음)")
    for c in pv.index.str.extract(r"g1=([+-]\d\.\d+_Rb=\d\.\d+)")[0].unique():
        sub = pv[pv.index.str.contains(re.escape(c))]
        ranks = sub["mean"].rank()
        lists = [p for p in ("BIC", "BERT", "FTFP", "INCLXX")
                 if (p in sub["mean"].columns) and sub["mean"][p].notna().all()]
        print(f"    {c}:")
        for p in lists:
            order = ranks[p].sort_values().index.str.replace(
                r"^.*A20_", "", regex=True).tolist()
            print(f"      {p:9s}: {' < '.join(order)}")
        # 최선 구성이 목록마다 같은가
        best = {p: sub["mean"][p].idxmin() for p in lists}
        print("      최선 구성 일치:", len(set(best.values())) == 1,
              "→", set(best.values()))

    # ---------- 5) 2차 입자 채널 ----------
    # 주의: n_sec_proton은 런 총합(RunAction.cc fNSecProton) — per-primary는
    # n_sec_proton/nEvents로 환산해야 한다.
    print("\n[F] 2차 입자 — 목록별 산출 (n_sec_proton: 런당 총합 및 1차당 환산)")
    dd = xd.copy()
    dd["key"] = dd["tag"].map(key_of)
    dd["phys"] = dd["tag"].map(phys_of)
    dd["cell"] = dd["key"].str.extract(r"g1=([+-]\d\.\d+_Rb=\d\.\d+)")[0]
    dd["nsp_per_primary"] = dd["n_sec_proton"] / dd["nEvents"]
    gn = dd.groupby(["phys", "cell"]).agg(
        nsp_run=("n_sec_proton", "mean"),
        nsp_pp=("nsp_per_primary", "mean"),
        N=("nEvents", "mean"))
    print(gn.to_string())
    xn = x.merge(dd[["tag", "n_sec_proton"]], on="tag")
    gn2 = xn.groupby("phys").agg(n_neutron=(NN, "mean"), nE=(NE, "mean"))
    print(gn2.to_string())

    # ================= T18s =================
    print("\n" + "=" * 88)
    print("[G] T18s — 3층 후보 vs 기준선 (선량/primary, 작을수록 좋음)")
    s["spec"] = s["tag"].str.extract(r"^(.*?)__A20")[0]
    s["cfg"] = s["tag"].str.extract(r"__A20_(.*?)__T18s")[0]
    s["kind"] = np.where(s["tag"].str.contains("T18sbr"), "baseline", "3layer")
    gs = s.groupby(["spec", "cfg", "kind"])[DOSE].agg(["count", "mean", "std"])
    gs["sem"] = gs["std"] / np.sqrt(gs["count"])
    for spec, g in gs.groupby("spec"):
        print(f"\n    스펙트럼: {spec}")
        gg = g.reset_index().sort_values("mean")
        ref_ = None
        for _, r in gg.iterrows():
            if r["cfg"] == "S_HDPE":
                ref_ = r["mean"]
        for _, r in gg.iterrows():
            rel = r["mean"] / ref_ if ref_ else np.nan
            print(f"      {r['cfg']:18s} [{r['kind']:8s}] "
                  f"{r['mean']:.3e} ± {r['sem']:.1e}  (S_HDPE 대비 ×{rel:.3f})")
        # 3층 최선이 '실질 최선' 대비 얼마나 뒤지는지 병기
        best_all = gg.iloc[0]
        best_3l = gg[gg["kind"] == "3layer"].iloc[0]
        if best_all["cfg"] != best_3l["cfg"]:
            print(f"      → 3층 최선 {best_3l['cfg']}는 실질 최선 "
                  f"{best_all['cfg']} 대비 "
                  f"+{(best_3l['mean']/best_all['mean']-1)*100:.1f}%")
    # 2rep → 각 스펙트럼 최선
    print("\n[H] 스펙트럼별 최선 구성")
    for spec, g in gs.groupby("spec"):
        best = g["mean"].idxmin()
        print(f"    {spec}: {best[1]} ({g.loc[best,'mean']:.3e})")

    # diag: GLE 스펙트럼의 입사 통계
    print("\n[I] T18s diag — 스펙트럼별 입사 에너지·cos")
    sd["spec"] = sd["tag"].str.extract(r"^(.*?)__A20")[0]
    gd = sd.groupby("spec").agg(n=("n_prim_hit", "mean"),
                                hit=("hit_frac", "mean"),
                                E=("mean_entryE_MeV", "mean"),
                                cos=("mean_launch_cos", "mean"))
    print(gd.to_string())


if __name__ == "__main__":
    main()
