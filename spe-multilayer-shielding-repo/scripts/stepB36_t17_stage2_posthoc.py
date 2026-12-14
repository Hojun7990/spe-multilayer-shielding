# -*- coding: utf-8 -*-
# stepB36_t17_stage2_posthoc.py — 9차 추가지시 (2): T17 2단계 사후 부분 설계.
#  (나) 반복 확장 TIER=T17b: 10셀 × (명목 상위5 + 계열대표) × 10반복
#       — 동등성 판정의 분산 자유도 확보용. seed는 기존 범위와 불겹침.
#  (다) 물리 목록 민감도 TIER=T17pB(QGSP_BERT_HP)/T17pF(FTFP_BERT_HP):
#       경질·경계인접 대표 각 1셀 × 같은 구성 집합 × 3반복.
#       두 물리 목록이 같은 (cell,cfg,rep)에 같은 seed 쌍을 공유(쌍 비교).
# 산출: geant4/macros/runs/T17b,T17pB,T17pF/*.mac, t17/t17x_runs.csv(매니페스트)
import sys, os, hashlib
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from stepB27_claim_audit import load
from stepB28_var_ratio import family

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G4 = os.path.join(ROOT, "geant4")
T17 = os.path.join(ROOT, "t17")

CELLS = {20.0: ["g1=-0.50_Rb=3.000", "g1=+1.50_Rb=1.845", "g1=+2.50_Rb=3.000",
                "g1=+1.00_Rb=0.698", "g1=+2.50_Rb=1.135"],
         10.0: ["g1=-0.50_Rb=3.000", "g1=+1.50_Rb=1.845", "g1=+2.50_Rb=3.000",
                "g1=+1.00_Rb=0.430", "g1=+2.50_Rb=1.135"]}
PL_CELLS = [(20.0, "g1=+1.50_Rb=1.845"), (20.0, "g1=+1.00_Rb=0.698")]
REPS_X, REPS_P = 10, 3

# seed 영역 (기존 <~700k와 불겹침, 부분 간에도 분리, 각 값 < 2^31-1 보장:
# ckey≤20996 기준 최대값 — x s2 ≈ 40M+861M+10k < 2.1e9)
def seeds_x(ckey, rep):
    return (10_000_001 + 7919 * ckey + 101 * rep,
            40_000_003 + 40999 * ckey + 1024 * rep)

def seeds_p(ckey, rep):
    return (80_000_011 + 7919 * ckey + 101 * rep,
            120_000_017 + 40999 * ckey + 1024 * rep)


def cfg_union(r, A, cell):
    sub = r[(r.cell == cell) & np.isclose(r.areal_gcm2, A)
            & ~r.cfg.astype(str).str.startswith("T_")
            & (r.dose_Gy_per_primary > 0)]
    s = sub.sort_values("dose_Gy_per_primary")
    top5 = s.cfg.head(5).tolist()
    fam = sub.assign(fam=sub.cfg.map(family))
    fmean = fam.groupby("fam").dose_Gy_per_primary.mean()
    reps = [fam[fam.fam == f_].iloc[
            (fam[fam.fam == f_].dose_Gy_per_primary - mu).abs().argmin()].cfg
            for f_, mu in fmean.items()]
    return list(dict.fromkeys(top5 + reps))


def main():
    r = load()
    r = r[~r.tag.str.contains(
        r"_hiN|_hiNb|_N\d|_seedB|_g2|_cos|_beam|_N500k", regex=True)]
    plan = pd.read_csv(os.path.join(T17, "t17_plan.csv"))
    Nof = {(int(p.areal), p.cell): int(p.N) for _, p in plan.iterrows()}

    runs = []
    idx = {t: 0 for t in ("T17b", "T17pB", "T17pF")}

    def emit(tier, A, cell, cfg, rep, s1, s2, N, tg, note):
        idx[tier] += 1
        lf = (f"config/layers/layers_A10_{cfg}.txt" if A == 10.0
              else f"config/layers/layers_{cfg}.txt")
        assert os.path.exists(os.path.join(G4, lf)), lf
        mac = (f"# {tier}-{idx[tier]:05d}: {cell} A{int(A)} {cfg} rep{rep} {note}\n"
               f"/shielding/layerFile {lf}\n"
               f"/shielding/out/tag {tg}\n"
               f"/shielding/out/file results_g4t17x.csv\n"
               f"/control/execute macros/gps/gps_{cell}_cos.mac\n"
               f"/run/initialize\n"
               f"/random/setSeeds {s1} {s2}\n"
               f"/run/beamOn {N}\n")
        d = os.path.join(G4, "macros", "runs", tier)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"run_{tier}-{idx[tier]:05d}.mac"),
                  "w", encoding="utf-8") as f:
            f.write(mac)
        runs.append(dict(tier=tier, areal=int(A), cell=cell, cfg=cfg, rep=rep,
                         N=N, seed1=s1, seed2=s2, tag=tg))

    # ── (나) 반복 확장 ──
    for A in (20.0, 10.0):
        for cell in CELLS[A]:
            ckey = int(hashlib.md5(cell.encode()).hexdigest(), 16) % 997
            N = Nof[(int(A), cell)]
            cfgs = cfg_union(r, A, cell)
            for rep in range(1, REPS_X + 1):
                s1, s2 = seeds_x(1000 * int(A) + ckey, rep)
                for cfg in cfgs:
                    emit("T17b", A, cell, cfg, rep, s1, s2, N,
                         f"{cell}__A{int(A)}_{cfg}__T17xr{rep}", "반복확장")

    # ── (다) 물리 목록 민감도 — 두 목록이 같은 seed 공유 ──
    for A, cell in PL_CELLS:
        ckey = int(hashlib.md5(cell.encode()).hexdigest(), 16) % 997
        N = Nof[(int(A), cell)]
        cfgs = cfg_union(r, A, cell)
        for rep in range(1, REPS_P + 1):
            s1, s2 = seeds_p(1000 * int(A) + ckey, rep)
            for cfg in cfgs:
                for tier, pl, suf in (("T17pB", "QGSP_BERT_HP", "QB"),
                                      ("T17pF", "FTFP_BERT_HP", "FB")):
                    emit(tier, A, cell, cfg, rep, s1, s2, N,
                         f"{cell}__A{int(A)}_{cfg}__T17p{suf}_r{rep}",
                         pl)

    R = pd.DataFrame(runs)
    R.to_csv(os.path.join(T17, "t17x_runs.csv"), index=False)

    # 요약
    rate = {"경질": 78e3, "경계인접": 111e3}
    typ = {(int(p.areal), p.cell): p.typ for _, p in plan.iterrows()}
    R["typ"] = [typ[(a, c)] for a, c in zip(R.areal, R.cell)]
    for t, g in R.groupby("tier"):
        sec = sum(n / rate[ty] for n, ty in zip(g.N, g.typ))
        print(f"{t}: {len(g)}런, {g.N.sum():.2e} 입자 "
              f"→ ~{sec / 3600:.2f} 코어시간 (벽시계≈최장런)")


if __name__ == "__main__":
    main()
