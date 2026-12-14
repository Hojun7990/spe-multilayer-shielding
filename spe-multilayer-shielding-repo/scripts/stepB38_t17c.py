# -*- coding: utf-8 -*-
# stepB38_t17c.py — T17c: +2.50_Rb=3.000@A10 등록 상위4구성 고반복 확인.
#  목적: 등록 1위 P_LiH-HDPE_5050이 T17b 집합에 없어 재현 확인 불가였던 셀을
#        등록 상위 4구성(P_LiH-HDPE_5050, S_LiH, S_HDPE, P_HDPE-LiH_5050)으로
#        cos·반복10회·계획N·신규 seed로 재측정 — 등록 판정과 사후 고반복 확인 병기용.
# 산출: geant4/macros/runs/T17c/*.mac (40개), t17/t17c_runs.csv (매니페스트)
import os, hashlib
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G4 = os.path.join(ROOT, "geant4")
T17 = os.path.join(ROOT, "t17")

CELL, A, N = "g1=+2.50_Rb=3.000", 10, 2_000_000
CFGS = ["P_LiH-HDPE_5050", "S_LiH", "S_HDPE", "P_HDPE-LiH_5050"]
REPS = 10
OUT = "results_g4t17c.csv"

# seed 영역: 기존 t17(<1M), T17x s1≈10–176M / s2≈40–901M 와 쌍 불겹침
# (같은 셀 ckey라도 base가 다름 → (s1,s2) 쌍 유일). 최대 s2≈291M < 2^31.
def seeds_c(ckey, rep):
    return (200_000_003 + 7919 * ckey + 101 * rep,
            250_000_019 + 40999 * ckey + 1024 * rep)


def main():
    ckey = int(hashlib.md5(CELL.encode()).hexdigest(), 16) % 997
    runs = []
    idx = 0
    d = os.path.join(G4, "macros", "runs", "T17c")
    os.makedirs(d, exist_ok=True)
    for rep in range(1, REPS + 1):
        s1, s2 = seeds_c(ckey, rep)          # rep 내 4구성 공유(CRN)
        for cfg in CFGS:
            idx += 1
            lf = f"config/layers/layers_A10_{cfg}.txt"
            assert os.path.exists(os.path.join(G4, lf)), lf
            tg = f"{CELL}__A{A}_{cfg}__T17c_r{rep}"
            mac = (f"# T17c-{idx:05d}: {CELL} A{A} {cfg} rep{rep} 고반복확인\n"
                   f"/shielding/layerFile {lf}\n"
                   f"/shielding/out/tag {tg}\n"
                   f"/shielding/out/file {OUT}\n"
                   f"/control/execute macros/gps/gps_{CELL}_cos.mac\n"
                   f"/run/initialize\n"
                   f"/random/setSeeds {s1} {s2}\n"
                   f"/run/beamOn {N}\n")
            with open(os.path.join(d, f"run_T17c-{idx:05d}.mac"),
                      "w", encoding="utf-8") as f:
                f.write(mac)
            runs.append(dict(tier="T17c", areal=A, cell=CELL, cfg=cfg,
                             rep=rep, N=N, seed1=s1, seed2=s2, tag=tg))
    R = pd.DataFrame(runs)
    R.to_csv(os.path.join(T17, "t17c_runs.csv"), index=False)
    print(f"T17c: {len(R)}런  총 {R.N.sum():.2e} 입자 "
          f"→ ~{R.N.sum()/78e3/3600:.2f} 코어시간 (경질 78k/s)")
    # seed 충돌 점검
    allseeds = set(zip(R.seed1, R.seed2))
    for f in ("t17_seeds.csv", "t17x_runs.csv", "t17_runs.csv"):
        p = os.path.join(T17, f)
        if os.path.exists(p):
            o = pd.read_csv(p)
            if {"seed1", "seed2"} <= set(o.columns):
                clash = allseeds & set(zip(o.seed1, o.seed2))
                print(f"  seed 충돌 vs {f}: {len(clash)}")


if __name__ == "__main__":
    main()
