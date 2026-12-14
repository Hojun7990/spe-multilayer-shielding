# -*- coding: utf-8 -*-
"""stepC02_t18_design.py — 11차 지시서 과업B: T18 보완 캠페인 설계·생성.

생성물(전부 신규 이름 — 기존 파일 덮어쓰기 없음):
  geant4/macros/runs/T18pB/  — QGSP_BERT_HP × Cell4·8 × T17b구성 × 10독립rep
                               (Cell8은 검토 옵션①로 N=4e6 상향)
  geant4/macros/runs/T18pI/  — QGSP_INCLXX_HP × 동일 (PHYSLIST는 -v로 전달)
  geant4/macros/runs/T18v/   — 사후선택 편향 제거: 셀별 명목1·2위+혼합1개 ×10독립rep
                               (HOLD — T18e 후 E>cut 재설계, 제출 금지)
  geant4/macros/runs/T18e/   — Cell7·10 저에너지 E≤50 + E≤80 MeV 컷오프 검증 (20런)
  geant4/macros/runs/T18s/   — 수소다량 3층 4종 × 4스펙트럼 × 2rep
                               + GLE05/GLE10 cos 대조군 6종 × 2rep (검토 수정③)
  geant4/macros/runs/T18sm/  — 물리목록 스모크 3개 (BIC/BERT/INCLXX)
  geant4/macros/gps/gps_*_cos_E050.mac, *_E080.mac — 저에너지 변형
                               (inter를 point 뒤로 — 검토 수정①)
  geant4/config/layers/layers_T_*.txt — 수소다량 3층 4종 (A20 균등)
  t18/t18_runs.csv           — 매니페스트
seed: (300_000_000+i, 500_000_000+i) 신규 영역 — 기존 매니페스트와 충돌 검증.
"""
import os, math
import numpy as np
import pandas as pd
from pathlib import Path

sys_path = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(sys_path))
sys.stdout.reconfigure(encoding="utf-8")
ROOT = sys_path.parent
G = ROOT / "geant4"
T18 = ROOT / "t18"
T18.mkdir(exist_ok=True)

# ---------------------------------------------------------------- seeds ----
used_s1, used_s2, used_pair = set(), set(), set()
for f in ("t17_seeds.csv", "t17_runs.csv", "t17x_runs.csv", "t17c_runs.csv"):
    m = pd.read_csv(ROOT / "t17" / f)
    if {"seed1", "seed2"} <= set(m.columns):
        used_s1.update(m["seed1"].tolist())
        used_s2.update(m["seed2"].tolist())
        used_pair.update(zip(m["seed1"].tolist(), m["seed2"].tolist()))
S1_BASE, S2_BASE = 300_000_000, 500_000_000
def seeds(i):
    s1, s2 = S1_BASE + i, S2_BASE + i
    assert s1 < 2**31 - 1 and s2 < 2**31 - 1
    assert s1 not in used_s1 and s2 not in used_s2 and (s1, s2) not in used_pair
    return s1, s2

# ------------------------------------------------------------ 참조 데이터 ----
x = pd.read_csv(ROOT / "t17" / "t17x_runs.csv")
gx = pd.read_csv(G / "results_g4t17x.csv")
t17b = x[x.tier == "T17b"].merge(
    gx[["tag", "dose_Gy_per_primary", "dose_Gy_sigma"]], on="tag", how="inner")
runs17 = pd.read_csv(ROOT / "t17" / "t17_runs.csv")
g17 = pd.read_csv(G / "results_g4t17.csv")

CELLNO = {("g1=-0.50_Rb=3.000", 10): 1, ("g1=-0.50_Rb=3.000", 20): 2,
          ("g1=+1.50_Rb=1.845", 10): 3, ("g1=+1.50_Rb=1.845", 20): 4,
          ("g1=+2.50_Rb=3.000", 10): 5, ("g1=+2.50_Rb=3.000", 20): 6,
          ("g1=+1.00_Rb=0.430", 10): 7, ("g1=+1.00_Rb=0.698", 20): 8,
          ("g1=+2.50_Rb=1.135", 10): 9, ("g1=+2.50_Rb=1.135", 20): 10}

def gps_cos(cell):
    return f"macros/gps/gps_{cell}_cos.mac"

def layer_path(cfg, areal):
    pref = "" if areal == 20 else f"A{int(areal)}_"
    cand = G / "config" / "layers" / f"layers_{pref}{cfg}.txt"
    if not cand.exists():
        cand = G / "config" / "layers" / f"layers_{cfg}.txt"
    return cand

def macro_lines(tier, idx, cell, areal, cfg, rep, N, s1, s2,
                outcsv, tag_suffix, gps=None, extra=()):
    gps = gps or gps_cos(cell)
    lay = layer_path(cfg, areal)
    assert lay.exists(), f"layer 없음: {cfg} A{areal}"
    rel = lay.relative_to(G).as_posix()
    tag = f"{cell}__A{int(areal)}_{cfg}{tag_suffix}"
    lines = [f"# {tier}-{idx:05d}: {cell} A{int(areal)} {cfg} rep{rep}",
             f"/shielding/layerFile {rel}",
             f"/shielding/out/tag {tag}",
             f"/shielding/out/file {outcsv}"]
    lines += list(extra)
    lines += [f"/control/execute {gps}", "/run/initialize",
              f"/random/setSeeds {s1} {s2}", f"/run/beamOn {N}"]
    return tag, "\n".join(lines) + "\n"

manifest = []
widx = 0
def emit(tier, cell, areal, cfg, rep, N, outcsv, tag_suffix, gps=None,
         extra=(), note=""):
    global widx
    widx += 1
    s1, s2 = seeds(widx)
    tag, txt = macro_lines(tier, widx, cell, areal, cfg, rep, N, s1, s2,
                           outcsv, tag_suffix, gps, extra)
    d = G / "macros" / "runs" / tier
    d.mkdir(parents=True, exist_ok=True)
    (d / f"run_{tier}-{widx:05d}.mac").write_text(txt, encoding="utf-8",
                                                  newline="\n")
    manifest.append(dict(idx=widx, tier=tier, cell=cell, areal=areal, cfg=cfg,
                         rep=rep, N=N, seed1=s1, seed2=s2, tag=tag, note=note))

# ============================================================ T18_phys ======
# Cell4(+1.50_1.845@A20), Cell8(+1.00_0.698@A20) — T17b와 동일 10구성, 10rep
PHYS_CELLS = [("g1=+1.50_Rb=1.845", 20), ("g1=+1.00_Rb=0.698", 20)]
print("=== T18_phys (QGSP_BERT_HP / QGSP_INCLXX_HP, 독립 10rep) ===")
physN = {}
# 검토 옵션① 채택: Cell8(+1.00_0.698@A20) N 상향 2e6 → 4e6
N_UP = {("g1=+1.00_Rb=0.698", 20): 4_000_000}
for cell, areal in PHYS_CELLS:
    cfgs = sorted(t17b[(t17b.cell == cell) & (t17b.areal == areal)]
                  ["cfg"].unique())
    N0 = int(t17b[(t17b.cell == cell) & (t17b.areal == areal)]["N"].iloc[0])
    N = N_UP.get((cell, areal), N0)
    physN[(cell, areal)] = N
    cellno = CELLNO[(cell, areal)]
    print(f"Cell{cellno} {cell} A{areal}: {len(cfgs)}구성 ×10rep ×N={N:,}"
          f"{'' if N==N0 else f'(상향 {N0:,}→)'} ×2목록")
    for cfg in cfgs:
        for rep in range(1, 11):
            for tier, lst, sfx in (("T18pB", "QGSP_BERT_HP", "pBr"),
                                   ("T18pI", "QGSP_INCLXX_HP", "pIr")):
                emit(tier, cell, areal, cfg, rep, N,
                     "results_g4t18x.csv",
                     f"__T18{sfx}{rep}", note=f"phys={lst}")

# ------------------------------------------------------------ T18_indep ----
print("\n=== T18_indep (명목1·2위 + 혼합1개, 독립 10rep) ===")
# 셀별 T17b 명목 1·2위
top2 = {}
for (cell, areal), sub in t17b.groupby(["cell", "areal"]):
    piv = sub.pivot_table(index="cfg", columns="rep",
                          values="dose_Gy_per_primary", aggfunc="mean").dropna()
    dbar = piv.mean(axis=1).sort_values()
    top2[(cell, areal)] = list(dbar.index[:2])
# 셀별 최선 'H외층+W/Al내층' 혼합 (T17 전체 자료, cos)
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

for (cell, areal), t2 in sorted(top2.items(), key=lambda kv: CELLNO[kv[0]]):
    cellno = CELLNO[(cell, areal)]
    N = int(t17b[(t17b.cell == cell) & (t17b.areal == areal)]["N"].iloc[0])
    mix = best_mixed(cell, areal)
    sel = t2 + ([mix] if mix and mix not in t2 else [])
    print(f"Cell{cellno:>2} {cell} A{areal}: {sel} ×10rep ×N={N:,}")
    for cfg in sel:
        for rep in range(1, 11):
            emit("T18v", cell, areal, cfg, rep, N, "results_g4t18v.csv",
                 f"__T18vr{rep}",
                 note="HOLD:indep-val (T18e 완료 후 E>cut 재설계 예정, 제출금지)")

# ------------------------------------------------- T18e 저에너지 컷오프 ----
print("\n=== T18e 저에너지 컷오프 검증 (Cell7·10, E≤50 MeV) ===")
# 스펙트럼 CSV에서 E≤cut 플루언스 분율 계산
def low_frac(cell, emax):
    csv = ROOT / "results" / "spectra" / "grid" / f"{cell}.csv"
    d = pd.read_csv(csv)
    E, w = d["E_MeV"].values, d["dF_dE_cm-2_MeV-1"].values
    tot = np.trapezoid(w, E)
    lo = np.trapezoid(w[E <= emax], E[E <= emax])
    return lo / tot

GPS_DIR = G / "macros" / "gps"
CUT_REC = []   # (cell, nominal_cut, E_boundary, n_pts, frac)
for cell, areal in [("g1=+1.00_Rb=0.430", 10), ("g1=+2.50_Rb=1.135", 20)]:
    src = GPS_DIR / f"gps_{cell}_cos.mac"
    lines = src.read_text(encoding="utf-8").splitlines()
    # /gps/hist/inter 는 head에서 빼서 point 전부 다음에 둔다 (검토 수정①)
    head = [l for l in lines
            if not l.startswith("/gps/hist/point")
            and not l.startswith("/gps/hist/inter")]
    inter = [l for l in lines if l.startswith("/gps/hist/inter")] \
        or ["/gps/hist/inter Lin"]
    pts = [l.split()[1:3] for l in lines if l.startswith("/gps/hist/point")]
    for cut in (50.0, 80.0):
        kp = [(e, w) for e, w in pts if float(e) <= cut]
        keep = [f"/gps/hist/point {e} {w}" for e, w in kp]
        ebd = max(float(e) for e, _ in kp)   # 마지막 경계 에너지
        frac = low_frac(cell, cut)
        CUT_REC.append((cell, cut, ebd, len(keep), frac))
        out = GPS_DIR / f"gps_{cell}_cos_E{int(cut):03d}.mac"
        body = (f"# 저에너지 컷오프 변형 — 원본 {src.name}\n"
                f"# E≤{cut:g} MeV 점 {len(keep)}/{len(pts)}개 유지, "
                f"마지막 경계 에너지 E_boundary={ebd:.4f} MeV, "
                f"플루언스 분율={frac:.4%}\n"
                f"# (여집합 E>{ebd:.4f} MeV와 합산 시 100.000% 정합)\n")
        body += "\n".join(head + keep + inter) + "\n"
        out.write_text(body, encoding="utf-8", newline="\n")
        print(f"  {cell}: E≤{cut:g} → {out.name}  "
              f"({len(keep)}점, 경계 {ebd:.4f} MeV, 플루언스분율 {frac:.4%})")

E_CFGS = ["S_LiH", "S_HDPE", "S_Al", "P_LiH-HDPE_5050", "P_HDPE-LiH_5050"]
for cell, areal in [("g1=+1.00_Rb=0.430", 10), ("g1=+2.50_Rb=1.135", 20)]:
    cellno = CELLNO[(cell, areal)]
    for cut in (50, 80):
        ebd = [r[2] for r in CUT_REC
               if r[0] == cell and int(r[1]) == cut][0]
        for cfg in E_CFGS:
            emit("T18e", cell, areal, cfg, 1, 2_000_000,
                 "results_g4t18e.csv", f"__T18e{cut}",
                 gps=f"macros/gps/gps_{cell}_cos_E{cut:03d}.mac",
                 note=f"lowE{cut} Cell{cellno} Ebd={ebd:.4f}MeV")

# ---------------------------------------------------------- T18_3layer -----
print("\n=== T18_3layer (수소≥2/3 3층 × 4스펙트럼 × 2rep) ===")
LAYERS_DIR = G / "config" / "layers"
NEW3 = {"T_LiH-HDPE-B4C": ["LiH", "HDPE", "B4C"],
        "T_HDPE-LiH-B4C": ["HDPE", "LiH", "B4C"],
        "T_HDPE-LiH-Al": ["HDPE", "LiH", "Al"],
        "T_LiH-HDPE-W": ["LiH", "HDPE", "W"]}
for name, mats in NEW3.items():
    p = LAYERS_DIR / f"layers_{name}.txt"
    body = "# material areal_g_cm2 (바깥 -> 안쪽)\n" + "".join(
        f"{m} 6.6667\n" for m in mats)
    p.write_text(body, encoding="utf-8", newline="\n")
    print(f"  layer: {p.name}  ({' + '.join(mats)}, 각 6.6667 g/cm²)")

SPECS = [("GLE05_Feb1956", "macros/gps/gps_GLE05_Feb1956_cos.mac", 1_000_000),
         ("GLE10_Nov1960", "macros/gps/gps_GLE10_Nov1960_cos.mac", 1_000_000),
         ("g1=-0.50_Rb=3.000", None, 200_000),
         ("g1=+1.50_Rb=1.845", None, 1_560_000)]
for spec, gps, N in SPECS:
    gps = gps or f"macros/gps/gps_{spec}_cos.mac"
    assert (G / gps).exists(), gps
    for cfg in NEW3:
        for rep in (1, 2):
            emit("T18s", spec, 20, cfg, rep, N, "results_g4t18s.csv",
                 f"__T18sr{rep}", gps=gps, note="3layer")

# 검토 수정③: GLE05/GLE10 cos 20 g/cm² 대조군(1·2층 + 비수소 3층) 추가
BASE3 = ["S_LiH", "S_HDPE", "P_LiH-HDPE_5050", "P_HDPE-LiH_5050",
         "T_Al-HDPE-B4C", "T_HDPE-Al-W"]
print("\n  T18s GLE 기준선 대조군:", ", ".join(BASE3))
for spec in ("GLE05_Feb1956", "GLE10_Nov1960"):
    gps = f"macros/gps/gps_{spec}_cos.mac"
    for cfg in BASE3:
        for rep in (1, 2):
            emit("T18s", spec, 20, cfg, rep, 1_000_000,
                 "results_g4t18s.csv", f"__T18sbr{rep}", gps=gps,
                 note="GLE baseline")

# ------------------------------------------------------------- smoke -------
print("\n=== T18sm 물리목록 스모크 (각 1런, N=1e5) ===")
for lst in ("QGSP_BIC_HP", "QGSP_BERT_HP", "QGSP_INCLXX_HP"):
    emit("T18sm", "g1=+1.50_Rb=1.845", 20, "S_HDPE", 1, 100_000,
         "results_g4t18sm.csv", f"__T18sm_{lst.replace('_HP','')}",
         note=f"smoke phys={lst}")

# ------------------------------------------------------------ 비용·검증 ----
mf = pd.DataFrame(manifest)
mf.to_csv(T18 / "t18_runs.csv", index=False)
pd.DataFrame(CUT_REC, columns=["cell", "nominal_cut_MeV", "E_boundary_MeV",
                               "n_points", "fluence_frac"]).to_csv(
    T18 / "t18e_cuts.csv", index=False)
print("\n=== 비용 추정 (10^6입자당 ~20 s 가정) ===")
tot = 0
for tier, sub in mf.groupby("tier"):
    n = sub["N"].sum()
    hrs = n / 1e6 * 20 / 3600
    tot += hrs
    print(f"  {tier}: {len(sub)}런  {n / 1e6:.1f}×10⁶입자  ≈{hrs:.2f} 코어시간")
print(f"  합계 ≈ {tot:.2f} 코어시간")

print("\n=== seed 충돌 검증 ===")
allpairs = set(zip(mf.seed1, mf.seed2))
print(f"  매니페스트 {len(mf)}런 — s1 범위 {mf.seed1.min()}–{mf.seed1.max()},"
      f" s2 {mf.seed2.min()}–{mf.seed2.max()}")
print(f"  기존(t17_seeds/t17_runs/t17x/t17c)와 쌍 충돌: "
      f"{len(allpairs & used_pair)}  s1 값 충돌: {len(set(mf.seed1)&used_s1)}"
      f"  s2 값 충돌: {len(set(mf.seed2)&used_s2)}")
assert not (allpairs & used_pair)

print("\n=== Cell8(+1.00_0.698@A20) N 상향 필요성 — T17b 반복간 sd ===")
for cell, areal in PHYS_CELLS:
    sub = t17b[(t17b.cell == cell) & (t17b.areal == areal)]
    piv = sub.pivot_table(index="cfg", columns="rep",
                          values="dose_Gy_per_primary", aggfunc="mean").dropna()
    dbar = piv.mean(axis=1)
    rel_sd = piv.std(axis=1, ddof=1) / dbar
    se10 = rel_sd / math.sqrt(10)
    print(f"  Cell{CELLNO[(cell,areal)]} {cell} A{areal} N={physN[(cell,areal)]:,}:"
          f"  반복간 상대sd 중앙 {rel_sd.median():.3%} (최대 {rel_sd.max():.3%})"
          f"  → mean-of-10 SE 중앙 {se10.median():.3%} (최대 {se10.max():.3%})")
    seN = se10.median() / math.sqrt(physN[(cell, areal)]
                                  / int(t17b[(t17b.cell == cell)
                                             & (t17b.areal == areal)]
                                        ["N"].iloc[0]))
    print(f"    ·현 N 기준 목록-간 평균차 SE ≈ √2×{seN:.3%} = "
          f"{math.sqrt(2)*seN:.3%} — 5% 체계차 검출 "
          f"{'가능' if math.sqrt(2)*seN < 0.025 else '한계'}")

print("\n=== 점검목록 자동 확인 ===")
bad = []
for tier_dir in (G / "macros" / "runs").glob("T18*"):
    for f in tier_dir.glob("run_*.mac"):
        b = f.read_bytes()
        if b"\r" in b or b.startswith(b"\xef\xbb\xbf"):
            bad.append(str(f))
for f in GPS_DIR.glob("*_E0*0.mac"):
    b = f.read_bytes()
    if b"\r" in b or b.startswith(b"\xef\xbb\xbf"):
        bad.append(str(f))
print(f"  CRLF/BOM 위반: {len(bad)}  {bad if bad else '— 전부 통과'}")
print(f"  매크로 수: "
      + ", ".join(f"{d.name}={len(list(d.glob('run_*.mac')))}"
                  for d in sorted((G/'macros'/'runs').glob('T18*'))))

# -------------------------------------------- Phase 2A 제출 명령 (출력용) ----
sm = mf[mf.tier == "T18sm"]
def smfile(note):
    i = sm[sm.note.str.contains(note)].idx.iloc[0]
    return f"macros/runs/T18sm/run_T18sm-{i:05d}.mac"
print("\n=== Phase 2A 제출 명령 (T18sm 3건 + T18e 20건) ===")
print("# 0) 헤더 사전 생성 (append 중복 방지) — 클러스터 ~/geant4에서:")
print("head -1 results_g4t17c.csv  > results_g4t18e.csv")
print("head -1 results_g4t17c.csv  > results_g4t18sm.csv")
print("head -1 results_g4t17c_diag.csv > results_g4t18e_diag.csv")
print("head -1 results_g4t17c_diag.csv > results_g4t18sm_diag.csv")
print("# 1) T18sm 물리목록 스모크 3건 — 단일잡(배열 아님), PHYSLIST 각각 지정:")
for lst in ("QGSP_BIC_HP", "QGSP_BERT_HP", "QGSP_INCLXX_HP"):
    print(f"qsub -v MACRO={smfile(lst)},PHYSLIST={lst} job_pbs_single.sh")
print("# 2) T18e 20런 배열 (정렬된 매크로 목록의 N번째 선택 방식):")
print("qsub -J 1-20 -v TIER=T18e job_pbs_array_hin.sh")
print("# T18v 290런은 HOLD — T18e 완료 후 E>cut 재설계 예정, 제출 금지")
print("#   재설계 시 Cell5는 T17c 등록 1·2위(P_LiH-HDPE_5050, S_LiH) 사용")

print("\n끝. 매니페스트: t18/t18_runs.csv")
