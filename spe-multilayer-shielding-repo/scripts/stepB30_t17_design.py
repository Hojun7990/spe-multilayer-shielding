# -*- coding: utf-8 -*-
# stepB30_t17_design.py — 6차 과업3: T17 고통계 재실행 설계 + 런 매크로 생성
# 출력: t17/t17_runs.csv(매니페스트), t17/t17_seeds.csv, t17/T17_설계.md,
#       geant4/config/layers/layers_A10_T_*.txt (신규 4개),
#       geant4/macros/gps/gps_<cell>_pen.mac (경질 1셀용),
#       geant4/macros/runs/T17/run_T17-*.mac
import sys, os, hashlib, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from stepB27_claim_audit import load
from stepB28_var_ratio import family

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G4 = os.path.join(ROOT, "geant4")
T17 = os.path.join(ROOT, "t17")

# ── 셀 선정 (6차 지시서: 면밀도 10/20, 경질 3 + 경계인접 2) ──
# dist = 관측 경계까지의 거리(셀 단위, stepB t17_cells 계산값)
CELLS = {
    10.0: [
        ("g1=-0.50_Rb=3.000", "경질",  "최경질 대표(경계+5.6셀), p27 주장 H1 영역"),
        ("g1=+1.50_Rb=1.845", "경질",  "중간대 대표(경계+4.2셀), p27 주장 H3 영역"),
        ("g1=+2.50_Rb=3.000", "경질",  "큰γ1·큰Rb 대표(경계+4.5셀), p27 주장 H2 영역"),
        ("g1=+1.00_Rb=0.430", "경계인접", "경계+1.4셀"),
        ("g1=+2.50_Rb=1.135", "경계인접", "경계+2.4셀"),
    ],
    20.0: [
        ("g1=-0.50_Rb=3.000", "경질",  "최경질 대표(경계+5.5셀), p27 주장 H1 영역"),
        ("g1=+1.50_Rb=1.845", "경질",  "중간대 대표(경계+3.4셀), p27 주장 H3 영역"),
        ("g1=+2.50_Rb=3.000", "경질",  "큰γ1·큰Rb 대표(경계+3.5셀), p27 주장 H2 영역"),
        ("g1=+1.00_Rb=0.698", "경계인접", "경계+2.0셀"),
        ("g1=+2.50_Rb=1.135", "경계인접", "경계+1.5셀"),
    ],
}
# 법선입사(pen) 추가 런: 경질 영역 셀 1개 (기존 지도 연결용)
PEN_CELL = (10.0, "g1=-0.50_Rb=3.000")
# 1단계 파일럿: A20 경질 1 + 경계인접 1
PILOT = [(20.0, "g1=+1.50_Rb=1.845"), (20.0, "g1=+1.00_Rb=0.698")]

VR = {"경질": 0.418, "경계인접": 1.000}   # 과업1 실측 분산비(전부비영/경계인접)
N0, CAP, NFLOOR = 5e4, 2_000_000, 100_000
REPS = 2

# ── 구성 집합 ──
T3 = ['P_Al-B4C_2575','P_Al-B4C_5050','P_Al-B4C_7525','P_Al-HDPE_7525',
      'P_Al-W_7525','P_LiH-W_7525','P_W-Al_2575','P_W-Al_5050',
      'P_W-HDPE_2575','P_W-HDPE_5050','P_W-LiH_2575','P_W-LiH_5050']
T4_2L = ['P_B4C-Al_5050','P_HDPE-B4C_5050','P_HDPE-LiH_5050','P_LiH-HDPE_5050',
         'P_W-HDPE_5050','P_W-LiH_5050','S_HDPE','S_LiH']
T_STAR = ['T_Al-HDPE-B4C','T_B4C-HDPE-Al','T_HDPE-Al-W','T_W-Al-HDPE']

def cfg_set(r, A, cell):
    """상위5 + 계열대표(계열평균 최근접 5개) + Table3(12) + Table4 이층승자(8) + 삼층(4)"""
    sub = r[(r.cell==cell) & np.isclose(r.areal_gcm2,A)
            & ~r.cfg.astype(str).str.startswith("T_")
            & (r.dose_Gy_per_primary>0)]
    s = sub.sort_values("dose_Gy_per_primary")
    top5 = s.cfg.head(5).tolist()
    fam = sub.assign(fam=sub.cfg.map(family))
    fmean = fam.groupby("fam").dose_Gy_per_primary.mean()
    rep = []
    for f_, mu in fmean.items():
        d = fam[fam.fam==f_]
        rep.append(d.iloc[(d.dose_Gy_per_primary-mu).abs().argmin()].cfg)
    union = list(dict.fromkeys(top5+rep+T3+T4_2L))
    return union + T_STAR

# ── 입자 수 (1·2위 10% 차이 2σ 검출 기준) ──
def plan_N(r, A, cell, typ):
    sub = r[(r.cell==cell) & np.isclose(r.areal_gcm2,A)
            & ~r.cfg.astype(str).str.startswith("T_")
            & (r.dose_Gy_per_primary>0)]
    s = sub.sort_values("dose_Gy_per_primary").head(2)
    d1,s1 = s.dose_Gy_per_primary.iloc[0], s.dose_Gy_sigma.iloc[0]
    d2,s2 = s.dose_Gy_per_primary.iloc[1], s.dose_Gy_sigma.iloc[1]
    sp0 = np.hypot(s1,s2); d = (d1+d2)/2
    Nreq = N0*(sp0*np.sqrt(VR[typ])/(0.05*d))**2
    N = int(np.clip(round(Nreq,-4), NFLOOR, CAP))
    mde = 2*sp0*np.sqrt(N0/N)*np.sqrt(VR[typ])/d   # N에서 2σ로 검출 가능한 최소비
    return N, Nreq, mde

# ── seed 설계: 같은 셀·같은 반복 안 모든 구성이 같은 seed 쌍을 공유 ──
# v2: iso 파일럿(110089, 구 seed 70000+/300017+)과 독립이어야 하므로 새 범위.
#     a ≡ 333/433 (mod 1000), b의 차이 104984는 7919의 배수가 아니라 구 seed와 충돌 없음.
def seedpair(cell_key, rep):
    a = 173333 + 1000*cell_key + 100*rep
    b = 405001 + 7919*cell_key + 131*rep
    return a, b

def layer_file(A, cfg):
    if A == 10.0:
        return f"config/layers/layers_A10_{cfg}.txt"
    return f"config/layers/layers_{cfg}.txt"

def gps_mac(cell, pen=False):
    # cos 런은 _cos 변형(/gps/ang/type cos) 사용 — 기본 gps_<cell>.mac은 iso (110089 오류 원인)
    return f"macros/gps/gps_{cell}{'_pen' if pen else '_cos'}.mac"

def tag(A, cell, cfg, rep, pen=False):
    suff = "_pen" if pen else ""
    r = f"__T17{'r' if pen else 'cr'}{rep}"   # cos=cr(재생성), pen=r(미실행)
    return f"{cell}__A{int(A)}_{cfg}{suff}{r}"

def main():
    os.makedirs(T17, exist_ok=True)
    os.makedirs(os.path.join(G4,"macros","runs","T17"), exist_ok=True)
    r = load()
    r = r[~r.tag.str.contains(r"_hiN|_hiNb|_N\d|_seedB|_g2|_cos|_beam|_N500k", regex=True)]

    # A10 삼층 층 파일 생성 (20→10 g/cm², 층당 10/3)
    for cfg in T_STAR:
        p = os.path.join(G4,"config","layers",f"layers_A10_{cfg}.txt")
        if not os.path.exists(p):
            src = os.path.join(G4,"config","layers",f"layers_{cfg}.txt")
            mats = [l.split()[0] for l in open(src,encoding="utf-8") if l.strip() and not l.startswith("#")]
            with open(p,"w",encoding="utf-8") as f:
                f.write("# material areal_g_cm2 (바깥 -> 안쪽)\n")
                for m in mats: f.write(f"{m} {10/3:.4f}\n")
            print("created", p)

    # pen gps 매크로 (경질 셀용)
    pen_cell = PEN_CELL[1]
    src = os.path.join(G4,"macros","gps",f"gps_{pen_cell}.mac")
    dst = os.path.join(G4,"macros","gps",f"gps_{pen_cell}_pen.mac")
    if not os.path.exists(dst):
        with open(dst,"w",encoding="utf-8") as f:
            f.write(open(src,encoding="utf-8").read().rstrip()+"\n\n"
                    "# 의도적 법선입사 (T17): iso 타입 + direction → +z 고정\n"
                    "# 구 버그/기존 지도와 동일 의미\n"
                    "/gps/direction 0 0 1\n")
        print("created", dst)

    # cos gps 변형 생성: /gps/ang/type iso → cos (맥스웰 코사인 분포, direction 없음)
    for A in CELLS:
        for cell, _, _ in CELLS[A]:
            src = os.path.join(G4, "macros", "gps", f"gps_{cell}.mac")
            dst = os.path.join(G4, "macros", "gps", f"gps_{cell}_cos.mac")
            if not os.path.exists(dst):
                t = open(src, encoding="utf-8").read()
                assert "/gps/ang/type iso" in t, src
                t = t.replace("/gps/ang/type iso", "/gps/ang/type cos")
                assert "/gps/direction" not in t
                with open(dst, "w", encoding="utf-8") as f:
                    f.write(t.rstrip() + "\n")
                print("created", dst)

    # 셀 순서: 파일럿 → 나머지 A20 → A10 → pen
    order = []
    seen = set()
    for A,cell in PILOT:
        typ = next(t for c,t,w in CELLS[A] if c==cell)
        order.append((A,cell,typ,1)); seen.add((A,cell))
    for A in (20.0,10.0):
        for cell,typ,why in CELLS[A]:
            if (A,cell) not in seen:
                order.append((A,cell,typ,2))
    order.append((PEN_CELL[0],PEN_CELL[1],"경질",2));  # pen 블록 (마지막)

    runs, seeds, nplan = [], {}, []
    idx = 0
    for i,(A,cell,typ,stage) in enumerate(order):
        pen = (A,cell)==PEN_CELL and i==len(order)-1
        N,Nreq,mde = plan_N(r,A,cell,typ)
        cfgs = cfg_set(r,A,cell)
        ckey = int(hashlib.md5(cell.encode()).hexdigest(),16)%997
        for rep in (1,2):
            s1,s2 = seedpair(1000*int(A)+ckey, rep)
            seeds[(A,cell,rep,pen)] = (s1,s2)
            for cfg in cfgs:
                idx += 1
                lf = layer_file(A,cfg)
                assert os.path.exists(os.path.join(G4,lf)), lf
                tg = tag(A,cell,cfg,rep,pen)
                mac = (f"# T17-{idx:05d}: {cell} A{int(A)} {cfg} rep{rep}"
                       f"{' pen' if pen else ' cos'} stage{stage}\n"
                       f"/shielding/layerFile {lf}\n"
                       f"/shielding/out/tag {tg}\n"
                       f"/shielding/out/file results_g4t17.csv\n"
                       f"/control/execute {gps_mac(cell,pen)}\n"
                       f"/run/initialize\n"
                       f"/random/setSeeds {s1} {s2}\n"
                       f"/run/beamOn {N}\n")
                mp = os.path.join(G4,"macros","runs","T17",f"run_T17-{idx:05d}.mac")
                with open(mp,"w",encoding="utf-8") as f: f.write(mac)
                runs.append(dict(idx=idx,stage=stage,areal=int(A),cell=cell,
                                 cfg=cfg,rep=rep,src="pen" if pen else "cos",
                                 N=N,seed1=s1,seed2=s2,tag=tg))
        nplan.append(dict(stage=stage,areal=int(A),cell=cell,typ=typ,
                          pen=pen,N=N,Nreq=Nreq,mde=mde,ncfg=len(cfgs),
                          nrun=len(cfgs)*REPS))

    import pandas as pd
    R = pd.DataFrame(runs)
    R.to_csv(os.path.join(T17,"t17_runs.csv"),index=False)
    S = pd.DataFrame([dict(areal=k[0],cell=k[1],rep=k[2],src="pen" if k[3] else "cos",
                           seed1=v[0],seed2=v[1]) for k,v in seeds.items()])
    S.to_csv(os.path.join(T17,"t17_seeds.csv"),index=False)
    P = pd.DataFrame(nplan)
    P.to_csv(os.path.join(T17,"t17_plan.csv"),index=False)

    # 요약 출력
    for p in nplan:
        print(f"S{p['stage']} A{p['areal']} {p['cell']} [{p['typ']}]{' pen' if p['pen'] else ''}: "
              f"{p['ncfg']}cfg×{REPS}rep={p['nrun']}런 N={p['N']:.0e} "
              f"(N_req={p['Nreq']:.1e}, 최소검출비={p['mde']*100:.0f}%)")
    hrs = {100000:0.3,1000000:2.8,2000000:5.5}
    tot = sum(p['nrun']*hrs[min(hrs,key=lambda h:abs(h-p['N']))] for p in nplan)
    s1n = P[P.stage==1].nrun.sum(); s1t = sum(p['nrun']*hrs[min(hrs,key=lambda h:abs(h-p['N']))] for p in nplan if p['stage']==1)
    print(f"\n총 {idx}런 · 예상 코어시간 ~{tot:.0f}h | 1단계 {s1n}런 ~{s1t:.0f}h")

if __name__ == "__main__":
    main()
