# -*- coding: utf-8 -*-
"""
gen_t16.py — T16 매크로 세트 생성 (지시서 과업6 + 추가지시 일곱째)

T16 = 32 잡 (job_pbs_array_hin.sh, TIER=T16, 런당 N=1e6, walltime 10h 내)

  idx 1–6   법선입사 평행빔 6런: 3구성 × GLE05/GLE10
            → 적중비·적중당 침적 진단 + 구 CSV(T1, N=1e5)와의 재현성 확인
  idx 7–8   cos 층순서 반전 2런: P_HDPE-LiH_5050(=LiH 안쪽) × GLE05/GLE10
            → 배치 효과 판정의 각분포 강건성 (T15의 P_LiH-HDPE_5050 cos와 쌍)
  idx 9–32  GLE10 증량 24런: 3구성 × {iso,cos} × 반복4 (seed 각각 다름)
            → 합산 N=4e6 상당. 4e6 단일 런은 walltime 10h 초과 위험이 있어
              1e6×4 분할 후 통계 합산 (동일 조건 독립 seed → 유효)

생성물:
  geant4/macros/gps/gps_<ev>_pen.mac     — iso 매크로 + /gps/direction 0 0 1
                                          (구 버그와 동일 의미의 의도적 법선입사)
  geant4/config/layers/layers_P_HDPE-LiH_5050.txt — 반전 층
  geant4/macros/runs/T16/run_T16-*.mac
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPS = os.path.join(ROOT, "geant4", "macros", "gps")
LAY = os.path.join(ROOT, "geant4", "config", "layers")
RUN = os.path.join(ROOT, "geant4", "macros", "runs", "T16")

EVS = ["GLE05_Feb1956", "GLE10_Nov1960"]
CFGS = ["S_Al", "S_HDPE", "P_LiH-HDPE_5050"]
OUTCSV = "results_g4t16.csv"
SEED0 = 21000


def make_pen_macros():
    """수정 iso 매크로 + /gps/direction 0 0 1 → 의도적 법선입사."""
    for ev in EVS:
        src = os.path.join(GPS, f"gps_{ev}.mac")
        dst = os.path.join(GPS, f"gps_{ev}_pen.mac")
        txt = open(src, encoding="utf-8").read()
        txt += ("\n# 의도적 법선입사 (T16): iso 타입 + direction → +z 고정\n"
                "# 구 버그와 동일 의미 — T1~T14 데이터 재현성 확인용\n"
                "/gps/direction 0 0 1\n")
        open(dst, "w", encoding="utf-8", newline="\n").write(txt)
        print("wrote", dst)


def make_reversed_layer():
    p = os.path.join(LAY, "layers_P_HDPE-LiH_5050.txt")
    txt = ("# material areal_g_cm2 (바깥 -> 안쪽)\n"
           "HDPE 10.0000\n"
           "LiH 10.0000\n")
    open(p, "w", encoding="utf-8", newline="\n").write(txt)
    print("wrote", p)


def macro(idx, comment, layfile, tag, gpsmac, seed, n=1000000):
    return (f"# T16-{idx:05d}: {comment}\n"
            f"/shielding/layerFile {layfile}\n"
            f"/shielding/out/tag {tag}\n"
            f"/shielding/out/file {OUTCSV}\n"
            f"/control/execute macros/gps/{gpsmac}\n"
            f"/run/initialize\n"
            f"/random/setSeeds {seed} {seed * 7 + 133}\n"
            f"/run/beamOn {n}\n")


def main():
    os.makedirs(RUN, exist_ok=True)
    make_pen_macros()
    make_reversed_layer()

    i = 0
    jobs = []
    # --- idx 1-6: 법선입사 ---
    for ev in EVS:
        for cfg in CFGS:
            i += 1
            tag = f"{ev}__{cfg}_pen"
            jobs.append((i, macro(i, f"pencil-source diag ({cfg}, {ev})",
                                  f"config/layers/layers_{cfg}.txt",
                                  tag, f"gps_{ev}_pen.mac", SEED0 + i)))
    # --- idx 7-8: cos 층순서 반전 ---
    for ev in EVS:
        i += 1
        tag = f"{ev}_P_HDPE-LiH_5050_cos"
        jobs.append((i, macro(i, f"cos reversed-layer ({ev})",
                              "config/layers/layers_P_HDPE-LiH_5050.txt",
                              tag, f"gps_{ev}_cos.mac", SEED0 + i)))
    # --- idx 9-32: GLE10 증량 4rep ---
    for rep in (1, 2, 3, 4):
        for src, sfx in (("iso", ""), ("cos", "_cos")):
            for cfg in CFGS:
                i += 1
                tag = f"GLE10_Nov1960__{cfg}{sfx}_hiN{rep}"
                jobs.append((i, macro(
                    i, f"GLE10 hiN rep{rep} ({cfg}, {src}, N=1e6)",
                    f"config/layers/layers_{cfg}.txt", tag,
                    f"gps_GLE10_Nov1960{sfx}.mac", SEED0 + 100 * rep + i)))

    for idx, txt in jobs:
        p = os.path.join(RUN, f"run_T16-{idx:05d}.mac")
        open(p, "w", encoding="utf-8", newline="\n").write(txt)
    print(f"\n{len(jobs)}개 런 매크로 → {RUN}")
    print("제출: qsub -J 1-%d -v TIER=T16 job_pbs_array_hin.sh" % len(jobs))


if __name__ == "__main__":
    main()
