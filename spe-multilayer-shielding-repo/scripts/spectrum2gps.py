# -*- coding: utf-8 -*-
"""
spectrum2gps.py — band_spectrum.py가 만든 스펙트럼 CSV를
GEANT4 GeneralParticleSource(GPS) 매크로로 변환한다.

사용법:
  python scripts\\spectrum2gps.py results\\spectra\\grid\\g1=+0.50_Rb=0.500.csv \
      --out geant4\\macros\\gps_test.mac --tag g1p05_Rb0500

출력 매크로는 소스 정의(proton, 평면 소스, iso 반구) + 에너지 히스토그램을
포함한다. 상위 매크로에서 /control/execute 로 포함해 사용.
"""
import sys
import argparse
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")


def write_gps_macro(spec_csv, out_path, tag="", particle="proton",
                    halfxy_m=0.5, source_z_cm=-2.0, isotropic=True):
    df = pd.read_csv(spec_csv)
    E = df["E_MeV"].to_numpy()
    w = df["dF_dE_cm-2_MeV-1"].to_numpy()

    # 가중치가 0/음수인 점 제거, 에너지 오름차순 정렬
    mask = (w > 0) & np.isfinite(w)
    E, w = E[mask], w[mask]
    order = np.argsort(E)
    E, w = E[order], w[order]

    lines = [
        f"# GPS source macro — {spec_csv}",
        f"# tag: {tag}",
        "/gps/particle " + particle,
        "/gps/pos/type Plane",
        "/gps/pos/shape Square",
        f"/gps/pos/halfx {halfxy_m} m",
        f"/gps/pos/halfy {halfxy_m} m",
        f"/gps/pos/centre 0 0 {source_z_cm} cm",
    ]
    if isotropic:
        # +z 반구 등방 (OLTARIS slab의 등방조사 근사)
        # 주의: /gps/direction 을 쓰면 ang type이 planar로 강제 리셋되므로
        #       절대 함께 쓰지 않는다. Plane 소스는 법선을 자동으로 원점 쪽
        #       (+z)으로 지향한다 — 단, 이 원점지향 반전은 소스 중심 좌표
        #       부호에 의존하므로 source_z_cm 를 +z 쪽으로 옮기면 발사 방향이
        #       뒤집힌다. 기하 변경 시 스모크로 부호를 재확인할 것.
        lines += [
            "/gps/ang/type iso",
            "/gps/ang/mintheta 0 deg",
            "/gps/ang/maxtheta 90 deg",
        ]
    else:
        # beam1d는 direction이 축으로 쓰이므로 먼저 지정하고 type을 나중에 설정
        lines += ["/gps/direction 0 0 1", "/gps/ang/type beam1d"]

    lines += [
        "/gps/ene/type Arb",
        "/gps/hist/type arb",
        "# NOTE: 버전에 따라 /gps/hist/type energy 일 수 있음 —",
        "#       첫 실행 시 /gps/hist/ help로 확인",
    ]
    for e, wi in zip(E, w):
        lines.append(f"/gps/hist/point {e:.6g} {wi:.6e}")
    lines += ["/gps/hist/inter Lin"]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out_path} ({len(E)} points)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("spec_csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--beam", action="store_true",
                    help="iso 대신 수직 입사 빔")
    args = ap.parse_args()
    write_gps_macro(args.spec_csv, args.out, args.tag,
                    isotropic=not args.beam)
