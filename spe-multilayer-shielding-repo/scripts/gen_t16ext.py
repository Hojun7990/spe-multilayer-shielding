#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_t16ext.py — T16 확장(idx 33–52) 기하 정합 런 생성기. 3차 지시서 과업5.

전제: 패치 v2 바이너리 필요 (phantomShape/depthEdges/shieldHalfXY 명령).
      미패치 바이너리는 /shielding/phantomShape 명령에서 즉시 실패 → 오탐 없음.

설계 (3차 지시서 과업5 — slab 팬텀 + cos 선원 + 조직 깊이 0 정합):
  idx33–38  slab+cos+depthEdges "0.1 0.5 1 3 10 30"cm: {GLE05,GLE10}
            x {S_Al, S_HDPE, P_HDPE-B4C_5050} (Table 2·OLTARIS와 동일 구성,
            HDPE-B4C는 PE가 환경쪽 첫 층 = OLTARIS 순서 일치)
            N=2e6 — 0–1mm 빈 선량 상대오차 ~4–5% 목표(근거: 구껍질 런의
            적중분율 대비 slab 교차분율 추정, worst case GLE10)
            → OLTARIS "Dose in Tissue @ depth 0"와 정합 비교
  idx39–44  sphere+depthEdges+cos: 동일 2x3, N=1e6  [우선순위 낮음 — 참고용]
  idx45–46  면적 스케일링(cos): {GLE05,GLE10}+S_Al, 선원·차폐·팬텀
            1m² → 4m²(halfXY 1.0m) — 무한평판 근사 오차 정량화
  idx47–52  법선입사 슬랩 참고용 6런 (정합 비교 근거로 쓰지 않음)

출력: geant4/t16ext_package.tar.gz (gps 추가 매크로 + run 매크로 20)
"""
import os
import re
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G4 = os.path.join(ROOT, 'geant4')
GPS = os.path.join(G4, 'macros', 'gps')
RUNS = os.path.join(G4, 'macros', 'runs', 'T16')
os.makedirs(GPS, exist_ok=True)
os.makedirs(RUNS, exist_ok=True)

MATS = ['S_Al', 'S_HDPE', 'P_HDPE-B4C_5050']   # Table 2 구성 (OLTARIS 동일)
LAY = {'S_Al': 'config/layers/layers_S_Al.txt',
       'S_HDPE': 'config/layers/layers_S_HDPE.txt',
       'P_HDPE-B4C_5050': 'config/layers/layers_P_HDPE-B4C_5050.txt'}
EVS = ['GLE05_Feb1956', 'GLE10_Nov1960']
EDGES = '0.1 0.5 1 3 10 30'                    # cm — 팬텀 전면 기준 깊이빈


def make_cos_h(ev, halfx, suffix):
    """cos 매크로의 halfx/halfy만 바꾼 사본 (면적 스케일링용)."""
    src = open(os.path.join(GPS, f'gps_{ev}_cos.mac'), encoding='utf-8').read()
    src = re.sub(r'(/gps/pos/halfx) .*', rf'\g<1> {halfx}', src)
    src = re.sub(r'(/gps/pos/halfy) .*', rf'\g<1> {halfx}', src)
    suf = f'cos_{suffix}'
    path = os.path.join(GPS, f'gps_{ev}_{suf}.mac')
    open(path, 'w', encoding='utf-8').write(src)
    return f'gps_{ev}_{suf}.mac'


gps_h100 = {ev: make_cos_h(ev, '1.0 m', 'h100') for ev in EVS}


def macro(idx, comment, layfile, tag, gpsmac, seed, n,
          shape=None, slabxy=None, shieldxy=None, edges=None):
    lines = [f'# T16-{idx:05d}: {comment}',
             f'/shielding/layerFile {layfile}']
    if shape:
        lines.append(f'/shielding/phantomShape {shape}')
    if slabxy:
        lines.append(f'/shielding/slabHalfXY {slabxy} m')
    if shieldxy:
        lines.append(f'/shielding/shieldHalfXY {shieldxy} m')
    if edges:
        lines.append(f'/shielding/depthEdges "{edges}"')
    lines += [f'/shielding/out/tag {tag}',
              '/shielding/out/file results_g4t16.csv',
              f'/control/execute macros/gps/{gpsmac}',
              '/run/initialize',
              f'/random/setSeeds {seed} {seed * 7 + 133}',
              f'/run/beamOn {n}']
    path = os.path.join(RUNS, f'run_T16-{idx:05d}.mac')
    open(path, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    return path


written = []
idx = 33
for ev in EVS:                                   # idx33–38 slab+cos+빈
    for m in MATS:
        written.append(macro(
            idx, f'geometry-matched slab+cos+depthbins ({m}, {ev})',
            LAY[m], f'{ev}__{m}_slab', f'gps_{ev}_cos.mac',
            33000 + idx, n=2000000, shape='slab', edges=EDGES))
        idx += 1
for ev in EVS:                                   # idx39–44 sphere 셸빈+cos (참고)
    for m in MATS:
        written.append(macro(
            idx, f'[optional] sphere shell bins, cos ({m}, {ev})',
            LAY[m], f'{ev}__{m}_shell', f'gps_{ev}_cos.mac',
            33000 + idx, n=1000000, edges=EDGES))
        idx += 1
for i, ev in enumerate(EVS):                     # idx45–46 면적 4배
    written.append(macro(
        45 + i, f'area-scaling 4m2 cos ({ev}, S_Al slab)',
        LAY['S_Al'], f'{ev}__S_Al_area4m2', gps_h100[ev],
        33045 + i, n=2000000, shape='slab',
        slabxy='1.0', shieldxy='1.0', edges=EDGES))
    idx += 1
for ev in EVS:                                   # idx47–52 법선 슬랩 참고용
    for m in MATS:
        written.append(macro(
            idx, f'[reference only] slab+planar+depthbins ({m}, {ev})',
            LAY[m], f'{ev}__{m}_slabpen', f'gps_{ev}_planar.mac',
            33000 + idx, n=1000000, shape='slab', edges=EDGES))
        idx += 1

tar = os.path.join(G4, 't16ext_package.tar.gz')
with tarfile.open(tar, 'w:gz') as t:
    for f in sorted(os.listdir(GPS)):
        if 'planar' in f or 'cos_h' in f:
            t.add(os.path.join(GPS, f), arcname=f'macros/gps/{f}')
    for f in sorted(os.listdir(RUNS)):
        if int(f.split('-')[1][:5]) >= 33:
            t.add(os.path.join(RUNS, f), arcname=f'macros/runs/T16/{f}')
print('gps 매크로:', [f for f in os.listdir(GPS)
                      if 'planar' in f or 'cos_h' in f])
print('run 매크로:', len([f for f in os.listdir(RUNS)
                        if int(f.split('-')[1][:5]) >= 33]))
print('패키지:', tar)
