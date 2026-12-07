"""Audit sustained joint movement from saved raw, source-verified trajectories."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import welch

from lightsem.dance.baseline import sha
from scripts.motion.train_song_only import read, write


REGIONS = dict(wrist=(20,21), elbow=(18,19), knee=(4,5), shoulder=(16,17), spine=(3,6,9))


def normalize(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def matrices(native):
    rows = native[:,3:135].reshape(len(native),22,6).astype(np.float64)
    x = normalize(rows[...,:3])
    y = rows[...,3:] - (rows[...,3:]*x).sum(axis=-1,keepdims=True)*x
    y = normalize(y)
    return np.stack((x,y,np.cross(x,y)),axis=-2)


def orientation_distance(a,b):
    return np.degrees(np.arccos(np.clip(((a*b).sum(axis=(-2,-1))-1)/2,-1,1)))


def measure(native,world):
    r=matrices(native)
    root=r[:,0]
    pelvis_local_xyz=np.einsum('tji,tkj->tki',root,world-world[:,:1])
    local_angles, position_ranges={},{}
    for name,ids in REGIONS.items():
        local_angles[name],position_ranges[name]={},{}
        for lag in (12,30,60):
            a=orientation_distance(r[lag:,ids],r[:-lag,ids])
            xyz=pelvis_local_xyz[:,ids]
            length=np.linalg.norm(xyz[lag:]-xyz[:-lag],axis=-1)*100
            local_angles[name][str(lag)]=np.quantile(a,[.1,.5,.9]).tolist()
            position_ranges[name][str(lag)]=np.quantile(length,[.1,.5,.9]).tolist()
    d=np.diff(pelvis_local_xyz[:,1:],axis=0)*30
    f,p=welch(d,fs=30,axis=0,nperseg=min(300,len(d)))
    quick=float(p[f>=3].sum()/max(p[1:].sum(),1e-12))
    return dict(local_rotation_deg=local_angles,pelvis_local_displacement_cm=position_ranges,
                rotation_pelvis_median_deg=float(np.median(orientation_distance(root[30:],root[:-30]))),
                pelvis_local_quick_energy_share=quick)


def check_saved(report, key, *, public=False):
    row=report['public' if public else 'dev']['records'][key]
    path=Path(row['path'])
    digest=row['candidate_sha256' if public else 'body_sha256']
    if sha(path)!=digest:
        raise ValueError(f'Raw archive changed on {key}')
    with np.load(path,allow_pickle=False) as z:
        native,world=z['native'],z['world']
    return native,world


def run(stage):
    archived=Path('runs/20261202_song_only_refine/evaluation/REPORT.json')
    stages={r:stage/r/'evaluation/REPORT.json' for r in ('control','gestures')}
    reports={role:read(path) for role,path in {'V2':archived,**stages}.items()}
    assert reports['control']['training']['schedule_sha256']==reports['gestures']['training']['schedule_sha256']
    assert all(r['dev']['records'].keys()==reports['V2']['dev']['records'].keys() for r in reports.values())
    reads={}
    for role,report in reports.items():
        dev={k:measure(*check_saved(report,k)) for k in report['dev']['records']}
        public={}
        for song in ('shpongle','cure_for_me'):
            native,world=check_saved(report,song,public=True)
            public[song]={'full':measure(native,world),'excerpt_160_172':measure(native[4800:5160],world[4800:5160])}
        reads[role]=dict(dev=dev,public=public,raw_dev=report['dev']['raw_safe'],
                         raw_public=report['public']['raw_both'],timing=report['gates']['timing'],
                         phrases=report['gates']['phrases'],
                         cross_song_velocity_cos=report['dev']['cross_song_velocity_median']['song_only'])
    v2,ctrl,candidate=(reads[r] for r in ('V2','control','gestures'))
    def elbow(values):
        return values['local_rotation_deg']['elbow']['30'][1]
    def wrist(values):
        return values['pelvis_local_displacement_cm']['wrist']['30'][1]
    medians={k:float(np.median([elbow(x) for x in r['dev'].values()])) for k,r in reads.items()}
    gains={k:(medians['gestures']/medians[k]-1) for k in ('V2','control')}
    song_deltas={}
    for song in candidate['public']:
        p,q=v2['public'][song],candidate['public'][song]
        song_deltas[song]=dict(full_elbow_gain=elbow(q['full'])/elbow(p['full'])-1,
                               clip_wrist_gain=wrist(q['excerpt_160_172'])/wrist(p['excerpt_160_172'])-1,
                               full_quick_delta=q['full']['pelvis_local_quick_energy_share']-p['full']['pelvis_local_quick_energy_share'])
    gates=dict(gesture_DEV=min(gains.values())>=.15,
               both_public_elbows_and_wrists=all(x['full_elbow_gain']>=.15 and x['clip_wrist_gain']>=.10
                                                 for x in song_deltas.values()),
               raw=candidate['raw_dev']==30 and candidate['raw_public'],
               motion_diff_and_quick=candidate['cross_song_velocity_cos']<.15 and all(
                   x['full_quick_delta']<=.05 for x in song_deltas.values()),
               timing=candidate['timing'] and candidate['phrases'])
    write(stage/'ARTICULATION.json',dict(scope='Same checkpoint ancestor at initialization, equally trained control, pelvis-local gestures intervention. Diagnostic if physically rejected. Raw trajectories unchanged.',roles=reads,
          medians_elbow_deg=medians,paired_gains=gains,public_gains=song_deltas,gates=gates,
          protocol_sha256=sha(stage/'PROTOCOL.json'),code_sha256=sha(__file__)))
    print('elbow degrees',medians,'gains',gains,flush=True)
    print('public',song_deltas,'gates',gates,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',type=Path,required=True)
    run(p.parse_args().stage)
