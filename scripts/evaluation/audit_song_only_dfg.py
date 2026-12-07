"""Compare saved DFG motion with matched controls before any light mapping."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import load_config, sha
from lightsem.dance.pipeline import music_input, native_body
from lightsem.dance.raw_safety import raw_gate
from lightsem.eval.music_motion import latent_metrics
from scripts.evaluation.audit_song_only_gestures import check_saved, measure
from scripts.evaluation.evaluate_song_only import phase_score, store
from scripts.motion.train_song_only import read, write


def samples(native, world, raw):
    features = measure(native, world)
    return {
        'wrist_cm': features['pelvis_local_displacement_cm']['wrist']['30'][1],
        'elbow_deg': features['local_rotation_deg']['elbow']['30'][1],
        'jerk_p95': raw['raw_physical']['candidate']['raw_relative_jerk_p95_m_s3'],
        'jerk_peak_ratio_to_c': raw['peak_kinematics']['ratios']['root_relative']['jerk'],
        'fast_energy_fraction': features['pelvis_local_quick_energy_share'],
        'raw_status': raw['status'],
    }


def summarize(report):
    sets = {}
    for group in ('dev', 'public'):
        values = {}
        for key, row in report[group]['records'].items():
            native, world = check_saved(report, key, public=group == 'public')
            values[key] = samples(native, world, row['raw'])
        sets[group] = values
    fields = ('wrist_cm', 'elbow_deg', 'jerk_p95', 'fast_energy_fraction')
    return dict(dev_median={key: float(np.median([row[key] for row in sets['dev'].values()]))
                            for key in fields},
                dev_raw_pass=report['dev']['raw_safe'], public=sets['public'],
                base_report_gates=report['gates'],
                dev_timing_ci=report['dev']['timing_gain_bootstrap_ci95'],
                cross_song_velocity_cos=report['dev']['cross_song_velocity_median']['song_only'])


def good_mistake(stage, out, roles):
    lock = read(stage / 'LOCK.json')['pins']
    if any(sha(lock[key]['path']) != lock[key]['sha256'] for key in ('gm_v4_delivery', 'gm_wav')):
        raise ValueError('Good Mistake input changed')
    wav = Path(lock['gm_wav']['path'])
    old_delivery = read(lock['gm_v4_delivery']['path'])
    old_root = Path(old_delivery['path']).with_name('gm-rng-free-v4_run')
    old_receipt = read(old_root / 'GENERATION.json')
    source = old_root / 'source/body.npz'
    ref = old_receipt['raw_safety']['reference']
    if sha(source) != old_delivery['body_sha256'] or sha(ref['path']) != ref['sha256']:
        raise ValueError('Prior Good Mistake raw trajectory changed')
    with np.load(ref['path'], allow_pickle=False) as pack:
        reference, clock = pack['world'], pack['time']
    with np.load(source, allow_pickle=False) as pack:
        if not np.array_equal(pack['time'], clock):
            raise ValueError('Good Mistake V4 and C clocks differ')
        result = {'v4': samples(pack['native'], pack['world'], old_receipt['raw_safety'])}

    parent, _ = load_config(lock['parent_render']['path'])
    music, base, binding, stereo = music_input(wav, out, parent)
    previous_audio = old_receipt['audio']
    same = ('audio_sha256', 'timeline_sha256', 'base92_sha256', 'stereo_conditioning')
    if any(binding[key] != previous_audio[key] for key in same):
        raise ValueError('Good Mistake audio features differ from previous render')
    for role, config in roles.items():
        body, _, plan, _ = native_body(music, base, config, stereo=stereo)
        if not np.array_equal(body.time, clock):
            raise ValueError('Candidate changed the original Good Mistake clock')
        raw = raw_gate(body.world, reference, check_peaks=True)
        path, digest = store(out, 'gm-' + role, body.world, body.native, plan['conditioning'])
        row = dict(samples(body.native, body.world, raw), raw=raw, path=str(path), sha256=digest,
                   latent=latent_metrics(plan['conditioning']),
                   phrase_recurrence=phase_score(body.world, music, base))
        result[role] = row
        print('Good Mistake', role, row['raw_status'], row['wrist_cm'], row['jerk_p95'], flush=True)
    return dict(source=binding, frames=len(clock), roles=result)


def run(stage, out, *, gm_only):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    stage, out = stage.resolve(), out.resolve()
    out.mkdir(exist_ok=False)
    arms = ('control', 'loss', 'dfg')
    configs = {arm: load_config(stage / arm / 'config.json')[0] for arm in arms}
    fit = {arm: read(stage / arm / 'FIT.json') for arm in arms}
    if len({r['schedule_sha256'] for r in fit.values()}) != 1:
        raise ValueError('Arms did not see the same training schedule')
    gm = good_mistake(stage, out, configs)
    write(out / 'GOOD_MISTAKE.json', gm)
    if gm_only:
        return
    lock = read(stage / 'LOCK.json')['pins']
    reports = {arm: stage / arm / 'evaluation/REPORT.json' for arm in arms}
    reports['v3'] = Path(lock['parent_evaluation']['path'])
    roles = {key: summarize(read(report)) for key, report in reports.items()}
    v3, control, dfg = (roles[k] for k in ('v3', 'control', 'dfg'))
    ratio = {key: dfg['dev_median']['wrist_cm'] / roles[key]['dev_median']['wrist_cm']
             for key in ('v3', 'control', 'loss')}
    public = {key: {metric: values[metric] / v3['public'][key][metric]
                    for metric in ('wrist_cm', 'jerk_p95')}
              for key, values in dfg['public'].items()}
    jerk_ratio = dfg['dev_median']['jerk_p95'] / v3['dev_median']['jerk_p95']
    gates = dict(raw=all(r['raw_status'] == 'pass' for r in dfg['public'].values()),
                 gm_raw=gm['roles']['dfg']['raw_status'] == 'pass',
                 all_dev_raw=dfg['dev_raw_pass'] == 30,
                 wrist=min(ratio['v3'], ratio['control']) >= 1.10
                 and all(v['wrist_cm'] > 1 for v in public.values()),
                 jerk=jerk_ratio <= .95 and all(v['jerk_p95'] <= 1.05 for v in public.values()))
    write(out / 'ASSESSMENT.json', dict(roles=roles, gates=gates, public_ratios=public,
          dev_wrist_ratios=ratio, dev_jerk_ratio_vs_v3=jerk_ratio, gm_report=str(out/'GOOD_MISTAKE.json'),
          reports={k: dict(path=str(v), sha256=sha(v)) for k, v in reports.items()},
          protocol_sha256=lock['protocol']['sha256'], code_sha256=sha(__file__)))
    print(gates, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gm-only', action='store_true')
    options = parser.parse_args()
    run(options.stage, options.out, gm_only=options.gm_only)
