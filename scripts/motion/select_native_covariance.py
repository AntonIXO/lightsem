"""Calibrate the learned slow covariance on fixed native TRAIN recordings.

The frozen selection is the highest mean paired FD timing-margin gain among
settings that pass all raw gates on every FD and JD sentinel. Validation of
the selected setting uses separate canonical groups and never selects a model.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch

from lightsem.dance.baseline import checked_asset, load_config, load_model, sha
from lightsem.dance.pipeline import accelerator_lock, load_stereo_context, sha_array
from lightsem.eval.native_pose_timing import _features, _correlation, _REGIONS, _SMPL
from lightsem.experiments.dynamic_dance.audio import model_features
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from scripts.evaluation.evaluate_conditional_native_prior import raw_gate, write_receipt
from scripts.evaluation.run_dance_feature_causal import _load_cached_stereo_context, _load_inputs, _prepare_generation

ROOT = Path('/root/lightsem/runs/20261127_motion_repair')
FROZEN = Path('/root/lightsem/runs/20261127_fd_stereo/FROZEN.json')
ARCHIVE = Path('/mnt/lightsem-data/experiments/lightsem')
GRID = {f's{sigma}_p{code}': (sigma, pooling)
        for sigma in (3, 6) for code, pooling in (('05', .5), ('10', 1.))}
SENTINELS = ('jd_-rIVyfLW-Rk', 'jd_3WjC-P1nbfk')


def pin(path, digest):
    return checked_asset({'path': str(path), 'sha256': digest})


def write(path, value):
    write_receipt(path, value)
    write_receipt(path.with_suffix('.json.sha256.json'), {'sha256': sha(path)})


def read_fd(meta, index, baseline, wait_ready):
    ready = FROZEN.parent / 'ready' / (meta['id'] + '.json')
    deadline = time.monotonic() + wait_ready
    while not ready.is_file():
        if time.monotonic() >= deadline or (FROZEN.parent / (meta['id'] + '_ALIGNMENT_FAILURE.json')).is_file():
            raise FileNotFoundError(f'Frozen item {index}: {ready}')
        time.sleep(2)
    row = json.loads(ready.read_text())
    if any(row.get(k) != v for k, v in meta.items()):
        raise ValueError(f'Ready row differs from the frozen cohort: {meta["id"]}')
    if not (row['fps'] == 30 and row['audio_offset_s'] == 0 and
            row['clock_check']['source_wav_time_zero_corr'] >= .99 and row['clock_check']['winning_lag_frames'] == 0):
        raise ValueError(f'Unqualified feature clock on {meta["id"]}')
    wav = pin(row['wav_path'], row['wav_sha256'])
    with np.load(pin(row['cache_path'], row['cache_sha256'])) as arrays:
        base, extra = arrays['x'], arrays['extra']
    with np.load(pin(row['path'], row['sha256'])) as arrays:
        joints, observed_native = arrays['joints'], arrays['features']
    n = 1200
    common = min(map(len, (base, extra, joints, observed_native)))
    if not (row['frames'] == common == row['clock_check']['native_common_frames'] and common >= n):
        raise ValueError(f'FineDance window/clock mismatch on {meta["id"]}: {common}')
    t = np.arange(n) / 30.
    base, extra, joints, observed_native = (x[:n] for x in (base, extra, joints, observed_native))
    if (base.shape != (n, 92) or extra.shape != (n, 1061) or observed_native.shape != (n, 139)
            or joints.shape != (n, 22, 3) or not all(np.isfinite(x).all() for x in (base, extra, joints, observed_native))):
        raise ValueError('Invalid FineDance native features or poses')
    recovered = joints_from_features(torch.from_numpy(observed_native)).numpy()
    if not np.allclose(joints-joints[:, :1], recovered-recovered[:, :1], atol=3e-5, rtol=0):
        raise ValueError('FineDance saved joint trajectory differs from native forward kinematics')
    context = pin(row['stereo_context'], row['stereo_context_sha256'])
    manifest = pin(row['stereo_manifest'], row['stereo_manifest_sha256'])
    stereo, binding = load_stereo_context(wav, SimpleNamespace(time=t), baseline, automatic_manifest=manifest)
    if binding['context_sha256'] != row['stereo_context_sha256'] or Path(binding['context']) != context:
        raise ValueError('Teacher context supplied by the frozen row differs from the bound input')
    with np.load(context) as arrays:
        times = arrays['time30']
        if times[0] != 0 or times[-1] + .1 < t[-1]:
            raise ValueError('Stereo teachers have insufficient source-time coverage')
    return (base, extra, stereo), joints, {'ready': str(ready), 'ready_sha256': sha(ready),
            'group': row['group'], 'source_partition': row['source_partition'], 'audio_sha256': row['wav_sha256'],
            'observed_sha256': row['sha256'], 'audio_features_sha256': row['cache_sha256'], 'stereo': binding,
            'release_alignment': row['alignment_status'], 'clock_check': row['clock_check']}


def read_jd(song, baseline):
    manifest = ARCHIVE / 'native_stereo_e2e_hybrid_20261011_v2/contexts/CONTEXT_MANIFEST.json'
    config = {**baseline, 'stereo_conditioning': {**baseline['stereo_conditioning'],
              'context_manifest': str(manifest), 'context_manifest_sha256': sha(manifest)}}
    source = ARCHIVE / 'native_dynamics_full_all_20261007_seed0_v6/features'
    timeline, base, binding = _load_inputs(None, source / 'timelines' / (song + '.npz'),
                                            source / 'base92' / (song + '.npz'), config, cached_only=True)
    stereo, stereo_binding = _load_cached_stereo_context(timeline, config)
    matching = [x for x in json.loads(manifest.read_text())['rows']
                if x['audio_sha256'] == binding['audio_sha256'] and x['split'] == 'train']
    if len(matching) != 1 or len(base) < 1800:
        raise ValueError('Invalid Just Dance sentinel')
    extra, _ = model_features(timeline, target_time=timeline.time[:1800])
    return (base[:1800], extra, stereo[:1800]), None, {**binding, 'group': matching[0]['group'], 'stereo': stereo_binding}


def timing(world, truth):
    """Match the external metric, with both FineDance and model using SMPL at 30 Hz."""
    t = np.arange(len(world)) / 30.
    edges = np.arange(int(np.floor(t[-1] * 2)) + 1) / 2.
    observed = _features(t, truth, _SMPL, edges, 30)[0]
    actual = _features(t, world, _SMPL, edges, 30)[0]
    shifted = np.roll(observed, len(observed) // 4, axis=0)
    regions = {}
    for i, name in enumerate(_REGIONS):
        fit = _correlation(actual[:, i], observed[:, i])
        null = _correlation(actual[:, i], shifted[:, i])
        if fit is None or null is None or not np.isfinite([fit, null]).all():
            raise ValueError(f'Undefined calibration correlation for {name}')
        regions[name] = {'aligned': fit, 'quarter_shift': null, 'margin': fit - null}
    return {'regions': regions, 'margin': float(np.mean([r['margin'] for r in regions.values()])),
            'bins': len(observed), 'shift_bins': len(observed) // 4, 'time_range_s': [float(edges[0]), float(edges[-1])]}


def forward(model, norms, inputs, noise, path):
    n = inputs[0].shape[0]
    native, _, _, _, _ = _prepare_generation(model, norms, *inputs, norms[2], n, noise)
    native = native[0].float().cpu()
    world = joints_from_features(native).numpy().astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as out:
        np.savez_compressed(out, time=np.arange(n)/30, native=native.numpy(), world=world, contacts=native[:, -4:].numpy())
    with np.load(path) as saved:
        return saved['world']


def calibrate(args):
    base, base_path = load_config()
    protocol = ROOT / 'PROTOCOL_V3.json'
    if sha(base['checkpoint']['path']) != json.loads(protocol.read_text())['baseline']:
        raise ValueError('Baseline checkpoint drift')
    cohort = json.loads(FROZEN.read_text())
    for path, digest in cohort['inputs'].items():
        pin(path, digest)
    if len(set(r['group'] for r in cohort['rows'])) != len(cohort['rows']):
        raise ValueError('Duplicate group in frozen cohort')
    reserve = args.split == 'train-reserve'
    source_partition = 'train' if reserve else args.split
    required_count = 8 if source_partition == 'train' else 6
    count = args.fd_count if args.fd_count is not None else required_count
    if count != required_count:
        raise ValueError('Frozen experiment requires eight TRAIN or six validation groups')
    partition_rows = [r for r in cohort['rows'] if r['source_partition'] == source_partition]
    start = 8 if reserve else 0
    subset = partition_rows[start:start + count]
    if len(subset) != count:
        raise ValueError('Frozen cohort has insufficient coverage')
    configs = args.configs or [ROOT / 'v3_grid' / (k + '.json') for k in GRID]
    labels = [c.stem for c in configs]
    if (args.split == 'train' and (len(labels) != 4 or set(labels) != set(GRID))
            or args.split != 'train' and (len(labels) != 1 or labels[0] not in GRID)):
        raise ValueError('TRAIN requires the entire grid; validation requires one selected member')
    config_paths = dict(zip(labels, configs, strict=True))
    arms = {'baseline': load_model(base, device='cpu')}
    identities = {}
    for label, path in config_paths.items():
        config = json.loads(path.read_text())
        for key in ('training_seed','draw_seed','body_fps','solver_steps','noise_reference_frames','muq','stereo_conditioning'):
            if config[key] != base[key]:
                raise ValueError('Changed paired setting: ' + key)
        arm = load_model(config, device='cpu')
        sigma, pooling = GRID[label]
        if arm[0].config.slow_prior_sigma != sigma or arm[0].config.slow_prior_pooling != pooling:
            raise ValueError(f'Unmatched covariance parameter labels: {label}')
        if any(not torch.equal(x, y) for a,b in zip(arms['baseline'][1], arm[1], strict=True)
               for x,y in zip(a,b,strict=True)):
            raise ValueError('Unmatched model normalizers')
        arms[label] = arm
        identities[label] = {'config': str(path.resolve()), 'config_sha256': sha(path), 'model': arm[2],
                             'sigma': sigma, 'pooling': pooling}
    if reserve and args.selection is None:
        raise ValueError('TRAIN reserve requires a sealed calibration selection')
    if args.split != 'train' and args.selection is not None:
        if reserve:
            pin(args.selection, json.loads(args.selection.with_suffix('.json.sha256.json').read_text())['sha256'])
        previous = json.loads(args.selection.read_text())
        if previous['selected'] != labels[0] or previous['arms'][labels[0]]['config_sha256'] != identities[labels[0]]['config_sha256']:
            raise ValueError('Validation config does not match selected frozen candidate')
        if reserve and (previous['split'] != 'train' or previous['frozen_sha256'] != sha(FROZEN)
                        or previous['protocol_sha256'] != sha(protocol)
                        or previous['fd_groups'] != [row['group'] for row in partition_rows[:8]]):
            raise ValueError('Reserve cohort does not match the original calibration selection')
    recipe = {'split': args.split, 'frozen': str(FROZEN), 'frozen_sha256': sha(FROZEN),
              'protocol': str(protocol), 'protocol_sha256': sha(protocol), 'code_sha256': sha(__file__),
              'seed': 7001, 'training_seed': 0, 'noise_reference_frames': 8320, 'solver_steps': 32,
              'fd_frames': 1200, 'jd_frames': 1800, 'arms': identities, 'baseline': arms['baseline'][2],
              'baseline_config_sha256': sha(base_path), 'device': args.device,
              'fd_groups': [r['group'] for r in subset], 'jd_sentinels': list(SENTINELS) if args.split == 'train' else [],
              'selection_input': str(args.selection.resolve()) if args.selection else None,
              'selection_input_sha256': sha(args.selection) if args.selection else None}
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=False, parents=True)
    write(args.out / 'RUN.json', recipe)
    collected = []
    ids = [r['id'] for r in subset] + recipe['jd_sentinels']
    for index, song in enumerate(ids):
        fd = index < count
        data, truth, provenance = read_fd(subset[index], index, base, args.wait_ready) if fd else read_jd(song, base)
        n = len(data[0])
        noise = cpu_noise(arms['baseline'][0].flow, 8320, 7001)[:, :n].contiguous()
        receipt = {'id': song, 'provenance': provenance, 'frames': n, 'seed': 7001,
                   'innovation_sha256': sha_array(noise.numpy()), 'arms': {}}
        with accelerator_lock() if args.device == 'cuda' else nullcontext():
            for label, (model, norms, _) in arms.items():
                model = model.to(args.device)
                device_norms = [tuple(x.to(args.device) for x in group) for group in norms]
                path = args.out / song / label / 'body.npz'
                world = forward(model, device_norms, data, noise, path)
                model.cpu()
                metrics = {'body': str(path), 'body_sha256': sha(path)}
                if label == 'baseline':
                    reference = world
                if not np.isfinite(world).all():
                    metrics['raw_safety_gate'] = {'status':'rejected_raw_safety', 'reason':'nonfinite'}
                else:
                    metrics['raw_safety_gate'] = raw_gate(world, reference)
                    if truth is not None:
                        metrics['timing'] = timing(world, truth)
                        metrics['gain'] = (0.0 if label == 'baseline' else
                                           metrics['timing']['margin'] - receipt['arms']['baseline']['timing']['margin'])
                receipt['arms'][label] = metrics
        write(args.out / song / 'REPORT.json', receipt)
        collected.append(receipt)
        print(f'{song}: {len(arms)} paired raw trajectories authenticated', flush=True)
    summary = {}
    for label in labels:
        rows = [r['arms'][label] for r in collected]
        valid = all(r['raw_safety_gate']['status'] == 'pass' for r in rows)
        gains = [r.get('gain') for r in rows[:count]]
        mean = float(np.mean(gains)) if all(x is not None for x in gains) else None
        summary[label] = {'all_raw_pass': valid, 'mean_timing_margin_gain': mean,
                          'median_timing_margin_gain': float(np.median(gains)) if mean is not None else None,
                          'positive_groups': sum(x is not None and x > 0 for x in gains),
                          'failed': [r['id'] for r in collected if r['arms'][label]['raw_safety_gate']['status'] != 'pass']}
    allowed = [k for k in labels if summary[k]['all_raw_pass'] and summary[k]['mean_timing_margin_gain'] is not None]
    chosen = (max(allowed, key=lambda k: (summary[k]['mean_timing_margin_gain'], -GRID[k][1], GRID[k][0]))
              if args.split == 'train' and allowed else None)
    write(args.out / 'REPORT.json', {**recipe, 'per_song': {
        s: {'report': str(args.out/s/'REPORT.json'), 'sha256': sha(args.out/s/'REPORT.json')} for s in ids},
        'summary': summary, 'selected': chosen, 'selected_config': identities[chosen]['config'] if chosen else None})
    print(json.dumps({'summary':summary,'selected':chosen}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--split', choices=('train','train-reserve','val'), default='train')
    parser.add_argument('--fd-count', type=int)
    parser.add_argument('--configs', nargs='+', type=Path)
    parser.add_argument('--selection', type=Path, help='Verify sealed training selection before validation')
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--wait-ready', type=int, default=0, help='Maximum seconds to await each frozen input before acquiring GPU locks')
    calibrate(parser.parse_args())
