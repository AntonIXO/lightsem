"""Paired native 30-Hz evaluation on authenticated own-song or AIST++ records.

Run through run_torch.sh. The checkpoint configuration is the only treatment.
Each arm uses the same 7001 innovation draw, waveform and feature clocks.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import checked_asset, load_config, load_model, sha
from lightsem.dance.pipeline import accelerator_lock, load_stereo_context, native_body, sha_array, write_json
from lightsem.dance.raw_safety import raw_gate
from lightsem.eval.music_motion import motion_profile, phrase_structure_alignment
from lightsem.eval.training_health import _json_value
from lightsem.experiments.dynamic_dance.audio import model_features
from lightsem.experiments.dynamic_dance.contracts import DanceResult, MIXTURE_FIELDS
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from scripts.evaluation.run_dance_feature_causal import (
    _load_cached_stereo_context, _load_inputs, _prepare_generation,
)

SEED = 7001
ARCHIVE = Path('/mnt/lightsem-data/experiments/lightsem')
SHOWCASE = ('shpongle', 'cure_for_me')


def pin(row, key):
    return checked_asset({'path': row[key], 'sha256': row[key + '_sha256']})


def load_input(row, config, showcase):
    if showcase:
        track = config['cached_tracks'][row['id']]
        timeline, base, identity = _load_inputs(None, checked_asset(track['timeline']),
                                                checked_asset(track['base92']), config, cached_only=True)
        stereo, stereo_identity = _load_cached_stereo_context(timeline, config)
    else:
        wav = pin(row, 'wav')
        timeline, base, identity = _load_inputs(wav, pin(row, 'timeline'), pin(row, 'base92'), config)
        stereo, stereo_identity = load_stereo_context(
            wav, timeline, config, automatic_manifest=pin(row, 'stereo_manifest'))
        if stereo_identity['context_sha256'] != row['stereo_context_sha256']:
            raise ValueError('Cohort and waveform-authenticated stereo context differ')
        pin(row, 'stereo_context')
        pin(row, 'pose')
    identity['stereo'] = stereo_identity
    return {'row': row, 'timeline': timeline, 'base': base, 'stereo': stereo, 'identity': identity}


def onsets(track, *, showcase):
    timeline = track['timeline']
    if showcase:
        # Reproduce the original 0.03 endpoint using its archived onset/beat series.
        path = ARCHIVE / 'paper_causal_audit_20261027_v1/audio_metrics' / (track['row']['id'] + '.npz')
        with np.load(path, allow_pickle=False) as data:
            series = {key: data[key] for key in ('time', 'onset', 'beats')}
            meter = int(data['beats_per_bar']) if 'beats_per_bar' in data else 4
        if abs(series['time'][-1] - timeline.time[-1]) > 0.1:
            raise ValueError('Showcase musicality and generation clocks differ')
        return series, meter, {'path': str(path), 'sha256': sha(path), 'source': 'paper method endpoint'}
    return {'time': timeline.time, 'onset': timeline.mixture[:, MIXTURE_FIELDS.index('onset')],
            'beats': timeline.beats}, 4, {'source': 'authenticated MusicTimeline mixture onset and beats'}


def musicality(world, track, showcase):
    audio, meter, binding = onsets(track, showcase=showcase)
    motion = motion_profile(world)
    if len(audio['beats']) < 9:
        return {'status': 'unqualified_insufficient_beats', 'audio': binding}
    result = phrase_structure_alignment(audio['time'], audio['onset'], motion['time'], motion['energy'],
                                        audio['beats'], beats_per_bar=meter, n_null=50, seed=SEED)
    result['audio'] = binding
    result['root_relative_hold_fraction_under_0p05_m_per_s'] = float((motion['energy'] < .05).mean())
    return result


def delta(after, before):
    return float(after - before) if after is not None and before is not None else None


def pose_score(world, time, row):
    from lightsem.eval.native_pose_timing import pose_timing
    return pose_timing(world, time, pin(row, 'pose'), offset_s=float(row.get('pose_offset_s', 0)))


def intervention_forwards(track, donor, config, device):
    """Run actual feature interventions on identical unwarped common prefixes."""
    model, norms, _ = load_model(config, device=device)
    n = min(len(track['base']), len(donor['base']))
    noise = cpu_noise(model.flow, max(config['noise_reference_frames'], n), SEED)[:, :n].contiguous()
    def inputs(x):
        extra, _ = model_features(x['timeline'], target_time=x['timeline'].time[:n])
        return x['base'][:n], extra, x['stereo'][:n]
    own, other = inputs(track), inputs(donor)
    shift = n // 4
    arms = {'own': own, 'repeat': own, 'shift': tuple(np.roll(x, shift, axis=0) for x in own),
            'donor': other}
    effort_streams = {}
    if getattr(model, 'section_effort_prior', None) is not None:
        predictor = model.section_effort_prior.predictor
        for key, source in (('own', track), ('donor', donor)):
            timeline = source['timeline']
            feat, rms, tempo, level = predictor.frame_features(
                timeline, source['base'], base_waveform_sha256=timeline.metadata['input_sha256'])
            current = (feat[:n], rms[:n], tempo, level)
            effort_streams[key] = predictor.curve(predictor.sections(*current), n)[None]
            if key == 'own':
                slipped = (torch.roll(feat[:n], shift, dims=0), torch.roll(rms[:n], shift, dims=0), tempo, level)
                effort_streams['shift'] = predictor.curve(predictor.sections(*slipped), n)[None]
                effort_streams['repeat'] = effort_streams['own']
    factual = None
    report = {}
    for name, (base, extra, stereo) in arms.items():
        native, _, _, _, _ = _prepare_generation(model, norms, base, extra, stereo, norms[2], n, noise,
                                                  effort_control=effort_streams.get(name))
        world = joints_from_features(native)[0].float().cpu().numpy()
        if not np.isfinite(world).all():
            raise ValueError(f'Nonfinite control {name}')
        relative = world - world[:, :1]
        if factual is None:
            factual = relative
        report[name] = {'world_sha256': sha_array(world), 'root_relative_rms_vs_own_m':
                        float(np.sqrt(np.mean(np.square(relative - factual)))),
                        'same_as_own': bool(np.array_equal(relative, factual))}
        if track['row'].get('pose'):
            report[name]['pose'] = pose_score(world, np.arange(n) / 30, track['row'])
    return {'frames': n, 'shift_frames': shift, 'draw_seed': SEED, 'noise_sha256': sha_array(noise.numpy()),
            'donor': donor['row']['id'], 'donor_identity': donor['identity'], 'arms': report}


def bpm(track):
    beats = track['timeline'].beats
    if len(beats) < 3:
        return None
    return float(60 / np.median(np.diff(beats)))


def choose_donor(track, tracks):
    tempo = bpm(track)
    choices = [x for x in tracks if x is not track and tempo is not None and bpm(x) is not None]
    if not choices:
        raise ValueError('Insufficient distinct tempo-measured tracks for donor control')
    return min(choices, key=lambda x: (abs(np.log(bpm(x) / tempo)), x['row']['id']))


def write_receipt(path, value):
    write_json(path, _json_value(value))


def evaluate_song(out, config_pair, track, donor, *, showcase, controls, device):
    song = track['row']['id']
    row = {'song': song, 'inputs': track['identity'], 'arms': {}}
    outputs = {}
    for label, config in config_pair.items():
        body, _, planner, model_id = native_body(track['timeline'], track['base'], config, stereo=track['stereo'],
                                           device=device, draw_seed=SEED,
                                           base_waveform_sha256=track['timeline'].metadata['input_sha256'])
        body.metadata.update(song=song, inputs=track['identity'], treatment=label)
        directory = out / song / label
        path = directory / 'body.npz'
        body.save(path)
        planner_path = directory / 'planner.npz'
        with planner_path.open('xb') as handle:
            np.savez_compressed(handle, time=planner['time'], conditioning=planner['conditioning'])
        # Use the saved raw artifact as gate input.
        saved = DanceResult.load(path)
        outputs[label] = saved
        baseline = outputs['baseline']
        if saved.metadata['noise_sha256'] != baseline.metadata['noise_sha256'] or not np.array_equal(saved.time, baseline.time):
            raise ValueError('Unpaired clock or underlying noise')
        gate = raw_gate(saved.world, baseline.world)
        receipt = {'song': song, 'checkpoint': model_id, 'body': str(path), 'body_sha256': sha(path),
                   'raw_safety_gate': gate, 'd4max': False, 'd6': False, 'noise_sha256': saved.metadata['noise_sha256'],
                   'draw_seed': SEED, 'frames': len(saved.time), 'inputs': track['identity'],
                   'planner': str(planner_path), 'planner_sha256': sha(planner_path)}
        write_receipt(directory / 'GENERATION.json', receipt)
        info = {'body': str(path), 'body_sha256': receipt['body_sha256'], 'generation': str(directory / 'GENERATION.json'),
                'raw_safety': gate['status'], 'phrase': musicality(saved.world, track, showcase)}
        if not showcase:
            info['pose'] = pose_score(saved.world, saved.time, track['row'])
        if controls:
            info['forward_controls'] = intervention_forwards(track, donor, config, device)
            info['donor_bpm'] = bpm(donor)
            info['own_bpm'] = bpm(track)
        row['arms'][label] = info
    b, c = row['arms']['baseline'], row['arms']['candidate']
    row['phrase_delta'] = {k: delta(c['phrase'].get(k + '_correlation'), b['phrase'].get(k + '_correlation'))
                           for k in ('recurrence', 'novelty')}
    if not showcase:
        row['pose_delta'] = {k: delta(c['pose'].get(k), b['pose'].get(k))
                             for k in ('timing_margin', 'direction_margin', 'aligned', 'shifted')}
    bw, cw = (outputs[k].world for k in ('baseline', 'candidate'))
    row['root_relative_rms_m'] = float(np.sqrt(np.mean(((cw-cw[:, :1]) - (bw-bw[:, :1]))**2)))
    row['exact_duplicate_of_baseline'] = bool(np.array_equal(cw, bw))
    write_receipt(out / song / 'EVALUATION.json', row)
    return row


def run(args):
    baseline, baseline_path = load_config()
    candidate_path = args.candidate_config.resolve()
    candidate = json.loads(candidate_path.read_text())
    for key in ('muq', 'cached_tracks', 'stereo_conditioning', 'body_fps', 'draw_seed', 'solver_steps',
                'training_seed', 'noise_reference_frames', 'addons'):
        if candidate[key] != baseline[key]:
            raise ValueError(f'Unexpected change in paired config: {key}')
    if baseline['solver_steps'] != 32 or baseline['draw_seed'] != SEED or baseline['noise_reference_frames'] != 8320:
        raise ValueError('Native solver or noise contract drifted')
    checked_asset(candidate['checkpoint'])
    showcase = args.cohort == 'showcase'
    if showcase:
        rows = [{'id': k} for k in SHOWCASE]
        cohort_pin = {'source': 'fixed config cached tracks', 'ids': list(SHOWCASE)}
    else:
        p = Path(args.cohort).resolve()
        manifest = json.loads(p.read_text())
        rows = manifest['rows'] if 'rows' in manifest else manifest['records']
        cohort_pin = {'path': str(p), 'sha256': sha(p), 'ids': [r['id'] for r in rows]}
    ids = [row['id'] for row in rows]
    if len(ids) < 2 or len(set(ids)) != len(ids) or any(Path(s).name != s or s in ('', '.', '..') for s in ids):
        raise ValueError('Invalid or duplicate IDs in cohort')
    tracks = [load_input(row, baseline, showcase) for row in rows]
    if len({t['identity']['analyzed_waveform_sha256'] for t in tracks}) != len(tracks):
        raise ValueError('Cohort contains duplicate analyzed waveforms')
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    config_pair = {'baseline': baseline, 'candidate': candidate}
    result = {'cohort': cohort_pin, 'baseline_config_sha256': sha(baseline_path),
              'candidate_config_sha256': sha(candidate_path), 'code_sha256': sha(__file__),
              'baseline_checkpoint': baseline['checkpoint'], 'candidate_checkpoint': candidate['checkpoint'], 'songs': {}}
    with accelerator_lock() if args.device == 'cuda' else nullcontext():
        for track in tracks:
            name = track['row']['id']
            donor = choose_donor(track, tracks) if args.controls else None
            result['songs'][name] = evaluate_song(args.out, config_pair, track, donor, showcase=showcase,
                                                  controls=args.controls, device=args.device)
            print(f'Saved both raw arms and per-song gates for {name}', flush=True)
    records = list(result['songs'].values())
    result['raw_safety_all'] = all(r['arms'][a]['raw_safety'] == 'pass' for a in config_pair for r in records)
    if showcase:
        result['both_showcase_phrase_gains_ge_0p03'] = all(
            r['phrase_delta']['recurrence'] is not None and r['phrase_delta']['recurrence'] >= .03 for r in records)
    else:
        margins = [r['pose_delta']['timing_margin'] for r in records]
        complete = len(margins) == 8 and all(x is not None for x in margins)
        result['external_timing'] = {'observed_songs': len(margins), 'median_gain': float(np.median(margins)) if complete else None,
                                     'positive_songs': sum(x is not None and x > 0 for x in margins),
                                     'pass': bool(complete and np.median(margins) >= .05 and sum(x > 0 for x in margins) > 4)}
    write_receipt(args.out / 'REPORT.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate-config', type=Path, required=True)
    parser.add_argument('--cohort', required=True, help="Authenticated cohort JSON, or literal 'showcase'")
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--controls', action='store_true', help='Also perform deterministic repeats, shifted and nearest-BPM donor forwards')
    result = run(parser.parse_args())
    print(json.dumps({k: v for k, v in result.items() if k in ('raw_safety_all', 'external_timing', 'both_showcase_phrase_gains_ge_0p03')}))


if __name__ == '__main__':
    main()
