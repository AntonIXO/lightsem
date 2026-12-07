"""Verify and rescore saved raw native bodies using the historical Base92 onset endpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lightsem.dance.baseline import checked_asset, sha
from lightsem.dance.pipeline import validate_base92_clock, write_json
from lightsem.eval.music_motion import motion_profile, phrase_structure_alignment
from lightsem.eval.training_health import _json_value
from lightsem.experiments.dynamic_dance.contracts import DanceResult, MusicTimeline
from scripts.evaluation.run_dance_feature_causal import BASE92_NAMES, _validate_audio_binding


PAPER = Path('/mnt/lightsem-data/experiments/lightsem/paper_causal_audit_20261027_v1')
SOURCE_HASH = '726873f34a4b44e174de6487203a57b2ccf5d119d4fece2c29940818fa0443bc'
HISTORICAL_HASH = {
    'shpongle': 'e3e18aabc1f471e8de3f3979c89b3bb9e7a797e9f7c373e368f2b1533e1a5f30',
    'cure_for_me': '1b3ff143a5bf5747807ac2fe7de91af9cb3b86c722c315edbc6f7aed3ba000de',
}
INDEX = 77


def read(path):
    return json.loads(Path(path).read_text())


def pin(path, digest):
    return checked_asset({'path': path, 'sha256': digest})


def features(timeline_path, base_path, audio_hash):
    timeline = MusicTimeline.load(timeline_path)
    if timeline.metadata['input_sha256'] != audio_hash or timeline.metadata.get('intervention') is not None:
        raise ValueError(f'Original same-song timeline required for {timeline_path}')
    _validate_audio_binding(timeline, base_path)
    with np.load(base_path, allow_pickle=False) as raw:
        time, base = raw['time30'], raw['x30']
    validate_base92_clock(base, time, timeline.time)
    if BASE92_NAMES[INDEX] != 'onset':
        raise ValueError('Base92 feature ordering changed')
    return (time, base[:, INDEX], timeline.beats), {
        'timeline': str(timeline_path), 'timeline_sha256': sha(timeline_path),
        'base92': str(base_path), 'base92_sha256': sha(base_path), 'audio_sha256': audio_hash,
        'analyzed_waveform_sha256': timeline.metadata['analyzed_waveform_sha256'],
    }


def paper_series(song):
    binding_path = pin(PAPER / 'SOURCE_BINDING.json', SOURCE_HASH)
    binding = read(binding_path)
    tracks, audio = binding['features'][song], binding['sources'][song]
    wav = pin(audio['decoded_path'], audio['decoded_sha256'])
    series, provenance = features(pin(tracks['timeline'], tracks['timeline_sha256']),
                                  pin(tracks['base92'], tracks['base92_sha256']), sha(wav))
    archive = pin(PAPER / 'audio_metrics' / f'{song}.npz', HISTORICAL_HASH[song])
    with np.load(archive, allow_pickle=False) as old:
        if int(old['beats_per_bar']) != 4:
            raise ValueError('Historical meter mismatch')
        for name, values in zip(('time', 'onset', 'beats'), series):
            if not np.array_equal(values, old[name]):
                raise ValueError(f'{song} historical {name} differs from original feature source')
    provenance.update(source_binding=str(binding_path), source_binding_sha256=SOURCE_HASH,
                      historical_audio_metrics=str(archive), historical_audio_metrics_sha256=HISTORICAL_HASH[song],
                      exact_historical_time_onset_beats=True)
    return series, provenance


def score(motion, series):
    time, onset, beats = series
    if len(beats) < 9:
        return {'status': 'unqualified_insufficient_beats', 'bar_count': 0}
    return phrase_structure_alignment(time, onset, motion['time'], motion['energy'], beats,
                                      n_null=50, seed=7001, beats_per_bar=4)


def delta(arms):
    result = {}
    for metric in ('recurrence', 'novelty'):
        key = metric + '_correlation'
        baseline, candidate = [arms[role].get(key) for role in ('baseline', 'candidate')]
        result[metric] = candidate - baseline if candidate is not None and baseline is not None else None
    return result


def compare_series(generation, metric):
    gt, go, gb = generation
    mt, mo, mb = metric
    if not np.array_equal(gt, mt):
        raise ValueError('Generation and metric clocks differ')
    same = np.array_equal(go, mo)
    corr = float(np.corrcoef(go, mo)[0, 1]) if np.std(go) > 0 and np.std(mo) > 0 else None
    return {'same_clock': True, 'same_beats': bool(np.array_equal(gb, mb)), 'same_onset': bool(same),
            'onset_max_abs_difference': float(np.max(np.abs(go.astype(float) - mo))),
            'onset_pearson': corr}


def audit(evaluation_root, output):
    if output.exists():
        raise FileExistsError(output)
    report_path = evaluation_root.resolve() / 'REPORT.json'
    report = read(report_path)
    cohort = report['cohort']
    ids = cohort['ids']
    if len(set(ids)) != len(ids) or set(report['songs']) != set(ids) or not ids:
        raise ValueError('Incomplete evaluation cohort')
    showcase = cohort.get('source') == 'fixed config cached tracks'
    if showcase and set(ids) != set(HISTORICAL_HASH):
        raise ValueError('Expected both original showcase tracks')
    if not showcase:
        pin(cohort['path'], cohort['sha256'])
    result = {'schema': 'lightsem.native_base92_phrase_audit.v1', 'report': str(report_path),
              'report_sha256': sha(report_path), 'code_sha256': sha(__file__), 'cohort': cohort,
              'method': {'onset': 'Base92.x30[:,77]', 'beats': 'own MusicTimeline.beats',
                         'motion': 'raw root-relative mean joint speed at 30 Hz',
                         'beats_per_bar': 4, 'n_null': 50, 'seed': 7001, 'binning': 'phrase_structure_alignment'},
              'songs': {}}
    for role in ('baseline', 'candidate'):
        checked_asset(report[role + '_checkpoint'])
    for song in ids:
        row = report['songs'][song]
        inputs = row['inputs']
        generation_series, generation_pin = features(pin(inputs['timeline_path'], inputs['timeline_sha256']),
                                                   pin(inputs['base92_path'], inputs['base92_sha256']),
                                                   inputs['audio_sha256'])
        if generation_pin['analyzed_waveform_sha256'] != inputs['analyzed_waveform_sha256']:
            raise ValueError(f'{song} generation source waveform mismatch')
        if inputs.get('audio_path'):
            pin(inputs['audio_path'], inputs['audio_sha256'])
        criterion, metric_pin = paper_series(song) if showcase else (generation_series, generation_pin)
        comparison = compare_series(generation_series, criterion)
        item = {'generation_features': generation_pin, 'scoring_features': metric_pin,
                'feature_comparison': comparison, 'bodies': {}, 'arms': {}}
        alternative = {}
        for role in ('baseline', 'candidate'):
            arm = row['arms'][role]
            generation = read(arm['generation'])
            if (generation['song'] != song or generation['inputs'] != inputs
                    or generation['checkpoint']['sha256'] != report[role + '_checkpoint']['sha256']
                    or generation['raw_safety_gate']['status'] != arm['raw_safety']
                    or generation['body_sha256'] != arm['body_sha256'] or generation['draw_seed'] != 7001):
                raise ValueError(f'{song}/{role} evaluation and generation bindings differ')
            path = pin(arm['body'], arm['body_sha256'])
            if Path(generation['body']).resolve() != path:
                raise ValueError('Evaluation and generation body paths differ')
            body = DanceResult.load(path)
            if (not np.array_equal(body.time, criterion[0]) or body.metadata['song'] != song
                    or body.metadata['inputs'] != inputs or body.metadata['draw_seed'] != 7001
                    or body.metadata['noise_sha256'] != generation['noise_sha256']
                    or body.metadata['treatment'] != role or body.metadata['checkpoint']['sha256'] != generation['checkpoint']['sha256']):
                raise ValueError(f'{song}/{role} raw body clock or provenance mismatch')
            motion = motion_profile(body.world, fps=30)
            item['arms'][role] = score(motion, criterion)
            item['bodies'][role] = {'path': str(path), 'sha256': arm['body_sha256'],
                                   'generation': arm['generation'], 'generation_sha256': sha(arm['generation']),
                                   'noise_sha256': generation['noise_sha256'], 'raw_safety': arm['raw_safety']}
            if not (comparison['same_beats'] and comparison['same_onset']):
                alternative[role] = score(motion, generation_series)
        if item['bodies']['baseline']['noise_sha256'] != item['bodies']['candidate']['noise_sha256']:
            raise ValueError(f'Unpaired noise draw for {song}')
        item['delta'] = delta(item['arms'])
        if alternative:
            item['using_generation_features'] = {'arms': alternative, 'delta': delta(alternative)}
        result['songs'][song] = item
    if showcase:
        result['both_recurrence_gains_ge_0p03'] = all(
            row['delta']['recurrence'] is not None and row['delta']['recurrence'] >= .03
            for row in result['songs'].values())
    write_json(output, _json_value(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.evaluation_root, args.out)
    print(json.dumps({key: row['delta'] for key, row in result['songs'].items()}))


if __name__ == '__main__':
    main()
