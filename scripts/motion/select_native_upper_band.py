"""Choose an upper-body native covariance setting on full paired TRAIN records.

Use the complete native song for the phrase and raw-safety endpoints. Compare
recorded and generated limb timing on its first 1200 frames. Freeze the winner
before the additional TRAIN and prior-exposed validation cohorts are opened.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lightsem.dance.baseline import load_config, load_model, sha
from lightsem.dance.pipeline import accelerator_lock, load_stereo_context, sha_array
from lightsem.eval.music_motion import motion_profile, phrase_structure_alignment
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from scripts.evaluation.evaluate_conditional_native_prior import raw_gate, delta
from scripts.motion.select_native_covariance import (
    ARCHIVE, FROZEN, ROOT, SENTINELS, forward, pin, read_fd, read_jd, timing, write,
)

GRID = ('upper_slow', 'upper_fast_within', 'upper_fast_both')
MUSIC_MANIFEST = ARCHIVE / 'dynamic_dance_20261005_v1/learning/cache/manifest.json'
METRIC = {'fd_timing_frames': 1200, 'native_fps': 30, 'fd_phrase': 'full_common_native_clock',
          'base92_onset_column': 77, 'beats_per_bar': 4, 'null_draws': 50, 'null_seed': 7001,
          'minimum_measurable_train_songs': 6, 'minimum_mean_phrase_gain': 0,
          'selection': 'mean of all-region and upper-region timing margin improvements; tie in frozen grid order'}


def full_fd(row, index, config, music_rows):
    # Check identities, source/feature clock, pose FK and teacher metadata using
    # the calibrated 40-s reader; then extend the exact same arrays on that clock.
    prefix, _, provenance = read_fd(row, index, config, 0)
    ready = json.loads(Path(provenance['ready']).read_text())
    n = row['frames']
    clock = np.arange(n, dtype=np.float64) / 30
    with np.load(pin(row['cache_path'], row['cache_sha256'])) as f:
        base, extra = f['x'][:n], f['extra'][:n]
    with np.load(pin(row['path'], row['sha256'])) as f:
        truth, native = f['joints'][:n], f['features'][:n]
    if (base.shape != (n, 92) or extra.shape != (n, 1061) or truth.shape != (n, 22, 3)
            or native.shape != (n, 139) or not all(np.isfinite(a).all() for a in (base, extra, truth, native))):
        raise ValueError('Invalid or truncated full native pair')
    recovered = joints_from_features(torch.from_numpy(native)).numpy()
    if not np.allclose(truth-truth[:, :1], recovered-recovered[:, :1], atol=3e-5, rtol=0):
        raise ValueError('Full FineDance trajectory differs from native FK')
    stereo, binding = load_stereo_context(row['wav_path'], SimpleNamespace(time=clock), config,
                                          automatic_manifest=pin(ready['stereo_manifest'], ready['stereo_manifest_sha256']))
    with np.load(pin(ready['stereo_context'], ready['stereo_context_sha256'])) as f:
        teacher_t = f['time30']
    if (binding['context_sha256'] != ready['stereo_context_sha256'] or teacher_t[0] != 0
            or teacher_t[-1] + .1 < clock[-1] or not all(np.array_equal(a[:1200], b)
                for a, b in zip((base, extra, stereo), prefix, strict=True))):
        raise ValueError('Full teacher context differs from calibrated input')
    known = music_rows[row['key']]
    if (known['wav_sha256'] != row['wav_sha256'] or known['canonical_id'] != row['canonical_id']
            or known['partition'] != row['source_partition']):
        raise ValueError('Beat reference belongs to a different waveform/group')
    candidates = [Path(p) for p in known['inputs'] if '/timelines/' in p and p.endswith('.npz')]
    if len(candidates) != 1:
        raise ValueError('No unique beat timeline reference')
    path = candidates[0]
    pin(path, known['inputs'][str(path)])
    sidecar = path.with_suffix('.json')
    pin(sidecar, known['inputs'][str(sidecar)])
    details = json.loads(sidecar.read_text())
    if (details['npz_sha256'] != sha(path) or details['metadata']['input_sha256'] != row['wav_sha256']
            or details['metadata'].get('intervention') is not None):
        raise ValueError('Beat timeline waveform mismatch')
    with np.load(path) as values:
        beats, times = values['beats'], values['time']
    if (not np.all(np.isfinite(beats)) or np.any(np.diff(beats) <= 0) or not np.all(np.isfinite(times))
            or np.any(np.diff(times) <= 0) or times[0] != 0 or times[-1] + .1 < clock[-1]):
        raise ValueError('Incomplete or invalid beat timeline')
    audio = {'time':clock, 'onset':base[:, 77], 'beats':beats[(beats >= 0) & (beats <= clock[-1])]}
    provenance.update(phrase_beat_timeline=str(path), phrase_beat_timeline_sha256=sha(path),
                      complete_seconds=n/30, onset_sha256=sha_array(base[:,77]), beats_sha256=sha_array(audio['beats']))
    return (base, extra, stereo), truth, audio, provenance


def phrase(world, audio):
    if len(audio['beats']) < 17:
        return {'status':'unqualified_insufficient_beats', 'recurrence_correlation':None, 'novelty_correlation':None}
    profile = motion_profile(world)
    return phrase_structure_alignment(audio['time'], audio['onset'], profile['time'], profile['energy'],
                                      audio['beats'], beats_per_bar=4, n_null=50, seed=7001)


def measure(world, reference, truth, audio):
    if not np.isfinite(world).all():
        return {'raw_pass':False, 'full_raw_safety':{'status':'rejected_raw_safety','reason':'nonfinite'}}
    full = raw_gate(world, reference)
    result = {'full_raw_safety':full, 'raw_pass':full['status'] == 'pass'}
    if truth is not None:
        result['prefix_raw_safety'] = raw_gate(world[:1200], reference[:1200])
        result['raw_pass'] &= result['prefix_raw_safety']['status'] == 'pass'
        result['timing'] = timing(world[:1200], truth[:1200])
        result['upper_margin'] = float(np.mean([result['timing']['regions'][region]['margin'] for region in ('wrists', 'elbows')]))
        result['phrase'] = phrase(world, audio)
    return result


def run(args):
    config, config_path = load_config()
    protocol = args.protocol.resolve()
    cohort = json.loads(FROZEN.read_text())
    for path, digest in cohort['inputs'].items():
        pin(path, digest)
    pin(MUSIC_MANIFEST, cohort['inputs'][str(MUSIC_MANIFEST)])
    music_rows = {r['key']:r for r in json.loads(MUSIC_MANIFEST.read_text())['entries']}
    if len({r['group'] for r in cohort['rows']}) != len(cohort['rows']):
        raise ValueError('Non-independent group identities')
    paths = args.configs or [ROOT/'v6_grid'/(label+'.json') for label in GRID]
    labels = [path.stem for path in paths]
    selection = args.split == 'train'
    if selection and (len(labels)!=3 or set(labels)!=set(GRID)):
        raise ValueError('Training selection requires all frozen candidates')
    if not selection and (len(labels)!=1 or labels[0] not in GRID or args.selection is None):
        raise ValueError('Reserve/validation requires one sealed training choice')
    source = 'val' if args.split=='val' else 'train'
    pool = [row for row in cohort['rows'] if row['source_partition']==source]
    start = 8 if args.split=='train-reserve' else 0
    count = 6 if args.split=='val' else 8
    subset = pool[start:start+count]
    if len(subset) != count:
        raise ValueError('Incomplete frozen cohort')
    models = {'baseline':load_model(config,device='cpu')}
    identities = {}
    for label,path in zip(labels,paths,strict=True):
        cfg = json.loads(path.read_text())
        for key in ('training_seed','draw_seed','body_fps','solver_steps','noise_reference_frames','muq','stereo_conditioning'):
            if cfg[key] != config[key]:
                raise ValueError(f'Paired config drift: {key}')
        model,norms,identity = load_model(cfg,device='cpu')
        if model.config.upper_band_prior != label:
            raise ValueError(f'Checkpoint upper-body mode differs from its registered arm: {label}')
        if any(not torch.equal(a,b) for new,old in zip(norms,models['baseline'][1],strict=True)
               for a,b in zip(new,old,strict=True)):
            raise ValueError('Paired normalizer drift')
        models[label] = (model,norms,identity)
        identities[label] = {'config':str(path.resolve()),'config_sha256':sha(path),'model':identity}
    if not selection:
        pin(args.selection,json.loads(args.selection.with_suffix('.json.sha256.json').read_text())['sha256'])
        prev=json.loads(args.selection.read_text())
        if (prev['selected'] != labels[0] or prev['arms'][labels[0]]['config_sha256'] != identities[labels[0]]['config_sha256']
                or prev['protocol_sha256'] != sha(protocol) or prev['frozen_sha256'] != sha(FROZEN)
                or prev['split'] != 'train' or set(prev['fd_groups']) & {row['group'] for row in subset}):
            raise ValueError('Reserve/validation differs from calibrated candidate or overlaps calibration')
    args.out=args.out.resolve()
    args.out.mkdir(exist_ok=False,parents=True)
    metadata={'split':args.split,'protocol':str(protocol),'protocol_sha256':sha(protocol),'frozen':str(FROZEN),
              'frozen_sha256':sha(FROZEN),'code_sha256':sha(__file__),'seed':7001,'noise_reference_frames':8320,
              'solver_steps':32,'device':args.device,'estimator':METRIC,'baseline':models['baseline'][2],
              'baseline_config_sha256':sha(config_path),'arms':identities,'fd_groups':[x['group'] for x in subset],
              'jd_sentinels':list(SENTINELS) if selection else [],'selection_input':str(args.selection) if args.selection else None,
              'selection_input_sha256':sha(args.selection) if args.selection else None}
    write(args.out/'RUN.json',metadata)
    scores=[]
    files={}
    for index, song in enumerate([r['id'] for r in subset]+metadata['jd_sentinels']):
        is_fd=index<count
        if is_fd:
            inputs,truth,audio,provenance=full_fd(subset[index],index,config,music_rows)
        else:
            inputs,truth,provenance=read_jd(song,config)
            audio=None
        n=len(inputs[0])
        noise=cpu_noise(models['baseline'][0].flow,max(8320,n),7001)[:,:n].contiguous()
        row={'song':song,'frames':n,'provenance':provenance,'innovation_sha256':sha_array(noise.numpy()),'arms':{}}
        with accelerator_lock() if args.device=='cuda' else nullcontext():
            for label,(model,norms,_) in models.items():
                path=args.out/song/label/'body.npz'
                model.to(args.device)
                world=forward(model,[tuple(t.to(args.device) for t in pair) for pair in norms],inputs,noise,path)
                model.cpu()
                if label=='baseline':
                    reference=world
                info=measure(world,reference,truth,audio)
                info.update(body=str(path),body_sha256=sha(path))
                if is_fd and label!='baseline':
                    b=row['arms']['baseline']
                    if 'phrase' in info and 'phrase' in b:
                        info['timing_gain']=delta(info['timing']['margin'],b['timing']['margin'])
                        info['upper_gain']=delta(info['upper_margin'],b['upper_margin'])
                        info['phrase_gain']=delta(info['phrase'].get('recurrence_correlation'),b['phrase'].get('recurrence_correlation'))
                row['arms'][label]=info
        path=args.out/song/'REPORT.json'
        write(path,row)
        files[song]={'path':str(path),'sha256':sha(path)}
        scores.append(row)
        print(f'{song}: {n} frames, {len(models)} saved native trajectories',flush=True)
    summary={}
    for name in labels:
        fd=[r['arms'][name] for r in scores[:count]]
        timing_gains=[r['timing_gain'] for r in fd if r.get('timing_gain') is not None]
        upper_gains=[r['upper_gain'] for r in fd if r.get('upper_gain') is not None]
        phrase_gains=[r['phrase_gain'] for r in fd if r.get('phrase_gain') is not None]
        raw=all(r['arms'][name]['raw_pass'] for r in scores)
        mean_t=float(np.mean(timing_gains)) if len(timing_gains)==count else None
        mean_u=float(np.mean(upper_gains)) if len(upper_gains)==count else None
        mean_p=float(np.mean(phrase_gains)) if phrase_gains else None
        obj=float((mean_t+mean_u)/2) if mean_t is not None and mean_u is not None else None
        # The six-of-eight threshold is the frozen selection gate; retain six-of-six
        # eligibility for the smaller split when the wrapper reports dev diagnostics.
        phrase_pass=len(phrase_gains)>=6 and mean_p is not None and mean_p>=0
        summary[name]={'all_raw_pass':raw,'failed':[r['song'] for r in scores if not r['arms'][name]['raw_pass']],
                       'mean_timing_gain':mean_t,'mean_upper_gain':mean_u,'timing_objective':obj,
                       'measurable_timing_groups':len(timing_gains),'mean_full_phrase_gain':mean_p,
                       'measurable_phrase_groups':len(phrase_gains),'positive_phrase_groups':sum(x>0 for x in phrase_gains),
                       'phrase_gate_pass':phrase_pass,'eligible':bool(raw and phrase_pass and obj is not None)}
    eligible=[k for k in GRID if k in summary and summary[k]['eligible']]
    chosen=max(eligible,key=lambda k:summary[k]['timing_objective']) if selection and eligible else None
    write(args.out/'REPORT.json',{**metadata,'summary':summary,'selected':chosen,
          'selected_config':identities[chosen]['config'] if chosen else None,'per_song':files})
    print(json.dumps({'selected':chosen,'summary':summary}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,default=ROOT/'PROTOCOL_V6.json')
    parser.add_argument('--split',choices=('train','train-reserve','val'),default='train')
    parser.add_argument('--configs',nargs='+',type=Path)
    parser.add_argument('--selection',type=Path)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    run(parser.parse_args())
