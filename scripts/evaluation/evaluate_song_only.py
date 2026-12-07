"""Audit the fixed song-only candidate on original DEV and the two public songs."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch

from lightsem.dance.baseline import load_config, sha
from lightsem.dance.pipeline import music_input, native_body, sha_array
from lightsem.dance.raw_safety import raw_gate
from lightsem.dance.song_only import load_song_only
from lightsem.eval.music_motion import latent_metrics, motion_profile, phrase_structure_alignment
from lightsem.eval.training_health import _json_value
from lightsem.experiments.motion_study.geometry import joints_from_features
from scripts.evaluation.evaluate_repertoire_excursions import excursion_signature
from scripts.evaluation.measure_shared_draw_repertoire import velocities
from scripts.motion.train_song_only import load_record, read, write, verified


def saved(path, digest, field='world'):
    path = Path(path)
    if sha(path) != digest:
        raise ValueError(f'Raw archive changed: {path}')
    with np.load(path,allow_pickle=False) as z:
        return z[field].copy()


def store(root, label, world, native, latent):
    path = root/(label+'.npz')
    with path.open('xb') as f:
        np.savez_compressed(f,world=world,native=native,latent=latent,time=np.arange(len(world))/30)
    return path, sha(path)


def inference(model, audio):
    with torch.inference_mode():
        native, latent = model(torch.from_numpy(np.ascontiguousarray(audio))[None],return_latent=True)
        world = joints_from_features(native)
    return world[0].numpy(), native[0].numpy(), latent[0].numpy()


def score_actor(world, actor):
    """Correlate signed changes in aggregate/regional speed over 4-second intervals."""
    n = len(world)//120*120
    if n < 360:
        return None
    signals = []
    for body in (world,actor):
        rel = body[:n] - body[:n,:1]
        speed = np.linalg.norm(np.diff(rel.reshape(-1,120,22,3),axis=1),axis=3)*30
        groups = ((1,4,7,10,2,5,8,11),(13,16,18,20),(14,17,19,21),(3,6,9,12,15))
        speed = np.stack([speed[:,:,k].mean(axis=(1,2)) for k in groups],axis=1)
        signals.append(np.diff(speed,axis=0))
    num = np.sum(signals[0]*signals[1])
    denom = np.linalg.norm(signals[0])*np.linalg.norm(signals[1])
    return float(num/denom) if denom else None


def cosine_of_world(a,b):
    n = min(len(a),len(b))
    def vector(w):
        xyz = w[:n].astype(np.float64)
        vel = np.diff(xyz[:,1:]-xyz[:,:1],axis=0)
        return (vel-vel.mean(0)).ravel()
    x,y = vector(a),vector(b)
    return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))


def phase_score(body, music, base):
    n = min(len(body),len(base))
    p = motion_profile(body[:n])
    beats = music.beats[(music.beats>=0)&(music.beats<n/30)]
    return phrase_structure_alignment(music.time[:n],base[:n,77],p['time'],p['energy'],
                                      beats,n_null=50,seed=7001)['recurrence_correlation']


def forward_development(model, rows, freeze, old, root):
    reports, vectors = {}, {r:[] for r in ('C','V13','song_only','actor')}
    retained = {}
    for key in freeze['primary_ids']:
        row = rows[key]
        pin = freeze['rows'][key]
        if pin['group'] != row['group'] or pin['wave'] != row['wav_sha256'] or pin['frames'] != row['frames']:
            raise ValueError(f'DEV metadata drift on {key}')
        audio, _ = load_record(row)
        with np.load(verified(row,'path','sha256'),allow_pickle=False) as z:
            human = z['joints']
        ref = old['rows'][key]['full']
        world_c, world_v13 = (saved(ref[r]['arrays']['path'],ref[r]['arrays']['sha256']) for r in ('baseline','candidate'))
        world, native, latent = inference(model, audio)
        out, digest = store(root,key,world,native,latent)
        world = saved(out,digest)
        gate = raw_gate(world,world_c,check_peaks=True)
        donor = rows[pin['donor']]
        if donor['group'] == row['group'] or donor['wav_sha256'] == row['wav_sha256']:
            raise ValueError(f'Wrong composition-matched donor for {key}')
        if donor['id'] not in retained:
            retained[donor['id']] = load_record(donor)[0]
        n = min(len(audio),len(retained[donor['id']]))
        shifted, _, _ = inference(model,np.roll(audio,len(audio)//4,axis=0))
        donor_world, _, _ = inference(model,retained[donor['id']])
        flat_world, _, _ = inference(model,np.broadcast_to(audio[:len(audio)//3*3].mean(0),audio.shape).copy())
        for role, w in zip(vectors,(world_c,world_v13,world,human),strict=True):
            vectors[role].append(velocities(w))
        measure = {r:score_actor(w[:n],human[:n]) for r,w in
                   (('C',world_c),('V13',world_v13),('true',world),('shift',shifted),('donor',donor_world))}
        controls = [measure['shift'],measure['donor']]
        gain = measure['true'] - max(controls) if measure['true'] is not None and None not in controls else None
        h, _ = excursion_signature(human)
        distances = {r:float(np.sqrt(np.mean((excursion_signature(w)[0]-h)**2))) for r,w in
                     (('C',world_c),('V13',world_v13),('song_only',world))}
        reports[key] = dict(group=row['group'],style=pin['style'],wave=row['wav_sha256'],
                            body_sha256=digest,raw=gate,path=str(out),donor=donor['id'],
                            timing=measure,timing_gain_vs_stronger=gain,excursion_error=distances,
                            source_response_RMS=dict(shift=float(np.std((world-world[:,:1])-(shifted-shifted[:,:1]))),
                                                     constant=float(np.std((world-world[:,:1])-(flat_world-flat_world[:,:1])))),
                            latent=latent_metrics(latent))
        print(key,gate['status'],flush=True)
    medians = {}
    i,j = np.tril_indices(len(reports),-1)
    for role, v in vectors.items():
        v=np.stack(v)
        corr = v @ v.T
        norm = corr.diagonal().copy()
        medians[role] = float(np.median(corr[i,j]/np.sqrt(norm[i]*norm[j])))
    gains = np.array([r['timing_gain_vs_stronger'] for r in reports.values()
                      if r['timing_gain_vs_stronger'] is not None])
    rand = np.random.default_rng(0)
    interval = np.quantile(np.mean(rand.choice(gains,(4000,len(gains)),replace=True),axis=1),[.025,.975])
    excursion = [(r['excursion_error']['C']-r['excursion_error']['song_only'])/r['excursion_error']['C']
                 for r in reports.values()]
    n_safe = sum(r['raw']['status']=='pass' for r in reports.values())
    return dict(records=reports,cross_song_velocity_median=medians,groups=len(reports),raw_safe=n_safe,
                timing_gain_mean=float(gains.mean()),timing_gain_bootstrap_ci95=interval.tolist(),
                timing_gain_positive_fraction=float(np.mean(gains>0)),timing_measured=len(gains),
                median_relative_excursion_gain=float(np.median(excursion)),
                scope='Timing and excursion diagnostics include physically rejected trajectories. Gates require admitted sets.')


def forward_public(config, baseline, prior, root):
    paths = {'shpongle':'/root/shpongle.wav',
             'cure_for_me':'/mnt/lightsem-data/experiments/lightsem/paper_causal_audit_20261027_v1/source/cure_for_me.wav'}
    rows, values, conditions_by_song = {}, {}, {}
    for key, path in paths.items():
        music, base, binding, stereo = music_input(Path(path),root,config)
        conditions_by_song[key] = (music,base)
        opts = dict(stereo=stereo,base_waveform_sha256=binding['audio_sha256'])
        bodies = {'C':native_body(music,base,baseline,**opts)[0],'V13':native_body(music,base,prior,**opts)[0]}
        b,_,plan,_ = native_body(music,base,config,**opts)
        repeat,_,p_repeat,_ = native_body(music,base,config,**opts)
        if not (np.array_equal(b.native,repeat.native) and np.array_equal(plan['conditioning'],p_repeat['conditioning'])):
            raise ValueError(f'Deterministic repeat failed for {key}')
        bodies['song_only'] = b
        file, digest = store(root,key,b.world,b.native,plan['conditioning'])
        world = saved(file,digest)
        gate = raw_gate(world,bodies['C'].world,check_peaks=True)
        values[key]={r:v.world for r,v in bodies.items()}
        rows[key] = dict(source=binding,native_frames=len(base),candidate_sha256=digest,
                         path=str(file),raw=gate,repeat_exact=True,latent=latent_metrics(plan['conditioning']),
                         own_recurrence={r:phase_score(v.world,music,base) for r,v in bodies.items()})
        print(key,gate['status'],flush=True)
    roles = tuple(values['shpongle'])
    corr = {r:cosine_of_world(*(v[r] for v in values.values())) for r in roles}
    crossed = {}
    for body_name, role_values in values.items():
        crossed[body_name] = {audio_name:{r:phase_score(v,*inputs) for r,v in role_values.items()}
                              for audio_name,inputs in conditions_by_song.items()}
    return dict(records=rows,cross_song_velocity_cosine=corr,recurrence_matrix=crossed,
                raw_both=all(x['raw']['status']=='pass' for x in rows.values()))


def run(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    stage = args.stage.resolve()
    lock = read(stage/'LOCK.json')
    for pin in lock['pins'].values():
        if sha(pin['path'])!=pin['sha256']:
            raise ValueError('Frozen training identity changed before evaluation')
    config, config_path = load_config(stage/'config.json')
    if sha(config['checkpoint']['path'])!=config['checkpoint']['sha256']:
        raise ValueError('Candidate changed before evaluation')
    model, training = load_song_only(config['checkpoint']['path'])
    if (training['engineering_only'] or training['updates'] != args.expected_updates
            or training['n_compositions'] != 109 or training['lock_sha256'] != sha(stage/'LOCK.json')):
        raise ValueError('Invalid scientific checkpoint')
    baseline,_ = load_config(lock['pins']['reference']['path'])
    prior,_ = load_config()
    cohort = read(lock['pins']['cohort']['path'])
    rows = {r['id']:r for r in cohort['rows'] if r['source_partition']=='val'}
    freeze = read(lock['pins']['development']['path'])
    old = read(args.reference_report)
    out = args.out.resolve()
    out.mkdir(exist_ok=False)
    dev = forward_development(model,rows,freeze,old,out)
    public = forward_public(config,baseline,prior,out)
    cosine_drop = dev['cross_song_velocity_median']['C']-dev['cross_song_velocity_median']['song_only']
    gates = dict(diversity=cosine_drop>=.15, raw_dev=dev['raw_safe']==30, raw_public=public['raw_both'],
                 timing=dev['timing_gain_positive_fraction']>.6 and dev['timing_gain_bootstrap_ci95'][0]>0,
                 excursion=dev['median_relative_excursion_gain']>=.05,
                 phrases=all(q['own_recurrence']['song_only']-q['own_recurrence']['C']>=.03
                             for q in public['records'].values() if None not in q['own_recurrence'].values()) and
                         all(None not in q['own_recurrence'].values() for q in public['records'].values()))
    write(out/'REPORT.json',_json_value(dict(candidate=config['checkpoint'],config_sha=sha(config_path),
         training=training,gates=gates,dev=dev,public=public,evaluation_code_sha256=sha(__file__),
         reference_report_sha256=sha(args.reference_report),controls_include_no_SSL=True)))
    print(gates,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--reference-report',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--expected-updates',type=int,default=1800)
    run(parser.parse_args())
