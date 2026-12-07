"""Cross local acoustic conditioning with authentic full-recording repertoire posteriors."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lightsem.dance.baseline import checked_asset, load_config, load_model, sha
from lightsem.dance.pipeline import prepare_native_repertoire, write_json
from lightsem.experiments.dynamic_dance.contracts import MusicTimeline
from lightsem.experiments.motion_study.geometry import joints_from_features
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from scripts.evaluation.audit_cross_song_flow_noise import compare, read_inputs, velocity
from scripts.evaluation.evaluate_conditional_native_prior import raw_gate
from scripts.evaluation.evaluate_native_style_repertoire import StyleReadout
from scripts.motion.audit_native_pairing import array_sha


SONGS = ('shpongle','cure_for_me')
FRAMES = 1800


def read(file):
    return json.loads(Path(file).read_text())


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def source_effect(own, other, probabilities, replacement, style):
    relative = lambda w: w[60:-60,1:].astype(np.float64)-w[60:-60,:1]
    delta = relative(other)-relative(own)
    dc = delta.mean(axis=0,keepdims=True)
    fraction = 1-float(np.square(dc).mean()/max(np.square(delta).mean(),1e-16))
    labels = style.classes
    scores = lambda w: np.array([style(w[60:-60],labels[0])['class_scores'][l] for l in labels])
    direction = replacement-probabilities
    return {'root_relative_position_rms_m_per_axis':rms(delta),'constant_pose_rms_m':rms(dc),
            'temporal_position_rms_m':rms(delta-dc),'temporal_fraction_squared_difference':fraction,
            'style_score_after_minus_before':dict(zip(labels.tolist(),(scores(other)-scores(own)).tolist())),
            'style_score_shift_in_donor_direction':float(np.dot(scores(other)-scores(own),direction)/np.linalg.norm(direction)),
            **compare(own,other)}


def run(args):
    cfg0,_=load_config()
    cfg=read(args.candidate)
    if cfg['checkpoint']['sha256']!=args.weights_sha256:
        raise ValueError('Frozen V13 checkpoint drift')
    parent,_,_=load_model(cfg0,'cpu')
    candidate,_,identity=load_model(cfg,'cpu')
    state=torch.load(cfg['checkpoint']['path'],map_location='cpu',weights_only=False)
    all_noise=cpu_noise(candidate.flow,8320,7001)
    noise=all_noise[:,:FRAMES].contiguous()
    inputs={};posterior={};bindings={}
    for song in SONGS:
        pin=args.source/(song+'.json');s=read(pin)
        native,kw=read_inputs(s,state,cfg0)
        if array_sha(all_noise[:,:native[0].shape[1]])!=s['noise_sha256']:
            raise ValueError('Native noise identity mismatch')
        f,c,v,i=native
        v[:,FRAMES//15:]=False;c[:,FRAMES//15:]=0
        kw['coarse_stereo'][:,FRAMES//15:]=0;kw['stereo_context']=kw['stereo_context'][:,:FRAMES]
        inputs[song]=(f[:,:FRAMES],c,v,i[:,:FRAMES],kw)
        p,info=prepare_native_repertoire(candidate,MusicTimeline.load(s['inputs']['timeline']),
                                         base_waveform_sha256=s['inputs']['audio_sha256'])
        posterior[song]=p
        bindings[song]={'source_receipt':str(pin.resolve()),'source_sha256':sha(pin),'repertoire':info}
    original=read(args.baseline/'REPORT.json'); outputs={};reports={}
    args.out.mkdir(exist_ok=False,parents=True)
    evaluator=StyleReadout(args.readout,'motion')
    def get_model_output(model,song,global_source,shift):
        f,c,v,i,kw=inputs[song]
        kw=dict(kw)
        if shift:
            f=f.roll(FRAMES//4,1)
            c=c.clone()
            c[:,:FRAMES//15]=c[:,:FRAMES//15].roll(FRAMES//60,1)
            kw['stereo_context']=kw['stereo_context'].roll(FRAMES//4,1)
            cs=kw['coarse_stereo'].clone();cs[:,:FRAMES//15]=cs[:,:FRAMES//15].roll(FRAMES//60,1)
            kw['coarse_stereo']=cs
        if global_source is not None:kw['repertoire_control']=posterior[global_source]
        with torch.inference_mode():
            native,_=model.generate(f,c,v,i,noise,**kw)
            return native[0].numpy(),joints_from_features(native)[0].numpy()
    for song in SONGS:
        row=original['bodies'][song+'_offset0']
        with np.load(checked_asset(row)) as z: ref=np.asarray(z['world'])
        _,replay=get_model_output(parent,song,None,False)
        if not np.array_equal(ref,replay):
            raise ValueError('Original common-clock native replay diverged')
        for global_source,shift in [(s,False) for s in SONGS]+[(song,True)]:
            native,w=get_model_output(candidate,song,global_source,shift)
            if shift: _,ref=get_model_output(parent,song,None,True)
            key=song+'__'+global_source+('__shift' if shift else '')
            path=args.out/(key+'.npz')
            np.savez_compressed(path, time=np.arange(FRAMES)/30, native=native, world=w)
            with np.load(path) as z:w=z['world']
            if not shift: outputs[song,global_source]=w
            score=evaluator(w[60:-60],evaluator.classes[0])
            reports[key]={'raw':raw_gate(w,ref),'path':str(path.resolve()),'sha256':sha(path),
                          'motion_class_scores':score['class_scores'],'prediction':score['prediction']}
            if shift:
                reports[key]['versus_own']=compare(outputs[song,song],w)
    effects={}
    for i,song in enumerate(SONGS):
        donor=SONGS[1-i]
        effects[song]=source_effect(outputs[song,song],outputs[song,donor],
                                    posterior[song][0].numpy(),posterior[donor][0].numpy(),evaluator)
    # Effect coding: local, global and interaction contrasts, averaged on the
    # intervention levels. Their squared norms sum to the four-cell variance.
    vel = {k:velocity(w) for k,w in outputs.items()}
    vel = {k:v-v.mean(0,keepdims=True) for k,v in vel.items()}
    a,b = SONGS
    local = (vel[b,a]+vel[b,b]-vel[a,a]-vel[a,b])/4
    global_ = (vel[a,b]+vel[b,b]-vel[a,a]-vel[b,a])/4
    interaction = (vel[a,a]+vel[b,b]-vel[a,b]-vel[b,a])/4
    components={'local_music':rms(local),'global_style':rms(global_),'interaction':rms(interaction)}
    total=sum(v*v for v in components.values())
    result={'schema':'lightsem.repertoire.factorial.v1','checkpoint':identity,'source':bindings,
            'source_script_sha256':sha(__file__),'protocol_sha256':sha(args.protocol),
            'frozen_motion_readout_sha256':sha(args.readout),'noise_sha256':array_sha(noise),
            'clock_sha256':array_sha(np.arange(FRAMES)/30),'center_frames':[60,1740],
            'local_within_own_style':{s:compare(outputs[a,s],outputs[b,s]) for s in SONGS},
            'own_vs_own':compare(outputs[a,a],outputs[b,b]), 'posterior_interventions':effects,
            'velocity_factor_rms_m_s_per_axis':components,
            'fraction_of_these_four_cells_temporal_velocity_difference':{k:v*v/total for k,v in components.items()},
            'native_records':reports, 'all_raw_pass':all(r['raw']['status']=='pass' for r in reports.values()),
            'both_donor_margin_and_temporal_share_pass':all(r['style_score_shift_in_donor_direction']>.02 and
                r['temporal_fraction_squared_difference']>.5 for r in effects.values())}
    write_json(args.out/'REPORT.json',result)
    print(result['all_raw_pass'],result['fraction_of_these_four_cells_temporal_velocity_difference'],
          {s:effects[s]['style_score_shift_in_donor_direction'] for s in SONGS},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('protocol','candidate','source','baseline','readout','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--weights-sha256',required=True)
    run(p.parse_args())
