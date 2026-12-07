"""Calibrate three continuous departures from the native Gaussian prior on TRAIN.

Only three scalar buffers differ among the 18 settings. Save every raw native
output on its original clock. One checkpoint is materialized after selection.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import itertools
import json
from pathlib import Path
import shutil

import torch

from lightsem.dance.baseline import load_config, load_model, sha
from lightsem.dance.pipeline import accelerator_lock, sha_array
from lightsem.experiments.native_dynamics.evaluation import cpu_noise
from scripts.motion.select_native_upper_band import FROZEN, ROOT, SENTINELS, MUSIC_MANIFEST, full_fd
from scripts.motion.select_native_covariance import forward, pin, read_jd, write

PROTOCOL = ROOT / 'PROTOCOL_V7.json'
PROTOCOL_HASH = '83151d17a43d96dbdd0dd6055fe4b261b07be5adf54f019a3ca6d339f772cdf3'
BUFFERS = ('slow_upper_weight', 'fast_upper_weight', 'slow_leg_weight')
GRID = {f'u{round(u*100):03}_f{round(f*100):03}_l{round(l*100):03}':dict(zip(BUFFERS,(u,f,l),strict=True))
        for u,f,l in itertools.product((.5,1.),(0.,.35,.7),(0.,.5,1.))}
RESERVE_BYTES = 2 * 1024**3


def assign(model, weights):
    prior = model.articulation_prior
    registered = dict(prior.named_buffers())
    for k,v in weights.items():
        if k not in registered or registered[k].numel()!=1 or not 0<=v<=1:
            raise ValueError(f'Invalid trust-region scalar buffer {k}')
        registered[k].fill_(v)


def materialize(template, selected, settings, root, calibration):
    original = pin(template['checkpoint']['path'],template['checkpoint']['sha256'])
    state=torch.load(original,map_location='cpu',weights_only=False)
    for k,v in settings.items():
        b=state['model']['articulation_prior.'+k]
        if b.numel()!=1:
            raise ValueError('Unexpected trust buffer schema')
        b.fill_(v)
    state['identity']={**state['identity'],'trust_selection':{
        'parent':template['checkpoint'],'label':selected,'weights':settings,'protocol_sha256':sha(PROTOCOL),
        'calibration_source':str(root/'REPORT.json'),
        'calibration_evidence_sha256':hashlib.sha256(json.dumps(calibration,sort_keys=True,allow_nan=False).encode()).hexdigest(),
        'calibration_inputs':calibration['fd_groups'],'per_record_reports':calibration['per_song']}}
    folder=root/'selected'
    folder.mkdir(exist_ok=False)
    path=folder/'candidate.pt'
    with path.open('xb') as f:
        torch.save(state,f)
    cfg={**template,'id':'native-contact-trust-'+selected,'checkpoint':{'path':str(path),'sha256':sha(path)}}
    config_path=folder/'candidate.json'
    write(config_path,cfg)
    # Verify that the published file drives the ordinary loader with the selected values.
    m,_,identity=load_model(cfg,device='cpu')
    for k,v in settings.items():
        actual=getattr(m.articulation_prior,k).item()
        if abs(actual-v)>1e-6:
            raise ValueError(f'Serialized checkpoint setting differs for {k}: {actual} vs {v}')
    return {'config':str(config_path),'config_sha256':sha(config_path),'checkpoint':identity}


def inputs_for_split(args,base,cohort):
    for path,digest in cohort['inputs'].items():
        pin(path,digest)
    src='val' if args.split=='val' else 'train'
    start=8 if args.split=='train-reserve' else 0
    n=6 if args.split=='val' else 8
    rows=[r for r in cohort['rows'] if r['source_partition']==src][start:start+n]
    if len(rows)!=n or len(set(r['group'] for r in cohort['rows']))!=len(cohort['rows']):
        raise ValueError('Invalid frozen cohort/group cardinality')
    music={r['key']:r for r in json.loads(MUSIC_MANIFEST.read_text())['entries']}
    data={}
    for i,r in enumerate(rows):
        x,t,a,p=full_fd(r,i,base,music)
        data[r['id']]={'inputs':x,'truth':t,'audio':a,'provenance':p,'group':r['group']}
    return rows,data


def run(args):
    from lightsem.eval.native_trust_selection import nearest_truth_donors, selection_measure, summarize
    pin(PROTOCOL,PROTOCOL_HASH)
    base,base_path=load_config()
    if base['checkpoint']['sha256']!=json.loads(PROTOCOL.read_text())['baseline']:
        raise ValueError('Baseline mismatch')
    cohort=json.loads(FROZEN.read_text())
    rows,data=inputs_for_split(args,base,cohort)
    # Deterministic full-song BPM donor is chosen only from these original source
    # identities, before any native model output is queried.
    donors=nearest_truth_donors(data)
    select=args.split=='train'
    if select:
        template_path=args.template.resolve()
        choices=GRID
        for s in SENTINELS:
            x,_,p=read_jd(s,base)
            data[s]={'inputs':x,'truth':None,'audio':None,'provenance':p,'group':p['group']}
    else:
        if args.selection is None:
            raise ValueError('Evaluation requires the sealed calibration selection')
        pin(args.selection,json.loads(args.selection.with_suffix('.json.sha256.json').read_text())['sha256'])
        prior_report=json.loads(args.selection.read_text())
        winner=prior_report['selected']
        if (winner not in GRID or prior_report['protocol_sha256']!=PROTOCOL_HASH
                or prior_report['frozen_sha256']!=sha(FROZEN) or prior_report['split']!='train'
                or set(prior_report['fd_groups']) & {r['group'] for r in rows}):
            raise ValueError('Invalid previous selection or calibration/validation overlap')
        template_path=pin(prior_report['candidate']['config'],prior_report['candidate']['config_sha256'])
        choices={winner:GRID[winner]}
    template=json.loads(template_path.read_text())
    for k in ('training_seed','draw_seed','body_fps','solver_steps','noise_reference_frames','muq','stereo_conditioning'):
        if template[k]!=base[k]:
            raise ValueError('Changed matched setting: '+k)
    baseline,bnorm,bid=load_model(base,device='cpu')
    candidate,cnorm,cid=load_model(template,device='cpu')
    if any(not torch.equal(a,b) for new,old in zip(cnorm,bnorm,strict=True) for a,b in zip(new,old,strict=True)):
        raise ValueError('Unmatched normalizers')
    if not select:
        for k,v in choices[winner].items():
            if abs(getattr(candidate.articulation_prior,k).item()-v)>1e-6:
                raise ValueError('Selected candidate runtime settings differ')
    estimate=sum(len(record['inputs'][0]) for record in data.values())*(139+66+4+2)*4*(1+len(choices))
    args.out=args.out.resolve()
    args.out.mkdir(parents=True,exist_ok=False)
    if shutil.disk_usage(args.out).free < RESERVE_BYTES+estimate:
        raise OSError(f'Need {estimate} bytes for uncompressed raw payload plus {RESERVE_BYTES} local reserve')
    metric_code=Path(__file__).resolve().parents[2]/'lightsem/eval/native_trust_selection.py'
    manifest={'split':args.split,'fd_groups':[r['group'] for r in rows],'fd_ids':[r['id'] for r in rows],
              'jd_sentinels':list(SENTINELS) if select else [],'baseline_config_sha256':sha(base_path),'baseline':bid,
              'source_config':str(template_path),'source_config_sha256':sha(template_path),'source_checkpoint':cid,
              'selection_input_sha256':sha(args.selection) if args.selection else None,
              'protocol':str(PROTOCOL),'protocol_sha256':PROTOCOL_HASH,'frozen_sha256':sha(FROZEN),
              'grid':choices,'donors':donors,'seed':7001,'noise_reference_frames':8320,'solver_steps':32,
              'device':args.device,'code_sha256':sha(__file__),'metric_sha256':sha(metric_code),'reserve_bytes':RESERVE_BYTES}
    write(args.out/'RUN.json',manifest)
    scores=[]
    per_song={}
    for song,record in data.items():
        truth,audio=record['truth'],record['audio']
        donor_id=donors.get(song)
        donor_truth=data[donor_id]['truth'] if donor_id else None
        x=record['inputs']; n=len(x[0])
        noise=cpu_noise(baseline.flow,max(8320,n),7001)[:,:n].contiguous()
        row={'song':song,'frames':n,'innovation_sha256':sha_array(noise.numpy()),'provenance':record['provenance'],
             'donor_truth':donor_id,'arms':{}}
        with accelerator_lock() if args.device=='cuda' else nullcontext():
            baseline.to(args.device)
            candidate.to(args.device)
            norms=[tuple(t.to(args.device) for t in p) for p in bnorm]
            for label in ('baseline',*choices):
                model=baseline if label=='baseline' else candidate
                if label!='baseline':
                    assign(model,choices[label])
                path=args.out/song/label/'body.npz'
                world=forward(model,norms,x,noise,path)
                if label=='baseline':
                    reference=world
                result=selection_measure(world,reference,truth,donor_truth,audio)
                result.update(body=str(path),body_sha256=sha(path))
                row['arms'][label]=result
            baseline.cpu()
            candidate.cpu()
        path=args.out/song/'REPORT.json'
        write(path,row)
        per_song[song]={'path':str(path),'sha256':sha(path)}
        scores.append(row)
        print(f'{song}: {n} frames, {len(choices)+1} raw trajectories audited',flush=True)
    summary={label:summarize(scores,label,len(rows)) for label in choices}
    eligible=[k for k,v in summary.items() if v['eligible']]
    selected=(max(eligible,key=lambda k:(summary[k]['weighted_score'],-sum(choices[k].values()))) if select and eligible else None)
    report={**manifest,'summary':summary,'per_song':per_song,'selected':selected,'candidate':None}
    if selected:
        report['candidate']=materialize(template,selected,choices[selected],args.out,report)
    write(args.out/'REPORT.json',report)
    print(json.dumps({'selected':selected,'raw_eligible':len(eligible),'candidate':report['candidate']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--template',type=Path,default=ROOT/'v7_template/candidate.json')
    p.add_argument('--selection',type=Path)
    p.add_argument('--split',choices=('train','train-reserve','val'),default='train')
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    run(p.parse_args())
