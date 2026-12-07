"""Test a physically identical rotation gauge through actual native FK and the exact flow."""
from pathlib import Path
import json
import numpy as np
import torch
from lightsem.dance.baseline import load_config,load_model,sha
from lightsem.experiments.motion_study.geometry import (prepare_native,rotation_6d_to_matrix,
      matrix_to_rotation_6d,joints_from_features)
from lightsem.experiments.native_dynamics.evaluation import cpu_noise,setup
from scripts.evaluation.audit_native_discrete_inverse import (R,CORPUS,pin,load_case,EulerWindow,evaluate,norm,maxabs,write)

def rotids(js):
    return np.concatenate([np.arange(3+6*i,9+6*i) for i in js])

REG={'all':np.arange(139),'articular_v14':np.arange(9,123),'root_xyz':np.arange(3),'root_and_torso_rotations':rotids([0,3,6,9,12,15]),
     'arms':rotids([13,14,16,17,18,19,20,21]),'legs':rotids([1,2,4,5,7,8,10,11]),'contacts':np.arange(135,139)}

def regionstats(v):
    return {k:norm(v[...,ids]) for k,ids in REG.items()}

def rotations(x):
    return rotation_6d_to_matrix(x[...,3:135].reshape(*x.shape[:-1],22,6))

def canon(x):
    y=x.clone()
    y[...,3:135]=matrix_to_rotation_6d(rotations(x)).flatten(-2)
    return y

def fk_pair_fields(z):
    world=joints_from_features(z)
    return world-world[:,:,:1]

def fk_jvp(x,v):
    with torch.inference_mode(False),torch.enable_grad():
        x=x.detach().double().clone().requires_grad_(True);v=v.detach().double().clone()
        _,j=torch.autograd.functional.jvp(fk_pair_fields,x,v)
        return j.detach()

def bias_explanation(a,g):
    res={}
    for label,ids in REG.items():
        v=a[ids].double();w=g[ids].double()
        res[label]={'actor_mean_rms':norm(v),'gauge_mean_rms':norm(w),'remaining_mean_rms':norm(v-w),
                    'cosine':float(torch.dot(v,w)/(v.norm()*w.norm()).clamp_min(1e-20)),
                    'explained':1-float((v-w).square().sum()/v.square().sum().clamp_min(1e-20))}
    return res

def handler():
    src=json.loads((R/'PROTOCOL.json').read_text());primary=R/'audit/REPORT.json';saved=json.loads(primary.read_text())
    if saved['summary']['known_positive_passes']!=8 or saved['summary']['actor_roundtrips']!=8:raise ValueError('Need complete prior inverse')
    setup();cfg,_=load_config();model,_,identity=load_model(cfg,'cpu')
    state=torch.load(pin(cfg['checkpoint']['path'],src['baseline_sha256']),map_location='cpu',weights_only=False)
    normalizer=Path('/mnt/lightsem-data/experiments/lightsem/motion_native_audio_20260910/data/motion_normalizers.json')
    normfile=json.loads(normalizer.read_text())
    predecessor=Path('/mnt/lightsem-data/experiments/lightsem/native_bf16_v7b/learning/runs/joint/seed_0/final.pt')
    previous=torch.load(predecessor,map_location='cpu',weights_only=False)
    contract={k:{'state_vs_historical':bool(torch.equal(torch.as_tensor(state['normalizers'][k]).float(),
                                                       torch.as_tensor(normfile[k]).float())),
                 'state_vs_predecessor':bool(torch.equal(torch.as_tensor(state['normalizers'][k]).float(),
                                                       torch.as_tensor(previous['normalizers'][k]).float())),
                 'live_buffer_vs_source':bool(torch.equal(getattr(model.flow,k).detach().cpu().float(),
                                                      torch.as_tensor(normfile[k]).float()))} for k in ('mean','std')}
    if not all(all(v.values()) for v in contract.values()):raise ValueError('Target standardization source mismatch')
    actors={r['key']:r for r in json.loads(pin(CORPUS,src['actor_manifest_sha256']).read_text())['entries'] if r['domain']=='fd' and r['partition']=='train'}
    noise=cpu_noise(model.flow,8320,7001)
    root=R/'gauge';root.mkdir(exist_ok=False);records={};cases={}
    for spec in src['cohort']:
        name=spec['id'];out=root/name;out.mkdir()
        inputs,kw,actor,_=load_case(spec,cfg,state,actors);mapper=EulerWindow(model,inputs,kw)
        lo=spec['start_frame'];hi=lo+spec['frames'];n=noise[:,lo:hi].contiguous()
        pre=mapper.forward(n)*model.flow.std+model.flow.mean
        with np.load(R/'audit'/name/'positive.npz') as d:
            if not np.array_equal(pre.numpy()[0],d['target_preclamp']):raise ValueError('Canonical reenactment mismatch')
        canonical=canon(pre);dy=canonical-pre;fk0=fk_pair_fields(pre);fk_g=fk_pair_fields(canonical)
        ja=fk_jvp(pre,dy)
        gcheck={'rotation_matrix_max':maxabs(rotations(canonical)-rotations(pre)),
                'root_relative_fk_max':maxabs(fk_g-fk0),'gauge_fk_jvp_rms':norm(ja),
                'root_identical':torch.equal(pre[...,:3],canonical[...,:3]),
                'contacts_identical':torch.equal(pre[...,135:],canonical[...,135:])}
        gcheck['pass']=all([gcheck['rotation_matrix_max']<=3e-6,gcheck['root_relative_fk_max']<=5e-6,
                            gcheck['gauge_fk_jvp_rms']<=2e-6,gcheck['root_identical'],gcheck['contacts_identical']])
        if not gcheck['pass']:raise RuntimeError('Canonicalized FK or physical tangent changed')
        rec,zg=evaluate(mapper,(canonical-model.flow.mean)/model.flow.std,canonical,n,out/'canonical.npz')
        with np.load(R/'audit'/name/'actor.npz') as d:za=torch.from_numpy(d['last_inverse_state'])[None];orig_actor=torch.from_numpy(d['target_preclamp'])[None]
        if not torch.equal(orig_actor,actor):raise ValueError('Actor endpoint changed')
        # Recompute the native 6D row order and root/contact construction from the original 315D release.
        row=json.loads(Path(spec['ready']).read_text());raw=row['original_head_record']
        raw_path=pin(raw['motion_path'],raw['motion_sha256'])
        pack=prepare_native(np.load(raw_path,allow_pickle=False));regen=torch.from_numpy(pack['features'][lo:hi])[None]
        head_path=pin(raw['path'],raw['sha256'])
        with np.load(head_path) as f:head=torch.from_numpy(f['features'][lo:hi])[None]
        compare={'raw315':str(raw_path),'raw315_sha256':raw['motion_sha256'],'older_archived_139_sha256':raw['sha256'],
                 'native139_vs_raw_regenerated_max':maxabs(actor-regen),'native139_vs_earlier_paired_max':maxabs(actor-head),
                 'group_raw_regenerated_rms':regionstats(actor-regen),'source_norm_standardization_roundtrip_max':
                    maxabs((actor-model.flow.mean)/model.flow.std*model.flow.std+model.flow.mean-actor),
                 'foot_contacts_equal':bool(torch.equal(actor[...,135:],regen[...,135:])),
                 'source_row_rotations_max':maxabs(rotations(actor)-rotations(regen))}
        source_rel=fk_pair_fields(actor)-fk_g
        difference=rotations(canonical).transpose(-2,-1)@rotations(actor)
        geod=torch.acos((difference.diagonal(dim1=-1,dim2=-2).sum(-1)-1).div(2).clamp(-1,1)).rad2deg()
        physical={'fk_rel_rms_m':norm(source_rel),'fk_rel_demeaned_rms_m':norm(source_rel-source_rel.mean(1,keepdim=True)),
                  'fk_rel_velocity_rms_m_s':norm(30*torch.diff(source_rel,dim=1)),
                  'wrists_rms_m':norm(source_rel[:,:,[20,21]]),'ankles_rms_m':norm(source_rel[:,:,[7,8]]),
                  'local_rotation_geodesic_median_deg':float(geod.median()),'local_rotation_geodesic_p90_deg':float(geod.quantile(.9))}
        report={'gauge_invariance':gcheck,'actor_source_contract':compare,'numeric':rec,'physical_actor_vs_model':physical}
        write(out/'geometry.json',report);records[name]=report
        if zg is not None:cases[name]={'zg':zg,'za':za,'n':n,'mapper':mapper,'actor':actor,'canonical':canonical}
        print(name,'canonical gauge re-inverted',rec['converged'], 'raw-315/139 maximum difference',compare['native139_vs_raw_regenerated_max'],flush=True)
    if len(cases)!=8:raise RuntimeError('No eight-case source comparison; see individual reports')
    observed=torch.stack([(v['za']-v['n']).mean((0,1)) for v in cases.values()])
    gauged=torch.stack([(v['zg']-v['n']).mean((0,1)) for v in cases.values()])
    actor_mean=observed.mean(0);gauge_mean=gauged.mean(0);common=actor_mean-gauge_mean
    byregion=bias_explanation(actor_mean,gauge_mean)
    for name,v in cases.items():
        mapper=v['mapper'];origin=v['zg'];d=v['za']-v['zg'];tmp={}
        for label,direction in [('common_non_gauge',common.expand_as(d)),('remaining_record_movement',d-common),
                                ('strict_time_centered_movement',d-d.mean(1,keepdim=True))]:
            magnitude=norm(direction);direction=direction/(magnitude+1e-20);lin=[]
            for eps in (.001,.0005):
                def transformed(sign):return mapper.forward(origin+sign*eps*direction)*model.flow.std+model.flow.mean
                a,b=transformed(+1),transformed(-1)
                df=(a-b)/(2*eps);jf=fk_jvp(v['canonical'],df)
                actual=(fk_pair_fields(a)-fk_pair_fields(b)).double()/(2*eps)
                lin.append(jf)
                if eps==.001:
                    tmp[label]={'initial_direction_rms':magnitude,'step_rms':eps,'endpoint_native_derivative_by_region':regionstats(df),
                        'fk_jvp_rms_m_per_unit_code_rms':norm(jf),'fk_jvp_demeaned_rms_m':norm(jf-jf.mean(1,keepdim=True)),
                        'wrists_fk_jvp_rms_m':norm(jf[:,:,[20,21]]),'ankles_fk_jvp_rms_m':norm(jf[:,:,[7,8]]),
                        'actual_composed_fd_fk_rms_m':norm(actual),'analytic_fk_vs_composed_relative_error':norm(jf-actual)/max(norm(jf),1e-15)}
            tmp[label]['eps_vs_half_eps_relative_error']=norm(lin[0]-lin[1])/max(norm(lin[0]),1e-15)
        records[name]['non_gauge_source_to_fk_tangents']=tmp
        write(root/name/'tangents.json',tmp)
    primary_stats=byregion['articular_v14']
    summary={'gauge_explains_most':bool(primary_stats['explained']>=.70 and primary_stats['cosine']>=.85),
             'output_pose_gauge_invariance_all':all(r['gauge_invariance']['pass'] for r in records.values()),
             'canonical_generated_roundtrips':sum(r['numeric']['roundtrip_pass'] for r in records.values()),
             'source_norm_comparison':byregion, 'native139_raw315_max_overall':max(v['actor_source_contract']['native139_vs_raw_regenerated_max'] for v in records.values()),
             'stationary_source_common_fraction_actor_dc':float(observed.mean(0)[9:123].square().mean()/observed[:,9:123].square().mean()),
             'own_song_spectral_geometry_note':'Small TRAIN diagnostic of a reproducing preimage. A local differential does not assign global causal shares; exact terminal rotations plus contacts, not all possible equivalent FK bodies.'}
    payload={'protocol_sha256':sha(R/'GAUGE_PROTOCOL.json'),'parent':str(primary.resolve()),'parent_sha256':sha(primary),'code_sha256':sha(__file__),
             'normalization':{'per_key':contract,'training_file':str(normalizer),'training_file_sha256':sha(normalizer),
                        'original_fit_partition':normfile['fit_partition'],'parent_model':str(predecessor),'parent_model_sha256':sha(predecessor),
                        'geometry_file_sha256':sha('/root/lightsem/lightsem/experiments/motion_study/geometry.py'),
                        'order':'vx, vz, relative floor height, 22 SMPL joints x 6 (first two ROWS), four contacts; stationary model decode clamps only the last four.'},
             'checkpoint':identity,'cases':records,'summary':summary}
    write(root/'REPORT.json',payload)
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    with torch.inference_mode():handler()
