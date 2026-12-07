#!/usr/bin/env python3
"""Run paired own-song generation and paper causal metrics for completed methods."""
from __future__ import annotations
import argparse, hashlib, json, subprocess, time
from pathlib import Path

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_once(p,d):
    if p.exists(): return
    p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n'); (p.with_name(p.name+'.sha256.json')).write_text(json.dumps({'sha256':sha(p)})+'\n')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--suite-manifest',type=Path,required=True); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--device',default='cuda'); ap.add_argument('--seed',type=int,default=7001); args=ap.parse_args()
    suite=json.loads(args.suite_manifest.read_text()); audit=Path('/mnt/lightsem-data/experiments/lightsem/paper_causal_audit_20261027_v1'); old=json.loads((audit/'paper_causal_manifest.json').read_text()); baseline=Path(suite['baseline']); results=[]
    for spec in suite['methods']:
        if spec['mode']!='trainable_adaptation': continue
        slug=spec['name'].lower().replace('/','_').replace(' ','_').replace('-','_'); method=args.root/'methods'/slug; ck=method/'training'/'final.pt'; follow=method/'OWN_SONG_FOLLOWUP.json'
        if follow.exists(): results.append(json.loads(follow.read_text())); continue
        if not ck.exists():
            rec={'schema':'lightsem.paper_method_own_song_followup.v1','method':spec['name'],'status':'missing_checkpoint','checkpoint':str(ck)}; write_once(follow,rec); results.append(rec); continue
        own=method/'own_song'; gen_cmd=['bash','run_torch.sh','scripts/evaluation/generate_paper_method_own_song.py','--checkpoint',str(ck),'--baseline',str(baseline),'--context-manifest','/mnt/lightsem-data/experiments/lightsem/paper_causal_audit_20261027_v1/stereo/combined_retry1/CONTEXT_MANIFEST.json','--features-root',str(audit/'features'),'--out',str(own),'--seed',str(args.seed),'--device',args.device]
        gp=subprocess.run(gen_cmd,cwd='/root/lightsem',text=True,capture_output=True); (method/'OWN_SONG_GENERATION.log').write_text(gp.stdout+'\n'+gp.stderr)
        rec={'schema':'lightsem.paper_method_own_song_followup.v1','method':spec['name'],'paper_ids':spec.get('paper_ids',[]),'checkpoint':str(ck),'checkpoint_sha256':sha(ck),'generation_command':gen_cmd,'generation_returncode':gp.returncode}
        report=own/'REPORT.json'
        if gp.returncode!=0 or not report.exists(): rec.update({'status':'generation_failed','error_tail':(gp.stdout+gp.stderr)[-4000:]}); write_once(follow,rec); results.append(rec); continue
        gen=json.loads(report.read_text()); rec['generation_report']=str(report); rec['raw_safety']={s:v['raw_safety'] for s,v in gen['songs'].items()}
        songs={}
        for song in ('shpongle','cure_for_me'):
            oldr=old['songs'][song]; bpath=Path(gen['songs'][song]['baseline']); cpath=Path(gen['songs'][song]['candidate']); pr=dict(oldr['provenance']); pr.update({'checkpoint_path':str(ck),'checkpoint_sha256':sha(ck),'body_path':str(bpath),'body_sha256':sha(bpath),'source_body_sha256':sha(bpath)})
            songs[song]={'audio':oldr['audio'],'factual_body':str(bpath),'interventions':{spec['name']:{'body':str(cpath)}},'provenance':pr}
        cm={'schema':'lightsem.paper_causal.manifest.v1','protocol_id':f'paper-method-suite-{slug}-own-song-20261027-v1','fps':30,'seed':args.seed,'raw_safety':old['raw_safety'],'gates':old['gates'],'papers':old['papers'],'songs':songs}
        cmanifest=own/'causal_manifest.json'; write_once(cmanifest,cm)
        cout=own/'causal_report.json'
        if not cout.exists():
            cp=subprocess.run(['bash','run.sh','scripts/evaluation/run_paper_derived_causal.py','--manifest',str(cmanifest),'--out',str(cout)],cwd='/root/lightsem',text=True,capture_output=True); (method/'CAUSAL_METRICS.log').write_text(cp.stdout+'\n'+cp.stderr); rec['causal_returncode']=cp.returncode
        if cout.exists():
            cr=json.loads(cout.read_text()); rec['causal_report']=str(cout); rec['phrase_metrics']={s:{n:{'phrase_delta':v['body'].get('phrase_delta'),'root_relative_articulation_rms':v['body'].get('root_relative_articulation_rms'),'safety_gate':v['body'].get('safety_gate')} for n,v in r['interventions'].items()} for s,r in cr.get('songs',{}).items()}; rec['status']='own_song_raw_safe_diagnostic' if all(x=='pass' for x in rec['raw_safety'].values()) else 'own_song_rejected_raw_safety'
        else: rec['status']='causal_metrics_failed'
        write_once(follow,rec); results.append(rec)
    summary={'schema':'lightsem.paper_method_own_song_summary.v1','campaign_id':'paper-method-suite-20261027-v1','seed':args.seed,'results':results,'counts':{}}
    for r in results: summary['counts'][r['status']]=summary['counts'].get(r['status'],0)+1
    write_once(args.root/'OWN_SONG_SUMMARY.json',summary); print(json.dumps({'counts':summary['counts'],'summary':str(args.root/'OWN_SONG_SUMMARY.json')}))
if __name__=='__main__': main()
