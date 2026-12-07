#!/usr/bin/env python3
"""Run the one-seed paper-method suite serially and emit one receipt per method."""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, time
from pathlib import Path


def sha(p: Path) -> str: return hashlib.sha256(p.read_bytes()).hexdigest()

def device_choice(requested: str) -> str:
    if requested != 'auto': return requested
    try:
        q=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
        util=float(q[0]); mem=float(q[1])
        return 'cpu' if util > 25 or mem > 1500 else 'cuda'
    except Exception:
        return 'cpu'

def write_json(path: Path, obj):
    if path.exists(): raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n')
    (path.with_name(path.name+'.sha256.json')).write_text(json.dumps({'sha256':sha(path)})+'\n')

def run_one(spec, args, root, manifest, ctx, baseline, global_train_args):
    name=spec['name']; slug=name.lower().replace('/','_').replace(' ','_').replace('-','_')
    out=root/'methods'/slug
    receipt_path=out/'METHOD_RECEIPT.json'
    if receipt_path.exists(): return json.loads(receipt_path.read_text())
    started=time.time(); rec={'schema':'lightsem.paper_method_receipt.v1','campaign_id':args.campaign_id,'method':name,'paper_ids':spec.get('paper_ids',[]),'mode':spec['mode'],'implementation':spec.get('implementation'),'seed':args.seed,'status':'started','started_unix':started}
    if spec['mode'] != 'trainable_adaptation':
        rec.update({'status':spec['mode'],'reason':spec.get('reason'),'evidence':{'prior_causal_root':'/mnt/lightsem-data/experiments/lightsem/paper_causal_audit_20261027_v1','prior_report':'/mnt/lightsem-data/experiments/lightsem/paper_causal_audit_20261027_v1/FOLLOWUP_RECEIPT.json'}})
        write_json(receipt_path,rec); return rec
    dev=device_choice(args.device)
    cmd=['bash','run_torch.sh','scripts/motion/train_native_stereo_e2e.py','--manifest',str(manifest),'--context-manifest',str(ctx),'--baseline',str(baseline),'--out',str(out/'training'),'--steps',str(args.steps),'--batch-size','2','--seed',str(args.seed),'--device',dev,'--fusion',spec['fusion']]
    cmd += list(spec.get('extra_args',[]))
    cmd += list(global_train_args)
    rec['train_command']=cmd; rec['device']=dev; rec['training_out']=str(out/'training')
    out.mkdir(parents=True,exist_ok=True)
    try:
        proc=subprocess.run(cmd,cwd=args.repo,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=False)
        (out/'TRAINING.log').write_text(proc.stdout)
        rec['train_returncode']=proc.returncode
        if proc.returncode != 0:
            rec.update({'status':'training_failed','error_tail':proc.stdout[-4000:]})
            write_json(receipt_path,rec); return rec
        ck=out/'training'/'final.pt'
        if not ck.exists():
            rec.update({'status':'training_failed','reason':'missing final.pt'})
            write_json(receipt_path,rec); return rec
        audit_out=out/'raw_audit'
        audit_cmd=['bash','run_torch.sh','scripts/evaluation/audit_paper_method_raw.py','--checkpoint',str(ck),'--baseline',str(baseline),'--manifest',str(manifest),'--context-manifest',str(ctx),'--out',str(audit_out),'--seed',str(args.seed),'--device',dev]
        rec['raw_audit_command']=audit_cmd
        aproc=subprocess.run(audit_cmd,cwd=args.repo,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,check=False)
        (out/'RAW_AUDIT.log').write_text(aproc.stdout); rec['raw_audit_returncode']=aproc.returncode
        report=audit_out/'REPORT.json'
        if report.exists():
            rd=json.loads(report.read_text()); rec['raw_audit_report']=str(report); rec['raw_safety']=rd.get('status'); rec['ratios']=rd.get('ratios'); rec['phrase_result']='unqualified_missing_own_song_generation'; rec['dmx_result']='not_run_raw_gate_pre_mapper'
            rec['status']='raw_safe_diagnostic' if rd.get('status')=='pass' else 'rejected_raw_safety'
        else:
            rec.update({'status':'raw_audit_failed','error_tail':aproc.stdout[-4000:]})
    except Exception as exc:
        rec.update({'status':'execution_error','error':repr(exc)})
    rec['elapsed_s']=time.time()-started
    write_json(receipt_path,rec); return rec

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--suite-manifest',type=Path,required=True)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--repo',type=Path,default=Path('/root/lightsem'))
    ap.add_argument('--steps',type=int,default=1000)
    ap.add_argument('--seed',type=int,default=7001)
    ap.add_argument('--device',default='auto',choices=('auto','cuda','cpu'))
    ap.add_argument('--campaign-id',default='paper-method-suite-20261027-v1')
    args=ap.parse_args(); suite=json.loads(args.suite_manifest.read_text()); root=args.root
    if root.exists() and (root/'SUITE_SUMMARY.json').exists(): raise FileExistsError(root/'SUITE_SUMMARY.json')
    root.mkdir(parents=True,exist_ok=True)
    manifest = root/'inputs/native_train_subset.json'
    if not manifest.exists():
        manifest=Path('/mnt/lightsem-data/experiments/lightsem/paper_method_suite_20261027_v1/inputs/native_train_subset.json')
    ctx=Path(suite['context_manifest']); baseline=Path(suite['baseline'])
    write_json(root/'CAMPAIGN_MANIFEST.json',{'suite_manifest':str(args.suite_manifest),'suite_manifest_sha256':sha(args.suite_manifest),'native_manifest':str(manifest),'native_manifest_sha256':sha(manifest),'context_manifest':str(ctx),'context_manifest_sha256':sha(ctx),'baseline':str(baseline),'baseline_sha256':sha(baseline),'steps':args.steps,'seed':args.seed,'device_policy':args.device,'serialized':True})
    results=[]
    for spec in suite['methods']:
        print(json.dumps({'method_start':spec['name']}),flush=True)
        r=run_one(spec,args,root,manifest,ctx,baseline,suite.get('corrected_global_train_args', [])); results.append(r)
        print(json.dumps({'method_done':spec['name'],'status':r.get('status')}),flush=True)
    summary={'schema':'lightsem.paper_method_suite_summary.v1','campaign_id':args.campaign_id,'suite_manifest':str(args.suite_manifest),'suite_manifest_sha256':sha(args.suite_manifest),'seed':args.seed,'steps':args.steps,'serialized':True,'results':results,'counts':{}}
    for r in results: summary['counts'][r['status']]=summary['counts'].get(r['status'],0)+1
    write_json(root/'SUITE_SUMMARY.json',summary)
    print(json.dumps({'summary':str(root/'SUITE_SUMMARY.json'),'counts':summary['counts']}))
if __name__=='__main__': main()
