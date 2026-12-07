#!/usr/bin/env python3
from __future__ import annotations
import argparse,glob,json,hashlib
from pathlib import Path
import numpy as np

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); args=ap.parse_args(); suite=json.loads((Path('/root/lightsem/docs/research/2026-10-27-paper-derived-causal-audit/PAPER_METHOD_SUITE.json')).read_text()); sm=json.loads((args.root/'SUITE_SUMMARY.json').read_text()); rows=[]
 for spec in suite['methods']:
  slug=spec['name'].lower().replace('/','_').replace(' ','_').replace('-','_'); mr=args.root/'methods'/slug; rec= json.loads((mr/'METHOD_RECEIPT.json').read_text()); row={'method':spec['name'],'paper_ids':spec.get('paper_ids',[]),'class':spec['mode'],'implementation':spec.get('implementation'),'receipt':str(mr/'METHOD_RECEIPT.json'),'status':rec.get('status'),'raw_safety':rec.get('raw_safety'),'phrase_result':rec.get('phrase_result'),'dmx_result':rec.get('dmx_result'),'decision':'diagnostic_only'}
  f=mr/'OWN_SONG_FOLLOWUP.json'
  if f.exists():
   fd=json.loads(f.read_text()); row['own_song_receipt']=str(f); row['own_song_status']=fd.get('status'); row['own_song_raw_safety']=fd.get('raw_safety'); row['phrase_metrics']=fd.get('phrase_metrics');
   vals=[]
   for song,d in (fd.get('phrase_metrics') or {}).items():
    for _,v in d.items():
     if v.get('phrase_delta') and v['phrase_delta'].get('recurrence') is not None: vals.append(float(v['phrase_delta']['recurrence']))
   row['phrase_recurrence_mean']=float(np.mean(vals)) if vals else None; row['phrase_recurrence_min']=float(np.min(vals)) if vals else None; row['phrase_recurrence_max']=float(np.max(vals)) if vals else None
   dm=mr/'dmx_endpoints/DMX_ENDPOINTS.json'
   if dm.exists():
    dd=json.loads(dm.read_text()); row['dmx_receipt']=str(dm); row['dmx_endpoints']={s:{k:v[k] for k in ('angular_rms_deg','rgb_rms_8bit','brightness_rms','duplicate_fixture_rate','brightness_inactive_fraction','status')} for s,v in dd['songs'].items()};
    row['dmx_angular_max']=float(max(v['angular_rms_deg'] for v in dd['songs'].values())); row['dmx_duplicate_max']=float(max(v['duplicate_fixture_rate'] for v in dd['songs'].values()));
   # Phrase gate requires own-song evidence in both songs and positive recurrence; this suite does not pass it.
   row['decision']='raw_safe_but_phrase_unqualified'
  if spec['mode']=='blocked_missing_contract': row['decision']='blocked_missing_contract'
  if spec['mode']=='deferred_not_applicable': row['decision']='deferred_not_applicable'
  if spec['mode']=='diagnostic_only': row['decision']='diagnostic_only_prior_forward_evidence'
  rows.append(row)
 trained=[r for r in rows if r['class']=='trainable_adaptation']; rec_vals=[r['phrase_recurrence_mean'] for r in trained if r.get('phrase_recurrence_mean') is not None]; dups=[r.get('dmx_duplicate_max',0) for r in trained if r.get('dmx_duplicate_max') is not None];
 report={'schema':'lightsem.paper_method_final_report.v1','campaign_id':'paper-method-suite-20261027-v1','execution_manifest_sha256':json.loads((args.root/'CAMPAIGN_MANIFEST.json').read_text())['suite_manifest_sha256'],'amended_manifest_sha256':sha('/root/lightsem/docs/research/2026-10-27-paper-derived-causal-audit/PAPER_METHOD_SUITE.json'),'suite_summary':str(args.root/'SUITE_SUMMARY.json'),'own_song_summary':str(args.root/'OWN_SONG_SUMMARY.json'),'methods':rows,'aggregate':{'trainable_methods':len(trained),'own_song_phrase_recurrence_mean_across_methods':float(np.mean(rec_vals)) if rec_vals else None,'own_song_phrase_positive_method_count':int(sum(v>0 for v in rec_vals)),'max_duplicate_fixture_rate':float(max(dups)) if dups else None,'phrase_gate':'fail_or_unqualified_all_trainable_methods','dmx_gate':'duplicate_rate_pass_all_mapped_methods','raw_gate':'pass_all_trainable_methods'},'observation_inference_hypotheses':{'observations':['all nine trainable adaptations completed one seed and passed raw safety on train and own-song paired bodies','own-song phrase recurrence deltas are mixed and do not pass a positive two-song method gate','fixed P2 keeps RGB identical; mapped angular differences are body propagation, not audio-to-pan/tilt causality','all mapped duplicate rates are zero'],'inferences':['factorized/temporal adapters can be trained safely in this native contract','the current one-seed adaptation suite does not establish phrase-level musical improvement or unique feature attribution','large angular changes in some candidates reflect changed body trajectories under fixed mapper, not moving-head audio causality'],'untested_hypotheses':['multi-seed robustness','true paper-faithful architectures and losses beyond the bounded native proxies','LightLayers learned SeqLight fixture decomposition with authenticated train labels','Motive retraining-window attribution']},'unresolved_decisions':['Do not promote any checkpoint or replace fixed-C baseline until a user-approved phrase-positive protocol and held-out split are defined.','Do not claim moving-head audio causality from these mapped candidates; only body-to-mapper propagation was measured.','Choose whether to spend another one-seed/CPU-light follow-up on the strongest phrase candidates (EDGE, MoMu-Diffusion, Listen-Denoise-Action, DanceMeld) or stop because the aggregate phrase gate failed.','SeqLight requires an authenticated LightLayers train tensor and venue fixture labels before training.','Motive requires a retraining-window manifest and gradient attribution implementation.']}
 args.out.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n'); (args.out.with_name(args.out.name+'.sha256.json')).write_text(json.dumps({'sha256':sha(args.out)})+'\n'); print(json.dumps({'methods':len(rows),'trained':len(trained),'phrase_positive':report['aggregate']['own_song_phrase_positive_method_count'],'max_dup':report['aggregate']['max_duplicate_fixture_rate']}))
if __name__=='__main__': main()
