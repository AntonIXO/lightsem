#!/usr/bin/env python3
"""Render a saved own-song body beside actual emitted mapper DMX for visual inspection."""
from __future__ import annotations
import argparse, hashlib, json, math, subprocess, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.rendering import render_native_bf16_v7b_3d as renderer
from lightsem.dance.lighting import _load_p2_colors, _resample_body_full_interval
from lightsem.experiments.dynamic_dance_combo.brightness import load_verified_loudness
from lightsem.conductor.body_transfer_v2 import make_outputs
from lightsem.conductor.body_transfer import decode
from lightsem.experiments.dynamic_dance_combo.campaign import compile_world
from lightsem.experiments.stage11.stage11_common import gpu_lock

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p,d): p.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--method-root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--start',type=float,default=224.6); ap.add_argument('--duration',type=float,default=20.0); args=ap.parse_args()
 if args.out.exists(): raise FileExistsError(args.out)
 root=Path('/mnt/lightsem-data/experiments/lightsem/paper_causal_audit_20261027_v1'); audio=root/'source/shpongle.wav'; body_path=args.method_root/'own_song/shpongle_candidate.npz'; dmx_path=args.method_root/'dmx_endpoints/shpongle.npz'; colors=root/'light_p2/shpongle/P2.npz'; loud=root/'loudness/shpongle/loudness.json'; args.out.parent.mkdir(parents=True,exist_ok=True)
 with np.load(body_path,allow_pickle=False) as z: body=z['body'].astype(np.float32); body_time=z['time'].astype(np.float64)
 with np.load(dmx_path,allow_pickle=False) as z: dmx=z['candidate_dmx'].astype(np.uint8)
 t40=np.arange(len(dmx),dtype=np.float64)/40.; world40=_resample_body_full_interval(body,body_time,t40)
 cfg=json.loads(Path('/root/lightsem/configs/dance/fixed_c.json').read_text()); plan=json.loads(Path('/mnt/lightsem-data/experiments/lightsem/dynamic_dance_combo_20261005_v1/PLAN.json').read_text()); left,right,_,_,_=_load_p2_colors(colors,audio,len(t40)); lv,_=load_verified_loudness(loud,audio); rebuilt,patch,intent,_,hard=compile_world(world40,t40,make_outputs(**cfg['lighting']['counts']),left,right,lv,cfg['lighting']['transfer'],mapper_id='01')
 if rebuilt.shape!=dmx.shape: raise ValueError('saved DMX shape differs from mapper output')
 decoded=decode(dmx,patch); start30=int(round(args.start*30)); n30=int(round(args.duration*30)); start40=int(round(args.start*40)); n40=int(round(args.duration*40));
 if start30+n30>len(body) or start40+n40>len(dmx): raise ValueError('window exceeds saved body/DMX')
 audio_crop=args.out.with_suffix('.m4a'); subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-ss',str(args.start),'-i',str(audio),'-t',str(args.duration),'-map','0:a:0','-vn','-c:a','aac','-b:a','128k','-ac','2','-ar','44100','-movflags','+faststart',str(audio_crop)],check=True)
 rs=renderer.renderers(patch); movie=args.out.with_suffix('.mp4'); partial=args.out.with_suffix('.partial.mp4'); command=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1280x1024','-r','30','-i','pipe:0','-i',str(audio_crop),'-map','0:v:0','-map','1:a:0','-frames:v',str(n30),'-c:v','libx264','-preset','fast','-threads','2','-b:v','1100k','-maxrate','1200k','-bufsize','2000k','-pix_fmt','yuv420p','-c:a','copy','-t',str(args.duration),'-movflags','+faststart',str(partial)]
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',12); large=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22); label=args.method_root.name.replace('_',' ').title()
 with gpu_lock():
  try:
   enc=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
   for frame in range(n30):
    bi=start30+frame; tick=start40+round(frame*40/30); pose=body[bi].copy(); pose-=pose[:1]*np.array([1.,0.,1.]); vals=tuple(decoded[k][tick] for k in ('directions','rgb','dimmer')); canvas=Image.new('RGB',(1280,1024),(7,10,16)); draw=ImageDraw.Draw(canvas); draw.text((16,8),f'{label} | Shpongle | body + emitted DMX',font=large,fill='white'); draw.text((16,40),'diagnostic only | own-song body | mapper-01 | P2 | restored brightness',font=font,fill='#c1d2e2'); draw.text((16,65),'OWN-SONG BODY',font=font,fill='#c1d2e2'); draw.text((656,65),'ACTUAL EMITTED LIGHTS',font=font,fill='#c1d2e2'); canvas.paste(Image.fromarray(rs[0].render_controls(*vals,pose)),(0,84)); canvas.paste(Image.fromarray(rs[1].render_controls(*vals,pose)),(640,84)); draw.text((16,690),f'{args.start+frame/30:.2f}s source time | no smoothing/retiming',font=font,fill='#bacedd'); enc.stdin.write(canvas.tobytes())
   enc.stdin.close(); err=enc.stderr.read().decode(errors='replace'); rc=enc.wait();
   if rc: raise RuntimeError(err)
  finally:
   for r in reversed(rs): r.close()
 partial.rename(movie); rec={'schema':'lightsem.paper_method_body_visible_demo.v1','method':args.method_root.name,'video':str(movie),'video_sha256':sha(movie),'audio_crop':str(audio_crop),'audio_crop_sha256':sha(audio_crop),'source_audio':str(audio),'source_audio_sha256':sha(audio),'body':str(body_path),'body_sha256':sha(body_path),'dmx':str(dmx_path),'dmx_sha256':sha(dmx_path),'start_s':args.start,'duration_s':args.duration,'body_fps':30,'dmx_fps':40,'mapper':'01','p2':str(colors),'p2_sha256':sha(colors),'loudness':str(loud),'loudness_sha256':sha(loud),'hard_mapper_checks':hard,'scope':'body-visible diagnostic render; no promotion','provenance_policy':'own-song waveform/body/DMX; no soundtrack swap, smoothing, retiming, oscillator or fixture caps','command':command}
 write_json(args.out.with_suffix('.json'),rec); print(json.dumps({'status':'complete','video':str(movie)}))
if __name__=='__main__': main()
