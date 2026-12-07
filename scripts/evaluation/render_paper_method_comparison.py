#!/usr/bin/env python3
"""Render baseline/candidate body+emitted-light comparison for one saved method."""
from __future__ import annotations
import argparse,hashlib,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scripts.rendering import render_native_bf16_v7b_3d as renderer
from lightsem.dance.lighting import _load_p2_colors,_resample_body_full_interval
from lightsem.experiments.dynamic_dance_combo.brightness import load_verified_loudness
from lightsem.conductor.body_transfer_v2 import make_outputs
from lightsem.conductor.body_transfer import decode
from lightsem.experiments.dynamic_dance_combo.campaign import compile_world
from lightsem.experiments.stage11.stage11_common import gpu_lock

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--method-root',type=Path,required=True); ap.add_argument('--baseline-root',type=Path,required=True); ap.add_argument('--out',type=Path,required=True); ap.add_argument('--song',choices=('shpongle','cure_for_me'),default='shpongle'); ap.add_argument('--start',type=float,default=None); ap.add_argument('--duration',type=float,default=20.); args=ap.parse_args()
 if args.out.exists(): raise FileExistsError(args.out)
 root=Path('/mnt/lightsem-data/experiments/lightsem/paper_causal_audit_20261027_v1'); audio=root/f'source/{args.song}.wav'; colors=root/f'light_p2/{args.song}/P2.npz'; loud=root/f'loudness/{args.song}/loudness.json'; cand_body=args.method_root/f'own_song/{args.song}_candidate.npz'; base_body=args.baseline_root/f'own_song/{args.song}_baseline.npz'; cand_dmx=args.method_root/f'dmx_endpoints/{args.song}.npz'; base_dmx=args.baseline_root/f'dmx_endpoints/{args.song}.npz';
 with np.load(cand_body,allow_pickle=False) as z: cb=z['body'].astype(np.float32); ct=z['time'].astype(np.float64)
 with np.load(base_body,allow_pickle=False) as z: bb=z['body'].astype(np.float32); bt=z['time'].astype(np.float64)
 with np.load(cand_dmx,allow_pickle=False) as z: cd=z['candidate_dmx'].astype(np.uint8)
 with np.load(base_dmx,allow_pickle=False) as z: bd=z['candidate_dmx'].astype(np.uint8)
 if args.start is None: args.start=224.6 if args.song=='shpongle' else 175.1
 t40=np.arange(len(cd))/40.; world40=_resample_body_full_interval(cb,ct,t40); cfg=json.loads(Path('/root/lightsem/configs/dance/fixed_c.json').read_text()); plan=json.loads(Path('/mnt/lightsem-data/experiments/lightsem/dynamic_dance_combo_20261005_v1/PLAN.json').read_text()); left,right,_,_,_=_load_p2_colors(colors,audio,len(t40)); lv,_=load_verified_loudness(loud,audio); _,patch,_,_,hard=compile_world(world40,t40,make_outputs(**cfg['lighting']['counts']),left,right,lv,cfg['lighting']['transfer'],mapper_id='01'); dc=decode(cd,patch); db=decode(bd,patch); s30=round(args.start*30); s40=round(args.start*40); n30=round(args.duration*30); relc=cb-cb[:,0:1]; relb=bb-bb[:,0:1]; speed_c=np.linalg.norm(np.diff(relc,axis=0,prepend=relc[:1]),axis=-1).mean(1)*30.; speed_b=np.linalg.norm(np.diff(relb,axis=0,prepend=relb[:1]),axis=-1).mean(1)*30.; speed_lo=0.; speed_hi=max(float(np.max(speed_b[s30:s30+n30])),float(np.max(speed_c[s30:s30+n30])),1e-6); rs=renderer.renderers(patch); args.out.parent.mkdir(parents=True,exist_ok=True); audio_crop=args.out.with_suffix('.m4a'); subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-ss',str(args.start),'-i',str(audio),'-t',str(args.duration),'-map','0:a:0','-vn','-c:a','aac','-b:a','128k','-ac','2','-ar','44100','-movflags','+faststart',str(audio_crop)],check=True); movie=args.out.with_suffix('.mp4'); partial=args.out.with_suffix('.partial.mp4'); cmd=['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1280x1550','-r','30','-i','pipe:0','-i',str(audio_crop),'-map','0:v:0','-map','1:a:0','-frames:v',str(n30),'-c:v','libx264','-preset','fast','-threads','2','-b:v','1500k','-maxrate','1600k','-bufsize','2500k','-pix_fmt','yuv420p','-c:a','copy','-t',str(args.duration),'-movflags','+faststart',str(partial)]; font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13); big=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22); label=args.method_root.name.replace('_',' ').title()
 with gpu_lock():
  try:
   enc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=subprocess.PIPE)
   for f in range(n30):
    bi=s30+f; ti=s40+round(f*40/30); cp=cb[bi].copy(); bp=bb[bi].copy(); cp-=cp[:1]*np.array([1.,0.,1.]); bp-=bp[:1]*np.array([1.,0.,1.]); cv=tuple(dc[k][ti] for k in ('directions','rgb','dimmer')); bv=tuple(db[k][ti] for k in ('directions','rgb','dimmer')); views=[rs[0].render_controls(*bv,bp),rs[1].render_controls(*bv,bp),rs[0].render_controls(*cv,cp),rs[1].render_controls(*cv,cp)]; canvas=Image.new('RGB',(1280,1550),(7,10,16)); draw=ImageDraw.Draw(canvas); draw.text((16,7),f'BASELINE vs {label} | Shpongle | same frame + source audio',font=big,fill='white'); draw.text((16,38),'top: baseline body / emitted DMX    bottom: candidate body / emitted DMX',font=font,fill='#c1d2e2'); labels=['BASELINE BODY','BASELINE EMITTED LIGHTS',f'{label} BODY',f'{label} EMITTED LIGHTS']; positions=[(0,64),(640,64),(0,684),(640,684)]
    for im,(x,y),lab in zip(views,positions,labels): canvas.paste(Image.fromarray(im),(x,y)); draw.text((x+8,y+5),lab,font=font,fill='white')
    # Raw speed graph: baseline cyan, candidate orange; no smoothing.
    gx,gy,gw,gh=16,1275,1248,240; draw.rectangle((gx,gy,gx+gw,gy+gh),outline='#3d5260'); draw.text((gx+8,gy+6),'RAW ROOT-RELATIVE MEAN JOINT SPEED (m/s)',font=font,fill='#d1e1ed'); bseg=speed_b[s30+f:s30+n30]; cseg=speed_c[s30+f:s30+n30];
    def plot(vals,color):
     if len(vals)<2:return
     pts=[]
     for j,v in enumerate(vals): pts.append((gx+int(j/max(len(vals)-1,1)*gw),gy+gh-10-int(min(max(v/speed_hi,0),1)*(gh-35))))
     draw.line(pts,fill=color,width=2)
    plot(speed_b[s30:s30+n30],'#45d9e8'); plot(speed_c[s30:s30+n30],'#ff9e4a'); draw.text((gx+gw-260,gy+8),'baseline',font=font,fill='#45d9e8'); draw.text((gx+gw-160,gy+8),'candidate',font=font,fill='#ff9e4a'); draw.text((16,1230),f'{args.start+f/30:.2f}s source time | diagnostic only | no smoothing/retiming',font=font,fill='#bacedd'); enc.stdin.write(canvas.tobytes())
   enc.stdin.close(); err=enc.stderr.read().decode(errors='replace'); rc=enc.wait();
   if rc: raise RuntimeError(err)
  finally:
   for r in reversed(rs): r.close()
 partial.rename(movie); rec={'schema':'lightsem.paper_method_comparison_demo.v1','method':args.method_root.name,'song':args.song,'baseline_video_input':str(base_body),'candidate_body':str(cand_body),'candidate_dmx':str(cand_dmx),'video':str(movie),'video_sha256':sha(movie),'audio_crop':str(audio_crop),'audio_crop_sha256':sha(audio_crop),'source_audio':str(audio),'source_audio_sha256':sha(audio),'start_s':args.start,'duration_s':args.duration,'mapper':'01','p2':str(colors),'loudness':str(loud),'hard_mapper_checks':hard,'scope':'body-visible baseline/candidate comparison; diagnostic only'}; args.out.with_suffix('.json').write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n'); print(json.dumps({'status':'complete','video':str(movie)}))
if __name__=='__main__': main()
