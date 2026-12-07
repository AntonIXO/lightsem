import assert from 'node:assert/strict';
import { spawn, execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { setTimeout as sleep } from 'node:timers/promises';

const file=path.resolve(process.argv[2]), root=path.dirname(file), chrome='/opt/google/chrome/chrome';
const output=process.argv[3]?path.resolve(process.argv[3]):root;
if(output!==root)await fs.mkdir(output,{recursive:false});
const profile=await fs.mkdtemp('/dev/shm/check-dance-listening-');
const url=pathToFileURL(file).href;
// Exercise ordinary local-file loading and ordinary gesture-gated media play.
const child=spawn(chrome,['--headless=new','--no-sandbox','--disable-gpu','--disable-background-networking',
  '--disable-extensions','--window-size=1100,760','--remote-debugging-port=0','--user-data-dir='+profile,url],{stdio:'ignore'});
let ws;
try {
  let endpoint;
  for(let i=0;i<120&&!endpoint;i++){
    try {const port=(await fs.readFile(path.join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0];
      endpoint=(await (await fetch('http://127.0.0.1:'+port+'/json')).json()).find(t=>t.url===url)?.webSocketDebuggerUrl;
    }catch{}
    if(!endpoint)await sleep(50);
  }
  assert.ok(endpoint);
  ws=new WebSocket(endpoint);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject;});
  let seq=0;
  const pending=new Map();
  ws.onmessage=e=>{const m=JSON.parse(e.data);if(pending.has(m.id)){pending.get(m.id)(m);pending.delete(m.id);}};
  async function send(method,params={}){
    const id=++seq;const reply=new Promise(ok=>pending.set(id,ok));ws.send(JSON.stringify({id,method,params}));
    const m=await reply;assert.ok(!m.error&&!m.result?.exceptionDetails,JSON.stringify(m));return m.result;
  }
  const ev=async(expression)=>(await send('Runtime.evaluate',{expression,returnByValue:true,userGesture:true,awaitPromise:true})).result.value;
  async function until(expr,timeout=25000){
    const end=Date.now()+timeout;
    while(Date.now()<end){if(await ev(expr))return;await sleep(70);}
    throw new Error('Timeout: '+expr+' / '+await ev('document.getElementById("notice").textContent'));
  }
  const initialSchedule=await ev('experiment.schedule');
  assert.equal(initialSchedule.length,12);
  for(const song of ['shpongle','cure_for_me']){
    const rows=initialSchedule.filter(x=>x.song===song);
    assert.equal(new Set(rows.map(x=>x.start)).size,6);assert.equal(rows.filter(x=>x.ownA).length,3);
  }
  await ev('$("begin").click()');
  const samples=[];
  for(let i=0;i<12;i++){
    if(i===5){
      await send('Page.reload');await until('typeof experiment!=="undefined" && experiment.answers.length===5 && !$("intro").hidden');
      assert.deepEqual(await ev('experiment.schedule'),initialSchedule);
      await ev('$("begin").click()');
    }
    await until('playing && !loading && media.currentTime >= active.start && media.currentTime < active.start + 7.5');
    assert.equal(await ev('document.body.innerText.includes("Shpongle")||document.body.innerText.includes("AURORA")'),false);
    assert.equal(await ev('$("pickA").disabled && $("pickB").disabled'),true);
    const trial=initialSchedule[i];
    const sample=await ev('({file:decodeURIComponent(media.currentSrc.split("/").at(-1)),'+
      'song:active.song,seconds:media.currentTime-active.start,volume:media.volume,muted:media.muted,width:media.videoWidth,'+
      'audioBytes:media.webkitAudioDecodedByteCount,videoBytes:media.webkitVideoDecodedByteCount})');
    assert.equal(sample.file,trial.song+'.mp4');assert.equal(sample.width,1536);
    assert.ok(!sample.muted&&sample.volume>0);
    if(await ev('Boolean(data.geometry)')){
      sample.joint_pixel_check=await ev(`(()=>{
        const other=names.find(s=>s!==active.song);
        const expected=active.ownA?[active.song,other]:[other,active.song];
        let total=0,hit=0,wrong=0;
        for(const testFrame of [15,87,189]){
          draw(testFrame);
          for(const [idx,id] of ["a","b"].entries()){
            const img=$(id).getContext("2d").getImageData(0,0,512,240).data;
            function coverage(song){
              const raw=Uint8Array.from(atob(data.geometry.songs[song].clips[active.start]),c=>c.charCodeAt(0));
              const v=new Int16Array(raw.buffer);
              let found=0;
              for(let j=1;j<22;j++)for(let view=0;view<2;view++){
                const n=(testFrame*22+j)*3,x=v[n+view],y=v[n+2],pos=4*(512*y+x);
                if(Math.max(img[pos],img[pos+1],img[pos+2])>150)found++;
              }
              return found;
            }
            hit+=coverage(expected[idx]);wrong+=coverage(expected[1-idx]);total+=42;
          }
        }
        draw();
        return {total,hit,wrong};
      })()`);
      const {hit,wrong,total}=sample.joint_pixel_check;
      assert.ok(hit/total>.98 && hit>wrong+total*.04,JSON.stringify(sample.joint_pixel_check));
    }
    if(i===0){await sleep(1200);
      const shot=await send('Page.captureScreenshot',{format:'png'});
      await fs.writeFile(path.join(output,'PREVIEW.png'),Buffer.from(shot.data,'base64'),{flag:'wx'});
    } else {
      await ev('media.playbackRate=8');
    }
    await until('heard && !playing && !$("pickA").disabled');
    const end=await ev('({seconds:media.currentTime-active.start,audioBytes:media.webkitAudioDecodedByteCount,videoBytes:media.webkitVideoDecodedByteCount})');
    assert.ok(end.seconds>=7.98&&end.seconds<8.75&&end.audioBytes>0&&end.videoBytes>0);
    if(i===0){
      await ev('$("again").click()');await until('playing && !loading && media.currentTime<active.start+2');
      await ev('$("play").click()');const t=await ev('media.currentTime');await sleep(180);
      assert.ok(Math.abs(t-await ev('media.currentTime'))<.02);
      await ev('$("play").click()');await until('playing && !loading');
    }
    samples.push({...sample,end});
    let selection;
    if(trial.start===142){selection='tie';}
    else{
      const expected=trial.start===82?'shpongle':trial.start===112?'cure_for_me':trial.song;
      selection=((expected===trial.song)===trial.ownA)?'pickA':'pickB';
    }
    await ev('$("'+selection+'").click()');
  }
  const result=await ev('summarize()');
  assert.equal(result.own,8);assert.equal(result.both,3);assert.equal(result.ties,2);
  assert.equal(await ev('document.querySelectorAll("#details tr").length'),12);
  assert.ok(await ev('!$("result").hidden'));
  await send('Page.reload');await until('document.getElementById("result")?.hidden===false');
  const receipt={scope:'Automated reviewer control with synthetic choices, not human ratings.',
    browser:execFileSync(chrome,['--version'],{encoding:'utf8'}).trim(),status:'pass',
    html_sha256:createHash('sha256').update(await fs.readFile(file)).digest('hex'),source_delivery:await ev('data.delivery_sha256'),
    first_trial_normal_speed:true,subsequent_trials_accelerated_for_QA:true,
    ordinary_file_playback:true,default_audio_control_verified:true,resume_preserved_schedule:true,
    tested:['actual decoded A/V','selection blocked before first hearing','no source names in visible trial UI',
      'balanced slot assignment','pause/replay','persisted answers','both swapped soundtrack directions','synthetic ties and final reveal'],
    samples,synthetic_result:{own:result.own,ties:result.ties,both:result.both}};
  await fs.writeFile(path.join(output,'BROWSER.json'),JSON.stringify(receipt,null,2)+'\n',{flag:'wx'});
} finally {
  if(ws)ws.close();
  const ended=new Promise(resolve=>child.once('exit',resolve));child.kill();await Promise.race([ended,sleep(3000)]);
  await fs.rm(profile,{recursive:true,force:true,maxRetries:3,retryDelay:80});
}
