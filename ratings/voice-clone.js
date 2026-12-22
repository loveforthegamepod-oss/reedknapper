/* "My voice" for the sim video: reads a line in the voice of a short clip, entirely on this device.
   Model: Pocket TTS by Kyutai (CC BY 4.0), ONNX files by KevinAHM/pocket-tts-onnx (CC BY 4.0).
   The run loop is adapted from KevinAHM/pocket-tts-web (Apache-2.0), shortened and changed: own tokenizer, cached downloads, one line at a time.
   The clip is never sent anywhere. */
const V="1.20.0",CDN=`https://cdn.jsdelivr.net/npm/onnxruntime-web@${V}/dist/`;
const SRC="https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/58a6d00cf13d239b6748cb0769f35c580a8f606c/onnx/english_2026-04/";
const FILES=["bundle.json","tokenizer.model","bos_before_voice.npy","mimi_encoder_int8.onnx","text_conditioner_int8.onnx","flow_lm_main_int8.onnx","flow_lm_flow_int8.onnx","mimi_decoder_int8.onnx"],TOTAL=146.3e6;
let ort,B,TK,BOS,S={},ready=null,voiceKey=null,base=null;

async function getAll(){let c=null,got=0,last=-1;try{c=await caches.open("rk-voice-1")}catch(e){}
  const tick=n=>{got+=n;const p=Math.min(99,Math.round(100*got/TOTAL));if(p!==last){last=p;postMessage({pct:p})}};
  const one=async f=>{const u=SRC+f;let r=c&&await c.match(u);if(r)return r.arrayBuffer();r=await fetch(u);if(!r.ok)throw new Error("download failed ("+r.status+")");
    const rd=r.body.getReader(),parts=[];let n=0;for(;;){const {done,value}=await rd.read();if(done)break;parts.push(value);n+=value.length;tick(value.length)}
    const want=+r.headers.get("x-linked-size")||0;if(want&&n!==want)throw new Error("the download was cut off");
    const o=new Uint8Array(n);let k=0;for(const p of parts){o.set(p,k);k+=p.length}if(c)try{await c.put(u,new Response(o))}catch(e){}return o.buffer};
  const out={};for(const f of FILES)out[f]=await one(f);return out}

/* SentencePiece unigram tokenizer: read the pieces and scores, then take the best-scoring split */
function tokenizer(buf){const b=new Uint8Array(buf),dv=new DataView(buf),P=new Map(),td=new TextDecoder();let id=0,min=0,max=1,unk=0;
  const vi=p=>{let v=0,m=1;for(;;){const x=b[p.i++];v+=(x&127)*m;if(x<128)return v;m*=128}};
  const skip=(p,w)=>{if(w===0)vi(p);else if(w===1)p.i+=8;else if(w===2){const n=vi(p);p.i+=n}else p.i+=4};
  const p={i:0};while(p.i<b.length){const t=vi(p);if(t!==10){skip(p,t&7);continue}const end=vi(p)+p.i;let s="",sc=0,ty=1;while(p.i<end){const q=vi(p);if(q===10){const n=vi(p);s=td.decode(b.subarray(p.i,p.i+n));p.i+=n}else if(q===21){sc=dv.getFloat32(p.i,true);p.i+=4}else if(q===24)ty=vi(p);else skip(p,q&7)}
    if(ty===2)unk=id;if(ty===1||ty===4){P.set(s,[id,sc]);if(sc<min)min=sc;max=Math.max(max,[...s].length)}if(ty===6)P.set("\u0000"+s,[id,0]);id++}
  return text=>{const c=[..."\u2581"+text.normalize("NFKC").trim().replace(/\s+/g," ").replace(/ /g,"\u2581")],n=c.length,best=new Array(n+1).fill(-1e18),from=new Array(n+1);best[0]=0;
    for(let i=0;i<n;i++){let s="",one=false;for(let j=i;j<n&&j<i+max;j++){s+=c[j];const h=P.get(s);if(h){if(j===i)one=true;const v=best[i]+h[1];if(v>best[j+1]){best[j+1]=v;from[j+1]=[i,[h[0]]]}}}
      if(!one){const v=best[i]+min-10;if(v>best[i+1]){best[i+1]=v;const by=[...new TextEncoder().encode(c[i])].map(x=>P.get("\u0000<0x"+x.toString(16).toUpperCase().padStart(2,"0")+">"));from[i+1]=[i,by.every(Boolean)?by.map(x=>x[0]):[unk]]}}}
    const o=[];for(let j=n;j>0;j=from[j][0])o.unshift(...from[j][1]);return o}}

const T=(t,d,s)=>new ort.Tensor(t,d,s),size=s=>s.reduce((a,b)=>a*b,1);
const fresh=man=>{const o={};for(const e of man){const n=size(e.shape);let d;if(e.dtype==="int64")d=new BigInt64Array(n);else if(e.dtype==="bool")d=new Uint8Array(n);else{d=new Float32Array(n);if(e.fill==="nan")d.fill(NaN);else if(e.fill==="ones")d.fill(1)}o[e.input_name]=T(e.dtype,d,e.shape)}return o};
const roll=(st,r,man)=>{for(const e of man)st[e.input_name]=r[e.output_name]};
const none=k=>T("float32",new Float32Array(0),[1,0,k]);
const dims3=t=>{const d=[...t.dims];while(d.length>3&&d[0]===1)d.shift();while(d.length<3)d.unshift(1);return d};

async function load(){const f=await getAll();postMessage({stage:"start"});ort=await import(CDN+"ort.min.mjs");ort=ort.default||ort;ort.env.wasm.wasmPaths=CDN;ort.env.wasm.numThreads=self.crossOriginIsolated?Math.min(navigator.hardwareConcurrency||4,8):1;
  B=JSON.parse(new TextDecoder().decode(f["bundle.json"]));TK=tokenizer(f["tokenizer.model"]);
  const nb=f["bos_before_voice.npy"],hl=new DataView(nb).getUint16(8,true);BOS=new Float32Array(nb.slice(10+hl));
  const o={executionProviders:["wasm"],graphOptimizationLevel:"all"};for(const [k,n] of [["enc","mimi_encoder"],["txt","text_conditioner"],["main","flow_lm_main"],["flow","flow_lm_flow"],["dec","mimi_decoder"]])S[k]=await ort.InferenceSession.create(new Uint8Array(f[n+"_int8.onnx"]),o)}

async function setVoice(key,audio){if(voiceKey===key&&base)return;const r=(await S.enc.run({audio:T("float32",audio,[1,1,audio.length])}))[S.enc.outputNames[0]];const d=dims3(r),k=d[2];
  const use=B.insert_bos_before_voice?BOS:new Float32Array(0),x=new Float32Array(use.length+r.data.length);x.set(use);x.set(r.data,use.length);
  const st=fresh(B.flow_lm_state_manifest),q=await S.main.run({sequence:none(B.latent_dim),text_embeddings:T("float32",x,[1,x.length/k,k]),...st});roll(st,q,B.flow_lm_state_manifest);base=st;voiceKey=key}

function chunks(text){let t=text.trim().replace(/\s+/g," ");if(!t)return[];t=t[0].toUpperCase()+t.slice(1);if(/[0-9A-Za-z]$/.test(t))t+=".";const max=B.max_token_per_chunk||50,out=[];let cur="";
  const parts=(t.match(/[^.!?]+[.!?]+|[^.!?]+$/g)||[t]).flatMap(s=>TK(s).length>max?(s.match(/[^,;:]+[,;:]?/g)||[s]):[s]);
  for(const s of parts){const j=(cur+" "+s.trim()).trim();if(cur&&TK(j).length>max){out.push(cur);cur=s.trim()}else cur=j}if(cur)out.push(cur);return out}

async function say(text){const D=B.latent_dim,A=[],std=Math.sqrt(.7),one=T("float32",new Float32Array([1]),[1,1]),zero=T("float32",new Float32Array([0]),[1,1]),cs=chunks(text);
  for(let ci=0;ci<cs.length;ci++){const ids=TK(cs[ci]),st={...base};const e=(await S.txt.run({token_ids:T("int64",BigInt64Array.from(ids,BigInt),[1,ids.length])}))[S.txt.outputNames[0]];
    roll(st,await S.main.run({sequence:none(D),text_embeddings:T("float32",new Float32Array(e.data),dims3(e)),...st}),B.flow_lm_state_manifest);
    const after=B.model_recommended_frames_after_eos??(cs[ci].split(" ").length<=4?3:1),cap=Math.min(500,Math.ceil((ids.length/3+2)*B.frame_rate*1.6));let cur=T("float32",new Float32Array(D).fill(NaN),[1,1,D]),eos=null,lat=[];
    for(let i=0;i<cap;i++){const r=await S.main.run({sequence:cur,text_embeddings:none(B.conditioning_dim),...st});if(eos===null&&r.eos_logit.data[0]>-4)eos=i;
      const x=new Float32Array(D);for(let k=0;k<D;k++)x[k]=Math.sqrt(-2*Math.log(1-Math.random()))*Math.cos(2*Math.PI*Math.random())*std;
      const v=(await S.flow.run({c:r.conditioning,s:zero,t:one,x:T("float32",x.slice(),[1,D])})).flow_dir.data;for(let k=0;k<D;k++)x[k]+=v[k];
      lat.push(x);cur=T("float32",x,[1,1,D]);roll(st,r,B.flow_lm_state_manifest);if(eos!==null&&i>=eos+after)break}
    const ms=fresh(B.mimi_state_manifest);for(let i=0;i<lat.length;i+=12){const g=lat.slice(i,i+12),l=new Float32Array(g.length*D);g.forEach((x,k)=>l.set(x,k*D));const r=await S.dec.run({latent:T("float32",l,[1,g.length,D]),...ms});A.push(new Float32Array(r[S.dec.outputNames[0]].data));roll(ms,r,B.mimi_state_manifest)}
    if(ci<cs.length-1)A.push(new Float32Array(Math.round(B.sample_rate*.2)))}
  let n=0;for(const a of A)n+=a.length;const o=new Float32Array(n);n=0;for(const a of A){o.set(a,n);n+=a.length}return o}

let q=Promise.resolve();
onmessage=e=>{const d=e.data;if(d.tok){q=q.then(()=>postMessage({tok:d.tok.map(tokenizer(d.model))}));return}
  q=q.then(async()=>{try{if(!ready)ready=load();try{await ready}catch(x){ready=null;throw x}postMessage({ready:1});await setVoice(d.key,d.voice);const a=await say(d.text);postMessage({id:d.id,audio:a,rate:B.sample_rate},[a.buffer])}catch(x){postMessage({id:d.id,err:String(x&&x.message||x)})}})};
