import * as ort from 'onnxruntime-web/wasm';
import {checkedResearchResult} from './model-input.js';
const BASE='/models/tb-baseline/';
const SOURCE_SHA='e9bf5e07306cfd50866454ac1406d815e6a23633cd71e135748bb28f3626a171';
ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;
ort.env.wasm.wasmPaths=new URL('/ort/',self.location.href).href;
let loaded=null,busy=false;
async function digest(bytes){
 if(!self.crypto?.subtle)throw Error('Model verification is unavailable. Use an updated browser.');
 const result=await self.crypto.subtle.digest('SHA-256',bytes);
 return Array.from(new Uint8Array(result),b=>b.toString(16).padStart(2,'0')).join('');
}
async function loadModel(){
 const r=await fetch(BASE+'manifest.json');if(!r.ok)throw Error('Connect to the internet to download the research model.');
 const m=await r.json();
 if(m.source_model_sha256!==SOURCE_SHA||m.clinical_validated!==false||m.research_only!==true||m.input_size!==224||
 !Number.isInteger(m.bytes)||m.bytes<1||m.bytes>64*1024*1024||!Array.isArray(m.parts)||m.parts.length<1||m.parts.length>8)throw Error('Model package verification failed.');
 const joined=new Uint8Array(m.bytes);let offset=0;
 for(const p of m.parts){
  if(!/^model\.part[1-8]\.bin$/.test(p.file)||!Number.isInteger(p.bytes)||p.bytes<1||offset+p.bytes>joined.length)throw Error('Invalid model part.');
  self.postMessage({type:'progress',message:`Loading model ${Math.round(offset/joined.length*100)}%`});
  const response=await fetch(BASE+p.file);if(!response.ok)throw Error('Model download interrupted. Reconnect and retry.');
  const bytes=new Uint8Array(await response.arrayBuffer());
  if(bytes.length!==p.bytes||await digest(bytes)!==p.sha256)throw Error('Model download failed verification.');
  joined.set(bytes,offset);offset+=bytes.length;
 }
 if(offset!==joined.length||await digest(joined)!==m.onnx_sha256)throw Error('Model integrity verification failed.');
 self.postMessage({type:'progress',message:'Preparing model on your device…'});
 const session=await ort.InferenceSession.create(joined,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
 return {session,manifest:m};
}
self.onmessage=async({data})=>{
 if(busy){self.postMessage({type:'error',id:data.id,message:'An analysis is already running.'});return;}
 busy=true;
 try{
  loaded ||= loadModel().catch(e=>{loaded=null;throw e;});
  const {session,manifest}=await loaded,input=new Float32Array(data.input);
  if(input.length!==3*224*224)throw Error('Invalid prepared image.');
  const feed=new ort.Tensor('float32',input,[1,3,224,224]);
  const result=await session.run({image:feed});
  const prediction=checkedResearchResult(Number(result.score.data[0]),manifest);
  feed.dispose();result.score.dispose();self.postMessage({type:'result',id:data.id,prediction});
 }catch(e){self.postMessage({type:'error',id:data.id,message:e.message||'Research analysis could not be completed.'});}
 finally{busy=false;}
};
