// Numerical verification of the actual browser WASM engine (no browser UI).
import * as ort from '../node_modules/onnxruntime-web/dist/ort.wasm.min.mjs';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths=new URL('../node_modules/onnxruntime-web/dist/',import.meta.url).pathname;
const root=new URL('../public/models/tb-baseline/',import.meta.url);
const manifest=JSON.parse(await readFile(new URL('manifest.json',root),'utf8'));
const parts=await Promise.all(manifest.parts.map(p=>readFile(new URL(p.file,root))));
const bytes=Buffer.concat(parts);
if(createHash('sha256').update(bytes).digest('hex')!==manifest.onnx_sha256)throw Error('Model digest mismatch.');
const session=await ort.InferenceSession.create(new Uint8Array(bytes),{executionProviders:['wasm']});
const fixtures=JSON.parse(await readFile(process.argv[2],'utf8'));
let largest=0;
for(const row of fixtures){
 const bytes=Buffer.from(row.input,'base64');
 const input=new Float32Array(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength));
 const tensor=new ort.Tensor('float32',input,[1,3,224,224]);
 const result=await session.run({image:tensor}),score=Number(result.score.data[0]);
 largest=Math.max(largest,Math.abs(score-row.expected));
 if(!Number.isFinite(score)||Math.abs(score-row.expected)>1e-5)throw Error('WASM output differs from original model.');
 if((score>=manifest.threshold)!==(row.expected>=manifest.threshold))throw Error('Fixture decision differs.');
 tensor.dispose();result.score.dispose();
}
await session.release();
console.log(JSON.stringify({engine:'onnxruntime-web 1.20.1 WASM, Node host',fixtures:fixtures.length,
 max_score_difference:largest,all_fixture_decisions_match:true,source_model_sha256:manifest.source_model_sha256,
 limits:'Numerical engine checks. End-to-end browser inference and physical devices remain unverified.'}));
