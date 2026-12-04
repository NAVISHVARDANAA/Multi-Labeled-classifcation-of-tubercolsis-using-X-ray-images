import {copyFile,mkdir,readFile} from 'node:fs/promises';
const root=new URL('../',import.meta.url),source=new URL('node_modules/onnxruntime-web/dist/',root),output=new URL('public/ort/',root);
await mkdir(output,{recursive:true});
for(const f of ['ort-wasm-simd-threaded.mjs','ort-wasm-simd-threaded.wasm'])await copyFile(new URL(f,source),new URL(f,output));
await copyFile(new URL('node_modules/onnxruntime-web/README.md',root),new URL('README.md',output));
const model=JSON.parse(await readFile(new URL('public/models/tb-baseline/manifest.json',root),'utf8').catch(()=>{throw Error('Run python scripts/build-browser-model.py to create browser model assets first.');}));
if(model.research_only!==true)throw Error('Expected research-only model.');
