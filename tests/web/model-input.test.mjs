import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {prepareModelInput,checkedResearchResult} from '../../src/model-input.js';
const fixtures=JSON.parse(await readFile(new URL('../fixtures/model-input.json',import.meta.url),'utf8'));
for(const f of fixtures)test(`Pillow parity ${f.width}x${f.height} ${f.mode}`,()=>{
 const rgba=new Uint8Array(f.width*f.height*4);
 for(let i=0;i<f.width*f.height;i++){
  rgba[i*4]=(i*17+3)%256;rgba[i*4+1]=f.mode==='gray'?rgba[i*4]:(i*29+7)%256;
  rgba[i*4+2]=f.mode==='gray'?rgba[i*4]:(i*43+11)%256;rgba[i*4+3]=255;
 }
 const input=prepareModelInput(rgba,f.width,f.height);
 const gray=Uint8Array.from(input.subarray(0,224*224),v=>Math.round(v*255));
 assert.equal(createHash('sha256').update(gray).digest('hex'),f.expected_gray_sha256);
 assert.deepEqual(input.subarray(0,224*224),input.subarray(224*224,2*224*224));
});
test('bad image data fails before inference',()=>{
 assert.throws(()=>prepareModelInput(new Uint8Array(4),0,1));
 assert.throws(()=>prepareModelInput(new Uint8Array(4),1,1),/transparent/);
});
test('scores are finite and decisions use the evaluated threshold',()=>{
 const m={threshold:.2,task:'tb_dataset_label_vs_normal'};
 assert.equal(checkedResearchResult(.2,m).classification,'TB-label');
 assert.equal(checkedResearchResult(.19,m).classification,'Normal-label');
 for(const x of [NaN,Infinity,-.1,1.1])assert.throws(()=>checkedResearchResult(x,m));
 assert.equal(checkedResearchResult(.9,m).clinical_validated,false);
});
