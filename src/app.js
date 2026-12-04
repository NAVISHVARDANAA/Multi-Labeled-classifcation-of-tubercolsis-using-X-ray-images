import {prepareModelInput} from './model-input.js';
import { Capacitor } from '@capacitor/core';
import { Filesystem, Directory } from '@capacitor/filesystem';
import { Share } from '@capacitor/share';
const $=id=>document.getElementById(id);
let original=null, prepared=null, stats=null, histogram=null, showingPrepared=false, uploadSequence=0;
let prediction=null,analysisRevision=0,modelPixels=null;
const invalidate=()=>{analysisRevision++;prediction=null;document.getElementById('prediction-result')?.replaceChildren();document.getElementById('local-prediction-result')?.replaceChildren();};
function toast(message){$('toast').textContent=message;$('toast').hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>$('toast').hidden=true,6000);}
function showView(name){document.querySelectorAll('.view').forEach(e=>e.hidden=e.id!==name);document.querySelectorAll('.nav').forEach(e=>e.classList.toggle('active',e.dataset.view===name));$('crumb').textContent={workspace:'Image inspection',method:'Research method',privacy:'Privacy & use'}[name];}
document.querySelectorAll('.nav').forEach(e=>e.onclick=()=>showView(e.dataset.view));
function canvas(w,h){const c=document.createElement('canvas');c.width=w;c.height=h;return c;}
function drawHistogram(){const c=$('histogram'),ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);ctx.strokeStyle='#e6edf4';for(let i=1;i<4;i++){ctx.beginPath();ctx.moveTo(0,i*40);ctx.lineTo(c.width,i*40);ctx.stroke();}if(!histogram)return;const max=Math.max(...histogram);ctx.fillStyle='#238f94';histogram.forEach((v,i)=>{const h=max?v/max*145:0;ctx.fillRect(i*3,160-h,2,h);});}
function prepare(){invalidate();if(!original)return;const size=Number($('size').value);prepared=canvas(size,size);const ctx=prepared.getContext('2d');ctx.fillStyle='black';ctx.fillRect(0,0,size,size);let source=original;if($('equalize').checked){source=canvas(original.width,original.height);const src=source.getContext('2d');src.drawImage(original,0,0);const img=src.getImageData(0,0,source.width,source.height);const total=source.width*source.height;let sum=0;const lut=[];const first=histogram.find(v=>v>0)||0;histogram.forEach((v,i)=>{sum+=v;lut[i]=total===first?i:Math.round((sum-first)/(total-first)*255);});for(let i=0;i<img.data.length;i+=4){img.data[i]=img.data[i+1]=img.data[i+2]=lut[img.data[i]];}src.putImageData(img,0,0);}const ratio=Math.min(size/source.width,size/source.height),w=Math.round(source.width*ratio),h=Math.round(source.height*ratio);ctx.drawImage(source,Math.floor((size-w)/2),Math.floor((size-h)/2),w,h);$('input-size').textContent=`${size} × ${size}`;render();}
function render(){if(!original)return;const source=showingPrepared?prepared:original,c=$('image');c.width=source.width;c.height=source.height;c.getContext('2d').drawImage(source,0,0);$('original-tab').classList.toggle('selected',!showingPrepared);$('prepared-tab').classList.toggle('selected',showingPrepared);$('preview-tag').textContent=showingPrepared?'PREPARED':'ORIGINAL';if(showingPrepared&&prediction)drawOverlay(c.getContext('2d'));}
function clear(){cancelLocalAnalysis();invalidate();uploadSequence++;modelPixels=null;original=prepared=stats=histogram=null;$('file').value='';$('image').width=$('image').height=0;$('image').hidden=true;$('upload-empty').hidden=false;$('dropzone').classList.remove('loaded');document.querySelector('.replace').hidden=true;['clear','save-image','save-report','run-on-device'].forEach(id=>$(id).disabled=true);['dimensions','mean','spread'].forEach(id=>$(id).textContent='—');$('image-label').textContent='No image selected';$('preview-tag').textContent='LOCAL ONLY';$('eda-status').textContent='Ready for your image';$('quality').textContent='The histogram will appear after you open an image.';drawHistogram();}
async function load(file){clear();const sequence=uploadSequence;if(!file)return;if(file.size>20*1024*1024){toast('Choose an image smaller than 20 MB.');return;}try{const signature=new Uint8Array(await file.slice(0,8).arrayBuffer());const png=[137,80,78,71,13,10,26,10].every((v,i)=>signature[i]===v),jpeg=signature[0]===255&&signature[1]===216&&signature[2]===255;if(!png&&!jpeg)throw Error('Only PNG and JPEG images are supported.');const url=URL.createObjectURL(file);const img=new Image();try{await new Promise((resolve,reject)=>{img.onload=resolve;img.onerror=()=>reject(Error('This image could not be opened.'));img.src=url;});if(sequence!==uploadSequence)return;if(img.naturalWidth*img.naturalHeight>20000000)throw Error('Choose an image smaller than 20 megapixels.');original=canvas(img.naturalWidth,img.naturalHeight);const ctx=original.getContext('2d',{willReadFrequently:true});ctx.fillStyle='black';ctx.fillRect(0,0,original.width,original.height);ctx.drawImage(img,0,0);const pixels=ctx.getImageData(0,0,original.width,original.height);modelPixels={rgba:pixels.data.slice(),width:original.width,height:original.height};histogram=Array(256).fill(0);let sum=0,sum2=0,dark=0,bright=0;for(let i=0;i<pixels.data.length;i+=4){const g=Math.round(.299*pixels.data[i]+.587*pixels.data[i+1]+.114*pixels.data[i+2]);pixels.data[i]=pixels.data[i+1]=pixels.data[i+2]=g;histogram[g]++;sum+=g;sum2+=g*g;if(g<10)dark++;if(g>245)bright++;}ctx.putImageData(pixels,0,0);const n=original.width*original.height,mean=sum/n;stats={width:original.width,height:original.height,mean_intensity:mean,std_intensity:Math.sqrt(Math.max(0,sum2/n-mean*mean)),dark_fraction:dark/n,bright_fraction:bright/n};$('dimensions').textContent=`${stats.width} × ${stats.height}`;$('mean').textContent=mean.toFixed(1);$('spread').textContent=stats.std_intensity.toFixed(1);$('image-label').textContent=file.name;$('eda-status').textContent='Image prepared';$('quality').textContent=stats.std_intensity<10?'Low intensity variation. Inspect image quality before research analysis.':'Pixel statistics describe image appearance; they do not detect disease.';$('image').hidden=false;$('upload-empty').hidden=true;$('dropzone').classList.add('loaded');document.querySelector('.replace').hidden=false;['clear','save-image','save-report','run-on-device'].forEach(id=>$(id).disabled=false);showingPrepared=false;prepare();drawHistogram();}finally{URL.revokeObjectURL(url);}}catch(e){if(sequence===uploadSequence){clear();toast(e.message||'Unable to process this image.');}}}
$('file').onchange=e=>load(e.target.files[0]);$('clear').onclick=clear;$('size').onchange=()=>{const size=Number($('size').value);$('input-size').textContent=`${size} × ${size}`;prepare();};$('equalize').onchange=prepare;$('original-tab').onclick=()=>{showingPrepared=false;render();};$('prepared-tab').onclick=()=>{showingPrepared=true;render();};
const zone=$('dropzone');['dragenter','dragover'].forEach(event=>zone.addEventListener(event,e=>{e.preventDefault();zone.classList.add('drag');}));['dragleave','drop'].forEach(event=>zone.addEventListener(event,e=>{e.preventDefault();zone.classList.remove('drag');}));zone.addEventListener('drop',e=>load(e.dataTransfer.files[0]));
async function exportBlob(blob,name){if(Capacitor.isNativePlatform()){const base64=await new Promise((resolve,reject)=>{const reader=new FileReader();reader.onload=()=>resolve(reader.result.split(',')[1]);reader.onerror=reject;reader.readAsDataURL(blob);});const path=`exports/${Date.now()}-${name}`;try{const file=await Filesystem.writeFile({path,data:base64,directory:Directory.Cache,recursive:true});await Share.share({title:'CXR research export',files:[file.uri]});}finally{await Filesystem.deleteFile({path,directory:Directory.Cache}).catch(()=>{});}}else{const url=URL.createObjectURL(blob),link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}}
$('save-image').onclick=()=>prepared?.toBlob(blob=>{if(blob)exportBlob(blob,'prepared-xray.png').catch(()=>toast('Export could not be completed.'));},'image/png');
$('save-report').onclick=()=>{if(!stats)return;const report={application:'CXR Research Lab',version:'0.2.0',status:prediction?'research_prediction':'preprocessing_only',image_statistics:stats,preprocessing:{size:Number($('size').value),equalize:$('equalize').checked,method:'grayscale; aspect-preserving padding'},models_available:{tb_binary_baseline:prediction?.task==='tb_dataset_label_vs_normal',paper_pipeline:prediction?.task==='normal_abnormal'},prediction,notice:'Research only. No clinical diagnosis generated.'};exportBlob(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}),'cxr-research-report.json').catch(()=>toast('Export could not be completed.'));};
let prompt;window.addEventListener('beforeinstallprompt',e=>{e.preventDefault();prompt=e;$('install').hidden=false;});$('install').onclick=async()=>{if(prompt){await prompt.prompt();prompt=null;$('install').hidden=true;}};
if('serviceWorker' in navigator&&!Capacitor.isNativePlatform())window.addEventListener('load',()=>navigator.serviceWorker.register('/sw.js').catch(()=>{}));drawHistogram();

// Enabled only by the locally hosted authenticated research service.
const apiBase=(window.CXR_RESEARCH_API?'':(import.meta.env.VITE_CXR_RESEARCH_API_URL||'')).replace(/\/$/,'');
const researchEnabled=window.CXR_RESEARCH_API||!!apiBase;
let secureEndpoint=!apiBase;try{const url=new URL(apiBase);secureEndpoint=url.protocol==='https:'||['localhost','127.0.0.1'].includes(url.hostname);}catch{}
if(researchEnabled&&secureEndpoint){
 document.querySelector('.local-pill').textContent='Research server enabled';
 const panel=document.createElement('section');panel.className='panel report-panel';
 panel.innerHTML='<h2>Research model analysis</h2><p>The research server receives the de-identified image for analysis. No clinical diagnosis is provided.</p><label for="access-token" class="field-label">Research access token</label><input id="access-token" type="password" autocomplete="off" style="width:100%;padding:10px;margin-bottom:12px"><label class="check"><input type="checkbox" id="analysis-consent"><span>I confirm this image is de-identified and consent to research processing.</span></label><button id="run-analysis" class="btn primary full" style="margin-top:16px">Run research pipeline</button><div id="prediction-result" role="status" aria-live="polite"></div>';
 document.querySelector('.right-column').append(panel);
 $('run-analysis').onclick=async()=>{
  if(!original){toast('Choose an image first.');return;}if(!$('analysis-consent').checked){toast('Research processing consent is required.');return;}
  const token=$('access-token').value;const headers={Authorization:`Bearer ${token}`};const sequence=uploadSequence;
  $('run-analysis').disabled=true;invalidate();const revision=analysisRevision;
  try{
   const readyResponse=await fetch(`${apiBase}/api/model-status`,{headers,cache:'no-store'});const ready=await readyResponse.json();
   if(!readyResponse.ok)throw Error(ready.detail||'Research service unavailable.');
   if(!ready.ready)throw Error('All trained models and an evaluation report are required.');
   if(Number($('size').value)!==ready.input_size||$('equalize').checked!==ready.equalize)throw Error('Image settings must match the evaluated model configuration.');
   const blob=await new Promise(resolve=>original.toBlob(resolve,'image/png'));headers['Content-Type']='image/png';
   const response=await fetch(`${apiBase}/api/analyze`,{method:'POST',headers,body:blob,cache:'no-store'});const result=await response.json();
   if(!response.ok)throw Error(result.detail||'Analysis failed.');
   if(sequence!==uploadSequence||revision!==analysisRevision)return;
   const img=new Image();await new Promise((resolve,reject)=>{img.onload=resolve;img.onerror=reject;img.src=`data:image/png;base64,${result.prepared_image}`;});
   if(sequence!==uploadSequence||revision!==analysisRevision)return;
   prepared=canvas(img.naturalWidth,img.naturalHeight);const ctx=prepared.getContext('2d');ctx.drawImage(img,0,0);
   delete result.prepared_image;prediction=result;showingPrepared=true;render();
   const summary=document.createElement('p');summary.textContent=`Research output: ${result.classification}. Model abnormality probability: ${(result.abnormal_probability*100).toFixed(1)}%. This is not validated diagnostic confidence.`;$('prediction-result').append(summary);
  }catch(e){toast(e.message||'Research analysis could not be completed.');}finally{$('run-analysis').disabled=false;}
 };
}

function drawOverlay(display){display.strokeStyle="#58e0c6";display.fillStyle="#58e0c6";display.lineWidth=3;display.font="16px sans-serif";for(const lesion of prediction.lesions||[]){const [x1,y1,x2,y2]=lesion.box;display.strokeRect(x1,y1,x2-x1,y2-y1);display.fillText(`${lesion.label} ${(lesion.confidence*100).toFixed(0)}%`,x1,Math.max(18,y1-4));}}

let localModelWorker=null,localAnalysisBusy=false,nextModelRequest=0;
function cancelLocalAnalysis(){
 if(localAnalysisBusy){localModelWorker?.terminate();localModelWorker=null;localAnalysisBusy=false;}
 const button=$('run-on-device');if(button){button.disabled=!original;button.textContent='Analyze on this device';}
}
$('run-on-device').onclick=()=>{
 if(!modelPixels||localAnalysisBusy)return;
 if(!$('research-acknowledgment').checked){toast('Confirm research-only use before analysis.');return;}
 let input;try{input=prepareModelInput(modelPixels.rgba,modelPixels.width,modelPixels.height);}catch(e){toast(e.message);return;}
 invalidate();localAnalysisBusy=true;const revision=analysisRevision,sequence=uploadSequence,id=++nextModelRequest;
 const button=$('run-on-device');button.disabled=true;button.textContent='Loading model…';
 if(!localModelWorker)localModelWorker=new Worker(new URL('./model-worker.js',import.meta.url),{type:'module'});
 localModelWorker.onmessage=({data})=>{
  if(data.type==='progress'){button.textContent=data.message;return;}
  if(data.id!==id)return;
  localAnalysisBusy=false;button.disabled=!original;button.textContent='Analyze on this device';
  if(sequence!==uploadSequence||revision!==analysisRevision)return;
  if(data.type==='error'){toast(data.message);return;}
  if(data.type!=='result')return;
  prediction=data.prediction;
  const label=document.createElement('p');label.className='research-label';
  label.textContent=prediction.classification==='TB-label'?'Research label: TB-labelled group':'Research label: normal-labelled group';
  const score=document.createElement('p');score.textContent=`Dataset-label score: ${prediction.score.toFixed(4)}. This score is uncalibrated and is not the probability of having tuberculosis.`;
  const note=document.createElement('p');note.className='caption';note.textContent='This model does not confirm or rule out disease. A qualified clinician must assess medical concerns.';
  $('local-prediction-result').replaceChildren(label,score,note);render();
 };
 localModelWorker.onerror=()=>{localModelWorker?.terminate();localModelWorker=null;localAnalysisBusy=false;button.disabled=!original;button.textContent='Analyze on this device';toast('This device could not run the model. Try an updated browser with more available memory.');};
 localModelWorker.postMessage({type:'analyze',id,input:input.buffer},[input.buffer]);
};
if(/iPad|iPhone|iPod/.test(navigator.userAgent)&&!window.matchMedia('(display-mode: standalone)').matches){
 $('install').hidden=false;$('install').textContent='Add to Home Screen';
 $('install').onclick=()=>toast('In Safari, tap Share, then Add to Home Screen. Offline analysis needs the downloaded model files to remain cached.');
}
