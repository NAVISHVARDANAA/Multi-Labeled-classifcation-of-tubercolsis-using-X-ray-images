// Pillow-compatible grayscale, antialiased bilinear resize and centered pad.
const PRECISION=2**22;
export const MODEL_SIZE=224;
function roundEven(v){const f=Math.floor(v);return v-f===.5?f+(f%2):Math.round(v);}
function coefficients(input,output){
 const scale=input/output,support=Math.max(1,scale);
 return Array.from({length:output},(_,i)=>{
  const center=(i+.5)*scale,start=Math.max(0,Math.trunc(center-support+.5)),end=Math.min(input,Math.trunc(center+support+.5));
  const weights=[];for(let p=start;p<end;p++)weights.push(Math.max(0,1-Math.abs((p-center+.5)/support)));
  const sum=weights.reduce((a,b)=>a+b,0);return {start,weights:weights.map(w=>Math.floor(w/sum*PRECISION+.5))};
 });
}
export function prepareModelInput(rgba,width,height){
 if(!Number.isInteger(width)||!Number.isInteger(height)||width<1||height<1||width*height>20000000||rgba.length!==width*height*4)throw Error('Invalid image dimensions.');
 const gray=new Uint8Array(width*height);
 for(let i=0;i<gray.length;i++){const p=i*4;if(rgba[p+3]!==255)throw Error('Choose an image without transparent pixels.');gray[i]=(19595*rgba[p]+38470*rgba[p+1]+7471*rgba[p+2]+32768)>>16;}
 const ratio=width/height;let tw=224,th=224;
 if(ratio>1)th=roundEven(224/ratio);else if(ratio<1)tw=roundEven(224*ratio);
 if(tw<1||th<1)throw Error('This image aspect ratio is not supported.');
 let horizontal=gray;
 if(tw!==width){
  const coefs=coefficients(width,tw);horizontal=new Uint8Array(tw*height);
  for(let y=0;y<height;y++)for(let x=0;x<tw;x++){
   const {start,weights}=coefs[x];let sum=PRECISION/2;
   for(let k=0;k<weights.length;k++)sum+=gray[y*width+start+k]*weights[k];
   horizontal[y*tw+x]=Math.min(255,Math.max(0,Math.floor(sum/PRECISION)));
  }
 }
 let resized=horizontal;
 if(th!==height){
  const coefs=coefficients(height,th);resized=new Uint8Array(tw*th);
  for(let y=0;y<th;y++)for(let x=0;x<tw;x++){
   const {start,weights}=coefs[y];let sum=PRECISION/2;
   for(let k=0;k<weights.length;k++)sum+=horizontal[(start+k)*tw+x]*weights[k];
   resized[y*tw+x]=Math.min(255,Math.max(0,Math.floor(sum/PRECISION)));
  }
 }
 const plane=224*224,tensor=new Float32Array(plane*3),left=roundEven((224-tw)/2),top=roundEven((224-th)/2);
 for(let y=0;y<th;y++)for(let x=0;x<tw;x++){
  const v=resized[y*tw+x]/255,i=(top+y)*224+left+x;tensor[i]=tensor[plane+i]=tensor[2*plane+i]=v;
 }
 return tensor;
}
export function checkedResearchResult(score,m){
 if(!Number.isFinite(score)||score<0||score>1||!Number.isFinite(m.threshold)||m.threshold<0||m.threshold>1||m.task!=='tb_dataset_label_vs_normal')throw Error('Invalid research model result.');
 return {task:m.task,research_only:true,clinical_validated:false,classification:score>=m.threshold?'TB-label':'Normal-label',score,threshold:m.threshold,
 model_id:m.id,source_model_sha256:m.source_model_sha256,execution:'on_device',input_size:224,notice:m.notice};
}
