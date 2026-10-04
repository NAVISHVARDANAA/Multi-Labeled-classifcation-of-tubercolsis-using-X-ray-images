import sys,csv,json,tempfile
from pathlib import Path
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'tests'))
from test_ml import RawYolo
from ml.prepare import split_group,prepare
from ml.models import YoloAdapter
from ml.train import train_refiner,train_classifier
from ml.evaluate import evaluate

torch.set_num_threads(2);torch.manual_seed(42)
with tempfile.TemporaryDirectory() as temp:
 root=Path(temp);rows=[]
 for split in ['train','val','test']:
  patients=[f'{split}-{i}' for i in range(100) if split_group(f'{split}-{i}',42)==split][:2]
  for label,patient in enumerate(patients):
   name=f'{patient}.png';Image.new('L',(100,50),10+len(rows)*15).save(root/name)
   boxes=[{'class_id':0,'box':[0,0,100,50]}] if label else []
   rows.append({'image_id':patient,'patient_id':patient,'source':'synthetic-test','path':name,'boxes':json.dumps(boxes)})
 with (root/'manifest.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (root/'labels.json').write_text('["fixture-lesion"]')
 prepare(root/'manifest.csv',root/'labels.json',root/'dataset',64)
 output=root/'models';output.mkdir()
 torch.jit.script(YoloAdapter(torch.jit.script(RawYolo()))).save(str(output/'yolov5.torchscript'))
 train_refiner(root/'dataset',output,1,'cpu',False)
 train_classifier(root/'dataset',output,1,'cpu',False)
 report=evaluate(root/'dataset',output)
 assert report['splits']['test']['count']==2
 assert set(report['weight_sha256'])=={'yolov5','faster_rcnn','classifier'}
 sys.path.insert(0,str(ROOT/'research-backend'))
 from pipeline import run_pipeline
 result=run_pipeline(Image.new('L',(64,64),80),output)
 assert result['status']=='research_prediction'
 print('SYNTHETIC integration: preparation, refiner training, classifier training, export, evaluation and inference passed. All temporary weights deleted.')
