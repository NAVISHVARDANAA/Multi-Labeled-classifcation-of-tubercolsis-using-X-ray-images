"""Run the prepared-dataset training chain. Does not download data or accept terms."""
import argparse
import subprocess
import sys
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def run(*args,legacy_yolo=False):
    env=os.environ.copy()
    env['YOLOv5_AUTOINSTALL']='false'
    # Only our own locally generated checkpoint is loaded by this pinned legacy exporter.
    if legacy_yolo:env['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
    subprocess.run([str(a) for a in args],check=True,cwd=ROOT,env=env)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--yolov5',required=True);p.add_argument('--output',required=True);p.add_argument('--epochs',type=int,default=30);p.add_argument('--device',default='cpu');p.add_argument('--pretrained',action='store_true');p.add_argument('--yolo-python',default=sys.executable);a=p.parse_args()
    root=Path(__file__).resolve().parents[1];dataset=Path(a.dataset).resolve();yolo=Path(a.yolov5).resolve();output=Path(a.output).resolve();output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):p.error('Choose an empty output directory to avoid mixing model runs.')
    if not (yolo/'train.py').exists():p.error('Provide a trusted local official YOLOv5 checkout.')
    if a.epochs<1:p.error('epochs must be positive')
    sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=yolo,text=True).strip()
    if sha!='915bbf294bb74c859f0b41f1c23bc395014ea679':p.error('YOLOv5 checkout must be the verified v7.0 commit. See docs/TRAINING.md.')
    import json
    size=json.loads((dataset/'dataset.json').read_text())['input_size']
    # Use a separate trusted YOLOv5 v7 environment; see docs/TRAINING.md.
    run(a.yolo_python,yolo/'train.py','--data',dataset/'dataset.yaml','--cfg',yolo/'models/yolov5s.yaml',
        '--weights','','--img',size,'--epochs',a.epochs,'--batch-size',4,'--device',a.device.replace('cuda:',''),
        '--project',output/'yolo-run','--name','lesions','--exist-ok')
    weights=output/'yolo-run/lesions/weights/best.pt'
    run(a.yolo_python,yolo/'export.py','--weights',weights,'--include','torchscript','--imgsz',size,'--device','cpu',legacy_yolo=True)
    run(sys.executable,'-m','ml.train','export-yolo','--raw-yolo',weights.with_suffix('.torchscript'),'--output',output/'yolov5.torchscript')
    extras=['--pretrained'] if a.pretrained else []
    for stage in ['refiner','classifier']:
        run(sys.executable,'-m','ml.train',stage,'--dataset',dataset,'--output',output,'--epochs',a.epochs,'--device',a.device,*extras)
    run(sys.executable,'-m','ml.evaluate','--dataset',dataset,'--models',output)
