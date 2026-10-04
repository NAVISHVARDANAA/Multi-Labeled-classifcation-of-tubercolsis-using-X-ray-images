import argparse
import json
import random
from pathlib import Path
import torch
from .data import records,tensor_for,target_for
from .models import make_detector,ProposalRefiner,YoloAdapter,BinaryClassifier,ProbabilityClassifier

def train_refiner(dataset,output,epochs,device,pretrained):
    root,meta,train=records(dataset,'train');model=make_detector(len(meta['labels']),meta['input_size'],pretrained).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    # Fixed epoch count; held-out test is never used for optimization.
    for epoch in range(epochs):
        random.shuffle(train);model.train();total=0
        for row in train:
            image=tensor_for(root,row).to(device);losses=model([image],[target_for(row,device)])
            loss=sum(losses.values())
            if not torch.isfinite(loss):raise ValueError('Non-finite detector loss.')
            optimizer.zero_grad();loss.backward();optimizer.step();total+=float(loss.detach())
        print(json.dumps({'stage':'faster_rcnn','epoch':epoch+1,'mean_loss':total/len(train)}),flush=True)
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    torch.save(model.cpu().state_dict(),out/'faster_rcnn.state.pt')
    torch.jit.script(ProposalRefiner(model.eval())).save(str(out/'faster_rcnn.torchscript'))

def export_yolo(raw,output):
    exported=torch.jit.load(raw,map_location='cpu').eval()
    torch.jit.script(YoloAdapter(exported)).save(output)

def train_classifier(dataset,output,epochs,device,pretrained):
    root,meta,train=records(dataset,'train');out=Path(output)
    yolo=torch.jit.load(str(out/'yolov5.torchscript'),map_location=device).eval()
    refiner=torch.jit.load(str(out/'faster_rcnn.torchscript'),map_location=device).eval()
    # Freeze both detectors; generate train features only, not test labels.
    features={}
    for row in train:
        with torch.inference_mode():
            image=tensor_for(root,row).unsqueeze(0).to(device)
            features[row['image']]=refiner(image,yolo(image)).cpu().clone()
    model=BinaryClassifier(len(meta['labels']),pretrained).to(device)
    positives=sum(r['abnormal'] for r in train);negatives=len(train)-positives
    criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(negatives/positives,device=device))
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    for epoch in range(epochs):
        random.shuffle(train);model.train();total=0
        for row in train:
            image=tensor_for(root,row).unsqueeze(0).to(device);boxes=features[row['image']].to(device)
            logit=model(image,boxes);loss=criterion(logit,torch.tensor(float(row['abnormal']),device=device))
            if not torch.isfinite(loss):raise ValueError('Non-finite classifier loss.')
            optimizer.zero_grad();loss.backward();optimizer.step();total+=float(loss.detach())
        print(json.dumps({'stage':'classifier','epoch':epoch+1,'mean_loss':total/len(train)}),flush=True)
    torch.save(model.cpu().state_dict(),out/'classifier.state.pt')
    torch.jit.script(ProbabilityClassifier(model.eval())).save(str(out/'classifier.torchscript'))
    config={'model_version':'research-training-run','input_size':meta['input_size'],'equalize':False,
            'classification_threshold':.5,'lesion_labels':meta['labels'],'task':'normal_abnormal',
            'validated':False,'clinical_use':False}
    (out/'config.json').write_text(json.dumps(config,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['refiner','classifier','export-yolo']);p.add_argument('--dataset');p.add_argument('--output',required=True);p.add_argument('--raw-yolo');p.add_argument('--epochs',type=int,default=10);p.add_argument('--device',default='cpu');p.add_argument('--pretrained',action='store_true');a=p.parse_args()
    random.seed(42);torch.manual_seed(42)
    if a.epochs<1:p.error('epochs must be positive')
    if a.stage=='export-yolo':export_yolo(a.raw_yolo,a.output)
    elif not a.dataset:p.error('--dataset required')
    elif a.stage=='refiner':train_refiner(a.dataset,a.output,a.epochs,a.device,a.pretrained)
    else:train_classifier(a.dataset,a.output,a.epochs,a.device,a.pretrained)
