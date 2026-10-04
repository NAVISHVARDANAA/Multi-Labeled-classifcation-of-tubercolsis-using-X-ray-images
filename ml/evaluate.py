"""Select a threshold on validation only; report classification and detection test metrics."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from torchvision.ops import box_iou
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, precision_recall_fscore_support
from .data import records,tensor_for

def detection_ap(predictions,ground_truth,classes,iou=.5):
    per_class={}
    for cls in range(classes):
        targets={i:torch.tensor([b['box'] for b in rows if b['class_id']==cls],dtype=torch.float32).reshape(-1,4) for i,rows in enumerate(ground_truth)}
        total=sum(len(b) for b in targets.values())
        if not total:
            per_class[str(cls)]=None;continue
        matched={i:set() for i in targets};candidates=[]
        for i,pred in enumerate(predictions):
            for row in pred:
                if int(row[5])==cls:candidates.append((float(row[4]),i,row[:4]))
        candidates.sort(key=lambda x:x[0],reverse=True);tp=[];fp=[]
        for score,i,box in candidates:
            available=[j for j in range(len(targets[i])) if j not in matched[i]]
            if available:
                overlaps=box_iou(torch.tensor([box],dtype=torch.float32),targets[i][available])[0]
                best=int(overlaps.argmax())
                if float(overlaps[best])>=iou:
                    matched[i].add(available[best]);tp.append(1);fp.append(0);continue
            tp.append(0);fp.append(1)
        # All-points interpolated AP with explicit missed positives in recall denominator.
        import numpy as np
        true=np.cumsum(tp);false=np.cumsum(fp);recall=true/total;precision=true/np.maximum(true+false,1)
        recall=np.concatenate(([0],recall,[1]));precision=np.concatenate(([0],precision,[0]))
        for j in range(len(precision)-2,-1,-1):precision[j]=max(precision[j],precision[j+1])
        changes=np.where(recall[1:]!=recall[:-1])[0]
        per_class[str(cls)]=float(((recall[changes+1]-recall[changes])*precision[changes+1]).sum())
    values=[v for v in per_class.values() if v is not None]
    return {'iou':iou,'per_class_ap':per_class,'mean_ap':sum(values)/len(values) if values else None}

def evaluate(dataset,folder):
    folder=Path(folder);config=json.loads((folder/'config.json').read_text())
    yolo=torch.jit.load(str(folder/'yolov5.torchscript')).eval()
    refiner=torch.jit.load(str(folder/'faster_rcnn.torchscript')).eval()
    classifier=torch.jit.load(str(folder/'classifier.torchscript')).eval()
    results={}
    for split in ['val','test']:
        root,meta,entries=records(dataset,split)
        if meta['labels']!=config['lesion_labels'] or meta['input_size']!=config['input_size']:
            raise ValueError('Evaluation dataset does not match the model contract.')
        truth=[];prob=[];predictions=[];boxes=[]
        for row in entries:
            with torch.inference_mode():
                image=tensor_for(root,row).unsqueeze(0);detected=refiner(image,yolo(image));p=float(classifier(image,detected))
            truth.append(row['abnormal']);prob.append(p);predictions.append(detected.tolist());boxes.append(row['boxes'])
        results[split]={'truth':truth,'prob':prob,'detection':detection_ap(predictions,boxes,len(config['lesion_labels']))}
    val=results['val']
    # Select validation threshold by Youden J; test results never affect it.
    candidates=[i/100 for i in range(1,100)]
    def j(threshold):
        tn,fp,fn,tp=confusion_matrix(val['truth'],[int(p>=threshold) for p in val['prob']],labels=[0,1]).ravel()
        return tp/(tp+fn)+tn/(tn+fp)-1
    threshold=max(candidates,key=j)
    report={'task':'normal_abnormal','clinical_validation':False,'threshold_selection':'validation Youden J','threshold':threshold,'splits':{}}
    for split,result in results.items():
        predicted=[int(p>=threshold) for p in result['prob']]
        tn,fp,fn,tp=confusion_matrix(result['truth'],predicted,labels=[0,1]).ravel()
        precision,recall,f1,_=precision_recall_fscore_support(result['truth'],predicted,average='binary',zero_division=0)
        report['splits'][split]={'count':len(predicted),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),
            'sensitivity':float(tp/(tp+fn)),'specificity':float(tn/(tn+fp)),'precision':float(precision),'f1':float(f1),
            'auroc':float(roc_auc_score(result['truth'],result['prob'])),'average_precision':float(average_precision_score(result['truth'],result['prob'])),
            'detection':result['detection']}
    report['weight_sha256']={stage:hashlib.sha256((folder/f'{stage}.torchscript').read_bytes()).hexdigest() for stage in ['yolov5','faster_rcnn','classifier']}
    (folder/'evaluation.json').write_text(json.dumps(report,indent=2))
    config.update(classification_threshold=threshold,research_evaluated=True,clinical_use=False)
    (folder/'config.json').write_text(json.dumps(config,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--models',required=True);a=p.parse_args();print(json.dumps(evaluate(a.dataset,a.models),indent=2))
