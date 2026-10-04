"""Training and exported inference modules with shared preprocessing contracts."""
import torch
from torch import nn, Tensor
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import batched_nms

def make_detector(classes, size=640, pretrained=False):
    model=fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None,
                                   weights_backbone=None,min_size=size,max_size=size)
    features=model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor=FastRCNNPredictor(features,classes+1)
    return model

class ProposalRefiner(nn.Module):
    """Add YOLO proposals to Faster R-CNN's RPN, then refine with its trained ROI heads."""
    def __init__(self,detector):super().__init__();self.detector=detector
    def forward(self, image:Tensor, proposals:Tensor)->Tensor:
        height,width=image.shape[2],image.shape[3]
        inputs,_=self.detector.transform([image[0]],None)
        features=self.detector.backbone(inputs.tensors)
        rpn,_=self.detector.rpn(inputs,features,None)
        if proposals.shape[0]>0:
            boxes=proposals[:,:4].clone()
            boxes[:,0::2]*=float(inputs.image_sizes[0][1])/float(width)
            boxes[:,1::2]*=float(inputs.image_sizes[0][0])/float(height)
            rpn[0]=torch.cat([rpn[0],boxes],dim=0)
        detections,_=self.detector.roi_heads(features,rpn,inputs.image_sizes,None)
        detections=self.detector.transform.postprocess(detections,inputs.image_sizes,[(height,width)])
        result=detections[0]
        return torch.cat([result['boxes'],result['scores'].unsqueeze(1),(result['labels']-1).to(image.dtype).unsqueeze(1)],dim=1)

class YoloAdapter(nn.Module):
    """Decode the official YOLOv5 exported raw predictions and apply class-aware NMS."""
    def __init__(self,raw,threshold=.05,iou=.45):
        super().__init__();self.raw=raw;self.threshold=threshold;self.iou=iou
    def forward(self,image:Tensor)->Tensor:
        output=self.raw(image)
        if isinstance(output,tuple): pred=output[0][0]
        else: pred=output[0]
        scores,labels=(pred[:,5:]*pred[:,4:5]).max(dim=1)
        keep=scores>=self.threshold;pred=pred[keep];scores=scores[keep];labels=labels[keep]
        xy=pred[:,:2];wh=pred[:,2:4]
        boxes=torch.cat([xy-wh/2,xy+wh/2],dim=1)
        boxes[:,0::2]=boxes[:,0::2].clamp(0,image.shape[3]);boxes[:,1::2]=boxes[:,1::2].clamp(0,image.shape[2])
        valid=(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1]);boxes=boxes[valid];scores=scores[valid];labels=labels[valid]
        selected=batched_nms(boxes,scores,labels,self.iou)[:300]
        return torch.cat([boxes[selected],scores[selected,None],labels[selected,None].to(image.dtype)],dim=1)

class BinaryClassifier(nn.Module):
    """Image features plus per-lesion confidence summaries; estimates abnormality."""
    def __init__(self,classes,pretrained=False):
        super().__init__();self.classes=classes
        self.encoder=resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.encoder.fc=nn.Identity();self.head=nn.Linear(512+classes,1)
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
    def forward(self,image:Tensor,boxes:Tensor)->Tensor:
        scores=torch.zeros((1,self.classes),dtype=image.dtype,device=image.device)
        for cls in range(self.classes):
            matching=boxes[boxes[:,5]==cls,4]
            if matching.numel()>0:scores[0,cls]=matching.max()
        image_features=self.encoder((image-self.mean)/self.std)
        return self.head(torch.cat([image_features,scores],dim=1)).reshape(())

class ProbabilityClassifier(nn.Module):
    def __init__(self,classifier):super().__init__();self.classifier=classifier
    def forward(self,image:Tensor,boxes:Tensor)->Tensor:
        return torch.sigmoid(self.classifier(image,boxes))
