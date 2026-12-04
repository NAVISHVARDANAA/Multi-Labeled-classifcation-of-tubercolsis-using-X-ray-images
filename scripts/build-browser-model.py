"""Export the evaluated binary research model for free on-device inference."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

ROOT=Path(__file__).resolve().parents[1]
SOURCE_SHA='e9bf5e07306cfd50866454ac1406d815e6a23633cd71e135748bb28f3626a171'
HEAD=ROOT/'research-model/tb-head.json'

def sha(data):return hashlib.sha256(data).hexdigest()

def backbone_digest(state):
    h=hashlib.sha256()
    for name,value in sorted(state.items()):
        value=value.detach().cpu().contiguous()
        h.update((name+'\0'+str(value.dtype)+'\0'+str(list(value.shape))+'\0').encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()

class BrowserModel(nn.Module):
    def __init__(self,backbone,head):
        super().__init__();self.backbone=backbone
        for key in ['mean','std','feature_mean','feature_scale']:
            self.register_buffer(key,torch.tensor(head['tensors'][key],dtype=torch.float32))
        self.head=nn.Linear(512,1)
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor(head['tensors']['head.weight'],dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(head['tensors']['head.bias'],dtype=torch.float32))
    def forward(self,image):
        features=self.backbone((image-self.mean)/self.std)
        return torch.sigmoid(self.head((features-self.feature_mean)/self.feature_scale)).flatten()

def build(output,original=None):
    torch.set_num_threads(2);torch.manual_seed(20261004);reference=None
    if original:
        model_path=original/'tb_binary_baseline.torchscript'
        if sha(model_path.read_bytes())!=SOURCE_SHA:raise ValueError('Original model digest mismatch.')
        config=json.loads((original/'model_config.json').read_text())
        report=json.loads((original/'evaluation.json').read_text())
        if config['threshold']!=report['test']['threshold'] or config['task']!='tb_dataset_label_vs_normal':
            raise ValueError('Original configuration and evaluation disagree.')
        reference=torch.jit.load(str(model_path)).eval();state=reference.state_dict()
        head={'task':config['task'],'source_model_sha256':SOURCE_SHA,'threshold':config['threshold'],
              'backbone':'ResNet18_IMAGENET1K_V1',
              'backbone_state_sha256':backbone_digest({k.removeprefix('backbone.'):v for k,v in state.items() if k.startswith('backbone.')}),
              'tensors':{k:state[k].tolist() for k in ['mean','std','feature_mean','feature_scale','head.weight','head.bias']}}
        HEAD.parent.mkdir(parents=True,exist_ok=True);HEAD.write_text(json.dumps(head,indent=2)+'\n')
    else:head=json.loads(HEAD.read_text())
    if head['source_model_sha256']!=SOURCE_SHA or head['task']!='tb_dataset_label_vs_normal':
        raise ValueError('Unsupported model provenance.')
    backbone=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1,progress=False)
    backbone.fc=nn.Identity();backbone.eval()
    if backbone_digest(backbone.state_dict())!=head['backbone_state_sha256']:
        raise ValueError('Backbone differs from evaluated model.')
    model=BrowserModel(backbone,head).eval()
    fixtures=[torch.zeros(1,3,224,224),torch.ones(1,3,224,224),
              torch.linspace(0,1,224).view(1,1,1,224).expand(1,3,224,224).contiguous()]
    fixtures += [torch.rand(1,3,224,224) for _ in range(5)]
    with torch.inference_mode():
        if reference:
            for image in fixtures:torch.testing.assert_close(model(image),reference(image),rtol=0,atol=1e-6)
    output.mkdir(parents=True,exist_ok=True);full=output/'model.onnx'
    torch.onnx.export(model,fixtures[0],str(full),input_names=['image'],output_names=['score'],
                      opset_version=17,do_constant_folding=True,dynamo=False)
    onnx.checker.check_model(onnx.load(str(full)))
    options=ort.SessionOptions();options.intra_op_num_threads=1
    session=ort.InferenceSession(str(full),sess_options=options,providers=['CPUExecutionProvider']);largest=0
    for image in fixtures:
        with torch.inference_mode():expected=model(image).numpy()
        actual=session.run(['score'],{'image':image.numpy()})[0]
        largest=max(largest,float(np.max(np.abs(expected-actual))))
        np.testing.assert_allclose(expected,actual,rtol=0,atol=1e-5)
    raw=full.read_bytes();parts=[]
    for offset in range(0,len(raw),16*1024*1024):
        chunk=raw[offset:offset+16*1024*1024];name=f'model.part{len(parts)+1}.bin'
        (output/name).write_bytes(chunk);parts.append({'file':name,'bytes':len(chunk),'sha256':sha(chunk)})
    manifest={'id':'tb-binary-research-v1','task':head['task'],'research_only':True,'clinical_validated':False,
              'source_model_sha256':SOURCE_SHA,'onnx_sha256':sha(raw),'bytes':len(raw),'parts':parts,
              'threshold':head['threshold'],'input_size':224,'preprocessing':'pillow-luma-bilinear-pad-v1',
              'onnx_export_parity_max_error':largest,'notice':'Uncalibrated dataset-label score. Not a clinical diagnosis.'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    artifacts=ROOT/'artifacts/browser-model';artifacts.mkdir(parents=True,exist_ok=True)
    full.replace(artifacts/'model.onnx')
    print(json.dumps({'onnx_bytes':len(raw),'parts':len(parts),'export_parity_max_error':largest,
                      'original_package_verified':reference is not None}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'public/models/tb-baseline')
    p.add_argument('--source-package',type=Path)
    a=p.parse_args();build(a.output,a.source_package)
