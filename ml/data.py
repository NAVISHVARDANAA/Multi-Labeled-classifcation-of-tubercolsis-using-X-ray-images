import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image

def records(folder,split):
    root=Path(folder);meta=json.loads((root/'dataset.json').read_text())
    entries=[r for r in json.loads((root/'manifest.json').read_text()) if r['split']==split]
    return root,meta,entries

def tensor_for(root,record):
    with Image.open(root/record['image']) as im:
        arr=np.asarray(im.convert('RGB'),dtype=np.float32).copy()/255
    return torch.from_numpy(arr).permute(2,0,1)

def target_for(record,device):
    return {'boxes':torch.tensor([b['box'] for b in record['boxes']],dtype=torch.float32,device=device).reshape(-1,4),
            'labels':torch.tensor([b['class_id']+1 for b in record['boxes']],dtype=torch.int64,device=device)}
