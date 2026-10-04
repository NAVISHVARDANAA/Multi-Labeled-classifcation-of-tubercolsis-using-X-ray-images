"""Convert a reviewed annotation manifest to a patient-separated YOLO dataset."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image, ImageOps

def split_group(patient, seed):
    value = int(hashlib.sha256(f'{seed}:{patient}'.encode()).hexdigest()[:8], 16) / 2**32
    return 'train' if value < .7 else 'val' if value < .85 else 'test'

def open_radiograph(path):
    if path.suffix.lower() in {'.dcm', '.dicom'}:
        import pydicom
        from pydicom.pixels import apply_modality_lut, apply_voi_lut
        ds = pydicom.dcmread(path)
        arr = np.asarray(apply_voi_lut(apply_modality_lut(ds.pixel_array, ds), ds), dtype=float)
        if arr.ndim != 2:
            raise ValueError('Only single-frame grayscale DICOM is supported.')
        if not np.isfinite(arr).all():
            raise ValueError('DICOM contains non-finite pixels.')
        low, high = arr.min(), arr.max()
        arr = (arr-low)/(high-low) if high > low else np.zeros_like(arr)
        if ds.PhotometricInterpretation == 'MONOCHROME1': arr = 1-arr
        return Image.fromarray(np.round(arr*255).astype('uint8'))
    # Do not rotate annotated images: boxes are in the original pixel space.
    with Image.open(path) as im:
        if im.getexif().get(274, 1) != 1:
            raise ValueError('Remove EXIF rotation and transform annotations before preparation.')
        return im.convert('L')

def prepare(manifest, labels_path, output, size=640, seed=42):
    labels = json.loads(Path(labels_path).read_text())
    if not isinstance(labels,list) or not labels or len(set(labels)) != len(labels):
        raise ValueError('labels.json must contain unique lesion names.')
    manifest = Path(manifest).resolve(); output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Output directory must be empty to prevent mixed splits.')
    with manifest.open() as source:rows = list(csv.DictReader(source))
    grouped = defaultdict(list)
    seen_images = set(); seen_pixels = {}
    records = []; split_counts = defaultdict(lambda: [0,0])
    for row in rows:
        for key in ['image_id','patient_id','source','path','boxes']:
            if not row.get(key): raise ValueError(f'Missing {key} in manifest.')
        if row['image_id'] in seen_images: raise ValueError('Duplicate image_id in manifest.')
        seen_images.add(row['image_id'])
        # Patient IDs must be globally consistent across sources.
        grouped[row['patient_id']].append(row)
    for patient, patient_rows in grouped.items():
        split = split_group(patient,seed)
        for row in patient_rows:
            path = Path(row['path']); path = path if path.is_absolute() else manifest.parent/path
            image = open_radiograph(path)
            digest = hashlib.sha256(image.tobytes()+str(image.size).encode()).hexdigest()
            if digest in seen_pixels:
                raise ValueError(f'Duplicate decoded image: {row["image_id"]} and {seen_pixels[digest]}. Deduplicate before splitting.')
            seen_pixels[digest] = row['image_id']
            scale = min(size/image.width,size/image.height)
            w,h = round(image.width*scale),round(image.height*scale)
            sx,sy = w/image.width,h/image.height; px,py=(size-w)//2,(size-h)//2
            prepared = Image.new('L',(size,size));prepared.paste(image.resize((w,h),Image.Resampling.BILINEAR),(px,py))
            boxes = json.loads(row['boxes']); transformed=[]; yolo=[]
            for box in boxes:
                cls = box['class_id'];x1,y1,x2,y2=box['box']
                if not isinstance(cls,int) or not 0<=cls<len(labels):raise ValueError('Invalid class_id.')
                if not (0<=x1<x2<=image.width and 0<=y1<y2<=image.height):raise ValueError('Invalid bounding box.')
                a,b,c,d=x1*sx+px,y1*sy+py,x2*sx+px,y2*sy+py
                transformed.append({'class_id':cls,'box':[a,b,c,d]})
                yolo.append(f'{cls} {(a+c)/2/size:.8f} {(b+d)/2/size:.8f} {(c-a)/size:.8f} {(d-b)/size:.8f}')
            # Hash filenames avoid path traversal and exposing identifiers.
            name=hashlib.sha256(row['image_id'].encode()).hexdigest()
            image_dir=output/'images'/split;label_dir=output/'labels'/split
            image_dir.mkdir(parents=True,exist_ok=True);label_dir.mkdir(parents=True,exist_ok=True)
            prepared.save(image_dir/f'{name}.png');(label_dir/f'{name}.txt').write_text('\n'.join(yolo))
            records.append({'image':f'images/{split}/{name}.png','patient_group':hashlib.sha256(patient.encode()).hexdigest(),
                            'source':row['source'],'split':split,'boxes':transformed,'abnormal':int(bool(boxes))})
            split_counts[split][int(bool(boxes))]+=1
    if any(min(split_counts[s])==0 for s in ['train','val','test']):
        raise ValueError('Every split must contain normal and abnormal samples. Increase data or revise the seed before training; do not tune against test results.')
    output.mkdir(parents=True,exist_ok=True)
    (output/'manifest.json').write_text(json.dumps(records,indent=2))
    (output/'dataset.json').write_text(json.dumps({'labels':labels,'input_size':size,'seed':seed,'equalize':False,'task':'normal_abnormal','counts':dict(split_counts)},indent=2))
    import yaml
    (output/'dataset.yaml').write_text(yaml.safe_dump({'path':str(output),'train':'images/train','val':'images/val','test':'images/test','names':labels}))
    return dict(split_counts)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--labels',required=True);p.add_argument('--output',required=True);p.add_argument('--size',type=int,default=640);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
    if a.size<64 or a.size>2048: p.error('size must be 64–2048')
    print(prepare(a.manifest,a.labels,a.output,a.size,a.seed))
