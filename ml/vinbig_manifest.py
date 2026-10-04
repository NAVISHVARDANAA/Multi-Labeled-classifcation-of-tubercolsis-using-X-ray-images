"""Import VinBigData annotations after dataset terms and patient IDs are resolved."""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict

LABELS=['Aortic enlargement','Atelectasis','Calcification','Cardiomegaly','Consolidation','ILD','Infiltration','Lung Opacity','Nodule/Mass','Other lesion','Pleural effusion','Pleural thickening','Pneumothorax','Pulmonary fibrosis']

def convert(annotation_csv, patient_csv, image_dir, output):
    with open(patient_csv) as source:patients={r['image_id']:r['patient_id'] for r in csv.DictReader(source)}
    groups=defaultdict(list)
    with open(annotation_csv) as source:
        for row in csv.DictReader(source): groups[row['image_id']].append(row)
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['image_id','patient_id','source','path','boxes']);writer.writeheader()
        for image_id,rows in groups.items():
            if not patients.get(image_id):raise ValueError(f'Missing verified patient ID for {image_id}.')
            # Explicit reproducible baseline: one reader per image, not a clinical consensus.
            reader=min(r['rad_id'] for r in rows);rows=[r for r in rows if r['rad_id']==reader]
            boxes=[]
            for r in rows:
                cls=int(r['class_id'])
                if cls==14:continue
                boxes.append({'class_id':cls,'box':[float(r[k]) for k in ['x_min','y_min','x_max','y_max']]})
            writer.writerow({'image_id':image_id,'patient_id':patients[image_id],'source':'vinbigdata',
                             'path':str((Path(image_dir)/f'{image_id}.dicom').resolve()),'boxes':json.dumps(boxes)})
    output.with_suffix('.labels.json').write_text(json.dumps(LABELS,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--annotations',required=True);p.add_argument('--patients',required=True);p.add_argument('--images',required=True);p.add_argument('--output',required=True);a=p.parse_args();convert(a.annotations,a.patients,a.images,a.output)
