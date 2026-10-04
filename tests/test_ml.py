import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from PIL import Image
from ml.models import YoloAdapter,ProposalRefiner,make_detector,BinaryClassifier,ProbabilityClassifier
from ml.evaluate import detection_ap
from ml.prepare import split_group,prepare

class RawYolo(nn.Module):
    def forward(self,image):
        return torch.tensor([[[20.,20.,10.,10.,.9,.9],[20.,20.,10.,10.,.8,.9]]])

class MLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_yolo_decode_nms_and_serialization(self):
        scripted=torch.jit.script(YoloAdapter(torch.jit.script(RawYolo())))
        buffer=io.BytesIO();torch.jit.save(scripted,buffer);buffer.seek(0)
        output=torch.jit.load(buffer)(torch.zeros(1,3,64,64))
        self.assertEqual(tuple(output.shape),(1,6));self.assertAlmostEqual(float(output[0,4]),.81,places=5)
        self.assertEqual(output[0,:4].tolist(),[15.,15.,25.,25.])

    def test_real_refiner_scripted_with_external_proposal(self):
        model=make_detector(2,64,False).eval();module=torch.jit.script(ProposalRefiner(model))
        with torch.inference_mode():output=module(torch.rand(1,3,64,64),torch.tensor([[10.,10.,30.,30.,.8,0.]]))
        self.assertEqual(output.shape[1],6);self.assertTrue(torch.isfinite(output).all())

    def test_classifier_script_and_training_gradient(self):
        model=BinaryClassifier(2).train();image=torch.rand(1,3,64,64);boxes=torch.tensor([[10.,10.,30.,30.,.8,1.]])
        torch.nn.functional.binary_cross_entropy_with_logits(model(image,boxes),torch.tensor(1.)).backward()
        self.assertIsNotNone(model.head.weight.grad)
        exported=torch.jit.script(ProbabilityClassifier(model.eval()))
        self.assertTrue(0<=float(exported(image,boxes))<=1)

    def test_patient_groups_consistent(self):
        self.assertEqual(split_group('patient-1',42),split_group('patient-1',42))

    def test_detection_ap_counts_misses(self):
        truth=[[{'class_id':0,'box':[0,0,10,10]}],[{'class_id':0,'box':[0,0,10,10]}]]
        predicted=[[[0,0,10,10,.9,0]],[]]
        self.assertEqual(detection_ap(predicted,truth,1)['mean_ap'],.5)

    def test_prepare_keeps_normal_and_transforms_boxes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);rows=[]
            for split in ['train','val','test']:
                patients=[f'{split}-{i}' for i in range(100) if split_group(f'{split}-{i}',42)==split][:2]
                for label,patient in enumerate(patients):
                    filename=f'{patient}.png';Image.new('L',(100,50),10+len(rows)*15).save(root/filename)
                    boxes=[{'class_id':0,'box':[0,0,100,50]}] if label else []
                    rows.append({'image_id':patient,'patient_id':patient,'source':'fixture','path':filename,'boxes':json.dumps(boxes)})
            with (root/'manifest.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            (root/'labels.json').write_text('["opacity"]')
            counts=prepare(root/'manifest.csv',root/'labels.json',root/'prepared',64)
            self.assertEqual(counts,{'train':[1,1],'val':[1,1],'test':[1,1]})
            records=json.loads((root/'prepared/manifest.json').read_text())
            self.assertEqual(next(r['boxes'][0]['box'] for r in records if r['abnormal']),[0.,16.,64.,48.])

if __name__=='__main__':unittest.main()
