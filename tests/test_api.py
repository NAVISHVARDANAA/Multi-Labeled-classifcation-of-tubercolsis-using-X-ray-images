import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from fastapi.testclient import TestClient
from ml import api

class APITests(unittest.TestCase):
    def setUp(self):self.client=TestClient(api.app)
    def test_unauthenticated_rejected(self):
        with patch.object(api,'TOKEN','a'*32):self.assertEqual(self.client.get('/api/model-status').status_code,401)
    def test_model_missing_stops_inference(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(api,'MODEL_DIR',Path(folder)),patch.object(api,'TOKEN','a'*32):
            headers={'Authorization':'Bearer '+'a'*32}
            self.assertFalse(self.client.get('/api/model-status',headers=headers).json()['ready'])
            response=self.client.post('/api/analyze',headers=headers,content=b'invalid')
            self.assertEqual(response.status_code,503)
    def test_upload_and_prediction_route(self):
        stream=io.BytesIO();Image.new('L',(128,64),80).save(stream,'PNG')
        config={'input_size':64,'equalize':False}
        with patch.object(api,'TOKEN','a'*32),patch.object(api,'evaluated_configuration',return_value=config),patch.object(api,'run_pipeline',return_value={'classification':'abnormal','lesions':[]}):
            response=self.client.post('/api/analyze',headers={'Authorization':'Bearer '+'a'*32,'Content-Type':'image/png'},content=stream.getvalue())
            self.assertEqual(response.status_code,200);self.assertIn('prepared_image',response.json())

if __name__=='__main__':unittest.main()
