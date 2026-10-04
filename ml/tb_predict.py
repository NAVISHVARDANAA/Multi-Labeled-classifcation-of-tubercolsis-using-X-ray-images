"""Local inference for the separate binary research baseline; not a diagnosis."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from ml.tb_baseline import digest, preprocess


def predict(model_dir, image_path):
    config = json.loads((model_dir/'model_config.json').read_text())
    path = model_dir/'tb_binary_baseline.torchscript'
    if config.get('task') != 'tb_dataset_label_vs_normal' or config.get('clinical_validated') is not False:
        raise ValueError('Unsupported research model configuration.')
    if digest(path) != config['model_sha256']:
        raise ValueError('Model digest does not match evaluated package.')
    model = torch.jit.load(str(path), map_location='cpu').eval()
    with Image.open(image_path) as image:
        prepared = preprocess(image).unsqueeze(0)
    torch.set_num_threads(4)
    with torch.inference_mode():
        score = float(model(prepared).item())
    if not 0 <= score <= 1:
        raise ValueError('Invalid model score.')
    return {'task': config['task'], 'research_only': True, 'score': score,
            'threshold': config['threshold'],
            'predicted_dataset_label': 'TB-label' if score >= config['threshold'] else 'Normal-label',
            'notice': 'Uncalibrated dataset-label score. Not a clinical diagnosis.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--image', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(predict(a.models, a.image), indent=2))
