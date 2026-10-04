"""Explicit exported-model contract; never substitute synthetic predictions."""
import json
from pathlib import Path
import numpy as np
from functools import lru_cache

@lru_cache(maxsize=3)
def load_model(path,mtime):
    import torch
    return torch.jit.load(path,map_location='cpu').eval()

STAGES = ['yolov5', 'faster_rcnn', 'classifier']

def model_status(folder):
    folder = Path(folder)
    return {stage: (folder / f'{stage}.torchscript').is_file() for stage in STAGES}

def validate_boxes(rows, size, labels, threshold):
    array = np.asarray(rows, dtype=float)
    if array.size == 0:
        return []
    if array.ndim != 2 or array.shape[1] != 6 or not np.isfinite(array).all():
        raise ValueError('Detector output must be finite Nx6 [x1,y1,x2,y2,score,class] rows.')
    boxes = []
    for x1, y1, x2, y2, score, cls in array:
        if not 0 <= score <= 1 or cls != int(cls) or not 0 <= cls < len(labels):
            raise ValueError('Invalid detector confidence or class ID.')
        if not (0 <= x1 < x2 <= size and 0 <= y1 < y2 <= size):
            raise ValueError('Detector coordinates are outside the preprocessed image.')
        if score >= threshold:
            boxes.append({'box': [float(x1), float(y1), float(x2), float(y2)],
                          'confidence': float(score), 'label': labels[int(cls)]})
    return boxes

def run_pipeline(image, folder, threshold=0.5):
    folder = Path(folder)
    if not all(model_status(folder).values()):
        raise ValueError('All three trained models are required. No prediction was generated.')
    import torch
    config = json.loads((folder / 'config.json').read_text())
    if config['input_size'] != image.width or image.width != image.height:
        raise ValueError('Configured model input size does not match the prepared image.')
    labels = config['lesion_labels']
    if not labels or len(set(labels)) != len(labels):
        raise ValueError('Lesion labels must be a nonempty list of unique names.')
    tensor = torch.from_numpy(np.asarray(image.convert('RGB'), dtype=np.float32).copy())
    tensor = tensor.permute(2, 0, 1).unsqueeze(0) / 255.0
    with torch.inference_mode():
        yolo_path=folder/'yolov5.torchscript'
        yolo = load_model(str(yolo_path),yolo_path.stat().st_mtime_ns)
        proposals = yolo(tensor)
        initial = validate_boxes(proposals.detach().cpu().numpy(), image.width, labels, threshold)
        # The refinement wrapper receives the image AND YOLO proposals.
        refiner_path=folder/'faster_rcnn.torchscript'
        refined = load_model(str(refiner_path),refiner_path.stat().st_mtime_ns)(tensor, proposals)
        lesions = validate_boxes(refined.detach().cpu().numpy(), image.width, labels, threshold)
        classifier_path=folder/'classifier.torchscript'
        output = load_model(str(classifier_path),classifier_path.stat().st_mtime_ns)(tensor, refined)
        if output.numel() != 1:
            raise ValueError('Classifier must return one abnormality probability.')
        probability = float(output.item())
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('Classifier must return a finite probability in [0,1].')
    cutoff = float(config['classification_threshold'])
    if not 0 < cutoff < 1:
        raise ValueError('Classification threshold must be between zero and one.')
    return {'status': 'research_prediction', 'classification': 'abnormal' if probability >= cutoff else 'normal',
            'abnormal_probability': probability, 'classification_threshold': cutoff,
            'yolo_proposals': initial, 'lesions': lesions,
            'model_version': config['model_version'],
            'notice': 'Research only. Normal/abnormal is not a tuberculosis diagnosis.'}
