# Run the paper's research flow

Implemented flow: reviewed lesion dataset → patient-separated preparation → YOLOv5 → Faster R-CNN trained ROI refinement → image-and-lesion normal/abnormal classifier → validation threshold → held-out evaluation → authenticated research inference → UI overlay and JSON export.

This is a new, explicit baseline implementation of the paper's architecture. It does not recover the authors' original weights, dataset, segmentation model, reinforcement learning method or results.

## 1. Install

Use Python 3.11 and Node.js 22+. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r ml/requirements.txt
npm ci
npm run build
```

For CPU environments, install the pinned torch/torchvision wheels from `https://download.pytorch.org/whl/cpu` before installing the remaining requirements. Windows activation is `.venv\Scripts\activate`.

## 2. Obtain and review data

Use the dataset sources in `DATASETS.md`. Download through your own Kaggle account after reviewing applicable terms; no account or terms are accepted by this code. The full lesion pipeline needs bounding boxes. The TB/normal dataset alone is insufficient.

Prepare a CSV with one row per image:

| Column | Meaning |
| --- | --- |
| image_id | Unique image identifier |
| patient_id | Verified patient identifier, consistent across all sources |
| source | Source dataset/site |
| path | PNG/JPEG/DICOM path, relative to CSV or absolute |
| boxes | JSON array of `{"class_id":0,"box":[x1,y1,x2,y2]}`; `[]` for no finding |

Do not fabricate patient identity from an image filename. If the dataset lacks a reliable patient mapping, obtain it from the source or explicitly conduct only a limited image-level study; this preparation tool deliberately requires the patient mapping. Inspect for near duplicates in addition to the automated exact pixel duplicate check.

For VinBigData, provide a verified CSV containing `image_id,patient_id`. The importer selects the first radiologist ID for each image as a documented reproducible annotation baseline, **not** adjudicated clinical consensus. Review this choice with a domain expert.

```bash
python -m ml.vinbig_manifest --annotations data/train.csv --patients data/patients.csv --images data/train --output data/reviewed.csv
python -m ml.prepare --manifest data/reviewed.csv --labels data/reviewed.labels.json --output data/prepared --size 640
```

Image IDs and patient grouping are hashed in prepared output. Normal images remain in every split with empty detection label files. DICOM handling includes modality/VOI LUT and MONOCHROME1 inversion, but supports only single-frame grayscale; compressed DICOM may require a separate decoder. Confirm consistent windowing and de-identification for the actual dataset.

## 3. Train and export

Use a trusted official YOLOv5 v7.0 checkout pinned to `915bbf294bb74c859f0b41f1c23bc395014ea679`. Its upstream license and all data terms apply independently of this project's code. The training runner verifies the commit. Third-party code is not vendored.

```bash
git clone --branch v7.0 --depth 1 https://github.com/ultralytics/yolov5.git vendor/yolov5
pip install -r vendor/yolov5/requirements.txt "setuptools<81"
python scripts/train-flow.py --dataset data/prepared --yolov5 vendor/yolov5 --output artifacts/models --epochs 30 --device cpu
```

For GPU training, use `--device cuda:0` for PyTorch; the runner translates that to `0` for YOLOv5. Choose an epoch budget before looking at test results. For a separate YOLO environment, pass `--yolo-python /absolute/path/to/its/python`; all other stages use the current interpreter. `--pretrained` initializes the Faster R-CNN and classifier from torchvision weights and requires their download; YOLO starts from scratch.

The pinned legacy YOLO exporter loads only the checkpoint produced by this training run with its required legacy deserialization setting. Never use untrusted checkpoints. The application itself loads locally trusted TorchScript packages, not uploaded model files.

Individual stages can be rerun:

```bash
python -m ml.train export-yolo --raw-yolo artifacts/models/yolo-run/lesions/weights/best.torchscript --output artifacts/models/yolov5.torchscript
python -m ml.train refiner --dataset data/prepared --output artifacts/models --epochs 30 --device cpu
python -m ml.train classifier --dataset data/prepared --output artifacts/models --epochs 30 --device cpu
python -m ml.evaluate --dataset data/prepared --models artifacts/models
```

The classifier uses frozen detector outputs plus ResNet image features. The validation split selects the normal/abnormal threshold; the test split does not select it. Reports include confusion counts, sensitivity, specificity, F1, AUROC, classification AP and per-class detection AP at IoU 0.5. Confidence intervals, external-site validation and clinical study design remain required for stronger claims. This does not train a confirmed-TB classifier.

## 4. Use the evaluated research service

```bash
export CXR_MODEL_DIR="$PWD/artifacts/models"
export CXR_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m uvicorn ml.api:app --host 127.0.0.1 --port 8000 --workers 1
```

Open `http://127.0.0.1:8000`. Enter your local token in the research analysis panel, select settings matching the model package, confirm de-identification/consent and run analysis. No token is built into the web app or saved to browser storage. The service streams the raw PNG/JPEG in memory with a 20 MB cap, checks evaluation/weight digests, and allows one inference at a time. It never persists the source image. Exported reports exclude pixels and source filenames.

`research_evaluated` means this code produced a held-out research report; it does **not** mean clinical validation, regulatory clearance or fitness for medical decisions. A poor model can still complete research evaluation, so the report needs human scientific review.

For private remote research hosting, add TLS, deployment access controls, monitoring and a documented health-data handling policy. Set explicit allowed origins rather than `*`. The public preview stays entirely local and has no diagnostic service attached.
