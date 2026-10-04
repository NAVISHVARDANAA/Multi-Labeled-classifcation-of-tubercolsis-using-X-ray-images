# CXR Research Lab

A runnable research application implementing the flow in **Multi-Label Classification For Diagnosis Of Tuberculosis From Chest X-Ray Images**, by Navish Vardanaa S, Devi N, Monish Murale, Rahul Prasanth K and Nilesh D.

## Run

Python 3.11 or 3.12 recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Windows activation: `.venv\Scripts\activate`. Open the local URL printed by Streamlit. For Codespaces, forward port 8501 privately.

## What works now

- PNG/JPEG upload with byte, format and pixel limits; EXIF orientation handling.
- Grayscale inspection, optional histogram equalization, aspect-preserving resize/padding.
- Intensity histogram, descriptive statistics, image-quality prompt.
- Prepared-image download and JSON research report.
- Explicit availability for all three model stages; predictions disabled until weights exist.
- Detection overlay and multi-label lesion table when compatible trained models are installed.
- Results clear whenever the image or preprocessing/threshold settings change.

Images are processed in server memory and are not written to disk by this app. Do not upload identifiable patient images. Hosting providers may have their own logs/session behavior. Authentication and clinical deployment are outside this version.

## Install trained models

```bash
pip install -r requirements-models.txt
```

Place trusted, locally exported `yolov5.torchscript`, `faster_rcnn.torchscript`, and `classifier.torchscript` in `models/`. Copy `models/config.example.json` to `models/config.json` and set the actual labels, input size, transform, model version and validated classification threshold.

These must be **custom TorchScript wrappers**, not arbitrary raw YOLOv5 `.pt` or torchvision state dictionaries. The paper does not define executable weight compatibility. Export wrappers from the original training code using this contract:

| Stage | Inputs | Output |
| --- | --- | --- |
| YOLOv5 wrapper | Float RGB tensor `[1,3,S,S]`, values 0–1 | Post-NMS tensor `[N,6]`: x1,y1,x2,y2,score,class |
| Faster R-CNN refinement wrapper | Image tensor and YOLO proposal tensor | Refined post-NMS tensor `[M,6]` |
| Binary classifier wrapper | Image tensor and refined detection tensor | One probability of **abnormality**, not a logit |

Coordinates are in the padded image pixel space; labels are zero-indexed from config. Empty detections use `[0,6]`. Wrappers must implement training-matched normalization internally. The refinement model is independent and must explicitly consume proposals; passing YOLO weights into Faster R-CNN is not a valid weight conversion. Only load trusted model files. CPU inference is the default.

No fake lesion detections, random confidence, or synthetic diagnosis is shown. No trained weights, dataset, segmentation network, reinforcement-learning stage or training algorithm is supplied by the document. These are not silently claimed as implemented. The app does not validate whether a uploaded photograph is actually a chest radiograph.

## Scientific scope

The paper reports 86% accuracy, but lacks the original weights, split identifiers and reproducible evaluation assets. It also has inconsistent latency statements, and an assertion of no false positives/negatives that requires supporting results. This application does not claim those figures. Lesion findings and normal/abnormal classification do not independently establish tuberculosis.

Before evaluating a model: recover dataset permission and label definitions; keep normal examples; split by patient before augmentation; preserve a held-out test set; report per-label precision/recall/F1/AP, classification sensitivity/specificity/AUROC and uncertainty; measure latency on named hardware. Lung segmentation is mentioned in the abstract but cannot be reconstructed without its weights and training details.

## Verify

```bash
python -m unittest discover -s tests -v
```

This release is a research application and model integration scaffold, not a trained diagnostic system.
