# CXR Research Lab

A web, Android and iOS **research application** based on the flow in *Multi-Label Classification For Diagnosis Of Tuberculosis From Chest X-Ray Images* by Navish Vardanaa S, Devi N, Monish Murale, Rahul Prasanth K and Nilesh D.

Implemented software flow:

**Dataset review → patient-separated preparation/EDA → YOLOv5 proposals → Faster R-CNN refinement → normal/abnormal classifier → validation threshold → held-out evaluation → authenticated inference → lesion overlay and research report.**

This is a new research baseline, not the original trained model or a clinically validated tuberculosis diagnosis product. No patient images, original 86% result or app-store release is included. The small learned binary head is tracked for reproducible export; full model binaries are generated during builds.

## Start the web app

Node.js 22+ and Python 3.11+ for the one-time model export:

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r ml/browser-requirements.txt
python scripts/build-browser-model.py
npm ci
npm run dev
```

The free version runs the trained binary research model on the device, using the same model on web, Android and iOS. See [free launch instructions](docs/FREE-LAUNCH.md). Initial use downloads about 55 MB; subsequent offline use depends on the model/runtime assets remaining cached. PNG/JPEG images are processed locally by default. Features include grayscale preview, intensity histogram, descriptive statistics, aspect-preserving padding, optional equalization, PNG/JSON exports and offline interface caching. The app does not automatically determine whether a selected file is a chest radiograph.

```bash
npm run build
npm run mobile:sync
```

`dist/` contains the website build. Android and iOS bundle the same interface locally. Native exports use the OS share sheet. The research API integration is disabled in ordinary builds; see the release guide to configure a private evaluated research service.

## Train and run the research pipeline

Follow [docs/TRAINING.md](docs/TRAINING.md) for reviewed dataset manifests, DICOM preparation, patient splits, all three training/export stages, evaluation and authenticated inference. Training is not run by ordinary CI. Kaggle sources and label/permission limitations are documented in [DATASETS.md](DATASETS.md).

The implementation keeps normal samples, detects exact pixel duplicates, validates bounding boxes, refines external YOLO proposals through trained Faster R-CNN ROI heads, and uses frozen detector outputs plus image features for classification. It selects a threshold on validation only and reports held-out classification and lesion detection metrics.

The inference service requires a private token and a research evaluation report whose weight hashes and preprocessing contract match the loaded files. Images stream in memory with a 20 MB limit; source images are not saved. A research evaluation report is not clinical validation and has no automatic minimum medical performance guarantee.

## Trained binary research baseline

A separate frozen-ResNet18/logistic-head classifier was trained on the public Kaggle TB-labelled versus normal collection on 4 October 2026. It achieved **99.05% image-level accuracy on 839 held-out images**. A second classifier with the NLM source fully held out achieved **97.11% on 795 images**; that second result does not evaluate the exported primary model. The collection has source/class confounding and no verified patient mapping, so these are research results, not clinical accuracy.

See [the training protocol](docs/TB-BASELINE.md) and [results](docs/TB-BASELINE-RESULTS.md). Trained weights are supplied separately in the delivered research package; binaries and X-ray images are excluded from Git. The binary model is separate from the lesion-pipeline API. The free public app now runs its ONNX export locally through WASM, without a paid inference server.

## Mobile projects

```bash
npm run android
npm run ios
```

Android requires Android Studio, SDK 36 and a compatible JDK. iOS requires macOS/Xcode and your signing team. Manual GitHub workflows produce a testing APK and an unsigned simulator app. Signed store releases, on-device verification and store submission remain separate work; see [docs/RELEASE.md](docs/RELEASE.md).

## Validate software

Python 3.11 recommended:

```bash
pip install -r ml/requirements.txt httpx
python -m unittest discover -s tests -v
PYTHONPATH=research-backend python -m unittest discover -s research-backend/tests -v
python scripts/smoke-flow.py
```

The smoke flow creates **synthetic test images** and temporary models, exercises preparation, training, export, evaluation and inference, then deletes its artifacts. Its output is software verification, not medical performance evidence. It uses a synthetic YOLO fixture; upstream YOLO training is a separate stage using the pinned official checkout.

## Git and privacy

Source excludes patient datasets, model binaries, secrets and signing keys. [docs/GIT-IMPORT.md](docs/GIT-IMPORT.md) explains cloning the published GitHub repository and using the earlier Git bundle as an offline snapshot.

The public preview processes images on the device. A configured research server receives images only after explicit consent. Use de-identified images and remove identifying information burned into pixels; automatic de-identification is not provided. No clinical diagnosis or treatment decision should be based on this software.
