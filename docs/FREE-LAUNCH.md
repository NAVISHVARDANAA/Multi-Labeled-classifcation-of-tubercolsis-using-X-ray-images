# Free research preview

The zero-additional-hosting-cost version runs the trained binary model on the user's device. The existing website serves static model and runtime assets. No new cloud inference account, paid instance, GPU service or automatic retraining is configured.

## Use

1. Open the website in a modern browser and choose a de-identified PNG or JPEG.
2. Confirm research-only use and select **Analyze on this device**.
3. First use downloads about 55 MB of model/runtime assets. Subsequent use can reuse those cached files. Browser storage may be evicted, so offline availability is conditional on the cache remaining present.
4. Export the research JSON report if desired. No source image, filename or model input is uploaded by the default on-device feature.

Android users can use the installable website or the testing APK from the Android workflow artifact. iPhone users can open the website in Safari and use **Share → Add to Home Screen**. Neither installation route is a Play Store or App Store publication. Standard store developer accounts have fees; no store account purchase or submission is performed.

## Rebuild from Git

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r ml/browser-requirements.txt
python scripts/build-browser-model.py
npm ci
npm run test:web
npm run build
npx cap sync
```

`research-model/tb-head.json` contains the learned scaling/head tensors extracted from the original evaluated package. The builder obtains the exact official ImageNet backbone, verifies every backbone tensor digest, reconstructs the model and checks ONNX numerical parity. Model assets are split into files under 25 MiB for static hosting. The browser verifies each part and the complete ONNX digest, then runs single-threaded WASM inside a Web Worker. Preprocessing is independent from the inspection/export controls.

CI rebuilds model assets, checks preprocessing against original Pillow pixel hashes, runs existing Python tests and builds the web app. Android PR checks produce a debug-signed testing APK with model/runtime assets bundled. iOS simulator builds remain manual and do not provide a signed device app.

## Research limits

The exported model is the separate frozen-ResNet18/logistic-head TB-labelled versus normal baseline. It is not the paper's full YOLO/Faster R-CNN pipeline. The original 99.05% result is an image-level dataset evaluation with source confounding and no verified patient mapping; it does not establish clinical diagnostic accuracy. Scores are uncalibrated. No automatic self-training occurs from user images.

The prior browser file-picker/inference QA was interrupted by automatic approval review reporting a usage-limit failure. The interface was observed, but that end-to-end browser inference path and physical-device behaviour must not be described as verified. Model export, preprocessing and WASM engine checks are separate evidence.

## Source and permissions

The existing dataset attribution and terms in `DATASETS.md` and `docs/TB-BASELINE.md` remain applicable. ONNX Runtime is distributed under its MIT license; retain its upstream notices. Torchvision's code and pretrained-weight terms apply independently. Model assets contain no selected user images.
