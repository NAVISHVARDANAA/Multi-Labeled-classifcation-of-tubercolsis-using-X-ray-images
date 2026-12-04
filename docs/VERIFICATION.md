# Software verification — 4 October 2026

- Nine ML/API tests passed, including TorchScript/NMS, actual Faster R-CNN ROI refinement, classifier gradients, patient grouping, box transformation and authentication/missing-model behavior.
- Four image/pipeline core tests passed.
- Synthetic integration exercised patient-separated preparation, one epoch of Faster R-CNN training, one epoch of classifier training, model export, validation/test evaluation and final pipeline inference. Temporary fixtures/weights were deleted; their metrics are not medical results.
- Official YOLOv5 v7.0 model raw export was traced and passed through the adapter with the expected Nx6 output contract. This verified export compatibility, not training accuracy.
- Vite production build passed; Android and iOS assets/plugins synchronized successfully.

- GitHub source commit `9589dca2b322d0fccc5e4dd56968590f81cf24fc` contains all 120 tracked files, with blob hashes and file modes matching the verified local source.
- [GitHub Actions run 37202481534](https://github.com/NAVISHVARDANAA/Multi-Labeled-classifcation-of-tubercolsis-using-X-ray-images/actions/runs/37202481534) passed both jobs: web production build/Android asset sync and all 13 Python tests.

- A separate TB-label binary baseline was trained on the real public Kaggle archive; [results](TB-BASELINE-RESULTS.md) document its image-level accuracy and limitations. The full paper pipeline remains separate and untrained on real lesion annotations.
- Six additional baseline tests passed locally; total local checks now include 19 tests. The binary package was verified on all 839 test images and through the local prediction command.

Not verified: real-data training of the full lesion pipeline, patient-separated or clinical validation, Docker runtime build, native device behavior, signed mobile releases, and the manual Android/iOS native build workflows.

## Free on-device export

- Nine JavaScript preprocessing/result tests pass, including byte-exact Pillow reference fixtures.
- The recovered original trained package and every frozen backbone tensor were verified before ONNX export. Native ONNX fixture differences were below 1e-5.
- The actual ONNX Runtime Web WASM engine was tested on eight input fixtures against the original TorchScript model; [report](../reports/browser-model-verification.json). This is numerical verification, not a browser UI test.
- The previous browser interface was inspected, but automatic approval review stopped the file-picker/inference test with a usage-limit error. End-to-end browser inference, mobile-device behaviour and offline behaviour remain unverified.
