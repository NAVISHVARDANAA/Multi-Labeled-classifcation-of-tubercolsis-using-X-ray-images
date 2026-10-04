# Software verification — 4 October 2026

- Nine ML/API tests passed, including TorchScript/NMS, actual Faster R-CNN ROI refinement, classifier gradients, patient grouping, box transformation and authentication/missing-model behavior.
- Four image/pipeline core tests passed.
- Synthetic integration exercised patient-separated preparation, one epoch of Faster R-CNN training, one epoch of classifier training, model export, validation/test evaluation and final pipeline inference. Temporary fixtures/weights were deleted; their metrics are not medical results.
- Official YOLOv5 v7.0 model raw export was traced and passed through the adapter with the expected Nx6 output contract. This verified export compatibility, not training accuracy.
- Vite production build passed; Android and iOS assets/plugins synchronized successfully.

- GitHub source commit `9589dca2b322d0fccc5e4dd56968590f81cf24fc` contains all 120 tracked files, with blob hashes and file modes matching the verified local source.
- [GitHub Actions run 37202481534](https://github.com/NAVISHVARDANAA/Multi-Labeled-classifcation-of-tubercolsis-using-X-ray-images/actions/runs/37202481534) passed both jobs: web production build/Android asset sync and all 13 Python tests.

Not verified: training on authorized patient data, external/clinical validation, Docker runtime build, native device behavior, signed mobile releases, and the manual Android/iOS native build workflows.
