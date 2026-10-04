# Software verification — 4 October 2026

- Nine ML/API tests passed, including TorchScript/NMS, actual Faster R-CNN ROI refinement, classifier gradients, patient grouping, box transformation and authentication/missing-model behavior.
- Four image/pipeline core tests passed.
- Synthetic integration exercised patient-separated preparation, one epoch of Faster R-CNN training, one epoch of classifier training, model export, validation/test evaluation and final pipeline inference. Temporary fixtures/weights were deleted; their metrics are not medical results.
- Official YOLOv5 v7.0 model raw export was traced and passed through the adapter with the expected Nx6 output contract. This verified export compatibility, not training accuracy.
- Vite production build passed; Android and iOS assets/plugins synchronized successfully.

Not verified: training on authorized patient data, external/clinical validation, Docker runtime build, native device behavior, signed mobile releases and actual GitHub Actions runs. The CI files are prepared but cannot execute in an empty remote repository while writes are blocked.
