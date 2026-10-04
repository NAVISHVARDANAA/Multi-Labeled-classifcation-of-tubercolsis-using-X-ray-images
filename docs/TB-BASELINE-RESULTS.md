# TB-label binary research results — 4 October 2026

A real public-data baseline was trained using frozen ImageNet ResNet18 features and a supervised standardized L2 logistic head. The backbone was not fine-tuned. This does not train the paper’s multi-label detector pipeline.

| Metric | Primary classifier | Separate NLM-source challenge classifier |
| --- | ---: | ---: |
| Accuracy | 99.05% | 97.11% |
| Sensitivity | 97.84% | 95.63% |
| Specificity | 99.29% | 98.52% |
| Precision | 96.45% | 98.41% |
| F1 | 97.14% | 97.00% |
| AUROC | 0.9988 | 0.9946 |
| Test images | 839 | 795 |
| False negatives | 3 | 17 |
| False positives | 5 | 6 |

Primary test confusion counts: TN 695, FP 5, FN 3, TP 136. Test set: 700 normal, 139 TB-labelled images. Always-normal accuracy is 83.43%. Accuracy’s image-level Wilson 95% interval is 98.13%–99.52%, under an image-independence assumption.

The archive had 4,200 images; six exact duplicates were removed, leaving 4,194. Perceptual grouping produced 3,348 components. Primary split: 2,684 training, 671 validation, 839 test images. Scaling and head fitting used training only. Regularization C=1 and threshold 0.1281167141 were chosen using validation only.

The second classifier was trained with every NLM-source image held out, and used different train/validation data. Its 97.11% accuracy is not an external evaluation of the exported primary classifier. It was tested on 795 deduplicated NLM images (406 normal, 389 TB-labelled).

No verified patient IDs are provided by the archive. Repeated patients across splits cannot be ruled out. Perceptual hashes do not capture all transformed duplicates. Class and source are confounded in the collection. These results measure dataset-label prediction, not clinical disease diagnosis; scores are uncalibrated. A patient-separated external study remains necessary.

Every primary test image was re-run through the exported TorchScript package. Its largest score difference from the evaluated classifier was 4.41e-7, with identical decisions. The local prediction command also passed. All 19 software tests passed locally (15 ML/API/baseline and four core tests).

[Full machine-readable evaluation](../reports/tb-baseline-20261004/evaluation.json) records model/archive hashes, candidates, subgroups and runtime versions. [Protocol and reproduction](TB-BASELINE.md). The separate delivered model ZIP contains weights, configuration, split membership, predictions, checksums and a model card. Patient images and weights are excluded from Git.

Archive SHA-256: `8f0964296531f2a88b84b8df0ab97d4bb7eb72b74a86291d2515529e68302489`

Model SHA-256: `e9bf5e07306cfd50866454ac1406d815e6a23633cd71e135748bb28f3626a171`
