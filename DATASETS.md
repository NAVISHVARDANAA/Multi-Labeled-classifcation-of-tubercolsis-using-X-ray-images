# Kaggle dataset candidates

Updated 4 October 2026. The public TB/normal archive was downloaded and used for a separate binary research baseline; see [the protocol](docs/TB-BASELINE.md) and [results](docs/TB-BASELINE-RESULTS.md). The full lesion pipeline remains untrained on real data.

| Dataset | Useful stage | Limitation |
| --- | --- | --- |
| [Tuberculosis (TB) Chest X-ray Database](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset) | TB-versus-normal classification research | Data card lists 700 public TB images and 3,500 normal images. It does not supply the lesion bounding boxes required by your multi-label detector pipeline. Additional NIAID images require an agreement. |
| [VinBigData Chest X-ray Abnormalities Detection](https://www.kaggle.com/competitions/vinbigdata-chest-xray-abnormalities-detection/data) | Multi-label lesion detection and normal/abnormal research | 14 findings plus No finding, DICOM images and bounding-box annotations from radiologists. Labels indicate thoracic abnormalities, not confirmed TB. Competition rules govern usage. |

The latter includes aortic enlargement, cardiomegaly, ILD and lung opacity, resembling examples in the paper. This does **not** prove it was the paper's private dataset.

Do not infer commercial deployment permission from the fact a dataset is downloadable. The TB data card lists “Data files © Original Authors”; VinBigData is subject to competition rules. Verify permissions for each source and intended commercial use before training production models.

## Preparation plan

1. Recover source/patient identifiers and dataset terms. Keep a manifest linking image IDs, patient IDs, source and labels. Do not fabricate patient IDs from filenames.
2. Keep normal images in the training/evaluation data. Do not discard them because they lack bounding boxes.
3. Split by patient before augmentation. Check duplicate and near-duplicate images across sources. If patient identity cannot be verified, disclose the resulting leakage limitation.
4. Define the lesion annotation reconciliation method across multiple radiologists. Do not blindly duplicate their boxes as independent examples.
5. Convert DICOM with a consistent windowing and photometric inversion policy; preserve spatial geometry and transform boxes consistently. The current public viewer supports PNG/JPEG only.
6. Train lesion models on lesion labels and a separate classifier on explicitly defined labels. **TB vs normal** and **abnormal vs normal** are different tasks; a TB-positive probability cannot be relabeled as an abnormality probability without changing the app contract.
7. Evaluate on a held-out source/site as well as patient-separated test data. Report per-label AP, sensitivity/specificity, AUROC and uncertainty. Choose thresholds on validation data and freeze them before test evaluation.
8. Only then export trusted, training-matched wrappers for the Python adapter contract and design a validated public inference path.

## Store references

- [Apple App Review Guidelines](https://developer.apple.com/app-store/review/guidelines/): medical accuracy claims require supporting methodology; beta apps use TestFlight.
- [Google Play Health Content and Services](https://support.google.com/googleplay/android-developer/answer/16679511): health functionality, privacy and medical disclaimers/declarations.
- [Capacitor installation](https://capacitorjs.com/docs/getting-started).
- [Filesystem privacy manifest](https://capacitorjs.com/docs/apis/filesystem).
