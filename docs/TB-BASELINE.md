# Separate TB-label binary research baseline

This experiment uses the public Kaggle TB Chest X-ray Database to train a binary classifier. It is separate from the paper's multi-label YOLO/Faster R-CNN pipeline. The dataset has no lesion boxes or verified patient mapping, so it cannot train that full pipeline or support a patient-separated validation claim.

## Reproduce

Install `ml/requirements.txt`, using the pinned CPU Torch wheels first if needed. From the repository root:

```bash
python scripts/download-tb.py --output data/tb-kaggle
python -m ml.tb_baseline --dataset data/tb-kaggle/raw/TB_Chest_Radiography_Database --archive data/tb-kaggle/dataset.zip --output artifacts/tb-baseline --threads 4
python -m ml.tb_predict --models artifacts/tb-baseline --image /path/to/research-image.png
```

The public endpoint does not require credentials at the time of this study. If access changes, obtain the archive through your own account. This script does not sign agreements. The public archive contains 3,500 normal and 700 TB-labelled images; it excludes the additional restricted NIAID images. Respect the dataset and original source terms. The download helper rejects invalid archives and unsafe extraction paths.

## Fixed protocol

- Decode grayscale pixels, remove same-label exact duplicates and exclude conflicting exact labels. Group similar images using 63-bit perceptual DCT hashes with Hamming distance at most six; keep each connected component in one partition. This heuristic does not identify patients or every transformed duplicate.
- Use a fixed seed of 20261004, five-fold stratified group splitting by label and source to reserve approximately 20% for test, then reserve one fifth of the remainder for validation. Only the first fold of each splitter is used; this is a single holdout study, not five-fold cross-validation.
- Prepare grayscale images with centered black aspect-preserving padding to 224×224, bilinear resizing and three repeated channels. The frozen ImageNet ResNet18 backbone applies ImageNet mean/std normalization. No target-data update is applied to this backbone.
- Train a supervised standardized L2 logistic classifier using only training features. Fit scaling on training data only. Choose C from `[0.001, 0.01, 0.1, 1, 10]` by validation AUROC, preferring the smallest C on ties. Choose the threshold by validation Youden J. Do not retrain or tune against test results.
- Report held-out accuracy, sensitivity, specificity, F1, AUROC, average precision, confusion counts, source subgroups and the always-normal baseline. Wilson intervals are image-level intervals with an independence assumption; they are not patient-level certainty.
- Run a separately trained source challenge: reserve all NLM-source images as test, excluding their near-duplicate groups from the training pool. Train and select a second head on RSNA normal images and Belarus TB-labelled images. This challenge exposes class/source confounding; its metrics are not the exported primary model's accuracy. Both models share a frozen, target-independent ImageNet backbone.
- Export the primary classifier with its scaler and normalization as TorchScript. Verify scores and decisions against the evaluated classifier on every test image. Record archive and model SHA-256 digests, split membership and per-image predictions.

## Outputs and limits

`evaluation.json`, `model_config.json`, `split_manifest.csv`, `test_predictions.csv`, `source_challenge_predictions.csv`, `source_challenge_head.npz` and `tb_binary_baseline.torchscript` are written to the output directory. Use an empty output directory for each run. Model binaries and dataset images are excluded from Git.

The exported score is an uncalibrated dataset-label score, not an individual probability of having TB. The package uses task `tb_dataset_label_vs_normal` and is deliberately incompatible with the existing `normal_abnormal` paper-pipeline API. It does not detect lesions, implement the paper's original trained architecture or establish clinical accuracy. No public app deployment is triggered by training.

The mixed-source collection has RSNA images only in the normal class and Belarus images only in the TB-labelled class. A high random-split score may reflect acquisition/source cues. Source-held-out evaluation helps expose this but does not replace a clinically designed, patient-separated external study. Source attribution in the Excel sheets does not provide original patient identity.

## Attribution

- Rahman et al., *Reliable Tuberculosis Detection using Chest X-ray with Deep Learning, Segmentation and Visualization*, IEEE Access (2020), DOI: 10.1109/ACCESS.2020.3031384. [Dataset](https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset).
- Jaeger et al., *Two public chest X-ray datasets for computer-aided screening of pulmonary diseases*, QIMS (2014), DOI: 10.3978/j.issn.2223-4292.2014.11.20. [NLM data description](https://www.lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html).
- [Torchvision ResNet18 IMAGENET1K_V1 documentation](https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.resnet18.html). Dataset and pretrained-weight permissions apply separately to any subsequent product use.
