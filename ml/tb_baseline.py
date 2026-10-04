"""Train a separate, explicitly limited TB-label research baseline.

Frozen ImageNet ResNet18 features + supervised L2 logistic head. No lesion
detector, clinical diagnosis, patient-separated claim, or app-service export.
"""
import argparse
import csv
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from PIL import Image, ImageOps
from scipy.fft import dctn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import __version__ as torchvision_version
from torchvision.models import ResNet18_Weights, resnet18

SEED = 20261004
SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]
NLM_URL = 'https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4256233/'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def preprocess(image):
    image = ImageOps.exif_transpose(image).convert('L')
    image = ImageOps.pad(image, (SIZE, SIZE), method=Image.Resampling.BILINEAR,
                         color=0, centering=(0.5, 0.5))
    pixels = np.asarray(image, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(pixels).unsqueeze(0).repeat(3, 1, 1)


def image_hashes(image):
    gray = ImageOps.exif_transpose(image).convert('L')
    exact = hashlib.sha256(str(gray.size).encode() + gray.tobytes()).hexdigest()
    small = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=float)
    low = dctn(small, norm='ortho')[:8, :8].ravel()[1:]
    bits = low > np.median(low)
    phash = sum(int(b) << i for i, b in enumerate(bits))
    return exact, phash


def near_groups(hashes, distance=6):
    """Connected components of perceptual hashes; this is not patient identity."""
    parent = list(range(len(hashes)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, left in enumerate(hashes):
        for j in range(i):
            if (left ^ hashes[j]).bit_count() <= distance:
                a, b = root(i), root(j)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    return np.asarray([root(i) for i in range(len(hashes))])


def load_records(dataset):
    records = []
    for label, name in enumerate(['Normal', 'Tuberculosis']):
        metadata = pd.read_excel(dataset / f'{name}.metadata.xlsx')
        if metadata['FILE NAME'].duplicated().any():
            raise ValueError('Duplicate metadata names.')
        urls = dict(zip(metadata['FILE NAME'], metadata['URL']))
        paths = sorted((dataset / name).glob('*.png'))
        if set(urls) != {p.stem for p in paths}:
            raise ValueError('Image/metadata mismatch.')
        for path in paths:
            with Image.open(path) as image:
                exact, phash = image_hashes(image)
            records.append({'path': str(path), 'id': hashlib.sha256(path.name.encode()).hexdigest(),
                            'label': label, 'source': str(urls[path.stem]).strip(),
                            'pixel_sha256': exact, 'phash': phash})
    by_exact = {}
    for r in records:
        by_exact.setdefault(r['pixel_sha256'], []).append(r)
    kept = []; duplicates = 0; conflicts = 0
    for matches in by_exact.values():
        if len({r['label'] for r in matches}) != 1:
            conflicts += len(matches)
            continue
        kept.append(matches[0]); duplicates += len(matches) - 1
    groups = near_groups([r['phash'] for r in kept])
    for r, group in zip(kept, groups):
        r['group'] = kept[int(group)]['id']
    return kept, {'original_images': len(records), 'exact_duplicates_removed': duplicates,
                  'conflicting_exact_labels_excluded': conflicts,
                  'retained_images': len(kept), 'perceptual_groups': len(set(groups.tolist())),
                  'phash_hamming_distance': 6,
                  'patient_ids_available': False}


def split_groups(labels, sources, groups, seed=SEED):
    strata = np.asarray([f'{s}|{int(y)}' for s, y in zip(sources, labels)])
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    development, test = next(outer.split(np.zeros(len(labels)), strata, groups))
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1)
    train_local, val_local = next(inner.split(np.zeros(len(development)),
                                 strata[development], np.asarray(groups)[development]))
    train, val = development[train_local], development[val_local]
    group_sets = [set(np.asarray(groups)[idx]) for idx in [train, val, test]]
    if any(group_sets[i] & group_sets[j] for i in range(3) for j in range(i)):
        raise AssertionError('Duplicate-group leakage.')
    return train, val, test


class Images(Dataset):
    def __init__(self, records):
        self.records = records
    def __len__(self):
        return len(self.records)
    def __getitem__(self, i):
        with Image.open(self.records[i]['path']) as image:
            return preprocess(image)


class TBResearchModel(nn.Module):
    def __init__(self, backbone, scaler, classifier):
        super().__init__()
        self.backbone = backbone
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1))
        self.register_buffer('feature_mean', torch.tensor(scaler.mean_, dtype=torch.float32))
        self.register_buffer('feature_scale', torch.tensor(scaler.scale_, dtype=torch.float32))
        self.head = nn.Linear(512, 1)
        with torch.no_grad():
            self.head.weight.copy_(torch.tensor(classifier.coef_, dtype=torch.float32))
            self.head.bias.copy_(torch.tensor(classifier.intercept_, dtype=torch.float32))
    def forward(self, image):
        torch._assert(image.dim() == 4, 'Expected NCHW images')
        torch._assert(image.size(1) == 3, 'Expected three grayscale-repeated channels')
        torch._assert(image.size(2) == 224 and image.size(3) == 224, 'Expected 224x224 images')
        features = self.backbone((image - self.mean) / self.std)
        features = (features - self.feature_mean) / self.feature_scale
        return torch.sigmoid(self.head(features)).flatten()


def fit_head(features, labels, train, val):
    scaler = StandardScaler().fit(features[train])
    x_train = scaler.transform(features[train]); x_val = scaler.transform(features[val])
    candidates = []; best = None
    for c in C_VALUES:
        classifier = LogisticRegression(C=c, class_weight='balanced', max_iter=3000,
                                        random_state=SEED, solver='lbfgs')
        classifier.fit(x_train, labels[train])
        scores = classifier.predict_proba(x_val)[:, 1]
        auc = float(roc_auc_score(labels[val], scores))
        candidates.append({'C': c, 'validation_auroc': auc, 'iterations': int(classifier.n_iter_[0])})
        if best is None or auc > best[0]:
            best = auc, classifier, scores, c
    _, classifier, scores, selected_c = best
    fpr, tpr, thresholds = roc_curve(labels[val], scores)
    valid = np.isfinite(thresholds) & (thresholds >= 0) & (thresholds <= 1)
    threshold = float(thresholds[valid][np.argmax((tpr - fpr)[valid])])
    return scaler, classifier, threshold, {'candidates': candidates, 'selected_C': selected_c,
                                          'selection': 'validation AUROC; smallest C breaks ties',
                                          'threshold_selection': 'validation Youden J'}


def wilson(successes, total):
    if not total:
        return None
    z = 1.959963984540054; p = successes / total
    center = (p + z*z/(2*total)) / (1 + z*z/total)
    radius = z*np.sqrt(p*(1-p)/total + z*z/(4*total*total)) / (1+z*z/total)
    return [float(center-radius), float(center+radius)]


def metrics(labels, scores, threshold):
    prediction = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, prediction, labels=[0, 1]).ravel()
    both = len(set(labels.tolist())) == 2
    return {'images': len(labels), 'normal': int((labels == 0).sum()), 'tb_label': int((labels == 1).sum()),
            'threshold': threshold, 'accuracy': float(accuracy_score(labels, prediction)),
            'accuracy_95ci_wilson_image_level': wilson(int(tp+tn), len(labels)),
            'sensitivity': float(tp/(tp+fn)) if tp+fn else None,
            'sensitivity_95ci_wilson_image_level': wilson(int(tp), int(tp+fn)),
            'specificity': float(tn/(tn+fp)) if tn+fp else None,
            'specificity_95ci_wilson_image_level': wilson(int(tn), int(tn+fp)),
            'precision': float(tp/(tp+fp)) if tp+fp else None,
            'f1': float(f1_score(labels, prediction, zero_division=0)),
            'auroc': float(roc_auc_score(labels, scores)) if both else None,
            'average_precision': float(average_precision_score(labels, scores)) if both else None,
            'always_normal_accuracy': float((labels == 0).mean()),
            'confusion_matrix': {'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}}


def write_predictions(path, records, indices, scores, threshold):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['image_id', 'source', 'label', 'score', 'prediction'])
        w.writeheader()
        for i, score in zip(indices, scores):
            r = records[int(i)]
            w.writerow({'image_id': r['id'], 'source': r['source'], 'label': r['label'],
                        'score': float(score), 'prediction': int(score >= threshold)})


def run(dataset, output, archive=None, threads=4):
    started = time.monotonic()
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use an empty output directory; completed test results must not be tuned against.')
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(threads)
    records, audit = load_records(dataset)
    print(json.dumps({'audit': audit}), flush=True)
    labels = np.asarray([r['label'] for r in records]); sources = np.asarray([r['source'] for r in records])
    groups = np.asarray([r['group'] for r in records])
    train, val, test = split_groups(labels, sources, groups)
    split = np.full(len(records), 'train', dtype=object); split[val] = 'validation'; split[test] = 'test'
    with (output/'split_manifest.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['image_id', 'pixel_sha256', 'group_id', 'source', 'label', 'split'])
        w.writeheader()
        for r, subset in zip(records, split):
            w.writerow({'image_id': r['id'], 'pixel_sha256': r['pixel_sha256'], 'group_id': r['group'],
                        'source': r['source'], 'label': r['label'], 'split': subset})
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1, progress=False)
    backbone.fc = nn.Identity(); backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    loader = DataLoader(Images(records), batch_size=32, shuffle=False, num_workers=0)
    chunks = []; processed = 0
    mean = torch.tensor(MEAN).view(1,3,1,1); std = torch.tensor(STD).view(1,3,1,1)
    with torch.inference_mode():
        for batch in loader:
            chunks.append(backbone((batch-mean)/std).numpy()); processed += len(batch)
            if processed % 320 == 0 or processed == len(records):
                print(json.dumps({'features_extracted': processed, 'total': len(records),
                                  'elapsed_seconds': round(time.monotonic()-started)}), flush=True)
    features = np.concatenate(chunks)
    scaler, head, threshold, selection = fit_head(features, labels, train, val)
    test_scores = head.predict_proba(scaler.transform(features[test]))[:, 1]
    main = metrics(labels[test], test_scores, threshold)
    subgroups = {s: metrics(labels[test][sources[test] == s], test_scores[sources[test] == s], threshold)
                 for s in sorted(set(sources[test]))}
    model = TBResearchModel(backbone, scaler, head).eval()
    script = torch.jit.script(model); script.save(str(output/'tb_binary_baseline.torchscript'))
    # Check the packaged model on every test image, independently of cached features.
    exported = torch.jit.load(str(output/'tb_binary_baseline.torchscript')).eval()
    package_scores = []
    with torch.inference_mode():
        for batch in DataLoader(Images([records[int(i)] for i in test]), batch_size=32, num_workers=0):
            package_scores.extend(exported(batch).numpy().tolist())
    parity_error = float(np.max(np.abs(test_scores-np.asarray(package_scores))))
    if parity_error > 1e-4 or not np.array_equal(test_scores >= threshold, np.asarray(package_scores) >= threshold):
        raise AssertionError('Exported model differs from evaluated classifier.')
    write_predictions(output/'test_predictions.csv', records, test, test_scores, threshold)
    # Predeclared challenge: NLM is completely held out for a SECOND classifier.
    # Its train/validation pool contains RSNA normals and Belarus TB labels only.
    is_nlm = sources == NLM_URL
    challenge_test = np.flatnonzero(is_nlm); pool = np.flatnonzero(~is_nlm)
    # Exclude non-NLM records linked by perceptual hashes to any NLM image.
    nlm_groups = set(groups[challenge_test]); pool = np.asarray([i for i in pool if groups[i] not in nlm_groups])
    strata = np.asarray([f'{sources[i]}|{labels[i]}' for i in pool])
    a, b = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED+2).split(
                np.zeros(len(pool)), strata, groups[pool]))
    c_train, c_val = pool[a], pool[b]
    c_scaler, c_head, c_threshold, c_selection = fit_head(features, labels, c_train, c_val)
    c_scores = c_head.predict_proba(c_scaler.transform(features[challenge_test]))[:,1]
    challenge = metrics(labels[challenge_test], c_scores, c_threshold)
    challenge.update({'train_images': len(c_train), 'validation_images': len(c_val),
                      'source_held_out': NLM_URL, 'selection': c_selection,
                      'limitation': 'Training class is confounded with source: RSNA normal, Belarus TB-label.'})
    write_predictions(output/'source_challenge_predictions.csv', records, challenge_test, c_scores, c_threshold)
    report = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
              'task': 'tb_dataset_label_vs_normal', 'clinical_validated': False,
              'architecture': 'Frozen ImageNet ResNet18 backbone; trained standardized L2 logistic head',
              'seed': SEED, 'dataset_url': 'https://www.kaggle.com/datasets/tawsifurrahman/tuberculosis-tb-chest-xray-dataset',
              'archive_sha256': digest(archive) if archive else None,
              'audit': audit, 'split': {'train': len(train), 'validation': len(val), 'test': len(test),
              'unit': 'exact-deduplicated images with near-duplicate groups; no verified patient IDs'},
              'source_counts': {s: dict(Counter(str(r['label']) for r in records if r['source']==s)) for s in sorted(set(sources))},
              'selection': selection, 'test': main, 'test_by_source': subgroups,
              'source_held_out_challenge_separate_classifier': challenge,
              'export_max_probability_difference': parity_error,
              'model_sha256': digest(output/'tb_binary_baseline.torchscript'),
              'runtime': {'python': platform.python_version(), 'torch': torch.__version__,
                          'torchvision': torchvision_version, 'sklearn': sklearn.__version__, 'device': 'cpu'},
              'elapsed_seconds': round(time.monotonic()-started),
              'limitations': ['Image-level study; repeated patients cannot be ruled out.',
                             'No external clinical validation; class/source confounding can inflate scores.',
                             'Perceptual-hash screening does not catch every near duplicate.',
                             'Wilson intervals assume independent images, not verified independent patients.',
                             'Scores are uncalibrated research scores, not individual disease probabilities.',
                             'No lesion localization or training of the full paper architecture.',
                             'Dataset and pretrained-weight terms require review before production use.']}
    (output/'evaluation.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    config = {'task': report['task'], 'clinical_validated': False, 'research_only': True,
              'threshold': threshold, 'model_sha256': report['model_sha256'],
              'preprocessing': {'grayscale': True, 'size': 224, 'pad': 'black aspect-preserving centered',
                                'resize': 'PIL bilinear', 'input': 'NCHW RGB repeated grayscale float32 0..1',
                                'normalization': 'ImageNet mean/std applied inside TorchScript'},
              'compatible_with_paper_pipeline_api': False}
    (output/'model_config.json').write_text(json.dumps(config, indent=2)+'\n')
    np.savez(output/'source_challenge_head.npz', mean=c_scaler.mean_, scale=c_scaler.scale_,
             coefficient=c_head.coef_, intercept=c_head.intercept_, threshold=c_threshold)
    print(json.dumps({'test': main, 'source_challenge': challenge, 'export_parity_error': parity_error,
                      'elapsed_seconds': report['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--archive', type=Path)
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    run(args.dataset, args.output, args.archive, args.threads)
