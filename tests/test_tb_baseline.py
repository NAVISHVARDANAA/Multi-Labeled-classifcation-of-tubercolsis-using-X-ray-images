import unittest
import numpy as np
import torch
from PIL import Image
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ml.tb_baseline import (MEAN, STD, TBResearchModel, image_hashes, metrics,
                            near_groups, preprocess, split_groups)


class TBBaselineTests(unittest.TestCase):
    def test_exact_hash_depends_on_pixels_and_shape(self):
        a = Image.fromarray(np.arange(24, dtype=np.uint8).reshape(4, 6))
        b = Image.fromarray(np.arange(24, dtype=np.uint8).reshape(6, 4))
        self.assertEqual(image_hashes(a)[0], image_hashes(a.copy())[0])
        self.assertNotEqual(image_hashes(a)[0], image_hashes(b)[0])

    def test_near_duplicate_components_are_transitive(self):
        groups = near_groups([0b0000, 0b0011, 0b1111, (1 << 63)-1], distance=2)
        self.assertEqual(groups[0], groups[2])
        self.assertNotEqual(groups[0], groups[3])

    def test_split_keeps_every_group_in_one_partition(self):
        labels = np.tile([0, 0, 1, 1], 50)
        sources = np.tile(['a', 'a', 'b', 'b'], 50)
        groups = np.repeat(np.arange(100), 2)
        parts = split_groups(labels, sources, groups)
        self.assertEqual(len(set(np.concatenate(parts))), len(labels))
        sets = [set(groups[p]) for p in parts]
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])

    def test_metrics_count_false_negatives_and_majority_baseline(self):
        report = metrics(np.array([0, 0, 0, 1, 1]), np.array([.1, .2, .7, .3, .9]), .5)
        self.assertEqual(report['confusion_matrix'], {'tn': 2, 'fp': 1, 'fn': 1, 'tp': 1})
        self.assertEqual(report['accuracy'], .6)
        self.assertEqual(report['always_normal_accuracy'], .6)
        self.assertEqual(report['sensitivity'], .5)
        self.assertLess(report['accuracy_95ci_wilson_image_level'][0], .6)
        self.assertGreater(report['accuracy_95ci_wilson_image_level'][1], .6)

    def test_export_preserves_normalization_and_supervised_head(self):
        torch.manual_seed(1); torch.set_num_threads(1)
        backbone = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 512)).eval()
        images = torch.rand(20, 3, 224, 224)
        mean = torch.tensor(MEAN).view(1,3,1,1); std = torch.tensor(STD).view(1,3,1,1)
        with torch.no_grad():
            features = backbone((images-mean)/std).numpy()
        labels = (features[:,0] > np.median(features[:,0])).astype(int)
        scaler = StandardScaler().fit(features)
        head = LogisticRegression(C=.01, max_iter=1000).fit(scaler.transform(features), labels)
        package = torch.jit.script(TBResearchModel(backbone, scaler, head).eval())
        with torch.no_grad():
            actual = package(images).numpy()
        expected = head.predict_proba(scaler.transform(features))[:,1]
        np.testing.assert_allclose(actual, expected, atol=1e-4)

    def test_preprocessing_preserves_aspect_and_repeats_grayscale(self):
        output = preprocess(Image.new('RGB', (100, 200), (255,255,255)))
        self.assertEqual(tuple(output.shape), (3,224,224))
        self.assertEqual(float(output[:,112,112].mean()), 1)
        self.assertEqual(float(output[:,:,0].max()), 0)
        self.assertTrue(torch.equal(output[0], output[2]))


if __name__ == '__main__':
    unittest.main()
