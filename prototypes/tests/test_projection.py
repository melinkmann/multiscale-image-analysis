import unittest

import numpy as np

from mia_multisample.assemble import assemble
from mia_multisample.pipeline import Block, EmbeddingPipeline
from mia_multisample.projection import fraction_table, label_transfer, ood_score
from mia_multisample.testdata import CLASSES, FOREIGN, generate_samples


def auc(positive, negative):
    """Probability that a random positive scores higher than a random negative."""
    values = np.concatenate([positive, negative])
    ranks = np.empty(values.size)
    ranks[np.argsort(values, kind="stable")] = np.arange(1, values.size + 1)
    return (ranks[:positive.size].sum() - positive.size * (positive.size + 1) / 2) / (positive.size * negative.size)


class ProjectionTest(unittest.TestCase):
    """Train on sample B, project samples A and C, compare with the known segments."""

    @classmethod
    def setUpClass(cls):
        cls.samples = generate_samples()
        cls.tables, _ = assemble(cls.samples)
        la = cls.tables["LA-ICP-MS"]
        cls.labels = np.concatenate([s.labels.ravel() for s in cls.samples])
        cls.rows = [la.sample_rows(s) for s in range(3)]
        channels = tuple(n for i, n in enumerate(la.channel_names) if all(p[i] for p in la.present))
        cls.pipelines, cls.features = {}, {}
        for scope in ("training", "per_sample"):
            pipeline = EmbeddingPipeline([Block("LA-ICP-MS", channels)], scope=scope)
            pipeline.fit(cls.tables, cls.rows[1])
            cls.pipelines[scope] = pipeline
            cls.features[scope] = [pipeline.features(cls.tables, rows) for rows in cls.rows]

    def transfer(self, scope, sample):
        features = self.features[scope]
        return label_transfer(features[1], self.labels[self.rows[1]], features[sample])

    def test_label_transfer_recovers_known_segments(self):
        for sample in (0, 2):
            labels, agreement = self.transfer("training", sample)
            truth = self.labels[self.rows[sample]]
            known = truth != FOREIGN
            self.assertGreater(np.mean(labels[known] == truth[known]), 0.97, self.samples[sample].name)
            self.assertTrue(((agreement > 0) & (agreement <= 1)).all())

    def test_fraction_table_matches_true_composition(self):
        labels, _ = self.transfer("training", 0)
        names = dict(enumerate(CLASSES))
        fractions = fraction_table(labels, names)
        truth = self.labels[self.rows[0]]
        self.assertAlmostEqual(sum(fractions.values()), 1.0)
        self.assertNotIn("Foreign", fractions)  # B has no Foreign segment to transfer
        for cls in range(FOREIGN):
            # Foreign pixels (about 2 %) are spread over B's segments
            self.assertAlmostEqual(fractions[names[cls]], np.mean(truth == cls), delta=0.03)

    def test_ood_score_finds_the_segment_b_does_not_have(self):
        features = self.features["training"]
        scores, threshold = ood_score(features[1], features[0])
        truth = self.labels[self.rows[0]]
        foreign = truth == FOREIGN
        self.assertGreater(auc(scores[foreign], scores[~foreign]), 0.98)
        self.assertGreater(np.mean(scores[foreign] > threshold), 0.9)
        self.assertLess(np.mean(scores[~foreign] > threshold), 0.03)
        self.assertAlmostEqual(float(np.median(scores[~foreign])), 1.0, delta=0.2)

    def test_per_sample_normalization_removes_a_global_intensity_shift(self):
        """Sample C's LA-ICP-MS signal is 1.5x higher. With B's statistics, C looks unusual."""
        medians = {}
        for scope in ("training", "per_sample"):
            features = self.features[scope]
            scores, _ = ood_score(features[1], features[2])
            medians[scope] = float(np.median(scores))
        self.assertGreater(medians["training"], 1.1)
        self.assertLess(medians["per_sample"], medians["training"])
        self.assertAlmostEqual(medians["per_sample"], 1.0, delta=0.15)

    def test_projecting_b_into_itself(self):
        labels, _ = self.transfer("training", 1)
        self.assertTrue((labels >= 0).all())
        self.assertGreater(np.mean(labels == self.labels[self.rows[1]]), 0.99)
        scores, threshold = ood_score(self.features["training"][1], self.features["training"][1])
        self.assertLess(np.mean(scores > threshold), 0.02)

    def test_missing_values_are_skipped(self):
        features = self.features["training"][0].copy()
        features[:5] = np.nan
        labels, agreement = label_transfer(self.features["training"][1], self.labels[self.rows[1]], features)
        scores, _ = ood_score(self.features["training"][1], features)
        self.assertTrue((labels[:5] == -1).all() and np.isnan(agreement[:5]).all() and np.isnan(scores[:5]).all())
        self.assertTrue((labels[5:] >= 0).all())


if __name__ == "__main__":
    unittest.main()
