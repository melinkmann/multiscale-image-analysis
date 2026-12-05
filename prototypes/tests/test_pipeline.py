import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mia_multisample.assemble import assemble
from mia_multisample.pipeline import Block, EmbeddingPipeline, MissingDataError
from mia_multisample.testdata import generate_samples

HAS_UMAP = importlib.util.find_spec("umap") is not None


def mia_reference_pca(blocks, weights, normalization="Z-score", per_channel=False, log_transform=True):
    """The in-memory computation of MIA's embedding creator (embedding_creator.cpp), with PCA via SVD."""
    combined = np.hstack(blocks).astype(np.float32)
    weights = np.asarray(weights, dtype=np.float64) / np.sum(weights)
    if log_transform:
        combined[combined < 0] = 0.0
        np.log1p(combined, out=combined)
    if normalization != "None":
        groups, start = [], 0
        for block, weight in zip(blocks, weights):
            count = block.shape[1]
            weight = weight / np.sqrt(count)
            if per_channel:
                groups += [(slice(start + i, start + i + 1), weight) for i in range(count)]
            else:
                groups.append((slice(start, start + count), weight))
            start += count
        for group, weight in groups:
            view = combined[:, group]
            if normalization == "Z-score":
                mean, std = np.mean(view), np.std(view)
                np.subtract(view, mean, out=view)
                if std != 0.0:
                    np.divide(view, std, out=view)
            else:
                minimum, maximum = np.min(view), np.max(view)
                np.subtract(view, minimum, out=view)
                np.divide(view, maximum - minimum, out=view)
            np.multiply(view, weight, out=view)
    data = combined.astype(np.float64)
    data -= data.mean(axis=0)
    _, _, components = np.linalg.svd(data, full_matrices=False)
    embedding = data @ components[:2].T
    embedding -= embedding.mean(axis=0)
    return embedding / np.max(np.abs(embedding))


def assert_equal_up_to_sign(test, actual, expected, atol):
    for axis in range(expected.shape[1]):
        sign = np.sign(np.dot(actual[:, axis], expected[:, axis])) or 1.0
        np.testing.assert_allclose(actual[:, axis] * sign, expected[:, axis], atol=atol)


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = generate_samples(scale=0.6)
        cls.tables, _ = assemble(cls.samples)
        cls.la, cls.xrf = cls.tables["LA-ICP-MS"], cls.tables["XRF"]
        common = lambda table: tuple(n for i, n in enumerate(table.channel_names) if all(p[i] for p in table.present))
        cls.la_channels, cls.xrf_channels = common(cls.la), common(cls.xrf)
        cls.rows_a, cls.rows_b, cls.rows_c = (cls.la.sample_rows(s) for s in range(3))

    def la_block(self, weight=100.0):
        return Block("LA-ICP-MS", self.la_channels, weight)

    def columns(self, table, names):
        return [table.channel_names.index(n) for n in names]


class PipelineTest(Fixture):
    def test_pca_matches_mia_reference(self):
        data = self.la.rows(self.rows_b, self.columns(self.la, self.la_channels))
        for normalization in ("None", "Z-score", "Min-Max"):
            for per_channel in (False, True):
                with self.subTest(normalization=normalization, per_channel=per_channel):
                    pipeline = EmbeddingPipeline([self.la_block()], normalization=normalization, per_channel=per_channel)
                    embedding = pipeline.fit(self.tables, self.rows_b)
                    expected = mia_reference_pca([data], [100.0], normalization, per_channel)
                    assert_equal_up_to_sign(self, embedding, expected, atol=2e-4)

    def test_two_techniques_with_weights_match_mia_reference(self):
        blocks = [self.la_block(70.0), Block("XRF", self.xrf_channels, 30.0)]
        pipeline = EmbeddingPipeline(blocks)
        embedding = pipeline.fit(self.tables, self.rows_a)

        la = self.la.rows(self.rows_a, self.columns(self.la, self.la_channels))
        xrf = self.xrf.rows(self.rows_a, self.columns(self.xrf, self.xrf_channels))
        complete = ~np.isnan(xrf).any(axis=1)
        self.assertTrue(0.5 < complete.mean() < 1.0)  # XRF does not cover the whole sample
        self.assertEqual(pipeline.excluded_count_, int((~complete).sum()))
        self.assertTrue(np.isnan(embedding[~complete]).all())
        expected = mia_reference_pca([la[complete], xrf[complete]], [70.0, 30.0])
        assert_equal_up_to_sign(self, embedding[complete], expected, atol=2e-4)

    def test_transform_reproduces_fit(self):
        for scope in ("training", "per_sample"):
            with self.subTest(scope=scope):
                pipeline = EmbeddingPipeline([self.la_block()], scope=scope)
                embedding = pipeline.fit(self.tables, self.rows_b)
                np.testing.assert_allclose(pipeline.transform(self.tables, self.rows_b), embedding, atol=1e-5)
                if scope == "training":  # per-sample statistics depend on which rows are given
                    subset = np.random.default_rng(0).permutation(self.rows_b)[:500]
                    np.testing.assert_allclose(pipeline.transform(self.tables, subset),
                                               embedding[subset - self.rows_b[0]], atol=1e-5)

    def test_batch_size_does_not_matter(self):
        small = EmbeddingPipeline([self.la_block()], batch_size=1024).fit(self.tables, self.rows_b)
        large = EmbeddingPipeline([self.la_block()], batch_size=1_000_000).fit(self.tables, self.rows_b)
        np.testing.assert_allclose(small, large, atol=1e-5)

    def test_memory_mapped_tables_give_the_same_embedding(self):
        expected = EmbeddingPipeline([self.la_block()]).fit(self.tables, self.rows_b)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            for layout in ("pixel", "channel"):
                tables, _ = assemble(self.samples, directory=Path(directory) / layout, layout=layout)
                embedding = EmbeddingPipeline([self.la_block()], batch_size=2048).fit(tables, self.rows_b)
                np.testing.assert_allclose(embedding, expected, atol=1e-5)
                del tables

    def test_missing_channels_are_listed(self):
        every_channel = Block("LA-ICP-MS", tuple(self.la.channel_names))
        pipeline = EmbeddingPipeline([every_channel])
        pipeline.fit(self.tables, self.rows_b)  # sample B has every channel
        with self.assertRaises(MissingDataError) as raised:
            pipeline.transform(self.tables, self.rows_c)
        self.assertEqual(sorted(raised.exception.missing[2]["LA-ICP-MS"]), ["75As", "78Se", "Rh103"])
        self.assertIn("sample 2, LA-ICP-MS: ", str(raised.exception))
        with self.assertRaises(MissingDataError):
            pipeline.transform(self.tables, np.concatenate([self.rows_b[:10], self.rows_c[:10]]))
        with self.assertRaises(MissingDataError) as raised:  # sample A lacks the Rh internal standard
            EmbeddingPipeline([every_channel]).fit(self.tables, self.rows_a)
        self.assertEqual(raised.exception.missing, {0: {"LA-ICP-MS": ["Rh103"]}})

    def test_missing_technique_is_listed(self):
        pipeline = EmbeddingPipeline([self.la_block(), Block("XRF", self.xrf_channels)])
        pipeline.fit(self.tables, self.rows_b)
        with self.assertRaises(MissingDataError) as raised:
            pipeline.transform({"LA-ICP-MS": self.la}, self.rows_a)
        self.assertEqual(raised.exception.missing[0]["XRF"], list(self.xrf_channels))

    def test_save_and_load(self):
        pipeline = EmbeddingPipeline([self.la_block()], scope="per_sample")
        pipeline.fit(self.tables, self.rows_b)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.pkl"
            pipeline.save(path)
            loaded = EmbeddingPipeline.load(path)
        np.testing.assert_array_equal(loaded.transform(self.tables, self.rows_a), pipeline.transform(self.tables, self.rows_a))
        json.dumps(loaded.describe())
        self.assertEqual(loaded.describe()["training_samples"], [1])

    def test_joint_training_on_two_samples(self):
        rows = np.concatenate([self.rows_a, self.rows_b])
        pipeline = EmbeddingPipeline([self.la_block()], scope="per_sample")
        embedding = pipeline.fit(self.tables, rows)
        self.assertEqual(pipeline.training_samples, [0, 1])
        self.assertEqual(sorted(pipeline.statistics_), [0, 1])
        self.assertFalse(np.isnan(embedding).any())
        self.assertAlmostEqual(float(np.max(np.abs(embedding))), 1.0, places=5)

    def test_unfitted_pipeline_refuses_to_transform(self):
        with self.assertRaises(RuntimeError):
            EmbeddingPipeline([self.la_block()]).transform(self.tables, self.rows_a)


@unittest.skipUnless(HAS_UMAP, "umap-learn is not installed")
class UmapPipelineTest(Fixture):
    def test_fit_on_subsample_and_reproduce(self):
        pipeline = EmbeddingPipeline([self.la_block()], algorithm="UMAP", umap_preprocessing=10, umap_fit_size=1500)
        embedding = pipeline.fit(self.tables, self.rows_b)
        self.assertEqual(pipeline.umap_fit_count_, 1500)
        self.assertFalse(np.isnan(embedding).any())
        again = pipeline.transform(self.tables, self.rows_b)
        # UMAP places known pixels close to, but not exactly at, their fitted coordinates
        self.assertLess(float(np.median(np.linalg.norm(again - embedding, axis=1))), 0.05)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "umap.pkl"
            pipeline.save(path)
            loaded = EmbeddingPipeline.load(path)
        projected = loaded.transform(self.tables, self.rows_a)
        self.assertEqual(projected.shape, (self.rows_a.size, 2))


if __name__ == "__main__":
    unittest.main()
