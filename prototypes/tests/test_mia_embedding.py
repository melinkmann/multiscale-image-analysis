"""Tests of MIA's embedding pipeline (resources/python/mia_embedding.py, plan Phase 4).

The module is the one MIA loads at run time; it is imported here from its file. scikit-learn and
umap-learn are not needed: PCA is compared with NumPy's SVD, and UMAP and t-SNE are replaced by
simple stand-ins that check how they are called.
"""
import importlib.util
import json
import pickle
import unittest
from pathlib import Path

import numpy as np

PATH = Path(__file__).resolve().parents[2] / "resources" / "python" / "mia_embedding.py"
_spec = importlib.util.spec_from_file_location("mia_embedding", PATH)
mia_embedding = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mia_embedding)


class FakeUMAP:
    """Deterministic stand-in: coordinates are a fixed linear map of the input."""
    calls = []

    def __init__(self, **parameters):
        self.parameters = parameters
        FakeUMAP.calls.append(parameters)

    def _map(self, data):
        weights = np.linspace(1.0, 2.0, data.shape[1])
        return np.column_stack([data @ weights, data @ weights[::-1] * 0.5 + 0.1]).astype(np.float32)

    def fit(self, data):
        self.fit_data = np.array(data)
        self.embedding_ = self._map(data)
        return self

    def transform(self, data):
        return self._map(data)


class FakeTSNE:
    def __init__(self, **parameters):
        self.parameters = parameters

    def fit_transform(self, data):
        return np.asarray(data)[:, :2] * 3.0


def channels(name, data, columns=None, names=None, weight=100.0):
    columns = list(range(data.shape[1])) if columns is None else list(columns)
    return {"name": name, "kind": "channels", "weight": weight, "data": data, "columns": columns,
            "column_names": names or [f"{name}-{column}" for column in columns]}


def features(name, arrays, names, weight=100.0):
    return {"name": name, "kind": "features", "weight": weight, "data": arrays, "column_names": names}


def original_embedding(inputs, rows, log_transform, normalization, per_channel):
    """MIA's original creator (source/embedding_creator.cpp before Phase 4) for PCA, in NumPy."""
    parts = []
    for block in inputs:
        if block["kind"] == "channels":
            parts.append(block["data"][np.ix_(rows, block["columns"])].astype(np.float32))
        else:
            parts.append(np.column_stack([np.asarray(array)[rows] for array in block["data"]]).astype(np.float32))
    combined = np.hstack(parts)
    if log_transform:
        combined[combined < 0] = 0.0
        np.log1p(combined, out=combined)
    combined = combined.astype(np.float64)
    if normalization != "None":
        total = sum(block["weight"] for block in inputs)
        start = 0
        for block in inputs:
            size = len(block["column_names"])
            weight = block["weight"] / total / np.sqrt(size)
            if block["kind"] == "channels" and not per_channel:
                slices = [slice(start, start + size)]
            else:
                slices = [slice(start + i, start + i + 1) for i in range(size)]
            for group in slices:
                view = combined[:, group]
                if normalization == "Z-score":
                    mean, std = view.mean(), view.std()
                    view -= mean
                    if std != 0.0:
                        view /= std
                else:
                    minimum, maximum = view.min(), view.max()
                    view -= minimum
                    view /= maximum - minimum
                view *= weight
            start += size
    centered = combined - combined.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:2]
    signs = np.sign(components[np.arange(2), np.argmax(np.abs(components), axis=1)])
    embedding = centered @ (components * signs[:, None]).T
    embedding -= embedding.mean(axis=0)
    return embedding / np.max(np.abs(embedding))


class Data:
    """400 pixels: sample A (id 7) at 0..179, a gap at 180..199, sample B (id 9) at 200..399."""

    def __init__(self, seed=0, a_factor=1.0, a_copy=False):
        rng = np.random.default_rng(seed)
        self.count = 400
        self.a = np.arange(0, 180)
        self.gap = np.arange(180, 200)
        self.b = np.arange(200, 400)
        self.element_samples = np.zeros(self.count, dtype=np.uint16)
        self.element_samples[self.a] = 1
        self.element_samples[self.b] = 2
        self.sample_ids = [7, 9]
        self.sample_names = ["A", "B"]

        centres = np.array([[50, 10, 5, 80, 20, 3], [5, 60, 40, 10, 30, 3]], dtype=np.float64)
        self.labels = np.zeros(self.count, dtype=np.int64)
        self.labels[self.b] = np.where(np.arange(self.b.size) < 120, 1, 2)
        self.labels[self.a] = np.where(np.arange(self.a.size) < 144, 1, 2)     # A: 80 % cluster 1
        t1 = np.full((self.count, 6), np.nan, dtype=np.float32)
        for element in np.concatenate([self.a, self.b]):
            t1[element] = centres[self.labels[element] - 1] * rng.uniform(0.8, 1.2, 6)
        if a_copy:
            t1[self.a[:self.b.size] if self.a.size >= self.b.size else self.a] = t1[self.b[:self.a.size]]
        t1[self.a] *= a_factor
        self.t1 = t1
        t2 = np.full((self.count, 3), np.nan, dtype=np.float32)
        t2[np.concatenate([self.a, self.b])] = rng.uniform(1, 9, (self.a.size + self.b.size, 3))
        self.t2 = t2
        self.f1 = np.where(self.element_samples > 0, rng.normal(3, 1, self.count), np.nan)
        self.f2 = np.where(self.element_samples > 0, rng.normal(-2, 4, self.count), np.nan)

    def samples(self):
        return {"element_samples": self.element_samples, "sample_ids": self.sample_ids, "sample_names": self.sample_names}


SETTINGS = {"algorithm": "PCA", "log_transform": True, "normalization": "Z-score", "per_channel": False, "scope": "training"}


class OriginalBehaviourTest(unittest.TestCase):
    def test_single_technique_matches_original(self):
        data = Data()
        inputs = [channels("T1", data.t1)]
        result = mia_embedding.create(inputs, SETTINGS, data.b)
        expected = original_embedding(inputs, data.b, True, "Z-score", False)
        np.testing.assert_array_equal(result["indices"], data.b)
        np.testing.assert_allclose(result["coordinates"], expected, rtol=1e-5, atol=1e-6)
        self.assertTrue(np.all(result["layers"] == 0))

    def test_several_blocks_match_original(self):
        data = Data()
        inputs = [channels("T1", data.t1, columns=[0, 2, 3, 5], weight=100.0), channels("T2", data.t2, weight=50.0),
                  features("T1", [data.f1, data.f2], ["f1", "f2"], weight=100.0)]
        for normalization in ("Z-score", "Min-Max"):
            for per_channel in (False, True):
                settings = {**SETTINGS, "normalization": normalization, "per_channel": per_channel, "log_transform": False}
                result = mia_embedding.create(inputs, settings, data.b)
                expected = original_embedding(inputs, data.b, False, normalization, per_channel)
                np.testing.assert_allclose(result["coordinates"], expected, rtol=1e-5, atol=1e-6,
                                           err_msg=f"{normalization}, per channel {per_channel}")

    def test_constant_group_is_only_shifted(self):
        data = Data()
        constant = np.where(data.element_samples > 0, 4.0, np.nan)
        inputs = [channels("T1", data.t1), features("T1", [constant], ["constant"])]
        for normalization in ("Z-score", "Min-Max"):
            result = mia_embedding.create(inputs, {**SETTINGS, "normalization": normalization}, data.b)
            self.assertTrue(np.all(np.isfinite(result["coordinates"])))

    def test_batches_do_not_change_the_result(self):
        data = Data()
        inputs = [channels("T1", data.t1), channels("T2", data.t2, weight=30.0)]
        settings = {**SETTINGS, "scope": "per_sample"}
        expected = mia_embedding.create(inputs, settings, data.b, data.a, **data.samples())
        previous = mia_embedding.BATCH_VALUES, mia_embedding.BATCH_MINIMUM_ROWS
        mia_embedding.BATCH_VALUES, mia_embedding.BATCH_MINIMUM_ROWS = 300, 7     # 33 rows per batch
        try:
            rows = np.concatenate([data.b, data.b[::2]])     # duplicates are removed
            result = mia_embedding.create(inputs, settings, rows, data.a, **data.samples())
        finally:
            mia_embedding.BATCH_VALUES, mia_embedding.BATCH_MINIMUM_ROWS = previous
        np.testing.assert_allclose(result["coordinates"], expected["coordinates"], rtol=1e-6, atol=1e-7)


class MissingValuesTest(unittest.TestCase):
    def test_incomplete_pixels_are_left_out_and_counted(self):
        data = Data()
        data.t1[data.b[:5], 1] = np.nan
        data.t1[data.b[5], 0] = np.inf
        rows = np.concatenate([data.gap, data.b])
        result = mia_embedding.create([channels("T1", data.t1)], SETTINGS, rows, **data.samples())
        np.testing.assert_array_equal(result["indices"], data.b[6:])
        self.assertEqual(result["model"]["training"]["pixels"], {"B": 194})
        self.assertEqual(result["model"]["training"]["left_out"], {"B": 6})   # the gap pixels belong to no sample
        self.assertIn("6 left out", result["summary"])

    def test_missing_channel_in_projected_sample_stops(self):
        data = Data()
        data.t1[data.a, 2] = np.nan
        with self.assertRaises(mia_embedding.MissingDataError) as context:
            mia_embedding.create([channels("T1", data.t1, names=list("abcdef"))], SETTINGS, data.b, data.a, **data.samples())
        self.assertIn("Sample 'A'", str(context.exception))
        self.assertIn("T1: c", str(context.exception))
        self.assertNotIn("Sample 'B'", str(context.exception))

    def test_no_training_pixels(self):
        data = Data()
        with self.assertRaises(ValueError):
            mia_embedding.create([channels("T1", data.t1)], SETTINGS, data.gap, **data.samples())
        with self.assertRaises(ValueError):
            mia_embedding.create([channels("T1", data.t1)], SETTINGS, [], **data.samples())


class ProjectionTest(unittest.TestCase):
    def test_copy_of_training_sample_lands_on_its_coordinates(self):
        data = Data(a_copy=True)
        inputs = [channels("T1", data.t1)]
        result = mia_embedding.create(inputs, SETTINGS, data.b, data.a, **data.samples())
        coordinates = dict(zip(result["indices"].tolist(), result["coordinates"]))
        layers = dict(zip(result["indices"].tolist(), result["layers"].tolist()))
        for a, b in zip(data.a, data.b):
            np.testing.assert_allclose(coordinates[a], coordinates[b], atol=1e-6)
            self.assertEqual((layers[a], layers[b]), (1, 0))
        # The training pixels still fill [-1, 1] exactly as without projection
        alone = mia_embedding.create(inputs, SETTINGS, data.b, **data.samples())
        np.testing.assert_allclose(np.array([coordinates[b] for b in data.b]), alone["coordinates"], atol=1e-7)

    def test_per_sample_normalization_removes_an_intensity_shift(self):
        data = Data(a_copy=True, a_factor=1.3)
        inputs = [channels("T1", data.t1)]

        def a_minus_b(scope):
            settings = {**SETTINGS, "log_transform": False, "per_channel": True, "scope": scope}
            result = mia_embedding.create(inputs, settings, data.b, data.a, **data.samples())
            coordinates = dict(zip(result["indices"].tolist(), result["coordinates"]))
            return max(np.abs(coordinates[a] - coordinates[b]).max() for a, b in zip(data.a, data.b))

        # A copy of 180 of B's 200 pixels: A's own statistics differ slightly from B's
        self.assertGreater(a_minus_b("training"), 0.05)
        self.assertLess(a_minus_b("per_sample"), a_minus_b("training") / 3)

    def test_projecting_later_matches_projecting_at_creation(self):
        data = Data(a_factor=1.3)
        inputs = [channels("T1", data.t1), features("T1", [data.f1], ["f1"], weight=40.0)]
        for scope in ("training", "per_sample"):
            settings = {**SETTINGS, "scope": scope}
            together = mia_embedding.create(inputs, settings, data.b, data.a, **data.samples())
            alone = mia_embedding.create(inputs, settings, data.b, **data.samples())
            model = pickle.loads(pickle.dumps(alone["model"]))
            later = mia_embedding.project(model, inputs, data.a, **data.samples())
            projected = together["layers"] == 1
            np.testing.assert_array_equal(later["indices"], together["indices"][projected])
            np.testing.assert_allclose(later["coordinates"], together["coordinates"][projected], rtol=1e-6, atol=1e-7)
            if scope == "per_sample":
                self.assertEqual(sorted(model["sample_statistics"]), [7, 9])
            self.assertEqual(len(model["projections"]), 1)

    def test_project_checks_inputs_and_model(self):
        data = Data()
        result = mia_embedding.create([channels("T1", data.t1)], SETTINGS, data.b, **data.samples())
        with self.assertRaises(ValueError):
            mia_embedding.project(result["model"], [channels("T1", data.t1, columns=[0, 1])], data.a, **data.samples())
        with self.assertRaises(ValueError):
            mia_embedding.project(("old", "model"), [channels("T1", data.t1)], data.a, **data.samples())


class UMAPTest(unittest.TestCase):
    def setUp(self):
        FakeUMAP.calls.clear()
        mia_embedding.umap_factory = FakeUMAP

    def tearDown(self):
        mia_embedding.umap_factory = None

    def test_fit_subsample_and_transform(self):
        data = Data()
        settings = {**SETTINGS, "algorithm": "UMAP", "umap_fit_maximum": 50, "umap_preprocessing": 3,
                    "umap_neighbors": 7, "umap_random_state": None}
        inputs = [channels("T1", data.t1)]
        result = mia_embedding.create(inputs, settings, data.b, data.a, **data.samples())
        model = result["model"]
        fitted = model["umap_fit_elements"]
        self.assertEqual(fitted.size, 50)
        self.assertTrue(np.all(np.isin(fitted, data.b)) and np.all(np.diff(fitted.astype(np.int64)) > 0))
        self.assertEqual(model["umap_model"].fit_data.shape, (50, 3))
        parameters = FakeUMAP.calls[0]
        self.assertEqual((parameters["n_neighbors"], parameters["n_jobs"], parameters["random_state"]), (7, -1, None))

        # Fitted pixels keep their fitted coordinates, the others are transformed the same way
        raw = (result["coordinates"].astype(np.float64) * model["scale"]) + model["center"]
        position = {element: i for i, element in enumerate(result["indices"].tolist())}
        fitted_raw = np.array([raw[position[element]] for element in fitted.tolist()])
        np.testing.assert_allclose(fitted_raw, model["umap_model"].embedding_, rtol=1e-5, atol=1e-6 * model["scale"])
        self.assertEqual(int(np.sum(result["layers"] == 1)), data.a.size)

        later = mia_embedding.project(pickle.loads(pickle.dumps(model)), inputs, data.a, **data.samples())
        np.testing.assert_allclose(later["coordinates"], result["coordinates"][result["layers"] == 1], rtol=1e-5, atol=1e-6)

        graph = mia_embedding.umap_graph(model)
        self.assertIs(graph[0], model["umap_model"])
        np.testing.assert_array_equal(graph[1], fitted)

    def test_fraction_and_neighbours(self):
        data = Data()
        settings = {**SETTINGS, "algorithm": "UMAP", "umap_subsampling": 0.25}
        model = mia_embedding.create([channels("T1", data.t1)], settings, data.b)["model"]
        self.assertEqual(model["umap_fit_elements"].size, 50)
        self.assertEqual(FakeUMAP.calls[0]["n_jobs"], 1)
        # A maximum below the neighbour count is raised to it; fewer pixels than that is an error
        model = mia_embedding.create([channels("T1", data.t1)], {**settings, "umap_fit_maximum": 10}, data.b)["model"]
        self.assertEqual(model["umap_fit_elements"].size, 16)
        with self.assertRaises(ValueError):
            mia_embedding.create([channels("T1", data.t1)], settings, data.b[:15])


class TSNETest(unittest.TestCase):
    def setUp(self):
        mia_embedding.tsne_factory = FakeTSNE

    def tearDown(self):
        mia_embedding.tsne_factory = None

    def test_tsne_trains_but_cannot_project(self):
        data = Data()
        settings = {**SETTINGS, "algorithm": "t-SNE"}
        result = mia_embedding.create([channels("T1", data.t1)], settings, data.b, **data.samples())
        self.assertAlmostEqual(float(np.max(np.abs(result["coordinates"]))), 1.0, places=6)
        self.assertFalse(mia_embedding.can_project(result["model"]))
        with self.assertRaises(ValueError):
            mia_embedding.create([channels("T1", data.t1)], settings, data.b, data.a, **data.samples())
        with self.assertRaises(ValueError):
            mia_embedding.project(result["model"], [channels("T1", data.t1)], data.a, **data.samples())


class WhereProjectedPixelsFallTest(unittest.TestCase):
    def test_label_transfer_fractions(self):
        data = Data(a_factor=1.0)
        inputs = [channels("T1", data.t1)]
        result = mia_embedding.create(inputs, SETTINGS, data.b, data.a, **data.samples())
        training = result["indices"][result["layers"] == 0]
        projected = result["indices"][result["layers"] == 1]
        transfer = mia_embedding.transfer_labels(result["model"], inputs, training, data.labels[training], projected,
                                                 **data.samples(), k=5)
        np.testing.assert_array_equal(transfer["labels"], data.labels[projected])
        self.assertAlmostEqual(transfer["fractions"]["A"][1], 0.8)
        self.assertAlmostEqual(transfer["fractions"]["A"][2], 0.2)
        self.assertTrue(np.all(transfer["agreement"] == 1.0))

    def test_unassigned_training_pixels_are_a_label_too(self):
        data = Data()
        inputs = [channels("T1", data.t1)]
        result = mia_embedding.create(inputs, SETTINGS, data.b, data.a, **data.samples())
        labels = np.where(data.labels == 2, 0, data.labels)
        transfer = mia_embedding.transfer_labels(result["model"], inputs, data.b, labels[data.b], data.a, **data.samples(), k=5)
        self.assertEqual(set(transfer["fractions"]["A"]), {0, 1})

    def test_ood_scores_find_pixels_unlike_the_training_data(self):
        data = Data()
        rng = np.random.default_rng(5)
        unusual = data.a[::3]
        data.t1[data.b, 5] = 3.0 + rng.normal(0, 0.01, data.b.size)
        data.t1[data.a, 5] = 3.0 + rng.normal(0, 0.01, data.a.size)
        data.t1[unusual, 5] = 300.0
        inputs = [channels("T1", data.t1)]
        result = mia_embedding.create(inputs, SETTINGS, data.b, data.a, **data.samples())
        for components in (2, mia_embedding.ANALYSIS_COMPONENTS):
            scores = mia_embedding.ood_scores(result["model"], inputs, result["indices"], data.b, **data.samples(),
                                              components=components)
            by_element = dict(zip(result["indices"].tolist(), scores["scores"].tolist()))
            unusual_scores = np.array([by_element[element] for element in unusual])
            usual_scores = np.array([by_element[element] for element in np.setdiff1d(data.a, unusual)])
            training_scores = np.array([by_element[element] for element in data.b])
            self.assertTrue(np.all(unusual_scores > scores["threshold"]), f"{components} components")
            self.assertLess(np.median(usual_scores), 2.0)
            self.assertAlmostEqual(float(np.median(training_scores)), 1.0, delta=0.15)

    def test_needs_a_pipeline(self):
        data = Data()
        with self.assertRaises(ValueError):
            mia_embedding.transfer_labels(None, [channels("T1", data.t1)], data.b, data.labels[data.b], data.a)


class HelpersTest(unittest.TestCase):
    def test_select_rows(self):
        data = Data()
        segmentation = np.zeros(data.count, dtype=np.uint32)
        segmentation[data.a[:10]] = 3
        segmentation[data.b[:4]] = 3
        np.testing.assert_array_equal(mia_embedding.select_rows(data.count), np.arange(data.count))
        np.testing.assert_array_equal(mia_embedding.select_rows(data.count, segmentation, 3, data.element_samples, [1]), data.b[:4])
        np.testing.assert_array_equal(mia_embedding.select_rows(data.count, segmentation, -1, data.element_samples, [0]), data.a)
        np.testing.assert_array_equal(mia_embedding.select_rows(data.count, segmentation, 3), np.concatenate([data.a[:10], data.b[:4]]))
        self.assertEqual(mia_embedding.select_rows(data.count, None, -1, data.element_samples, []).size, 0)

    def test_describe(self):
        data = Data()
        result = mia_embedding.create([channels("T1", data.t1)], {**SETTINGS, "scope": "per_sample", "training_filter": "Tumour"},
                                      data.b, data.a, **data.samples())
        description = json.loads(result["description"])
        self.assertEqual(description["algorithm"], "PCA")
        self.assertEqual(description["blocks"][0]["column_names"][0], "T1-0")
        self.assertEqual(description["settings"]["training_filter"], "Tumour")
        self.assertEqual(description["training"]["pixels"], {"B": 200})
        self.assertEqual(description["projections"][0]["pixels"], {"A": 180})
        self.assertEqual(description["normalization_samples"], ["A", "B"])
        self.assertIn("older MIA", mia_embedding.describe(None))


if __name__ == "__main__":
    unittest.main()
