import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mia_multisample.testdata import CLASSES, FOREIGN, generate_samples, write_dataset


def read_like_mia(path):
    """Parses a CSV the way MIA's generic table importer does (dataset_importer.cpp, from_table)."""
    lines = Path(path).read_text().splitlines()
    header = [h.strip() for h in lines[0].split(",")]
    assert header[:2] == ["x", "y"], header[:2]
    channels = []
    for name in header[2:]:
        if "@" in name:
            identifier, position = name.rsplit("@", 1)
            channels.append((identifier.strip(), float(position)))
        else:
            channels.append((name, float(name)))  # MIA: a numeric header doubles as the position
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return channels, data


class TestDataTest(unittest.TestCase):
    def test_samples_have_the_promised_properties(self):
        samples = generate_samples()
        self.assertEqual([s.name for s in samples], ["Sample A", "Sample B", "Sample C"])
        self.assertEqual(len({s.shape for s in samples}), 3)
        self.assertTrue((samples[0].labels == FOREIGN).any())
        self.assertFalse(any((s.labels == FOREIGN).any() for s in samples[1:]))
        self.assertEqual(samples[2].intensity_factor["LA-ICP-MS"], 1.5)
        for sample in samples:
            for cls in range(FOREIGN):
                self.assertGreater(np.mean(sample.labels == cls), 0.01, (sample.name, CLASSES[cls]))
            xrf = sample.techniques["XRF"]
            self.assertLess(xrf.values.shape[0], sample.shape[0])  # coarser grid
            self.assertAlmostEqual(np.sqrt(abs(np.linalg.det(xrf.transform[:2, :2]))), 2.0)

    def test_generation_is_deterministic(self):
        a, b = generate_samples(scale=0.3), generate_samples(scale=0.3)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x.techniques["LA-ICP-MS"].values, y.techniques["LA-ICP-MS"].values)

    def test_csv_files_follow_mias_table_format(self):
        with tempfile.TemporaryDirectory() as directory:
            samples = write_dataset(directory, scale=0.3)
            truth = json.loads((Path(directory) / "ground_truth.json").read_text())
            self.assertEqual(len(truth["samples"]), 3)
            for sample, entry in zip(samples, truth["samples"]):
                for name, technique in sample.techniques.items():
                    channels, data = read_like_mia(Path(directory) / entry["techniques"][name]["file"])
                    height, width, count = technique.values.shape
                    self.assertEqual(len(channels), count)
                    self.assertEqual(data.shape, (height * width, count + 2))
                    self.assertEqual([c[0] for c in channels], [c.name for c in technique.channels])
                    np.testing.assert_allclose([c[1] for c in channels], [c.position for c in technique.channels])
                    np.testing.assert_array_equal(data[:, 2:], technique.values.reshape(-1, count))
                    self.assertTrue((data[:, 2:] >= 0).all())
                labels = np.load(Path(directory) / entry["labels_file"])
                np.testing.assert_array_equal(labels, sample.labels)


if __name__ == "__main__":
    unittest.main()
