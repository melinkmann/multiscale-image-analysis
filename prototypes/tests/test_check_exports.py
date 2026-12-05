"""Tests of check_exports with a small fake project and CSV files written the way MIA writes them."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from mia_multisample import check_exports


def g6(value: float) -> str:
    """QTextStream's default: 6 significant digits."""
    if np.isnan(value):
        return "nan"
    return f"{value:.6g}"


class CheckExportsTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.folder = Path(self.directory.name)
        rng = np.random.default_rng(3)

        # Canvas 7 x 3: sample A at x 0..2, gap at x 3, sample B at x 4..6. B lacks channel 2.
        self.width, self.height, self.channels = 7, 3, 3
        store = np.full((self.width * self.height, self.channels), np.nan, dtype=np.float32)
        for y in range(self.height):
            for x in range(self.width):
                element = y * self.width + x
                if x < 3:
                    store[element] = rng.uniform(0, 10, self.channels)
                elif x > 3:
                    store[element, :2] = rng.uniform(5, 20, 2) * 1.3
        np.save(self.folder / "technique_0_1.npy", store)
        self.store = store

        self.project = {
            "format": "mia-project", "version": 1,
            "canvas": {"width": self.width, "height": self.height, "columns": 2},
            "techniques": [{"name": "LA-ICP-MS", "store": "technique_0_1.npy",
                            "channels": [{"name": "56Fe"}, {"name": "63Cu"}, {"name": "75As"}]}],
            "samples": [
                {"id": 1, "name": "A", "x": 0, "y": 0, "width": 3, "height": 3},
                {"id": 2, "name": "B", "x": 4, "y": 0, "width": 3, "height": 3},
            ],
        }
        (self.folder / "project.miaproj").write_text(json.dumps(self.project), encoding="utf-8")

    def tearDown(self):
        self.directory.cleanup()

    def sample_values(self, sample):
        return self.store[check_exports.sample_pixels(self.project, sample)].astype(np.float64)

    def write_spectra(self, path, shift=0.0):
        lines = ["identifier,color,count,statistic,56Fe,63Cu,75As"]
        for sample in self.project["samples"]:
            values = self.sample_values(sample)
            present = ~np.isnan(values)
            for statistic in ("average", "minimum", "maximum"):
                row = []
                for channel in range(self.channels):
                    column = values[present[:, channel], channel]
                    if column.size == 0:
                        # MIA: average NaN, extremes at the limits of double
                        value = {"average": np.nan, "minimum": 1.79769e308, "maximum": -1.79769e308}[statistic]
                        row.append("nan" if np.isnan(value) else f"{value:.6g}")
                    else:
                        value = {"average": column.mean(), "minimum": column.min(), "maximum": column.max()}[statistic]
                        row.append(g6(value + shift))
                lines.append(f"{sample['name']},#ff0000,9,{statistic}," + ",".join(row))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_histogram(self, path, percent=False, bincount=4):
        values = self.store[:, 0].astype(np.float64)
        minimum, maximum = np.nanmin(values), np.nanmax(values)
        binsize = (maximum - minimum) / bincount
        header = "identifier,color,total_count,values," + ",".join(f"b{index}" for index in range(bincount))
        lines = [header]
        for sample in self.project["samples"]:
            sample_values = values[check_exports.sample_pixels(self.project, sample)]
            sample_values = sample_values[~np.isnan(sample_values)]
            counts = np.zeros(bincount)
            for value in sample_values:
                counts[min(int(max(0.0, (value - minimum) / binsize)), bincount - 1)] += 1
            total = counts.sum()
            shown = 100.0 * counts / total if percent else counts
            unit = "percent" if percent else "count"
            lines.append(f"{sample['name']},#00ff00,{int(total)},{unit}," + ",".join(g6(value) for value in shown))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_boxplot(self, path, channel=0):
        lines = ["identifier,color,count,minimum,maximum,average,standard_deviation,lower_quartile,upper_quartile,median"]
        for sample in self.project["samples"]:
            values = self.sample_values(sample)[:, channel]
            values = values[~np.isnan(values)]
            lines.append(f"{sample['name']},#0000ff,{values.size},{g6(values.min())},{g6(values.max())},{g6(values.mean())},0,0,0,0")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run_checks(self, function, *arguments):
        output = io.StringIO()
        with redirect_stdout(output):
            ok = function(self.project, self.store, *arguments)
        return ok, output.getvalue()

    def test_spectra_match(self):
        path = self.folder / "spectra.csv"
        self.write_spectra(path)
        ok, output = self.run_checks(check_exports.check_spectra, path)
        self.assertTrue(ok, output)

    def test_spectra_difference_is_found(self):
        path = self.folder / "spectra.csv"
        self.write_spectra(path, shift=0.01)
        ok, output = self.run_checks(check_exports.check_spectra, path)
        self.assertFalse(ok)
        self.assertIn("FAIL", output)

    def test_histogram_counts_and_percent(self):
        for percent in (False, True):
            path = self.folder / "histogram.csv"
            self.write_histogram(path, percent=percent)
            ok, output = self.run_checks(check_exports.check_histogram, 0, path)
            self.assertTrue(ok, output)

    def test_boxplot(self):
        path = self.folder / "boxplot.csv"
        self.write_boxplot(path)
        ok, output = self.run_checks(check_exports.check_boxplot, 0, path)
        self.assertTrue(ok, output)

    def test_missing_sample_row(self):
        path = self.folder / "boxplot.csv"
        self.write_boxplot(path)
        path.write_text("\n".join(path.read_text(encoding="utf-8").splitlines()[:2]) + "\n", encoding="utf-8")
        ok, output = self.run_checks(check_exports.check_boxplot, 0, path)
        self.assertFalse(ok)
        self.assertIn("no row for sample 'B'", output)


if __name__ == "__main__":
    unittest.main()
