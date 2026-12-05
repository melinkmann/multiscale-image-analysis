import unittest

import numpy as np

from mia_multisample.spatial import affine_from_point_pairs, apply_affine, resample_to_grid, similarity_transform
from mia_multisample.testdata import generate_samples


class AffineTest(unittest.TestCase):
    def test_three_point_pairs_recover_the_transform(self):
        truth = similarity_transform(2.0, 7.0, (12.5, -3.0))
        source = np.array([[0.0, 0.0], [40.0, 5.0], [10.0, 30.0]])
        matrix = affine_from_point_pairs(source, apply_affine(truth, source))
        np.testing.assert_allclose(matrix, truth, atol=1e-9)

    def test_more_pairs_are_fitted_by_least_squares(self):
        rng = np.random.default_rng(0)
        truth = similarity_transform(0.5, -4.0, (3.0, 8.0))
        source = rng.uniform(0, 100, (12, 2))
        target = apply_affine(truth, source) + rng.normal(0, 0.05, (12, 2))
        matrix = affine_from_point_pairs(source, target)
        np.testing.assert_allclose(matrix[:2, :2], truth[:2, :2], atol=0.002)
        np.testing.assert_allclose(matrix[:2, 2], truth[:2, 2], atol=0.1)
        residuals = apply_affine(matrix, source) - target
        self.assertLess(np.sqrt(np.mean(residuals ** 2)), 0.06)

    def test_collinear_points_are_rejected(self):
        with self.assertRaises(ValueError):
            affine_from_point_pairs([[0, 0], [1, 1], [2, 2]], [[0, 0], [1, 1], [2, 2]])


class ResampleTest(unittest.TestCase):
    def setUp(self):
        self.image = np.arange(6 * 8 * 2, dtype=np.float32).reshape(6, 8, 2)

    def test_identity(self):
        for method in ("nearest", "bilinear"):
            np.testing.assert_array_equal(resample_to_grid(self.image, np.eye(3), (6, 8), method), self.image)

    def test_shift_marks_unmeasured_pixels_as_nan(self):
        # Technique pixel (x, y) lies at reference pixel (x + 2, y + 1)
        result = resample_to_grid(self.image, similarity_transform(translation=(2, 1)), (6, 8), "nearest")
        self.assertTrue(np.isnan(result[0]).all())
        self.assertTrue(np.isnan(result[:, :2]).all())
        np.testing.assert_array_equal(result[1:, 2:], self.image[:5, :6])

    def test_bilinear_is_exact_on_a_linear_ramp(self):
        yy, xx = np.mgrid[0:20, 0:30].astype(np.float32)
        ramp = 3 * xx + 2 * yy + 1
        transform = similarity_transform(1.0, 5.0, (1.3, 0.7))
        result = resample_to_grid(ramp, transform, (20, 30), "bilinear")
        reference_points = np.column_stack([xx.ravel(), yy.ravel()])
        source = apply_affine(np.linalg.inv(transform), reference_points)
        expected = (3 * source[:, 0] + 2 * source[:, 1] + 1).reshape(20, 30)
        valid = ~np.isnan(result)
        self.assertGreater(valid.mean(), 0.7)
        np.testing.assert_allclose(result[valid], expected[valid], rtol=1e-5)

    def test_chunking_does_not_change_the_result(self):
        transform = similarity_transform(0.5, 12.0, (2.0, -1.0))
        for method in ("nearest", "bilinear"):
            a = resample_to_grid(self.image, transform, (13, 17), method, chunk_rows=3)
            b = resample_to_grid(self.image, transform, (13, 17), method, chunk_rows=1000)
            np.testing.assert_array_equal(a, b)

    def test_synthetic_xrf_lands_on_the_right_segments(self):
        for sample in generate_samples():
            xrf = sample.techniques["XRF"]
            aligned = resample_to_grid(xrf.center_labels.astype(np.float32), xrf.transform, sample.shape, "nearest")
            measured = ~np.isnan(aligned)
            # XRF covers about 85 % of the height, so some of the sample is not measured
            self.assertGreater(measured.mean(), 0.6, sample.name)
            self.assertLess(measured.mean(), 0.95, sample.name)
            # At half the resolution, segment borders blur; the bulk must agree
            agreement = np.mean(aligned[measured] == sample.labels[measured])
            self.assertGreater(agreement, 0.85, sample.name)


if __name__ == "__main__":
    unittest.main()
