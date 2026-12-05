import tempfile
import unittest
from pathlib import Path

import numpy as np

from mia_multisample.assemble import assemble
from mia_multisample.storage import CombinedTable, create_matrix, layout_of, open_matrix
from mia_multisample.testdata import generate_samples


class MatrixFileTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.path = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_both_layouts_store_the_same_logical_matrix(self):
        data = np.random.default_rng(0).random((50, 7)).astype(np.float32)
        for layout in ("pixel", "channel"):
            matrix = create_matrix(self.path / f"{layout}.npy", 50, 7, layout)
            self.assertTrue(np.isnan(matrix).all())
            matrix[:] = data
            matrix.flush()
            del matrix
            reopened = open_matrix(self.path / f"{layout}.npy")
            self.assertEqual(layout_of(reopened), layout)
            np.testing.assert_array_equal(reopened, data)
            del reopened

    def test_npy_header_marks_the_layout(self):
        """The C++ data store reads the same files, so the header must say which layout is used."""
        for layout, flag in (("pixel", b"'fortran_order': False"), ("channel", b"'fortran_order': True")):
            matrix = create_matrix(self.path / f"{layout}.npy", 4, 3, layout)
            del matrix
            header = (self.path / f"{layout}.npy").read_bytes()[:128]
            self.assertTrue(header.startswith(b"\x93NUMPY"))
            self.assertIn(flag, header)
            self.assertIn(b"'descr': '<f4'", header)
            self.assertIn(b"'shape': (4, 3)", header)


class CombinedTableTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.a = rng.random((5, 3)).astype(np.float32)
        self.c = np.asfortranarray(rng.random((4, 3)).astype(np.float32))
        present = [np.ones(3, bool), np.zeros(3, bool), np.array([True, False, True])]
        self.c[:, 1] = np.nan
        self.table = CombinedTable("T", ["x", "y", "z"], [self.a, None, self.c], [5, 2, 4], present)

    def test_rows_span_samples_and_missing_techniques(self):
        self.assertEqual(self.table.row_count, 11)
        np.testing.assert_array_equal(self.table.sample_of_rows([0, 4, 5, 6, 7, 10]), [0, 0, 1, 1, 2, 2])
        block = self.table.rows([3, 5, 8, 0])
        np.testing.assert_array_equal(block[0], self.a[3])
        self.assertTrue(np.isnan(block[1]).all())
        np.testing.assert_array_equal(block[2], self.c[1])
        np.testing.assert_array_equal(block[3], self.a[0])

    def test_channel_selection_and_images(self):
        np.testing.assert_array_equal(self.table.rows([7, 8], channels=[2, 0]), self.c[[0, 1]][:, [2, 0]])
        np.testing.assert_array_equal(self.table.channel(2, 2), self.c[:, 2])
        self.assertTrue(np.isnan(self.table.channel(0, 1)).all())
        np.testing.assert_array_equal(self.table.spectrum(4), self.a[4])

    def test_batches_cover_all_rows_in_order(self):
        rows = np.concatenate([index for index, _ in self.table.iter_batches(batch_size=3)])
        np.testing.assert_array_equal(rows, np.arange(11))
        blocks = np.vstack([block for _, block in self.table.iter_batches(batch_size=4)])
        np.testing.assert_array_equal(blocks, self.table.rows(np.arange(11)))

    def test_out_of_range_rows_raise(self):
        with self.assertRaises(IndexError):
            self.table.rows([11])


class AssembleTest(unittest.TestCase):
    def test_memory_mapped_layouts_match_memory(self):
        samples = generate_samples(scale=0.4)
        in_memory, alignments = assemble(samples)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            for layout in ("pixel", "channel"):
                tables, _ = assemble(samples, directory=Path(directory) / layout, layout=layout)
                for name, table in tables.items():
                    self.assertEqual(table.channel_names, in_memory[name].channel_names)
                    for s in range(3):
                        self.assertEqual(layout_of(table.matrices[s]), layout)
                        np.testing.assert_array_equal(table.matrices[s], in_memory[name].matrices[s])
                del tables

        la = in_memory["LA-ICP-MS"]
        # Sample C lacks 75As: missing in the present mask and NaN in the data
        index = la.channel_names.index("75As")
        self.assertFalse(la.present[2][index])
        self.assertTrue(np.isnan(la.channel(index, 2)).all())
        # The reference technique is copied unchanged
        sample = samples[0]
        technique = sample.techniques["LA-ICP-MS"]
        mapping = alignments["LA-ICP-MS"].index_map(0)
        np.testing.assert_array_equal(
            la.rows(la.sample_rows(0))[:, [p for p, c in enumerate(mapping) if c >= 0]],
            technique.values.reshape(-1, technique.values.shape[2])[:, [c for c in mapping if c >= 0]],
        )


if __name__ == "__main__":
    unittest.main()
