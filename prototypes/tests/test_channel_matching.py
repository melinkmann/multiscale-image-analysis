import json
import time
import unittest

from mia_multisample.channel_matching import (
    EXACT, MANUAL, NEW, NORMALIZED, POSITION, REFERENCE, Channel, MatchOptions, align_channels, parse_name,
)
from mia_multisample.testdata import generate_samples


class ParseNameTest(unittest.TestCase):
    def test_isotope_notations_are_equal(self):
        keys = {parse_name(n).key for n in ["56Fe", "Fe56", "Fe-56", "[56Fe]+", "56fe", "FE56", " 56 Fe ", "Fe 56", "56Fe (cps)"]}
        self.assertEqual(keys, {"56Fe"})

    def test_isotope_identity_details_are_kept(self):
        self.assertNotEqual(parse_name("56Fe++").key, parse_name("56Fe").key)
        self.assertNotEqual(parse_name("56Fe(MR)").key, parse_name("56Fe(LR)").key)
        self.assertNotEqual(parse_name("57Fe").key, parse_name("56Fe").key)

    def test_xray_line_notations_are_equal(self):
        keys = {parse_name(n).key for n in ["Fe Ka", "Fe-Ka", "FeKa", "Fe K-alpha", "Fe Kα", "fe ka", "Fe_Ka"]}
        self.assertEqual(keys, {"Fe Ka"})
        self.assertEqual(parse_name("Fe K-beta").key, "Fe Kb")
        self.assertEqual(parse_name("ClKa").key, "Cl Ka")
        self.assertEqual(parse_name("Pb La").key, "Pb La")
        self.assertNotEqual(parse_name("Fe Ka").key, parse_name("Fe Kb").key)

    def test_numeric_names_carry_no_identity(self):
        parsed = parse_name("55.935")
        self.assertIsNone(parsed.key)
        self.assertEqual(parsed.kind, "numeric")
        self.assertAlmostEqual(parsed.value, 55.935)
        self.assertEqual(Channel("55.935").effective_position, 55.935)

    def test_generic_names(self):
        self.assertEqual(parse_name("Total Ion Count").key, parse_name("total_ion-count").key)
        self.assertIsNone(parse_name("  ").key)


class AlignChannelsTest(unittest.TestCase):
    def test_exact_normalized_and_position_stages(self):
        alignment = align_channels([
            [("56Fe", 55.935), ("63Cu", 62.930), ("66Zn", 65.926)],
            [("56Fe", 55.940), ("Cu63", 62.934), ("65.929", None)],
        ])
        self.assertTrue(alignment.is_resolved)
        self.assertEqual(len(alignment.project_channels), 3)
        self.assertEqual(alignment.index_map(1), [0, 1, 2])
        rules = [pc.cells[1].rule for pc in alignment.project_channels]
        self.assertEqual(rules, [EXACT, NORMALIZED, POSITION])
        self.assertEqual({pc.cells[0].rule for pc in alignment.project_channels}, {REFERENCE})

    def test_missing_and_extra_channels(self):
        alignment = align_channels([
            [("56Fe", 55.935), ("75As", 74.922)],
            [("Fe56", 55.935), ("Rh103", 102.906)],
        ])
        self.assertEqual([pc.name for pc in alignment.project_channels], ["56Fe", "75As", "Rh103"])
        self.assertEqual(alignment.missing(0), ["Rh103"])
        self.assertEqual(alignment.missing(1), ["75As"])
        self.assertEqual(alignment.index_map(1), [0, -1, 1])
        self.assertEqual(alignment.project_channels[2].cells[1].rule, NEW)

    def test_relative_tolerance(self):
        samples = [[("a", 500.000)], [("500.004", None)]]
        self.assertEqual(len(align_channels(samples, MatchOptions(absolute_tolerance=0.001)).project_channels), 2)
        alignment = align_channels(samples, MatchOptions(absolute_tolerance=None, relative_tolerance_ppm=10))
        self.assertEqual(len(alignment.project_channels), 1)
        self.assertEqual(alignment.project_channels[0].cells[1].rule, POSITION)

    def test_ambiguous_position_is_a_conflict_and_can_be_resolved(self):
        alignment = align_channels([[("As Ka", 10.544), ("Pb La", 10.551)], [("10.548", None)]])
        self.assertFalse(alignment.is_resolved)
        conflict = alignment.conflicts[0]
        self.assertEqual(conflict.sample, 1)
        self.assertEqual(sorted(alignment.project_channels[c].name for c in conflict.candidates), ["As Ka", "Pb La"])
        self.assertEqual(alignment.unassigned(1), [0])

        alignment.assign(conflict.candidates[0], 1, 0)
        self.assertTrue(alignment.is_resolved)
        self.assertEqual(alignment.project_channels[conflict.candidates[0]].cells[1].rule, MANUAL)
        self.assertEqual(alignment.unassigned(1), [])

    def test_two_channels_claiming_one_project_channel(self):
        alignment = align_channels([[("A", 1.0)], [("1.004", None), ("0.996", None)]])
        self.assertEqual(len(alignment.conflicts), 2)
        self.assertEqual(alignment.index_map(1), [-1])
        new = alignment.add_as_new(1, 1)
        alignment.assign(0, 1, 0)
        self.assertTrue(alignment.is_resolved)
        self.assertEqual(alignment.index_map(1)[0], 0)
        self.assertEqual(alignment.project_channels[new].cells[1].channel, 1)

    def test_different_names_are_not_merged_by_position(self):
        alignment = align_channels([[("As Ka", 10.544)], [("Pb La", 10.551)]])
        self.assertEqual([pc.name for pc in alignment.project_channels], ["As Ka", "Pb La"])
        self.assertTrue(alignment.is_resolved)
        self.assertEqual(len(alignment.warnings), 1)
        self.assertIn("names differ", alignment.warnings[0].message)

        merged = align_channels([[("foo", 5.0)], [("bar", 5.003)]], MatchOptions(match_named_by_position=True))
        self.assertEqual(len(merged.project_channels), 1)

    def test_name_match_with_distant_position_warns(self):
        alignment = align_channels([[("56Fe", 55.935)], [("Fe56", 56.2)]])
        self.assertEqual(len(alignment.project_channels), 1)
        self.assertIn("positions differ", alignment.warnings[0].message)

    def test_manual_move_prunes_emptied_project_channel(self):
        alignment = align_channels([[("56Fe", 55.935)], [("iron", 80.0)]])
        self.assertEqual(len(alignment.project_channels), 2)
        alignment.assign(0, 1, 0)
        self.assertEqual(len(alignment.project_channels), 1)
        self.assertEqual(alignment.project_channels[0].cells[1].channel, 0)
        alignment.assign(0, 1, None)
        self.assertEqual(alignment.missing(1), ["56Fe"])

    def test_sorted_by_position(self):
        alignment = align_channels([[("b", 2.0), ("a", 1.0)], [("c", 0.5)]])
        self.assertEqual([pc.name for pc in alignment.project_channels], ["c", "a", "b"])

    def test_template_round_trip(self):
        first = align_channels([[("56Fe", 55.935), ("63Cu", 62.930)], [("Fe56", 55.937), ("Cu63", 62.931)]],
                               MatchOptions(absolute_tolerance=0.02))
        template = json.loads(first.to_json())
        self.assertEqual(template["options"]["absolute_tolerance"], 0.02)

        second = align_channels([[("Fe56", 55.936)], [("[63Cu]+", 62.93), ("Zn66", 65.926)]], template=template)
        self.assertEqual([pc.name for pc in second.project_channels], ["56Fe", "63Cu", "Zn66"])
        self.assertEqual(second.project_channels[0].cells[0].rule, EXACT)  # via the alias learned before
        self.assertEqual(second.index_map(0), [0, -1, -1])
        self.assertEqual(second.index_map(1), [-1, 0, 1])

    def test_many_channels_are_fast(self):
        reference = [(f"{100 + i}X", 100 + i * 1.0) for i in range(500)]
        shifted = [(f"{100 + i + 0.003:.3f}", None) for i in range(500)]
        start = time.perf_counter()
        alignment = align_channels([reference, shifted, reference])
        self.assertLess(time.perf_counter() - start, 3.0)
        self.assertEqual(len(alignment.project_channels), 500)
        self.assertTrue(alignment.is_resolved)


class TestDataAlignmentTest(unittest.TestCase):
    """The channel notations in the synthetic samples are aligned to their true identities."""

    def test_synthetic_samples(self):
        samples = generate_samples(scale=0.3)
        expected_missing = {
            "LA-ICP-MS": [["103Rh"], [], ["75As", "78Se", "103Rh"]],
            "XRF": [[], [], ["Br Ka"]],
        }
        for technique, missing in expected_missing.items():
            alignment = align_channels([s.techniques[technique].channels for s in samples])
            self.assertTrue(alignment.is_resolved, technique)
            self.assertEqual(alignment.warnings, [], technique)
            for pc in alignment.project_channels:
                identities = {samples[s].techniques[technique].canonical[cell.channel]
                              for s, cell in enumerate(pc.cells) if cell.channel is not None}
                self.assertEqual(len(identities), 1, f"{technique}: {pc.name} mixes {identities}")
            for s, expected in enumerate(missing):
                got = [parse_name(name).key for name in alignment.missing(s)]
                self.assertEqual(sorted(got), sorted(parse_name(n).key for n in expected), f"{technique}, sample {s}")


if __name__ == "__main__":
    unittest.main()
