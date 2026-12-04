"""Exercise the regression policy with controlled evidence, never host timings."""
import copy
import json
import pathlib
import unittest

import track_performance as tracker


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        path = pathlib.Path(__file__).resolve().parents[1] / "docs/qualification/packed-gemm-x86_64-ci.json"
        report = json.loads(path.read_text())
        for case in report["cases"]:
            for mode in tracker.MODES:
                case[mode] = [1000] * 50
            case["median_ns"] = [1000] * 3
        self.baseline = [copy.deepcopy(report) for _ in range(4)]
        self.candidate = copy.deepcopy(self.baseline)

    def scale(self, factor, rounds=range(4)):
        for i in rounds:
            case = self.candidate[i]["cases"][0]
            case["automatic_registry_ns"] = [1000 * factor] * 50
            case["median_ns"][2] = 1000 * factor

    def test_repeatable_regression_requires_investigation(self):
        self.scale(1.06)
        result = tracker.compare(self.baseline, self.candidate)
        self.assertEqual(result["status"], "investigate_regression")
        self.assertEqual(len(result["cases"]), 45)

    def test_five_percent_boundary_and_improvement(self):
        for factor in (1.05, 1, .8):
            self.scale(factor)
            self.assertEqual(tracker.compare(self.baseline, self.candidate)["status"],
                             "no_regression_observed")

    def test_between_process_noise_and_single_spike_are_inconclusive(self):
        self.scale(1.2, (0,))
        self.assertEqual(tracker.compare(self.baseline, self.candidate)["status"], "inconclusive")

    def test_within_process_noise_is_inconclusive(self):
        for report in self.candidate:
            case = report["cases"][0]
            case["automatic_registry_ns"] = [900] * 25 + [1100] * 25
        self.assertEqual(tracker.compare(self.baseline, self.candidate)["status"], "inconclusive")

    def test_round_disagreement_is_inconclusive_even_with_low_spread(self):
        self.scale(1.06)
        self.scale(1.04, (0,))
        self.assertEqual(tracker.compare(self.baseline, self.candidate)["status"], "inconclusive")

    def test_rejects_noncomparable_or_corrupt_evidence(self):
        def mutate(path, value):
            row = self.candidate[0]
            for key in path[:-1]:
                row = row[key]
            row[path[-1]] = value
        cases = [(("hardware", "model"), "different CPU"),
                 (("build", "encoded_rustflags"), "-Ctarget-cpu=native"),
                 (("environment", "cpu_affinity_list"), "999"),
                 (("cases", 0, "input_sha256"), "b" * 64),
                 (("cases", 0, "verified_output_checksum"), 9),
                 (("cases", 0, "median_ns"), [1, 1, 1]),
                 (("cases", 0, "automatic_registry_ns"), [float("nan")] * 50),
                 (("cases", 0, "selection", "selected", "required_features"), ["absent_isa"])]
        for path, value in cases:
            with self.subTest(path=path):
                self.candidate = copy.deepcopy(self.baseline)
                mutate(path, value)
                with self.assertRaises(ValueError):
                    tracker.compare(self.baseline, self.candidate)

    def test_rejects_missing_or_duplicate_workloads_and_rounds(self):
        for field in ("cases",):
            self.candidate[0][field].pop()
            with self.assertRaises(ValueError):
                tracker.compare(self.baseline, self.candidate)
        with self.assertRaises(ValueError):
            tracker.compare(self.baseline[:3], self.baseline)


if __name__ == "__main__":
    unittest.main()
