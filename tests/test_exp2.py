import random
import unittest
from unittest.mock import patch

from exp2.completeness import run_minimality_pruning
from exp2.eval_core import CircuitComponent
from exp2.legacy_corruption import randomized_sources
from exp2.run_path_patching import build_argparser, _validate_args, _run_config

CLEAN = ("Box A contains the apple. Box B contains the book. "
         "Swap the items of Box B and Box A. "
         "Question: Which item does Box A contain? Answer: Box A contains the")
POOL = ["apple", "book", "cup", "pencil", "hat"]


class DiscoveryTests(unittest.TestCase):
    def test_archived_example(self):
        state = random.getstate()
        expected = ("Box Z contains the cup. Box X contains the pencil. "
                    "Swap the items of Box Z and Box X. "
                    "Question: Which item does Box Z contain? Answer:")
        self.assertEqual(randomized_sources([CLEAN], POOL, 20), [expected])
        self.assertEqual(random.getstate(), state)

    def test_second_box_and_exclusion(self):
        query_b = CLEAN.replace("does Box A", "does Box B").split(" Answer:")[0] + " Answer:"
        for seed in range(25):
            result, = randomized_sources([query_b], POOL, seed)
            second = result.split(". ")[1].split()[1]
            self.assertIn(f"Which item does Box {second} contain?", result)
            for original in ("Box A ", "Box B ", "apple", "book"):
                self.assertNotIn(original, result)

    def test_reject_invalid_prompts_and_pool(self):
        for prompt, pool in [(CLEAN, ["cup"]), ("Box C contains the hat. " + CLEAN, POOL),
                             (CLEAN.replace("does Box A", "does Box B"), POOL)]:
            with self.assertRaises(ValueError):
                randomized_sources([prompt], pool, 20)

    def test_runner_modes(self):
        parser = build_argparser()
        self.assertEqual(parser.parse_args([]).counterfactual_mode, "path_patching_shifted")
        flags = ["--counterfactual-mode", "legacy_randomized"]
        with self.assertRaises(ValueError):
            _validate_args(parser.parse_args(flags))
        flags += ["--num-boxes", "2", "--prompt-format", "raw"]
        args = parser.parse_args(flags)
        _validate_args(args)
        self.assertEqual(len(_run_config(args)["objects_sha256"]), 64)
        with self.assertRaises(ValueError):
            _validate_args(parser.parse_args(flags + ["--datafile", __file__]))


class PruningTests(unittest.TestCase):
    def check_rule(self, metric, before, after, threshold, rule, removed):
        component = CircuitComponent("value_fetcher", "last_token", "blocks.0.attn.hook_z", 0, 0, 1)
        with patch("exp2.completeness.evaluate_metrics",
                   side_effect=[{metric: before}, {metric: after}]):
            kept, report = run_minimality_pruning(
                model=None, dataloader=None, device=None, components=[component],
                mean_activations={}, hook_names=[], primary_metric=metric,
                minimality_threshold=threshold,
                minimality_criterion="retention" if rule == "retention" else "minimality-py",
                ablate_non_circuit_positions=True, preserve_all_heads_at_circuit_positions=False,
            )
        self.assertEqual(report["removal_rule"], rule)
        self.assertEqual(not kept, removed)

    def test_signed(self):
        self.check_rule("mean_label_logit", 12, 11.95, .01, "signed_drop", False)
        self.check_rule("mean_candidate_margin", -2, -1, .01, "signed_drop", True)
        self.check_rule("mean_label_logit", .01, 0, .01, "signed_drop", False)

    def test_relative(self):
        self.check_rule("candidate_accuracy", .505, .5, .008, "relative_drop", False)
        self.check_rule("mean_label_prob", .501, .5, .01, "relative_drop", True)
        self.check_rule("mean_label_prob", 0, 0, .01, "relative_drop", False)

    def test_retention(self):
        self.check_rule("candidate_accuracy", 1, .99, .99, "retention", True)
