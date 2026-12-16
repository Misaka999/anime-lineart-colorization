"""Reference choice and paired aggregation checks with no model or dataset."""

import unittest

from evaluation.evaluate_pairs import Scores
from experiments.report_comparison import summarize
from experiments.run_comparison import history, select_backup


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.pick = dict(pair_id="amy_0112", target_frame="0112", temporal_ref="0111", visual_ref="0111")
        self.candidates = [dict(pair_id="amy_0112", ref_frame=ref, cosine_similarity=score)
                           for ref, score in zip(history("0112"), [0.6, 0.8, 0.8, 0.9], strict=True)]

    def test_backup_excludes_primary_and_breaks_ties_by_recency(self):
        self.assertEqual(select_backup(self.pick, self.candidates), "0110")
        self.candidates[1]["cosine_similarity"] = 0.95
        self.pick["visual_ref"] = "0109"
        self.assertEqual(select_backup(self.pick, self.candidates), "0109")

    def test_incomplete_or_future_candidate_is_rejected(self):
        with self.assertRaises(ValueError):
            select_backup(self.pick, self.candidates[1:])
        self.candidates[0]["ref_frame"] = "0113"
        with self.assertRaises(ValueError):
            select_backup(self.pick, self.candidates)

    def test_pooled_scores_and_fixed_fallback_primary(self):
        def case(target, primary, visual, backup, base, auto, fused, fills):
            pick = dict(target_frame=target, temporal_ref=primary, visual_ref=visual, fallback_backup_ref=backup)
            return dict(pick=pick, fills=fills, scores=dict(temporal=base, automatic=auto, fallback=fused))

        small = Scores(0, 1, 0, 1)
        large = Scores(9, 9, 2, 2)
        rows = summarize([
            case("0112", "0111", "0110", "0110", small, Scores(1, 1, 1, 1), small, 0),
            case("0113", "0112", "0112", "0110", large, large, Scores(8, 9, 1, 2), 1),
        ])
        self.assertEqual(rows[0]["reference_b"], "0110")
        self.assertEqual(rows[2]["pixel_a_pct"], "90.0000")
        self.assertEqual(rows[2]["pixel_delta_pp"], "+10.0000")
        self.assertEqual(rows[3]["reference_b"], "0111")
        self.assertEqual(rows[3]["fallback_backup"], "0110")
        self.assertEqual(rows[-1]["region_delta_pp"], "-33.3333")
        self.assertEqual(rows[-1]["filled_model_regions"], 1)
