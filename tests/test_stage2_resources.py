"""Boundary cases for the model-independent Stage 2 admission contract."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "CNN/Experiment/Demand_Model"))
from segment_level.stage2.segment_resource_feasibility import (
    BufferDecision, assess_segment_buffer, evaluate_segment_strategies,
)


class SegmentResources(unittest.TestCase):
    def test_exact_fit_and_overflow_keep_both_candidates(self):
        rows = [{"peak": 1024, "traffic": 8192}, {"peak": 1025, "traffic": 64}]
        exact, over = evaluate_segment_strategies(
            iter(rows), capacity_bytes=1024, peak_field="peak", traffic_field="traffic"
        )
        self.assertIs(exact.strategy, rows[0])
        self.assertEqual((exact.peak_bytes, exact.traffic_bytes, exact.decision),
                         (1024, 8192, BufferDecision.FITS))
        self.assertIs(over.decision, BufferDecision.PEAK_EXCEEDS_CAPACITY)

    def test_bounds_and_unavailable_estimates(self):
        self.assertIs(assess_segment_buffer(1200, 1024, lower_bound_bytes=1025),
                      BufferDecision.LOWER_BOUND_EXCEEDS_CAPACITY)
        self.assertIs(assess_segment_buffer(1200, 1024, lower_bound_bytes=1024),
                      BufferDecision.PEAK_EXCEEDS_CAPACITY)
        self.assertIs(assess_segment_buffer(None, 1024), BufferDecision.UNKNOWN)
        self.assertIs(assess_segment_buffer(1024, None), BufferDecision.UNKNOWN)
