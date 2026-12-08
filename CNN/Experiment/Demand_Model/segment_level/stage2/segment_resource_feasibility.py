"""Shared Stage 2 Feature Map capacity assessment for a costed segment."""
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import Enum


class BufferDecision(Enum):
    FITS = "fits"
    PEAK_EXCEEDS_CAPACITY = "peak-exceeds-capacity"
    LOWER_BOUND_EXCEEDS_CAPACITY = "lower-bound-exceeds-capacity"
    UNKNOWN = "unknown"


def assess_segment_buffer(
    peak_bytes: int | None,
    capacity_bytes: int | None,
    *,
    lower_bound_bytes: int | None = None,
) -> BufferDecision:
    """Compare one strategy's modeled peak (or peak upper bound) to capacity.

    A model with a range can distinguish a definite overflow at its lower
    bound from a strategy whose conservative upper estimate exceeds capacity.
    Structural legality and deriving the peak belong to the model evaluator.
    """
    if peak_bytes is None or capacity_bytes is None:
        return BufferDecision.UNKNOWN
    if lower_bound_bytes is not None and lower_bound_bytes > capacity_bytes:
        return BufferDecision.LOWER_BOUND_EXCEEDS_CAPACITY
    if peak_bytes > capacity_bytes:
        return BufferDecision.PEAK_EXCEEDS_CAPACITY
    return BufferDecision.FITS


@dataclass(frozen=True, slots=True)
class SegmentAssessment:
    strategy: dict
    traffic_bytes: int
    peak_bytes: int
    decision: BufferDecision


def evaluate_segment_strategies(
    strategies: Iterable[dict], *, capacity_bytes: int, peak_field: str, traffic_field: str
) -> Iterator[SegmentAssessment]:
    """Assess costed strategies in input order, including over-capacity options.

    Both fields are byte counts supplied by the model's evaluator. Keep its
    original row for policy, execution and tie-breaking data used downstream.
    """
    for row in strategies:
        peak = int(row[peak_field])
        yield SegmentAssessment(row, int(row[traffic_field]), peak,
                                assess_segment_buffer(peak, capacity_bytes))
