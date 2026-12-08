"""Shared IC, II, and IE overlap-handling semantics."""

from __future__ import annotations

from collections.abc import Callable

from . import ic, ie, ii
from .cost import (
    AggregateStrategyCost,
    OverlapContext,
    OverlapPartition,
    StrategyCost,
    aggregate_strategy_steps,
    partition_overlap,
)


StrategyEvaluator = Callable[[OverlapContext], StrategyCost]
STRATEGIES: dict[str, StrategyEvaluator] = {
    "IC": ic.evaluate,
    "II": ii.evaluate,
    "IE": ie.evaluate,
}


def evaluate(strategy: str, context: OverlapContext) -> StrategyCost:
    normalized = strategy.strip().upper()
    try:
        evaluator = STRATEGIES[normalized]
    except KeyError as error:
        raise ValueError(f"unsupported overlap strategy: {strategy}") from error
    return evaluator(context)


__all__ = [
    "AggregateStrategyCost",
    "OverlapContext",
    "OverlapPartition",
    "STRATEGIES",
    "StrategyCost",
    "aggregate_strategy_steps",
    "evaluate",
    "partition_overlap",
]

