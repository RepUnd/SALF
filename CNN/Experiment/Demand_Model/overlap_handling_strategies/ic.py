"""IC: along-track internal reuse and across-track recomputation."""

from __future__ import annotations

from .cost import OverlapContext, StrategyCost, build_strategy_cost


def evaluate(context: OverlapContext) -> StrategyCost:
    return build_strategy_cost(
        context,
        strategy="IC",
        across_action="recompute",
    )

