"""II: internal reuse on both along-track and across-track sides."""

from __future__ import annotations

from .cost import OverlapContext, StrategyCost, build_strategy_cost


def evaluate(context: OverlapContext) -> StrategyCost:
    return build_strategy_cost(
        context,
        strategy="II",
        across_action="internal",
    )

