"""Complete-cover candidate ordering without roofline FPS/dominance pruning."""
from functools import lru_cache
import hashlib
import json
from dataclasses import asdict, is_dataclass

from segment_level.stage3.core.performance_utils import execution_module_ids_from_stage2_row
from segment_level.stage3.selection.yolo_segment_optimizer import _allowed_statuses, _activation_saving


class EnumerationBudgetExceeded(ValueError):
    pass


def ranked_ema_partitions(rows, module_ids, *, selection_policy, limit=64, state_limit=100000,
                          standalone_admitted=None, ranking='ema', seed_ema=False):
    """Return ordered complete covers within the admitted catalog.

    Standalone modules fill uncovered ownership. Zero/negative-saving alternatives
    are retained because their event schedules may be faster. Top-k truncation is
    an explicit search budget, not a claim of Stage-4 timing dominance.
    EMA ordering is exact additive cost; cycle-saving ordering is only a search
    heuristic. An optional EMA seed precedes that heuristic prefix.
    """
    if limit < 1 or state_limit < 1:
        raise ValueError('partition search limits must be positive')
    if ranking not in {'ema','estimated-cycle-saving'}:
        raise ValueError('Unknown partition ordering')
    if seed_ema:
        # A cheap complete EMA cover guards against an overly narrow timing
        # heuristic prefix. Both enumerations are charged to the state budget.
        ids=list(module_ids)
        seeds,seed_info=ranked_ema_partitions(rows,ids,selection_policy=selection_policy,
            limit=1,state_limit=state_limit,standalone_admitted=standalone_admitted)
        remaining=state_limit-seed_info['states_visited']
        if remaining<=0:
            raise EnumerationBudgetExceeded('Partition seed state budget exceeded; feasibility unknown')
        choices,info=ranked_ema_partitions(rows,ids,selection_policy=selection_policy,
            limit=limit,state_limit=remaining,standalone_admitted=standalone_admitted,ranking=ranking)
        merged=[];seen=set()
        for selection in seeds+choices:
            key=tuple(r['configuration_id'] for r in selection)
            if key not in seen:
                merged.append(selection);seen.add(key)
        info.update(candidate_order='EMA-seeded-'+ranking,
            states_visited=seed_info['states_visited']+info['states_visited'],state_limit=state_limit,
            enumeration_truncated=info['enumeration_truncated'] or len(merged)>limit,
            candidate_count=min(limit,len(merged)))
        return merged[:limit],info
    ids = sorted(set(module_ids))
    if standalone_admitted is None:
        standalone_admitted = {module: True for module in ids}
    if set(standalone_admitted) != set(ids):
        raise ValueError('Standalone admission map must cover every module')
    bits = {m: 1 << i for i, m in enumerate(ids)}
    choices = {m: [] for m in ids}
    catalog = []
    for row in rows:
        if row.get('status') not in _allowed_statuses(selection_policy):
            continue
        owners = execution_module_ids_from_stage2_row(row)
        if not owners or not set(owners) <= set(ids):
            raise ValueError('Invalid partition ownership')
        mask = sum(bits[m] for m in set(owners))
        index = len(catalog)
        catalog.append(row)
        score=(_activation_saving(row) if ranking=='ema'
               else int(row['estimated_cycle_saving']))
        choices[min(owners)].append((mask, score, index))
    visited = 0
    truncated = False

    @lru_cache(None)
    def solve(remaining):
        nonlocal visited, truncated
        visited += 1
        if visited > state_limit:
            raise EnumerationBudgetExceeded('Partition enumeration state budget exceeded; feasibility unknown')
        if not remaining:
            return ((0, ()),)
        bit = remaining & -remaining
        module = ids[bit.bit_length()-1]
        options = list(solve(remaining ^ bit)) if standalone_admitted[module] else []
        for mask, saving, index in choices[module]:
            if remaining & mask != mask:
                continue
            options.extend((saving+score, (index,)+selected)
                           for score, selected in solve(remaining ^ mask))
        options.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
        truncated |= len(options) > limit
        return tuple(options[:limit])

    ranked = solve((1 << len(ids))-1)
    return [[catalog[i] for i in indices] for _, indices in ranked], {
        'candidate_limit': limit, 'state_limit': state_limit, 'states_visited': visited,
        'candidate_count': len(ranked), 'enumeration_truncated': truncated,
        'stage3_fps_filter_applied': False,
        'disabled_standalone_modules': [module for module in ids if not standalone_admitted[module]],
        'candidate_order': ranking,
        'scope': 'admitted complete module partitions; fixed global tile; ordering is not Stage-4 dominance',
    }


def stage4_objective_key(outcome, objective):
    """Lower is better; exact FPS ties favor lower activation EMA."""
    if objective == 'fps-opt':
        return (-float(outcome['fps']), int(outcome['stage4_activation_ema_B']))
    if objective == 'ema-opt':
        return (int(outcome['stage4_activation_ema_B']),)
    raise ValueError('Unknown Stage-4 objective')


def expanding_ema_partitions(rows, module_ids, *, metadata, initial_limit, raw_limit,
                             state_limit, enumerate_fn=ranked_ema_partitions, **kwargs):
    """Grow exact top-k prefixes without charging duplicates as replay evaluations.

    Raw lowering work and cumulative enumeration states remain bounded separately.
    Only a fully exhausted catalog proves infeasibility; any budget stop is unknown.
    """
    if min(initial_limit, raw_limit, state_limit) < 1:
        raise ValueError('partition search limits must be positive')
    requested = min(initial_limit, raw_limit)
    consumed = states = 0
    metadata.update(enumeration_rounds=[], enumeration_truncated=True,
                    raw_candidate_limit=raw_limit, total_states_visited=0)
    while True:
        try:
            partitions, info = enumerate_fn(rows, module_ids, limit=requested,
                state_limit=state_limit-states, **kwargs)
        except EnumerationBudgetExceeded:
            metadata.update(enumeration_truncated=True, budget_reason='enumeration-state-limit',
                            total_states_visited=state_limit)
            return
        states += info['states_visited']
        metadata.update({k: v for k, v in info.items() if k not in {'candidate_limit', 'state_limit'}},
                        enumeration_prefix_limit=requested, total_states_visited=states,
                        state_limit=state_limit)
        metadata['enumeration_rounds'].append(dict(requested=requested,
            returned=len(partitions), states_visited=info['states_visited']))
        for partition in partitions[consumed:]:
            consumed += 1
            yield partition
        if not info['enumeration_truncated']:
            return
        if requested == raw_limit or states >= state_limit:
            metadata['budget_reason'] = ('raw-candidate-limit' if requested == raw_limit
                                        else 'enumeration-state-limit')
            return
        requested = min(raw_limit, requested*2)


def execution_equivalence_key(workloads, **schedule_context):
    """Fingerprint lowered execution, not equal aggregate EMA/FPS.

    Keep all workload fields (including unknown future fields) except explicit
    provenance labels. Normalize unit IDs and their references by execution
    order. This deliberately misses some equivalences rather than merging plans
    whose scheduling, allocation, ownership or accounting may differ.
    Call only after behavior and cost validation; cache scope is one search.
    """
    ids = {str(w.get('unit_id', w['segment_id'])): i for i, w in enumerate(workloads)}
    if len(ids) != len(workloads):
        raise ValueError('Duplicate execution unit IDs')

    def encode(value):
        if is_dataclass(value):
            return asdict(value)
        if isinstance(value, dict):
            return {k: encode(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [encode(v) for v in value]
        return value

    units = []
    for index, workload in enumerate(workloads):
        unit = encode(workload)
        unit['unit_id'] = unit['segment_id'] = index
        certificate = unit.get('buffer_lifetime_certificate', {})
        certificate.pop('configuration_id', None)
        for tile in unit['tiles']:
            tile['required_regions'] = [[ids[str(producer)], region]
                                       for producer, region in tile['required_regions']]
        units.append(unit)
    payload = dict(contract='lowered-workload-equivalence-v1',
                   schedule_context=schedule_context, workloads=units)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()
