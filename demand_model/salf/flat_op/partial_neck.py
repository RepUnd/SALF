"""Exact analytical adapter for module-complete partial neck candidates.

No full-neck halo, lateral-source execution, or consumer cost is inherited.
The existing operation DAG defines both demand seeds and external tensor ports.
"""
from __future__ import annotations
import json
from pathlib import Path
from segment_level.stage2.segment_resource_feasibility import BufferDecision, assess_segment_buffer
from common.execution_ownership import explicit_execution_module_ids
from common.boundary_tensor_policy import CONSERVATIVE_DRAM, boundary_policy_annotation
from .yolov8n import build_yolov8n_flat_op_profile
from .profile import FlatOpGraphView
from .stage1 import assess_operation_group
from .module_lifetime_alignment import _operation_span, _load_or_build_lifetime_catalog

CONTRACT = 'module-partial-neck-v1'


def build_partial_neck_configurations(profile_path, candidate, *, tile_h, tile_w,
                                      bytes_act, fm_buffer_kb, concat_mode,
                                      boundary_policy):
    path = Path(profile_path).resolve()
    owners = explicit_execution_module_ids(candidate)
    if not owners or len(owners) != 2 or candidate.get('candidate_contract_id') != CONTRACT:
        raise ValueError('partial neck requires two explicit executable modules')
    flat = build_yolov8n_flat_op_profile(json.loads(path.read_text()), source_path=str(path))
    span = _operation_span(flat, owners)
    check = assess_operation_group(FlatOpGraphView(flat), list(span))
    if not check['supported']:
        raise ValueError('invalid partial neck: ' + check['reason_code'])
    for field, actual in [('boundary_input_tensors', check['entry_tensors']),
                          ('boundary_output_tensors', check['exit_tensors'])]:
        if json.loads(candidate[field]) != actual:
            raise ValueError('partial neck boundary contract mismatch: ' + field)
    catalog, _ = _load_or_build_lifetime_catalog(
        path, flat, required_spans={span}, tile_h=tile_h, tile_w=tile_w,
        bytes_act=bytes_act, maximum_operations=20, cache_root=None)
    op_by_id = {op['id']: op for op in flat['operations']}
    policy_ops = [op_by_id[oid]['path'] for oid in span if op_by_id[oid]['policy_bearing']]
    rows = []
    for exact in catalog['stage2_configurations']:
        depth = int(exact['d_ic']); peak = int(exact['B_peak_high_B'])
        count = len(policy_ops)
        suffix = 'II' if depth == 0 else ('IC' if depth == count else f'HYBRID-dIC{depth}')
        valid_contract = boundary_policy == CONSERVATIVE_DRAM and concat_mode != 'cut-boundary'
        capacity = None if fm_buffer_kb is None else fm_buffer_kb * 1024
        fits = assess_segment_buffer(peak, capacity) is BufferDecision.FITS
        status = ('structural-boundary' if not valid_contract else
                  'conditional-fusion-capable' if fits else 'buffer-sensitive')
        reason = ('partial neck requires conservative-dram and an enabled Concat model'
                  if not valid_contract else 'exact partial-neck demand ' + ('fits capacity' if fits else 'exceeds or lacks capacity'))
        row = dict(candidate)
        row.update(boundary_policy_annotation(boundary_policy))
        row.update(
            strategy_preexpanded=CONTRACT, resource_model='partial_neck_exact_dag',
            tile_h=tile_h, tile_w=tile_w, bytes_act=bytes_act, fm_buffer_kb=fm_buffer_kb,
            requested_concat_mode=concat_mode,
            concat_mode='materialized-dram-backed' if valid_contract else 'cut-boundary',
            status=status, reason=reason, configuration_id=f"{candidate['segment_id']}|T{tile_h}x{tile_w}|{suffix}",
            d_ic=depth, overlap_policy=exact['overlap_policy'], overlap_pattern=exact['overlap_pattern'],
            policy_layer_count=count,
            policy_assignment=';'.join(f"{oid}:{'IC' if i < depth else 'II'}" for i,oid in enumerate(policy_ops)) or '-',
            strategy_buffer_model=exact['resource_model'],
            selected_overlap_policy=exact['overlap_policy'],
            selected_peak_low_B=peak, selected_peak_high_B=peak,
            peak_low_B=peak, peak_high_B=peak,
            trace_activation_ema_B=int(exact['activation_ema_B']),
            fused_segment_read_write_B=int(exact['activation_ema_B']),
            fused_input_read_B_no_cache=int(exact['boundary_input_read_B']),
            fused_output_write_B=int(exact['boundary_output_write_B']),
            baseline_layerwise_read_write_B=int(exact['baseline_singleton_activation_ema_B']),
            estimated_activation_ema_saving_B=int(exact['activation_ema_saving_B']),
            base_macs=int(exact['base_macs']), recompute_extra_macs=int(exact['recompute_extra_macs']),
            effective_macs=int(exact['effective_macs']),
            peak_working_B=int(exact['peak_working_B']),
            peak_persistent_retained_B=int(exact['peak_persistent_retained_B']),
            num_tiles_total=int(exact['tile_count']), fallback_policy='none', fallback_applied='no',
            boundary_input_producers=','.join(sorted({r['source'] for r in check['entry_tensors']})),
        )
        rows.append(row)
    return rows
