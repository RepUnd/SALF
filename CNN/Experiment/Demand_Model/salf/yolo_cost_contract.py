"""Shared cost definitions and Stage-3/4 accounting reconciliation."""
import math

CONTRACT_ID = 'yolo-raw-head-activation-cost-v1'


def hardware_contract(hw):
    # Current coordinate/cycle models are registered for this array only.
    if hw.mac_count != 6144 or hw.macs_per_cycle_per_unit != 1:
        raise ValueError('Unsupported YOLO compute hardware: requires 6x32x32, 6144 MAC/cycle')
    if not 0 < hw.compute_efficiency <= 1:
        raise ValueError('Compute efficiency must be in (0,1]')
    if not (0 < hw.dram_efficiency <= 1) or any(
        not math.isfinite(v) or v <= 0 for v in [hw.freq_hz, hw.memory_rate_Bps]
    ):
        raise ValueError('Hardware clock and effective bandwidth must be finite and positive')
    return dict(contract_id=CONTRACT_ID, activation_bits=8, weight_bits=8,
                compute_architecture='6x32x32', clock_hz=hw.freq_hz,
                compute_efficiency=hw.compute_efficiency,
                efficiency_model='ceil(registered execution cycles / compute_efficiency)',
                effective_dram_Bps=hw.memory_rate_Bps,
                dram_bytes_per_cycle=hw.memory_rate_Bps/hw.freq_hz,
                ema_scope='activation reads+writes only; weight traffic excluded',
                output_boundary='raw Detect tensors before DFL/decode/formatting/NMS',
                buffer_scope='live-region workspace plus Stage-4 DMA reservation',
                fps_roles={'stage3':'estimate', 'stage4':'event-replay admission'})


def reconcile_units(selected, baseline_units, demands, lifetime_report, workloads):
    from segment_level.stage3.core.performance_utils import execution_module_ids_from_stage2_row
    selections = {tuple(execution_module_ids_from_stage2_row(r)): r for r in selected}
    baselines = {tuple(execution_module_ids_from_stage2_row(u)): u for u in baseline_units}
    fallback = {r['module_id']: r for r in lifetime_report['module_fallbacks']}
    covered = []
    rows = []
    for unit in workloads:
        owners = tuple(unit['execution_modules'])
        covered.extend(owners)
        selected_row = selections.get(owners)
        if selected_row is not None:
            expected_ema = int(selected_row['trace_activation_ema_B'])
            expected_write = int(selected_row['fused_output_write_B'])
            base = int(selected_row['base_macs'])
            extra = int(selected_row['recompute_extra_macs'])
            peak = int(selected_row['selected_peak_high_B'])
        else:
            if len(owners) != 1 or owners not in baselines:
                raise ValueError('Reconciliation has no standalone cost reference')
            expected_ema = int(baselines[owners]['activation_ema_bytes'])
            expected_write = sum(t['output_write_bytes'] for t in baselines[owners]['tile_trace'])
            base = int(demands[owners[0]]['macs'])
            extra = 0
            peak = int(fallback[owners[0]]['B_peak_high_B'])
        actual_ema = sum(t['read_bytes']+t['write_bytes'] for t in unit['tiles'])
        actual_write = sum(t['write_bytes'] for t in unit['tiles'])
        effective = sum(t['accounted_effective_macs'] for t in unit['tiles'])
        actual_base = sum(t['accounted_base_macs'] for t in unit['tiles'])
        actual_extra = sum(t['accounted_recompute_macs'] for t in unit['tiles'])
        if (actual_ema, actual_write, actual_base, actual_extra, effective, unit['peak_fm_buffer_B']) != (
            expected_ema, expected_write, base, extra, base+extra, peak):
            raise ValueError(f"Stage-3/4 cost mismatch in {unit['unit_id']}: "
                             f"actual={(actual_ema, actual_base, actual_extra, effective, unit['peak_fm_buffer_B'])}, "
                             f"expected={(expected_ema, base, extra, base+extra, peak)}")
        rows.append(dict(unit_id=unit['unit_id'], execution_modules=list(owners),
            stage3_activation_ema_B=expected_ema, stage4_activation_ema_B=actual_ema,
            stage3_read_B=expected_ema-expected_write, stage4_read_B=actual_ema-actual_write,
            stage3_write_B=expected_write, stage4_write_B=actual_write,
            ema_difference_B=actual_ema-expected_ema, base_macs=base,
            recompute_macs=extra, effective_macs=effective, internal_live_peak_B=peak,
            stage3_base_macs=base, stage4_base_macs=actual_base,
            stage3_recompute_macs=extra, stage4_recompute_macs=actual_extra,
            stage3_effective_macs=base+extra, stage4_effective_macs=effective,
            effective_macs_difference=effective-base-extra,
            stage4_compute_cycles=sum(t['compute_cycles'] for t in unit['tiles']),
            timing_source=unit['timing_source'], passed=True))
    if sorted(covered) != sorted(demands):
        raise ValueError('Reconciliation requires exactly-once complete module coverage')
    return dict(contract_id=CONTRACT_ID, passed=True, units=rows,
                activation_ema_B=sum(r['stage4_activation_ema_B'] for r in rows),
                effective_macs=sum(r['effective_macs'] for r in rows),
                mac_verification='accounting conservation; normalized raw Detect uses independently audited DAG-region MACs; other tile MACs may be allocated metadata; no RTL measurement',
                timing_note='Stage-3 roofline FPS need not equal scheduled Stage-4 FPS',
                buffer_note='Stage-4 reservation adds slots and concurrent units to internal live peaks')
