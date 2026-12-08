"""Lower registered raw Detect heads using the existing operation DAG regions."""
import json
import math

from common.spatial_regions import disjoint_union
from salf.common_overlap_adapter import evaluate_salf_overlap
from salf.flat_op.profile import FlatOpGraphView
from salf.flat_op.yolov8n import build_yolov8n_flat_op_profile
from salf.flat_op.mappings import backward_input_regions
from salf.flat_op.stage2_demand import (
    _tile_traces, _regions_for_ref, _boundary_regions, _conv_cost,
    _tile_working_peak, _persistent_reuse_lifetime_peak,
)

CONTRACT = 'raw-detect-dag-regions-v2'


def detect_execution_configurations(profile, *, tile_h, tile_w, bytes_act=1, detect_id=22):
    flat = build_yolov8n_flat_op_profile(profile)
    view = FlatOpGraphView(flat)
    operations = [op for op in flat['operations'] if op['top_module_id'] == detect_id]
    policy = [op for op in operations if op['op_type'] in {'ConvAct', 'Conv2d'}]
    exits = [op for op in operations if '.raw_head.' in op['path']]
    if len(exits) != 3 or len(policy) != 18:
        raise ValueError('Unregistered raw Detect DAG')
    descriptor = dict(operation_ids=[o['id'] for o in operations],
        policy_operation_ids=[o['id'] for o in policy], bytes_act=bytes_act,
        tile_h=tile_h, tile_w=tile_w,
        exit_tensors=[dict(source=o['id'], source_output=0, shape=o['output_shapes'][0]) for o in exits])
    traces = _tile_traces(view, descriptor)
    grids = {(t['exit_ref'], tile.grid_x, tile.grid_y): t for tile, t in traces}
    cached = []
    for tile, trace in traces:
        along = grids.get((trace['exit_ref'], tile.grid_x, tile.grid_y-1))
        across = grids.get((trace['exit_ref'], tile.grid_x-1, tile.grid_y))
        entry = next(iter(trace['boundary_inputs'].values()))
        source = view.operation(entry['source'])['top_module_id']
        raw = disjoint_union(entry['regions'])
        bounds = dict(y0=min(r.y0 for r in raw), x0=min(r.x0 for r in raw),
                      y1=max(r.y1 for r in raw), x1=max(r.x1 for r in raw))
        ends = []
        for strategy in ('II', 'IC'):
            read = 0
            for key, value in trace['boundary_inputs'].items():
                cost = evaluate_salf_overlap(strategy, required_regions=value['regions'],
                    previous_along_regions=_boundary_regions(along,key),
                    previous_across_regions=_boundary_regions(across,key),
                    channels=int(value['shape'][1]), bytes_per_element=bytes_act)
                read += cost.computed_input_B
            ends.append(read)
        op_costs = []
        for op in policy:
            ref = (op['id'],0)
            values=[]
            for strategy in ('II','IC'):
                cost = evaluate_salf_overlap(strategy, required_regions=_regions_for_ref(trace,ref),
                    previous_along_regions=_regions_for_ref(along,ref),
                    previous_across_regions=_regions_for_ref(across,ref),
                    channels=int(op['output_shapes'][0][1]), bytes_per_element=bytes_act)
                area=sum(r.area for r in cost.computed_regions)
                inputs=disjoint_union([backward_input_regions(op,r)[0] for r in cost.computed_regions])
                attrs=op['attributes']; ci=int(op['input_shapes'][0][1]); co=int(op['output_shapes'][0][1])
                kernel=attrs.get('kernel_size',[1,1]); kernel=[kernel,kernel] if isinstance(kernel,int) else kernel
                k=ci//int(attrs.get('groups',1))*int(kernel[0])*int(kernel[1])
                # Registered packed-spatial 6x32x32 analytical timing, not RTL.
                cycles = (max(math.ceil(math.ceil(co/32)*math.ceil(area/32)/6)*(math.ceil(k/32)*32+62),
                              math.ceil(sum(r.area for r in inputs)*ci*bytes_act/192))
                          + math.ceil(area*co*bytes_act/192)) if area else 0
                values.append((_conv_cost(op,cost.computed_regions),cycles))
            op_costs.append(values)
        region=tile.region
        cached.append(dict(tile_id=tile.tile_id,grid_y=tile.grid_y,grid_x=tile.grid_x,
            scale_name=f"P{trace['exit_index']+3}",source_module_id=source,
            output_region=dict(y0=region.y0,x0=region.x0,y1=region.y1,x1=region.x1),
            input_region=bounds, reads=ends,ops=op_costs,
            segment_output_bytes=region.area*int(trace['exit_tensor']['shape'][1])*bytes_act,
            working_B=_tile_working_peak(view,descriptor,trace,bytes_act=bytes_act)))
    configurations=[]
    for depth in range(len(policy)+1):
        tiles=[]
        for cached_tile in cached:
            tile={k:v for k,v in cached_tile.items() if k not in {'ops','reads','working_B'}}
            base=sum(v[0][0] for v in cached_tile['ops'])
            effective=sum(v[int(i<depth)][0] for i,v in enumerate(cached_tile['ops']))
            cycles=sum(v[int(i<depth)][1] for i,v in enumerate(cached_tile['ops']))
            read=cached_tile['reads'][int(depth>0)]
            tile.update(input_bytes=read,new_input_bytes=read,reuse_bytes=0,
                analytical_compute_cycles=cycles,accounted_base_macs=base,
                accounted_recompute_macs=effective-base,accounted_effective_macs=effective)
            tiles.append(tile)
        lifetime=_persistent_reuse_lifetime_peak(view,descriptor,traces,d_ic=depth)
        working=max(t['working_B'] for t in cached)
        configurations.append(dict(d_ic=depth,tiles=tiles,
            policy_assignment=';'.join(f"{op['path']}:{'IC' if i<depth else 'II'}" for i,op in enumerate(policy)),
            read_B=sum(t['input_bytes'] for t in tiles),write_B=sum(t['segment_output_bytes'] for t in tiles),
            base_macs=sum(t['accounted_base_macs'] for t in tiles),
            recompute_extra_macs=sum(t['accounted_recompute_macs'] for t in tiles),
            compute_cycles=sum(t['analytical_compute_cycles'] for t in tiles),
            peak_working_B=working,peak_B=working+int(lifetime['peak_persistent_retained_B']),**lifetime))
    return configurations


def align_detect_rows(rows, configurations):
    """Raw-head boundaries are materialized in both legacy and conservative modes."""
    for row in rows:
        row['raw_detect_execution_contract']=CONTRACT
        if row.get('segment_type') != 'terminal-head':
            continue
        c=configurations[int(row['d_ic'])]
        if int(row['selected_peak_high_B']) != c['peak_B']:
            raise ValueError('Detect execution and lifetime peak disagree')
        for key in ('trace_activation_ema_B','trace_compute_cycles','policy_assignment','recompute_extra_macs'):
            row['pre_region_'+key]=row[key]
        ema=c['read_B']+c['write_B']
        row.update(terminal_region_model=CONTRACT,terminal_region_tiles_json=json.dumps(c['tiles']),
            cost_contract_id=CONTRACT,
            terminal_region_lifetime_model='per-scale DAG working set plus persistent stripe upper bound',
            policy_assignment=c['policy_assignment'],trace_activation_ema_B=ema,
            trace_compute_cycles=c['compute_cycles'],fused_segment_read_write_B=ema,
            fused_input_read_B_no_cache=c['read_B'],fused_output_write_B=c['write_B'],
            base_macs=c['base_macs'],recompute_extra_macs=c['recompute_extra_macs'],
            effective_macs=c['base_macs']+c['recompute_extra_macs'],
            estimated_dram_saving_B=int(row['baseline_layerwise_read_write_B'])-ema)
        row['trace_activation_ema_model']=CONTRACT
        row['strategy_compute_model']=CONTRACT
        baseline=int(row['baseline_layerwise_read_write_B'])
        row['estimated_dram_saving_ratio']=(baseline-ema)/baseline if baseline else 0
    return rows


def previous_detect_tile_changes(profile, rows, configurations, tile_h, tile_w, bytes_act):
    """Diagnostic only: locate the old tile/scale allocation differences."""
    from common.yolo_profile_utils import top_level_modules
    from segment_level.stage3.estimation.yolo_tile_ema_estimator import _shape_general_dataflow_schedule
    modules={int(m['index']):m for m in top_level_modules(profile)}
    changes=[]
    for row in rows:
        if row.get('segment_type')!='terminal-head':continue
        old=_shape_general_dataflow_schedule(row,profile=profile,modules_by_id=modules,
            tile_h=tile_h,tile_w=tile_w,bytes_act=bytes_act)
        current={(t['scale_name'],t['grid_x'],t['grid_y']):t
                 for t in configurations[int(row['d_ic'])]['tiles']}
        for tile in old:
            new=current[tile['scale_name'],tile['grid_x'],tile['grid_y']]
            changes.append(dict(configuration_id=row['configuration_id'],scale=tile['scale_name'],
                grid_x=tile['grid_x'],grid_y=tile['grid_y'],old_read_B=tile['input_bytes'],
                new_read_B=new['input_bytes'],old_cycles=tile['analytical_compute_cycles'],
                new_cycles=new['analytical_compute_cycles'],old_write_B=tile['segment_output_bytes'],
                new_write_B=new['segment_output_bytes']))
    return changes
