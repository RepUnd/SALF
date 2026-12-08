"""Independent pixel-set oracle for the registered two-branch raw Detect head.

No FlatOp, common region, overlap, cost, or execution-estimator helpers are used.
Storage is the declared working-set + persistent-stripe upper-bound contract,
not a claim of exact cycle-level allocation or RTL timing.
"""
import math
import json
from functools import lru_cache


def _points(y0,x0,y1,x1):
    return {(y,x) for y in range(y0,y1) for x in range(x0,x1)}


def _box(points):
    return dict(y0=min(y for y,x in points),x0=min(x for y,x in points),
                y1=max(y for y,x in points)+1,x1=max(x for y,x in points)+1) if points else None


def _input(points,op):
    attrs=op['attributes']; kh,kw=attrs['kernel_size']; ph,pw=attrs['padding']
    _,ci,h,w=op['input_shape']
    return {(y+dy-ph,x+dx-pw) for y,x in points for dy in range(kh) for dx in range(kw)
            if 0<=y+dy-ph<h and 0<=x+dx-pw<w}


def reference_detect(profile, *, tile_h, tile_w, bytes_act=1, detect_id=22):
    if min(tile_h,tile_w,bytes_act)<=0:
        raise ValueError('Reference tile and precision must be positive')
    layers={o['path']:o for o in profile['layers']}
    policy=[]; scales=[]
    for scale in range(3):
        branches=[]
        for name in ('cv2','cv3'):
            chain=[layers[f'model.{detect_id}.{name}.{scale}.{i}'+('.conv' if i<2 else '')]
                   for i in range(3)]
            for i,op in enumerate(chain):
                a=op['attributes']
                if (op['module_type']!='Conv2d' or a.get('stride')!=[1,1]
                    or a.get('dilation',[1,1])!=[1,1] or int(a.get('groups',1))!=1
                    or a['kernel_size'] not in ([3,3],[1,1])
                    or a['padding']!=[k//2 for k in a['kernel_size']]
                    or op['input_shape'][0]!=1 or op['output_shape'][0]!=1
                    or op['input_shape'][2:]!=op['output_shape'][2:]
                    or (i and chain[i-1]['output_shape']!=op['input_shape'])):
                    raise ValueError('Unregistered independent Detect reference shape/attributes')
            policy.extend(chain);branches.append(chain)
        if branches[0][0]['input_shape']!=branches[1][0]['input_shape']:
            raise ValueError('Detect branch sources disagree')
        _,ci,h,w=branches[0][0]['input_shape']
        co=sum(b[-1]['output_shape'][1] for b in branches)
        channels={'source':ci,'raw':co}
        for b in branches:
            channels.update({op['path']:op['output_shape'][1] for op in b})
        tiles={}
        for gx,x0 in enumerate(range(0,w,tile_w)):
            for gy,y0 in enumerate(range(0,h,tile_h)):
                core=_points(y0,x0,min(h,y0+tile_h),min(w,x0+tile_w))
                regions={'raw':core,'source':set()}
                for chain in branches:
                    needed=core
                    for op in reversed(chain):
                        regions[op['path']]=needed
                        needed=_input(needed,op)
                    regions['source'] |= needed
                # Execute cv2 then cv3; keep first branch result until concat.
                ordered=[op['path'] for b in branches for op in b]+['raw']
                release={ordered[i]:i+1 for i in range(6)}
                release[ordered[2]]=release[ordered[5]]=release['raw']=6
                peak=0
                for step in range(7):
                    live=(len(regions['source'])*ci if step<=3 else 0)
                    live+=sum(len(regions[key])*channels[key] for i,key in enumerate(ordered)
                              if i<=step<=release[key])
                    peak=max(peak,live*bytes_act)
                tiles[gx,gy]=dict(regions=regions,working_B=peak)
        scales.append(dict(tiles=tiles,channels=channels,branches=branches))
    index={op['path']:i for i,op in enumerate(policy)}
    results=[]
    for depth in range(len(policy)+1):
        totals=dict(read_B=0,write_B=0,base_macs=0,recompute_extra_macs=0,
                    peak_working_B=0,peak_persistent_retained_B=0,compute_cycles=0)
        events=[]
        for scale,model in enumerate(scales):
            tiles=model['tiles'];ch=model['channels']
            for (gx,gy),tile in tiles.items():
                regions=tile['regions']
                along=tiles.get((gx,gy-1),{}).get('regions',{})
                across=tiles.get((gx-1,gy),{}).get('regions',{})
                retained=regions['source'] & (along.get('source',set()) |
                                               (across.get('source',set()) if depth==0 else set()))
                read=(len(regions['source'])-len(retained))*ch['source']*bytes_act
                write=len(regions['raw'])*ch['raw']*bytes_act
                ops=[];base=extra=cycles=0
                for chain in model['branches']:
                    for op in chain:
                        key=op['path'];required=regions[key]
                        ay=required & along.get(key,set());ax=required & across.get(key,set())
                        computed=required-(ay if index[key]<depth else ay|ax)
                        ii=required-(ay|ax)
                        ci=op['input_shape'][1];co=op['output_shape'][1]
                        kh,kw=op['attributes']['kernel_size'];per_pixel=ci*co*kh*kw
                        bm=len(ii)*per_pixel;em=(len(computed)-len(ii))*per_pixel
                        area=len(computed);input_points=_input(computed,op)
                        waves=math.ceil(math.ceil(co/32)*math.ceil(area/32)/6)
                        oc=(max(waves*(math.ceil(ci*kh*kw/32)*32+62),
                                math.ceil(len(input_points)*ci*bytes_act/192))+
                            math.ceil(area*co*bytes_act/192)) if area else 0
                        base+=bm;extra+=em;cycles+=oc
                        ops.append(dict(path=key,strategy='IC' if index[key]<depth else 'II',
                            required_region=_box(required),input_region=_box(_input(required,op)),
                            computed_pixels=len(computed),along_retained_pixels=len(ay),
                            across_only_pixels=len(ax-ay),base_macs=bm,recompute_macs=em,
                            compute_cycles=oc))
                events.append(dict(scale_name=f'P{scale+3}',grid_x=gx,grid_y=gy,
                    output_region=_box(regions['raw']),input_region=_box(regions['source']),
                    read_B=read,write_B=write,retained_input_B=len(retained)*ch['source']*bytes_act,
                    base_macs=base,recompute_extra_macs=extra,compute_cycles=cycles,operations=ops))
                totals['read_B']+=read;totals['write_B']+=write
                totals['base_macs']+=base;totals['recompute_extra_macs']+=extra
                totals['compute_cycles']+=cycles
                totals['peak_working_B']=max(totals['peak_working_B'],tile['working_B'])
            # Independently reconstruct the declared full-track retention bound.
            for gx in sorted({x for x,y in tiles}):
                incoming={k:set() for k in ch};outgoing={k:set() for k in ch};along_peak=0
                for x,gy in tiles:
                    if x!=gx:continue
                    current=tiles[x,gy]['regions'];prev=tiles.get((x,gy-1),{}).get('regions',{})
                    left=tiles.get((x-1,gy),{}).get('regions',{})
                    right=tiles.get((x+1,gy),{}).get('regions',{})
                    along_peak=max(along_peak,sum(len(current[k]&prev.get(k,set()))*ch[k]*bytes_act for k in ch))
                    for k in ch:
                        enabled=(depth==0 if k=='source' else k=='raw' or index[k]>=depth)
                        if enabled:
                            incoming[k] |= current[k]&left.get(k,set())
                            outgoing[k] |= current[k]&right.get(k,set())
                stripe=max(sum(len(v)*ch[k]*bytes_act for k,v in incoming.items()),
                           sum(len(v)*ch[k]*bytes_act for k,v in outgoing.items()))
                totals['peak_persistent_retained_B']=max(totals['peak_persistent_retained_B'],stripe+along_peak)
        totals['peak_B']=totals['peak_working_B']+totals['peak_persistent_retained_B']
        results.append(dict(d_ic=depth,tiles=events,
            policy_assignment=';'.join(f"{op['path']}:{'IC' if i<depth else 'II'}" for i,op in enumerate(policy)),**totals))
    return dict(reference='independent-pixel-set-raw-detect-v1',
        boundary_policy='shared source per scale; global d_ic>0 disables across-track source retention',
        scope='raw-head only; excludes DFL/decode/formatting/NMS; modeled timing, not RTL',
        buffer_scope='working-set plus persistent-stripe conservative upper bound',configurations=results)


def compare_detect(configurations, reference):
    if len(configurations)!=len(reference['configurations']):
        raise ValueError('Detect reference configuration count mismatch')
    comparisons=[]
    for actual,expected in zip(configurations,reference['configurations']):
        differences={}
        for key in ('d_ic','policy_assignment','read_B','write_B','base_macs','recompute_extra_macs','compute_cycles',
                    'peak_working_B','peak_persistent_retained_B','peak_B'):
            if actual[key]!=expected[key]:differences[key]=dict(actual=actual[key],reference=expected[key])
        expected_tiles={(t['scale_name'],t['grid_x'],t['grid_y']):t for t in expected['tiles']}
        tile_differences=[]
        for t in actual['tiles']:
            e=expected_tiles.pop((t['scale_name'],t['grid_x'],t['grid_y']))
            fields=dict(input_bytes='read_B',segment_output_bytes='write_B',accounted_base_macs='base_macs',
                        accounted_recompute_macs='recompute_extra_macs',analytical_compute_cycles='compute_cycles',
                        input_region='input_region',output_region='output_region')
            delta={a:dict(actual=t[a],reference=e[b]) for a,b in fields.items() if t[a]!=e[b]}
            if delta:tile_differences.append(dict(scale=t['scale_name'],x=t['grid_x'],y=t['grid_y'],differences=delta))
        comparisons.append(dict(d_ic=actual['d_ic'],differences=differences,tile_differences=tile_differences,
                                passed=not differences and not tile_differences and not expected_tiles))
    return dict(passed=len(comparisons)==19 and all(c['passed'] for c in comparisons),configurations=comparisons)


@lru_cache(maxsize=8)
def audited_detect_configurations(profile_text, tile_h, tile_w, bytes_act=1):
    # The oracle above remains independent. Import only at the comparison seam.
    from salf.detect_execution import detect_execution_configurations
    profile=json.loads(profile_text)
    actual=detect_execution_configurations(profile,tile_h=tile_h,tile_w=tile_w,bytes_act=bytes_act)
    reference=reference_detect(profile,tile_h=tile_h,tile_w=tile_w,bytes_act=bytes_act)
    return actual,reference,compare_detect(actual,reference)
