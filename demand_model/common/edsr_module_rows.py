"""Independent explicit EDSRx2 IC-prefix/II-tail row-stream schedule.

One vertical track at a time, scalar INT32 Conv/Add accumulation, INT8 FM.
Fresh tensor rows have separate aligned slots. II tensor outputs are retained
in full-height columns through their final future read; shared tensor identity
is preserved. Cache rows are updated only after their final old read.
This is a new analytical execution contract, not the v2.3 batched arena.
"""
from functools import lru_cache
from collections import defaultdict, Counter
import heapq

VERSION='edsr-module-rows-v1'
SCRATCH=256  # 32 INT32 partial sums; bounded byte-copy workspace

def full_graph(height,width):
    nodes=[]
    def add(name,kind,parents,ci=64,co=64,index=None,relu=False):
        nodes.append(dict(name=name,kind=kind,parents=parents,ci=ci,co=co,index=index,relu=relu));return name
    head=add('head','conv',['rgb'],3,64,0);prev=head
    for b in range(16):
        first=add(f'block{b}.conv1','conv',[prev],index=1+2*b,relu=True)
        second=add(f'block{b}.conv2','conv',[first],index=2+2*b)
        prev=add(f'block{b}.add','add',[prev,second])
    tail=add('body_tail','conv',[prev],index=33)
    skip=add('global_add','add',[head,tail])
    ex=add('expand256','conv',[skip],64,256,34)
    sh=add('shuffle2','shuffle',[ex]);add('rgb_tail','conv',[sh],64,3,35)
    shapes={'rgb':(height,width,3)}
    for n in nodes:
        h,w,_=shapes[n['parents'][0]]
        shapes[n['name']]=(2*h,2*w,64) if n['kind']=='shuffle' else (h,w,n['co'])
    return nodes,shapes

def module_id(name):
    if name=='head':return 1
    if name.startswith('block'):return 2+int(name.split('.')[0][5:])
    return {'body_tail':18,'global_add':19,'expand256':20,'shuffle2':20,'rgb_tail':21}[name]

def graph(height,width,start=1,end=21):
    if not 1<=start<=end<=21:raise ValueError('module interval')
    all_nodes,all_shapes=full_graph(height,width)
    nodes=[dict(n,module=module_id(n['name'])) for n in all_nodes if start<=module_id(n['name'])<=end]
    names={n['name'] for n in nodes}
    inputs=sorted({p for n in nodes for p in n['parents'] if p not in names})
    shapes={k:all_shapes[k] for k in inputs+[n['name'] for n in nodes]}
    # Reset local Conv indices; preserve intact module operators.
    index=0
    for n in nodes:
        if n['kind']=='conv':n['index']=index;index+=1
    return nodes,shapes

def boundaries(height,width,start,end):
    nodes,shapes=graph(height,width,start,end);names={n['name'] for n in nodes}
    all_nodes,_=full_graph(height,width)
    inputs=tuple(k for k in shapes if k not in names)
    exported={p for n in all_nodes if n['name'] not in names for p in n['parents'] if p in names}
    exported.add(nodes[-1]['name'])
    outputs=tuple(n['name'] for n in nodes if n['name'] in exported)
    assert len({shapes[k][:2] for k in outputs})==1
    return inputs,outputs

def tracks(height,width,tile,depth,start=1,end=21):
    nodes,shapes=graph(height,width,start,end)
    inputs,outputs=boundaries(height,width,start,end)
    count=sum(n['kind']=='conv' for n in nodes)
    if min(height,width,tile)<=0 or tile%2 or not 0<=depth<=count:raise ValueError('dimensions/tile/depth')
    policies={name:('II' if depth==0 else 'IC') for name in inputs};index=-1
    for n in nodes:
        if n['kind']=='conv':index=n['index']
        policies[n['name']]='IC' if index<depth else 'II'
    seen={name:set() for name in shapes if policies[name]=='II'}
    trace=[];last={name:{} for name in seen}
    for ti,ox in enumerate(range(0,shapes[outputs[-1]][1],tile)):
        wanted={k:set() for k in shapes}
        owned={k:set(range(ox,min(ox+tile,shapes[k][1]))) for k in outputs}
        for k in outputs:wanted[k]|=owned[k]
        fresh={};hits={};edge_needs={}
        for n in reversed(nodes):
            name=n['name'];hits[name]=wanted[name]&seen.get(name,set());xs=wanted[name]-hits[name];fresh[name]=xs
            for par in n['parents']:
                if n['kind']=='conv':req={x+dx for x in xs for dx in (-1,0,1) if 0<=x+dx<shapes[par][1]}
                elif n['kind']=='shuffle':req={x//2 for x in xs}
                else:req=set(xs)
                edge_needs[name,par]=req;wanted[par]|=req
        for name in inputs:
            hits[name]=wanted[name]&seen.get(name,set());fresh[name]=wanted[name]-hits[name]
        for name in seen:
            seen[name]|=fresh[name]
            for x in wanted[name]:last[name][x]=ti
        trace.append(dict(origin=ox,demand=fresh,wanted=wanted,hits=hits,edge_needs=edge_needs,owned=owned))
    kept={name:set() for name in seen};slots={name:{} for name in seen};capacities={name:0 for name in seen}
    for ti,tr in enumerate(trace):
        keep={name:{x for x in kept[name]|tr['wanted'][name] if last[name][x]>ti} for name in seen};newslots={}
        for name in seen:
            assert tr['hits'][name]<=kept[name] and not (tr['demand'][name]&kept[name])
            retained={x:slot for x,slot in slots[name].items() if x in keep[name]}
            count=max(len(kept[name]),len(keep[name]),capacities[name]);capacities[name]=count
            free=iter(sorted(set(range(count))-set(retained.values())))
            for x in sorted(keep[name]-set(retained)):retained[x]=next(free)
            newslots[name]=retained
        tr.update(old={k:set(v) for k,v in kept.items()},keep=keep,old_slots={k:dict(v) for k,v in slots.items()},new_slots=newslots)
        kept=keep;slots=newslots
    assert all(not v for v in kept.values())
    for tr in trace:
        tr['cache_columns']=capacities
        yield tr

def plan_key(nodes,tr):
    edges=tuple((n['name'],p,bool(tr['edge_needs'][n['name'],p]&tr['demand'][p]),bool(tr['edge_needs'][n['name'],p]&tr['hits'][p])) for n in nodes for p in n['parents'])
    return (tuple(k for k,v in tr['demand'].items() if v),edges,tuple(k for k in tr['keep'] if tr['keep'][k]-tr['old'][k]),tuple((k,bool(v & tr['demand'][k]),bool(v & tr['hits'][k])) for k,v in tr['owned'].items()))

@lru_cache(maxsize=8)
def row_plan(height,start,end,active,edges,cache_new,store_flags):
    nodes,shapes=graph(height,1,start,end);by={n['name']:n for n in nodes};active=set(active);cache_new=set(cache_new)
    inputs,outputs=boundaries(height,1,start,end)
    edgeflags={(n,p):(f,c) for n,p,f,c in edges}
    born={};last={};events=[];cache_last={}
    def ensure(name,y):
        token=(name,y)
        if token in born:return token
        assert name in active and 0<=y<shapes[name][0]
        deps=[];cache_rows=[]
        if name not in inputs:
            n=by[name]
            for par in n['parents']:
                ys=range(max(0,y-1),min(shapes[par][0],y+2)) if n['kind']=='conv' else [y//2] if n['kind']=='shuffle' else [y]
                f,c=edgeflags[name,par]
                for yy in ys:
                    if f:deps.append(ensure(par,yy))
                    if c:cache_rows.append((par,yy))
        e=len(events)
        for tok in deps:assert born[tok]<e;last[tok]=e
        for key in cache_rows:cache_last[key]=e
        born[token]=last[token]=e;events.append(('produce',name,y,tuple(deps)))
        return token
    # Seed every boundary output. A side output may be fresh or retained from
    # an earlier track; store its owned core exactly once in either case.
    for y in range(shapes[outputs[-1]][0]):
        for name,fresh,cached in reversed(store_flags):
            deps=[]
            if fresh:deps.append(ensure(name,y))
            event=len(events)
            for tok in deps:last[tok]=event
            if cached:cache_last[name,y]=event
            events.append(('store',name,y,tuple(deps)))
    commits={key:e for key,e in cache_last.items()}
    for tok,first in born.items():
        if tok[0] in cache_new:
            commits[tok]=max(first,commits.get(tok,first))
            last[tok]=max(last[tok],commits[tok])
    slots={};counts={};lifetimes=[]
    for name in shapes:
        heap=[];free=[];count=0
        for tok in sorted((k for k in born if k[0]==name),key=born.get):
            while heap and heap[0][0]<born[tok]:_,slot=heapq.heappop(heap);heapq.heappush(free,slot)
            if free:slot=heapq.heappop(free)
            else:slot=count;count+=1
            slots[tok]=slot;heapq.heappush(heap,(last[tok],slot));lifetimes.append((tok,born[tok],last[tok],slot))
        counts[name]=count
    commit_events=defaultdict(list)
    for key,e in commits.items():commit_events[e].append(key)
    byslot=defaultdict(list)
    for (name,y),first,final,slot in lifetimes:byslot[name,slot].append((first,final))
    for intervals in byslot.values():
        intervals.sort();assert all(a[1]<b[0] for a,b in zip(intervals,intervals[1:]))
    return dict(events=events,slots=slots,counts=counts,last=last,commits=dict(commit_events),lifetimes=lifetimes)

def layout(height,width,depth,track,plan,start=1,end=21):
    nodes,shapes=graph(height,width,start,end);offset=0;rows={};cache={}
    # Persistent II caches precede variable-sized track row slots. Their
    # addresses therefore remain unchanged when the next track width changes.
    for name,columns in track['cache_columns'].items():
        h,_,c=shapes[name];stride=((columns*c+31)//32)*32
        cache[name]=dict(base=offset,stride=stride,bytes=h*stride)
        offset+=h*stride
    for name in shapes:
        stride=((len(track['demand'][name])*shapes[name][2]+31)//32)*32
        size=plan['counts'][name]*stride
        rows[name]=dict(base=offset,stride=stride,slots=plan['counts'][name],bytes=size)
        offset+=size
    return dict(rows=rows,caches=cache,workspace_base=offset,workspace_bytes=SCRATCH,total_bytes=offset+SCRATCH)

def evaluate(height,width,tile,depth,start=1,end=21,detail=True):
    nodes,shapes=graph(height,width,start,end);inputs,outputs=boundaries(height,width,start,end)
    read=write=macs=peak=0;reports=[];generated=Counter();input_reads=Counter();output_writes=Counter()
    for track in tracks(height,width,tile,depth,start,end):
        p=row_plan(height,start,end,*plan_key(nodes,track));lay=layout(height,width,depth,track,p,start,end)
        rd={k:len(track['demand'][k])*shapes[k][0]*shapes[k][2] for k in inputs}
        wr={k:len(track['owned'][k])*shapes[k][0]*shapes[k][2] for k in outputs}
        cm=0
        for n in nodes:
            if n['kind']=='conv':
                positions=len(track['demand'][n['name']])*shapes[n['name']][0]
                cm+=positions*9*n['ci']*n['co'];generated[n['name']]+=positions
        input_reads.update(rd);output_writes.update(wr)
        read+=sum(rd.values());write+=sum(wr.values());macs+=cm;peak=max(peak,lay['total_bytes'])
        if detail:reports.append(dict(origin=track['origin'],input_reads=rd,output_writes=wr,capacity_bytes=lay['total_bytes'],row_storage_bytes=sum(r['bytes'] for r in lay['rows'].values()),II_cache_bytes=sum(r['bytes'] for r in lay['caches'].values())))
    assert all(output_writes[k]==shapes[k][0]*shapes[k][1]*shapes[k][2] for k in outputs)
    if depth==0:
        assert all(input_reads[k]==shapes[k][0]*shapes[k][1]*shapes[k][2] for k in inputs)
        assert all(generated[n['name']]==shapes[n['name']][0]*shapes[n['name']][1] for n in nodes if n['kind']=='conv')
    return dict(version=VERSION,height=height,width=width,start=start,end=end,modules=list(range(start,end+1)),tile=tile,d_ic=depth,d_ii=sum(n['kind']=='conv' for n in nodes)-depth,fm_ema_bytes=read+write,input_read_bytes=read,output_write_bytes=write,input_reads=dict(input_reads),output_writes=dict(output_writes),macs=macs,fm_peak_bytes=peak,generated_positions=dict(generated),tracks=reports,scope='intact module interval, materialized boundary tensors, explicit row arenas')
