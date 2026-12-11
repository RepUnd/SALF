# SALF calculation guide

A profile supplies the tensor shapes and connections. A segment's execution schedule determines how often external memory is accessed and which Feature Maps occupy the on-chip buffer at the same time. External traffic is the sum of reads and writes over a frame (Byte/frame). The frame peak is the largest modeled segment reservation (bytes) for the selected serial partition.

## Equations used in the analysis

**Region size and convolution work.** Let $|Q|$ be the number of distinct spatial positions in a region or union of regions. For a Feature Map with $C$ channels and $b$ bytes per element, its storage is $S(Q)=|Q|Cb$ bytes. For a convolution evaluated over output region $O$ with kernel dimensions $K_h,K_w$ and $g$ groups, the MAC count is

$$
M(O)=|O| C_{\mathrm{out}} (C_{\mathrm{in}}/g) K_h K_w .
$$

**Tile overlap.** For the required region $Q$, let $P_a$ and $P_c$ denote coverage from the previous tiles along and across the traversal track. The overlap helper partitions $Q$ into three disjoint regions:

$$
A=Q\cap P_a, \qquad X=(Q\setminus A)\cap P_c, \qquad F=Q\setminus(A\cup X).
$$

Both IC and II reuse $A$ on chip. For an intermediate that can be regenerated inside the segment, IC computes $F\cup X$, while II computes $F$ and reuses $X$ on chip. Assigning the shared corner to $A$ counts it once. For a YOLOv8n segment input supplied by external memory, the boundary rule charges a repeated read when IC needs the across-track overlap again.

**Live storage (Chapter III, Eqs. 7–8).** For segment $s$, tile shape $T$ and activation width $b_a$ in bits, let $L(t)$ contain the distinct storage allocations live at step $t$. An allocation belongs to this set from its allocation step up to, but excluding, its release step. Aliased views share one allocation. For a region $\rho$ with dimensions $C_\rho,H_\rho,W_\rho$, the instantaneous demand in bytes and its conceptual peak are

$$
B_{\mathrm{live}}(s,t,T,b_a)=\sum_{\rho\in L(t)} C_\rho H_\rho W_\rho\frac{b_a}{8},
\qquad B_{\mathrm{peak}}(s,T,b_a)=\max_t B_{\mathrm{live}}(s,t,T,b_a).
$$

**Stage 2 admission (Eq. 12).** A configuration $q=(s,T,p)$ specifies a segment, tile shape and overlap policy. For YOLOv8n fusion candidates, the working-storage peak and retained-overlap peak can occur at different steps. Their sum supplies the conservative serial storage bound. The capacity test in MiB is

$$
B_{\mathrm{peak}}^{\mathrm{high}}(q,b_a)/2^{20}\le \mathrm{budget}_{\mathrm{MiB}} .
$$

The code compares bytes on both sides and admits an exact fit. Each model evaluator supplies the reservation appropriate to its schedule.

**Partition selection and frame results (Eqs. 13–14 and Stage 4).** At fixed tile shape and budget, Stage 3 considers complete partitions $S$ that cover each module exactly once with admitted configurations. If $R_q$ and $W_q$ count external activation bytes read and written over one frame, the objective is to minimize

$$
A(S)=\sum_{q\in S} A(q), \qquad A(q)=R_q+W_q .
$$

Stage 4 checks boundary inputs in execution order. Each segment releases its reservation before the next begins, so the frame peak is the maximum of the selected reservations. For the YOLOv8n serial evaluation this is $\max_{q\in S} B_{\mathrm{peak}}^{\mathrm{high}}(q,b_a)$.

Traffic accumulates over the frame (bytes/frame). The peak describes the largest modeled reservation (bytes). For example, the bundled residual model reads 4,608 bytes and writes 12,288 bytes per frame, yielding 16,896 bytes/frame of traffic with a peak reservation of 1,728 bytes. [Residual example](../models/example_residual/README.md)

## Find a calculation

| Calculation | What to look for | Implementation |
| --- | --- | --- |
| Region size, convolution MACs and live storage | `region_bytes()`, `conv_macs()` and `peak_live_bytes()` | [Cost primitives](common/cost_primitives.py) |
| IC and II overlap | `partition_overlap()` identifies overlapping regions. Each strategy's `evaluate()` assigns costs to reuse and recomputation. | [Overlap cost](overlap_handling_strategies/cost.py) · [IC](overlap_handling_strategies/ic.py) · [II](overlap_handling_strategies/ii.py) |
| Stage 2 buffer admission | `assess_segment_buffer()` compares the supplied peak with the capacity. An exact fit is admitted. | [Segment resource feasibility](segment_level/stage2/segment_resource_feasibility.py) |

## Follow a model from candidate costs to the reported result

| Model | Segment cost | Selection and frame result |
| --- | --- | --- |
| YOLOv8n | The operation DAG determines external reads, writes and the working and retained tile storage for each segment. [Operation costs](salf/flat_op/stage2_demand.py) | Select a complete partition under the buffer constraint, check the boundary tensors in segment order and accumulate traffic. [Partition selection and summary](../models/yolov8/yolov8n/analysis/pipeline.py) |
| EDSR ×2 | `layout()` calculates storage for one tile track. `evaluate()` sums reads and writes over tracks and takes the largest track allocation. [Row schedule and costs](../models/edsr/edsr_x2/analysis/row_schedule.py) | `select_segments()` chooses among candidates under the buffer limit. `run_edsr()` produces the frame result. [EDSR pipeline](../models/edsr/edsr_x2/analysis/pipeline.py) |
| Declarative custom model | `cost_segment()` computes external input reads, output writes and reserved tile storage for the built-in operators. A model adapter can supply these three costs for additional operators. [Local model evaluator](salf/local_model.py) | `analyze_local()` selects segments and reports their costs. [Worked residual example](../models/example_residual/README.md) |

For instructions on describing a new model, exporting a profile and checking tensor dependencies, see the [model profiling workflow](../models/README.md#model-profiling-workflow).
