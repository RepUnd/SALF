# SALF calculation guide

A profile supplies the tensor shapes and connections. A segment's execution schedule determines how often external memory is accessed and which Feature Maps occupy the on-chip buffer at the same time. External traffic is the sum of reads and writes over a frame (Byte/frame). Peak buffer is the largest simultaneous reservation (Byte).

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

**Live storage and Stage 2 admission.** For allocation $i$ of size $s_i$ bytes, let $a_i$ be its first live step and $r_i$ its release step. Let $L(t)$ contain the allocations live at step $t$. Allocation $i$ belongs to $L(t)$ during the half-open interval $[a_i,r_i)$, including its first live step and excluding its release step. The peak reservation is

$$
B_{\mathrm{live}}=\max_t \sum_{i\in L(t)} s_i .
$$

Each model evaluator supplies its own peak reservation $B_s$ for a candidate segment and strategy $s$. For YOLOv8n candidates that combine working and retained tile storage, the evaluator uses the conservative upper bound $B_s=B_{\mathrm{working,peak}}+B_{\mathrm{retained,peak}}$. The two component peaks can occur at different steps. Stage 2 admits a costed candidate when $B_s\le B_{\mathrm{budget}}$, including an exact fit.

**Partition selection and frame results.** Let $R_s$ and $W_s$ be the external Feature Map bytes read and written by segment configuration $s$ over one frame. Among complete partitions composed of admitted candidates, Stage 3 minimizes total traffic. The model guide specifies any tie-breaking rules. For the selected partition $P$, the reported results are

$$
\mathrm{EMA}_{\mathrm{frame}}=\sum_{s\in P}(R_s+W_s), \qquad
B_{\mathrm{frame,peak}}=\max_{s\in P}B_s .
$$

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
| YOLOv8n | The operation DAG determines external reads, writes and the working and retained tile storage for each segment. [Operation costs](salf/flat_op/stage2_demand.py) | Select a complete partition under the buffer constraint, check the boundary tensors in segment order and accumulate traffic. [Partition selection and summary](salf/yolo_pipeline.py) |
| EDSR ×2 | `layout()` calculates storage for one tile track. `evaluate()` sums reads and writes over tracks and takes the largest track allocation. [Row schedule and costs](common/edsr_module_rows.py) | `select_segments()` chooses among candidates under the buffer limit. `run_edsr()` produces the frame result. [EDSR pipeline](salf/edsr_pipeline.py) |
| Declarative custom model | `cost_segment()` computes external input reads, output writes and reserved tile storage for the built-in operators. A model adapter can supply these three costs for additional operators. [Local model evaluator](salf/local_model.py) | `analyze_local()` selects segments and reports their costs. [Worked residual example](../models/example_residual/README.md) |

For instructions on describing a new model, exporting a profile and checking tensor dependencies, see the [model profiling workflow](../models/README.md#model-profiling-workflow).
