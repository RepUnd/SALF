# SALF calculation guide

A profile supplies the tensor shapes and connections. A segment's execution schedule determines how often external memory is accessed and which Feature Maps occupy the on-chip buffer at the same time. External traffic is the sum of reads and writes over a frame (Byte/frame). Peak buffer is the largest simultaneous reservation (Byte).

## Find a calculation

| Calculation | What to look for | Implementation |
| --- | --- | --- |
| Region size, convolution MACs and live storage | `region_bytes()`, `conv_macs()` and `peak_live_bytes()` | [Cost primitives](common/cost_primitives.py) |
| IC and II overlap | `partition_overlap()` identifies overlapping regions. Each strategy's `evaluate()` assigns costs to reuse and recomputation. | [Overlap cost](overlap_handling_strategies/cost.py) · [IC](overlap_handling_strategies/ic.py) · [II](overlap_handling_strategies/ii.py) |
| Stage 2 buffer admission | `assess_segment_buffer()` compares the supplied peak with the capacity. An exact fit is admitted. | [Segment resource feasibility](segment_level/stage2/segment_resource_feasibility.py) |

## Follow a model from candidate costs to the reported result

| Model | Segment cost | Selection and frame result |
| --- | --- | --- |
| YOLOv8n | `estimate_configuration_tile_ema()` estimates tile traffic for a candidate configuration. [Tile EMA estimator](segment_level/stage3/estimation/yolo_tile_ema_estimator.py) | Stage 4 ranks and replays candidate partitions. The replay sums segment reads and writes and tracks peak committed buffer. [Partition search](salf/stage4_partition_search.py) · [Event simulator](salf/cycle_model/yolo_partition_event_simulator.py) · [Pipeline and summary](salf/yolo_pipeline.py) |
| EDSR ×2 | `layout()` calculates storage for one tile track. `evaluate()` sums reads and writes over tracks and takes the largest track allocation. [Row schedule and costs](common/edsr_module_rows.py) | `select_segments()` chooses among candidates under the buffer limit. `run_edsr()` produces the frame result. [EDSR pipeline](salf/edsr_pipeline.py) |
| Declarative custom model | `cost_segment()` computes external input reads, output writes and reserved tile storage for the built-in operators. A model adapter can supply these three costs for additional operators. [Local model evaluator](salf/local_model.py) | `analyze_local()` selects segments and reports their costs. [Worked residual example](../../../models/example_residual/README.md) |

For instructions on describing a new model, exporting a profile and checking tensor dependencies, see the [model profiling workflow](../../../models/README.md#model-profiling-workflow).
