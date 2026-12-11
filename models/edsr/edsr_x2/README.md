# EDSR ×2

SALF models the RGB **EDSR baseline ×2** variant (`r16f64x2`) with 16 residual blocks and 64 feature channels. Upstream also defines a larger ×2 variant (`r32f256x2`). The [profile builder](profiling/profile.py) constructs the baseline graph locally for each low-resolution input shape, in height × width order. A 1080 × 1920 input produces a 2160 × 3840 output.

## Model source

The architecture reference is EDSR-PyTorch revision `8dba558`. The model definition specifies the head, body, global residual addition and tail. The shared modules define the residual block and the expansion convolution followed by PixelShuffle ×2. [Model definition](https://github.com/sanghyun-son/EDSR-PyTorch/blob/8dba5581a7502b92de9641eb431130d6c8ca5d7f/src/model/edsr.py) · [Shared modules](https://github.com/sanghyun-son/EDSR-PyTorch/blob/8dba5581a7502b92de9641eb431130d6c8ca5d7f/src/model/common.py) · [Baseline defaults](https://github.com/sanghyun-son/EDSR-PyTorch/blob/8dba5581a7502b92de9641eb431130d6c8ca5d7f/src/option.py)

SALF assumes INT8 activations for its Feature Map traffic and buffer estimates. The exported profile records the upstream model definition in its `source` field.

## Python environment and workflows

Use the same Python 3.13 analysis environment for all three workflows. Each uses only the standard library. The adapter derives the profile from the EDSR ×2 architecture and the low-resolution input shape. [Conda and venv setup](../../../README.md#set-up-the-analysis-environment)

| Workflow | Command options |
| --- | --- |
| Analyze at a given resolution | `--resolution HEIGHTxWIDTH --out-dir DIR` |
| Export a profile for reuse | `--resolution HEIGHTxWIDTH --export-profile FILE` |
| Analyze a saved profile with a different tile or buffer | `--profile FILE --tile-h H --tile-w W --fm-buffer-kib KIB --out-dir DIR` |

## Reference run

```bash
python run_salf.py --model-dir models/edsr/edsr_x2 --profile models/edsr/edsr_x2/profiles/edsr_x2_1080x1920.json --tile-h 112 --tile-w 112 --fm-buffer-kib 1024 --out-dir runs/edsr_reference
python inspect_run.py runs/edsr_reference
```

| External reads (Byte/frame) | External writes (Byte/frame) | Total (Byte/frame) | Peak reserved Feature Map buffer (Byte) |
| ---: | ---: | ---: | ---: |
| 14,087,520 | 24,883,200 | 38,970,720 | 993,632 |

The selected segment covers M1–M21 with dIC35+dII1. M1 is the head convolution, M2–M17 are residual blocks, M18 is the body-tail convolution, M19 adds the global skip, M20 upsamples and M21 produces RGB. The input and output MeanShift modules (M0 and M22) are folded into the endpoints.

## Analysis assumptions

- Use equal, positive, even tile dimensions. The [row schedule](analysis/row_schedule.py) traverses vertical tracks of this width in each segment's output coordinates.
- The search considers contiguous intact modules and IC-prefix/II-tail policies. Each cut materializes its required boundary tensors in external memory. The selector minimizes frame traffic, then MACs, then reserved buffer. The buffer estimate includes aligned row storage, retained columns and 256 Byte of workspace.
- The report counts external activation bytes and analytical buffer capacity. This EDSR model has no cycle or FPS estimator.
- The 1080 × 1920 reference catalog accelerates lookup for the 14 research tile sizes. Other geometries generate costs during the run and can take longer. Selected row segments are evaluated again. At reference geometry five previously verified full-IC layouts also participate, using their recorded traffic and capacity.
- The catalog contains the unique rows from the research module-partition experiment (`edsr_module_partition_20261110/candidate_summary.json`, SHA-256 `19c3d4a4ec483e0175b15173402c11b825bd185dec0b5818434ed662acb1e726`). Equal-length intervals wholly within M2–M17 reuse the same candidate costs.
