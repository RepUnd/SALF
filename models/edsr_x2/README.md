# EDSR ×2

The architecture adapter generates the standard RGB EDSR baseline graph with 16 residual blocks, 64 feature channels, PixelShuffle ×2 and INT8 activations. It uses the Python standard library. The resolution is the low-resolution input in height × width order. A 1080 × 1920 input produces a 2160 × 3840 output. [EDSR model implementation](https://github.com/sanghyun-son/EDSR-PyTorch)

## Reference run

```bash
python run_salf.py --model edsr_x2 --resolution 1080x1920 --tile-h 112 --tile-w 112 --fm-buffer-kb 1024 --out-dir runs/edsr_reference
python inspect_run.py runs/edsr_reference
```

| External reads (Byte/frame) | External writes (Byte/frame) | Total (Byte/frame) | Peak reserved Feature Map buffer (Byte) |
| ---: | ---: | ---: | ---: |
| 14,087,520 | 24,883,200 | 38,970,720 | 993,632 |

The selected segment covers M1–M21 with dIC35+dII1. M1 is the head convolution, M2–M17 are residual blocks, M18 is the body-tail convolution, M19 adds the global skip, M20 upsamples and M21 produces RGB. The input and output MeanShift modules (M0 and M22) are folded into the endpoints.

## Analysis assumptions

- Use equal, positive, even tile dimensions. The row schedule traverses vertical tracks of this width in each segment's output coordinates.
- The search considers contiguous intact modules and IC-prefix/II-tail policies. Each cut materializes its required boundary tensors in external memory. The selector minimizes frame traffic, then MACs, then reserved buffer. The buffer estimate includes aligned row storage, retained columns and 256 Byte of workspace.
- The report counts external activation bytes and analytical buffer capacity. This EDSR model has no cycle or FPS estimator.
- The 1080 × 1920 reference catalog accelerates lookup for the 14 research tile sizes. Other geometries generate costs during the run and can take longer. Selected row segments are evaluated again. At reference geometry five previously verified full-IC layouts also participate, using their recorded traffic and capacity.
- The catalog contains the unique rows from the research module-partition experiment (`edsr_module_partition_20261110/candidate_summary.json`, SHA-256 `19c3d4a4ec483e0175b15173402c11b825bd185dec0b5818434ed662acb1e726`). Equal-length intervals wholly within M2–M17 reuse the same candidate costs.
