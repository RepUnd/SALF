# EDSR super-resolution models

The thesis evaluated the RGB EDSR baseline at ×2. The scale factor applies to both spatial dimensions. The evaluated network has 16 residual blocks and 64 feature channels.

| Architecture | Scale | SALF support |
| --- | --- | --- |
| EDSR baseline | ×2 | [Validated model, profile and reference run](edsr_x2/README.md) |
| EDSR baseline | ×3 | Planned |
| EDSR baseline | ×4 | Planned |

Select the evaluated variant with `--model edsr_x2` or `--model-dir models/edsr/edsr_x2`.
