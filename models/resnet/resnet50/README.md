# ResNet50

Analyze the recorded Keras ResNet50 classifier with a 224 × 224 RGB input, INT8 Feature Maps and 1,000 output classes. The 18 indivisible modules are the stem (M0), the 16 residual bottlenecks (M1–M16) and the classification head (M17). Both endpoints can fuse with adjacent modules. SALF selects their boundaries for the specified tile and buffer budget. [Folded execution graph and module names](profiles/resnet50_224x224.json)

## Run the thesis reference

From the repository root, using the Python standard library:

```bash
python models/check_profile.py --model-dir models/resnet/resnet50 --profile models/resnet/resnet50/profiles/resnet50_224x224.json
python run_salf.py --model-dir models/resnet/resnet50 --resolution 224x224 --tile-h 1 --tile-w 1 --fm-buffer-kib 1024 --out-dir runs/resnet50_reference
python inspect_run.py runs/resnet50_reference
```

The shortcut is `--model resnet50`. Specify both tile dimensions to reproduce the reference. The common CLI defaults to a 16 × 16 tile. Use `--export-profile FILE` to export the recorded graph or `--profile FILE` to analyze a matching copy. The model uses precomputed costs for square tile widths 1, 2, 4, 7, 8, 14, 16, 28, 32, 56, 112 and 224. Each invocation evaluates one tile and one buffer budget.

At 1 MiB and tile 1 × 1, SALF selects M0–M14 (All-II, 47 strategy-bearing operations) and M15–M17 (All-II, 6). The first segment reads 150,528 bytes and writes 100,352 bytes. The second reads 100,352 bytes and writes 1,000 bytes. Traffic totals 352,232 bytes/frame and the largest segment reservation is 376,751 bytes. At 1.5 MiB the same tile admits a single segment, yielding 151,528 bytes/frame.

## Profile and cost scope

The profile records the folded graph from the thesis execution profile (SHA-256 `2f250cd52e489dcdf733c7d694b735ade3ed7423c7d5d2bc7b1856c7966ec955`). Its source Keras model used TensorFlow 2.3.0 and Keras 2.4.3. Operation records preserve the folded convolution, residual Add, padding, pooling and classification dependencies. [Original ResNet architecture](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)

The bundled cost table derives from the thesis endpoint-inclusive SALF catalog (225,156 schedule records, SHA-256 `4e12348f4a22c7022b96994ddc7398f937bd9b799aa443dd89ce20c35b595cc4`). Costs include the recorded scalar scratch and endpoint workspace. For each tile and module interval, the table retains the best schedule whenever increasing the capacity changes that choice. It preserves the research ordering by external activation traffic, effective MACs and peak reservation, including the first recorded schedule on a tie. The selector recomputes the minimum over complete partitions for the requested capacity. A new graph or tile outside the recorded set requires new segment costs. The matched-endpoint control in Table XIX is a separate experiment.

Stage 1 reports cataloged module intervals and boundary tensors. Stage 2 reports their retained cost alternatives, Stage 3 the selected configurations, and Stage 4 the serial boundary checks and transfer totals.
