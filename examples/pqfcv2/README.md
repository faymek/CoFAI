# PQFCv2 CTC evaluation

Use the [native CTC workflow](../ctc/rd/README.md#native-ctc-workflow) for the M2572 PQFCv2 release and multi-GPU commands.

Each rate point is a self-contained NumPy archive. It holds the fixed RMS,
orthogonal rotation, grouped codebooks, static PMF, and both Stage 2 token
transforms. The [codec](../../cofai/latent_codecs/pqfcv2.py) uses the standard
CoFAI real-bitstream interface with one rANS stream per group. Running the
plans requires only the released weights, backbone, task heads and test data.

| Backbone | Layer | PQ | Block tokens | Quality order (N) | Tasks |
|---|---|---|---:|---|---|
| DINOv3 ViT-L/16 | blk05 / slot 6 | K256 e32 | 241 | 20, 48, 72, 96, 120, 144, 192, 240 | ADE20K, NYUv2, COCO val 1k |
| DINOv3 ViT-L/16 | blk23 / slot 24 | K2048 e8 | 241 | 20, 48, 72, 96, 120, 144, 192, 240 | ADE20K, NYUv2 |
| Qwen3-VL 8B | blk08 / slot 9 | K256 e32 | 240 | 48, 72, 120, 192, 240 | MMStar |

## Prepare the inputs

From the repository root, follow the [DINOv3](../ctc/README-DINOv3.md) and
[Qwen3-VL](../ctc/README-QWEN3VL.md) CTC guides for the datasets and models.
Set `PROJECT_ROOT` to the directory containing `data/` and `weights/`.
If you use a `.env` file, set the same path there. For a local Qwen model,
set `QWEN_MODEL_PATH` to the directory containing its Hugging Face files.

The [release manifest](pqfcv2.manifest.txt) lists all 21 files with SHA-256
checksums. Extract `pqfcv2-ctc.zip` into `PROJECT_ROOT` to populate `weights/pqfcv2/`,
or use a mirror serving the relative paths in the manifest with
`poetry run cofai-download examples/pqfcv2/pqfcv2.manifest.txt --base-url "$MIRROR_URL"`.
Verify the files before running the plans.

```bash
export PROJECT_ROOT="$PWD"
poetry run cofai-download examples/pqfcv2/pqfcv2.manifest.txt --verify
```

## Run evaluation

Run all six plans sequentially on a single visible GPU. The script defaults
to Poetry. Set `PYTHON_BIN` to use an existing CoFAI Python environment.

```bash
CUDA_VISIBLE_DEVICES=0 bash examples/pqfcv2/scripts/run_eval_release_ctc.sh
```

For one task, select a YAML file from [DINOv3](plan/dinov3/) or
[Qwen3-VL](plan/qwen3vl/). This example runs all eight ADE20K rates at slot 6.

```bash
plan=examples/pqfcv2/plan/dinov3/ade20k-val__dinov3-vitl16-slot6__PQFCv2__semseg.yaml
poetry run cofai-eval "$plan" args.real=true args.multi_run=true
```

Single runs default to the first rate. To evaluate just N=72, override the
file path. Use `model.qwen_codec.weights_path` for Qwen3-VL.

```bash
poetry run cofai-eval "$plan" args.real=true \
  "model.dino_codec.weights_path=$PROJECT_ROOT/weights/pqfcv2/dinov3/blk05/N072.npz"
```

## Check the results

The full script writes each plan's `summary.json` and its
`q<quality>/{result.json,config.yaml}` under `$PROJECT_ROOT/logs/pqfcv2/`.
Set `OUTPUT_DIR` to change this location. Quality indices start at 1.

[Reference results](reference_results.csv) cover 45 real-bitstream evaluations.
They use mIoU (%) for ADE20K, RMSE (m) for NYUv2, AP (%) for COCO, and
accuracy (%) for MMStar. The CSV uses the measured blk23 results. At NYUv2
N=72 the available adapter uses λ=10 (1.667982 bpp, 0.539325 RMSE). The
historical plot used a different λ=20 adapter for that point.

Run the regression after evaluation with pytest installed. The local check
uses absolute tolerances of 0.00005 for BPP, BPFP and RMSE and 0.005 percentage
points for the other metrics. These limits reflect reporting precision.
The reference file retains the original measured values.
Different hardware or library versions may change floating-point results,
particularly Qwen generation. Without `PQFCV2_RESULTS`, the tests exercise
the codec and plans using small synthetic inputs.

```bash
PQFCV2_RESULTS="${OUTPUT_DIR:-$PROJECT_ROOT/logs/pqfcv2}" \
  poetry run python -m pytest tests/test_pqfcv2.py
```
