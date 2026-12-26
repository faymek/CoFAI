# Reproduce the six CTC rate–distortion figures

[points.csv](points.csv) maps every operating point to a plan, quality, weight,
sample count and reference metrics. Both M2507 training domains are evaluated
on every task. The baseline uses the matching uncompressed feature path.

| Split | Test set | M2446 | M2507 ADE | M2507 NYU | Proposed | Bypass |
|---|---|---:|---:|---:|---:|---:|
| DINOv3 blk05 | ADE20K 2,000 | 4 | 5 | 5 | 8 | 1 |
| DINOv3 blk05 | NYUv2 654 | 4 | 5 | 5 | 8 | 1 |
| DINOv3 blk05 | COCO val 1,000 | 4 | 5 | 5 | 8 | 1 |
| DINOv3 blk23 | ADE20K 2,000 | 8 | 8 | 8 | 8 | 1 |
| DINOv3 blk23 | NYUv2 654 | 8 | 8 | 8 | 8 | 1 |
| Qwen3-VL 8B blk08 | MMStar 1,500 | 7 | 5 | 5 | 5 | 1 |
| Total | 206,124 sample evaluations | 35 | 36 | 36 | 45 | 6 |

## Native CTC workflow

The three release identifiers map to the existing CoFAI YAML paths. The
M2446 slot 24 path is shared with the transform-enabled M2488 PQFC plans.

| ID | Codec | ZIP | Files | Example |
|---|---|---|---:|---|
| 2446 | ORFC | `M2446_ORFC.zip` | 19 | `examples/orfc_2446` |
| 2507 | VQ-UFC | `M2507_VQ-UFC.zip` | 36 | `examples/vq_ufc` |
| 2572 | PQFCv2 | `M2572_PQFCv2.zip` | 21 | `examples/pqfcv2` |

Use the integrated CoFAI checkout. The combined archive
`CoFAI-RD-M2446-M2507-M2572.zip` groups artifacts, snapshots of their YAMLs
and SHA-256 manifests by method. The prepare command strips the distribution
folder, installs only the manifest-listed weights and verifies the paths.
It preserves existing files and fails if a checksum differs. Each individual
archive contains only the original YAML-relative `weights/...` paths and
can also be unzipped directly at `PROJECT_ROOT`.

From the repository root, set `PROJECT_ROOT` to the data and weight directory.
The scripts use the PQFC environment helper. Set `PYTHON_BIN` to an existing
CoFAI interpreter if you do not use Poetry. Prepare the backbone, heads and
test sets using the CTC guides below. For offline MMStar runs, export
`QWEN_MODEL_PATH` with the path to the local Qwen3-VL-8B-Instruct model.

```bash
export PROJECT_ROOT="$PWD"
export OUTPUT_DIR="$PWD/logs/ctc_rd_native"
ARCHIVE="$PWD/CoFAI-RD-M2446-M2507-M2572.zip" bash examples/ctc/rd/ctc.sh prepare
DRY_RUN=1 GPU_IDS=0,1 bash examples/ctc/rd/ctc.sh eval
GPU_IDS=0,1 bash examples/ctc/rd/ctc.sh eval
python examples/ctc/rd/reproduce.py report --out "$OUTPUT_DIR"
```

For a single method, use its scripts. Omit `ARCHIVE` to verify an existing
installation. Individual archives contain only the codec files for that method.

```bash
ARCHIVE="$PWD/M2572_PQFCv2.zip" bash examples/pqfcv2/scripts/prepare_ctc.sh
GPU_IDS=0,1 TASK=both BLOCK=blk23 bash examples/pqfcv2/scripts/run_eval_ctc.sh
GPU_IDS=0 TASK=det bash examples/orfc_2446/scripts/run_eval_ctc.sh
GPU_IDS=1 TASK=vqa bash examples/vq_ufc/scripts/run_eval_ctc.sh
```

The shared launcher accepts `METHOD=2446|2507|2572|bypass|all`,
`BLOCK=blk05|blk23|blk08|all`, `TASK=semseg|depth|both|det|vqa|all`,
`GPU_IDS`, `DRY_RUN` and `OUTPUT_DIR`. The default selection includes
all tasks. As in PQFC, `both` selects segmentation and depth.
Each GPU runs one plan at a time via `python -m cofai.engine.run_eval`.
The 18 codec plans use real coding and native multi_run. Bypass uses
the six uncompressed CTC plans in single-run mode. Each of the three
MMStar codec plans opts into a fresh process for each quality to release
the model and CUDA context. Outputs are `<plan>/q<quality>/result.json`,
`<plan>/summary.json`, `<plan>/result.json` for Bypass and `runner_logs/`.
Use a separate output directory for this workflow. The launcher runs each
selected plan again, including previously completed qualities.

To package a verified installation, run `bash examples/ctc/rd/ctc.sh pack`.
The default destination is `$PROJECT_ROOT/weights/ctc-rd-release`.
Override it with `RELEASE_DIR`.

## Inputs and historical reproduction

Use the CoFAI environment from the repository root. Follow the [DINOv3](../README-DINOv3.md)
and [Qwen3-VL](../README-QWEN3VL.md) guides for test data, backbone weights
and task heads. Set `PROJECT_ROOT` to the absolute directory containing
`data` and `weights`. Use the prepare command above or extract the original flat `ctc-rd-76.zip` into that directory. The
[manifest](weights.manifest.txt) lists the SHA-256 of each of the 19 ORFC,
36 VQ-UFC and 21 PQFCv2 files. There are no training features or optimizer
states to prepare. Plotting requires Matplotlib.

```bash
export PROJECT_ROOT="$PWD"
# Set QWEN_MODEL_PATH to a local Qwen3-VL-8B-Instruct folder for offline use.
export PYTORCH_ALLOC_CONF=expandable_segments:True
python examples/ctc/rd/reproduce.py check
CUDA_VISIBLE_DEVICES=0 python examples/ctc/rd/reproduce.py run
python examples/ctc/rd/reproduce.py report
```

`check` composes all 24 Hydra plans, verifies codec hashes and paths, and
checks required dataset paths, DINOv3 files and local Qwen model shards.
Without `QWEN_MODEL_PATH`, Transformers resolves the model ID at runtime.
`run` calls the CoFAI evaluator in real coding mode for compressed points.
It evaluates Bypass with `real=false`. Each MMStar rate gets a separate
process to release GPU memory. The default output is `$PROJECT_ROOT/logs/ctc_rd`.
Use `--out DIR` consistently to change it. To resume after interruption, run
the same command. Completed points are checked before reuse. Use a fresh
directory if you change any inputs.

To split work across GPUs, run disjoint selections with the same output
directory. For instance, the following command evaluates a single rate.

```bash
CUDA_VISIBLE_DEVICES=1 python examples/ctc/rd/reproduce.py run \
    --figure dinov3_blk23_depth --curve M2507-NYU --quality T03_N72
```

Omit `--quality` to run the full curve and `--curve` to run the full figure.
Use `--max-samples 3` for a smoke test. These outputs go under `smoke-3/`.
`report` requires the full results, checks the configuration and distinct
sample count at each rate, and writes `measured.csv` and six PNGs under
`measured/`. The delta columns compare the new measurements to `bpp`, `bpfp`
and `value` in the release table. Segmentation uses mIoU in percent, depth
uses RMSE in metres, detection uses COCO AP in percent, and VQA uses accuracy
in percent.

## Historical settings and known differences

* M2446 uses ECVQ on the two early splits and nearest-neighbour assignment
  on blk23. The original blk23 curves combined rates from cached tokens
  with offline task metrics. The integrated plans encode live features.
* M2507 uses separate ADE (S) and NYU (T) rate series. MMStar uses greedy
  generation with a 512-token limit. The runner enables channels-last 3D
  storage for the Qwen patch projection. On the four long-generation
  VQ-UFC rates it reproduces the [historical suffix lookup](decoding.py)
  with Transformers 5.9.0. The model verifies proposed tokens. Selected
  rows also check exact token agreement with serial greedy generation.
  NYU N48 uses serial generation for the original fallback ranges
  [0, 300) and [750, 1200). The standard CoFAI CLI uses serial generation.
* Proposed uses frozen Stage 2 adapters. The original blk23 graph was
  digitized. At NYUv2 N72 the original λ=20 adapter is missing. The supplied
  λ=10 adapter measured 1.667982 BPP and 0.539325 RMSE. The original graph
  gives approximately 1.67393 BPP and 0.538014 RMSE.

To redraw the archived figures from `plot_bpp` and `plot_value`, use
`python examples/ctc/rd/reproduce.py reference`. This only writes
`reference/*.png` and performs no inference. The measured report always
uses the actual `result.json` records.
