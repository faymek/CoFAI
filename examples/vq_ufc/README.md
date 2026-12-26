# VQ-UFC

Use the [native CTC workflow](../ctc/rd/README.md#native-ctc-workflow) for the M2507 VQ-UFC release and multi-GPU commands.

VQ-UFC encodes DINOv3 features, including the five CLS/REG prefix tokens. Each prefix position has its own per-channel RMS; patch positions share one per-channel RMS vector. The model uses one shared VQ codebook and reuses CoFAI's `SoftmaxPrior` and `DiscreteEntropyModel` for rANS coding.

## Shallow CTC evaluation (M2507)

The [shallow plans](shallow/plan/) cover DINOv3 blk05 / slot 6 (ADE20K,
NYUv2, COCO val 1k) and Qwen3-VL 8B blk08 / slot 9 (MMStar).
Each plan evaluates both sets of frozen Stage 2 adapters trained on final
MSE. S01–S05 use ADE and T01–T05 use NYU, in order N=48, 72, 120, 192, 240.
All weights use K2048 and D=8. DINOv3 uses 241-token blocks and five prefix
tokens. Qwen uses 240-token blocks and patch RMS only. The
[40 reference points](shallow/reference_results.csv) retain both training
domains, including the low MMStar accuracies at some rates. Keep greedy
generation and the 512-token limit for reproducibility.

Prepare the [DINOv3](../ctc/README-DINOv3.md) and
[Qwen3-VL](../ctc/README-QWEN3VL.md) CTC inputs. Extract
`vq_ufc-shallow-ctc.zip` into `PROJECT_ROOT` or use `cofai-download --base-url`
with a mirror serving the [manifest paths](shallow/weights.manifest.txt).
Set `QWEN_MODEL_PATH` to use a local Qwen3-VL-8B-Instruct directory.

```bash
export PROJECT_ROOT="$PWD"
export PYTORCH_ALLOC_CONF=expandable_segments:True
poetry run cofai-download examples/vq_ufc/shallow/weights.manifest.txt --verify
for plan in examples/vq_ufc/shallow/plan/*dinov3*.yaml; do
    poetry run cofai-eval "$plan" args.real=true args.multi_run=true || exit 1
done
```

On a 24 GB GPU, repeated Qwen model loads can exhaust VRAM. Run each MMStar rate in a separate process.

```bash
for rate in {S,T}{01_N48,02_N72,03_N120,04_N192,05_N240}; do
    poetry run cofai-eval examples/vq_ufc/shallow/plan/mmstar*.yaml \
        args.real=true args.multi_run=false "args.output_dir=logs/$rate" \
        "model.qwen_codec.checkpoint_path=$PROJECT_ROOT/weights/vq_ufc/qwen3vl_blk08/$rate.pth.tar" || exit 1
done
```

Find DINOv3 summaries in `logs/<plan>/summary.json` and MMStar results in `logs/<rate>/<plan>/result.json`.
The slot 24 release below retains its original quality mapping.

## Layout

```text
cofai/entropy_models/vq_ufc_model.py       # Quantization and token transforms
cofai/latent_codecs/vq_ufc.py              # CoFAI codec adapter
cofai/utils/utils_vqufc.py                 # Feature splits and RMS helpers
examples/vq_ufc/dinov3/plan/*VQUFC*.yaml   # Evaluation plans
examples/vq_ufc/dinov3/data_lists/*.txt     # Training image selections
examples/vq_ufc/dinov3/all_token_rms.py    # RMS command-line entry point
examples/vq_ufc/dinov3/train_vq_ufc_dinov3.py
examples/vq_ufc/train_stage{1,2}.sh
```

## Online Evaluation (Engine)

The engine runs the DINOv3 backbone, VQ-UFC, and a downstream task head. Invoke `cofai-eval`, which maps to `cofai.engine.run_eval:main`. The codec and its Python dependencies are imported from `cofai`, not from `examples`.

### Requirements

1. Set up the environment as described in `README_DEV.md`. Provide the evaluation dataset, DINOv3 backbone weights, the corresponding task-head weights, and the VQ-UFC checkpoints.
2. Use a CoFAI worktree containing `DinoFeatureCodecModel`, the DINOv3 backbone and task head, the dataset loader, and a matching evaluation plan.
3. The checkpoint must contain the model configuration, codebook, entropy logits, and prefix/patch RMS. The separate training `.npz` is not needed for evaluation.

### Download Checkpoints

Run from the repository root to download the 16 VQ-UFC checkpoints from CoFAI-share with SHA256 verification:

```bash
poetry run cofai-download examples/vq_ufc/dinov3-vqufc.manifest.txt
```

Files are saved under `$PROJECT_ROOT/weights/vq_ufc/dinov3/rd_points/`, as specified by both plans; no extraction is needed. For datasets, backbone weights, and task-head weights, see the [DINOv3 CTC guide](../ctc/README-DINOv3.md).

Original checkpoints: [author's download](https://pan.quark.cn/s/0eeea25c643c).

### Commands

Run from a CoFAI worktree with the DINOv3 evaluation components. Choose one of the plans in `examples/vq_ufc/dinov3/plan`; the plan is a YAML configuration file, not an `examples` Python module. Place the flat checkpoint files `T01_N20.pth.tar` through `T08_N240.pth.tar` and `S01_N20.pth.tar` through `S08_N240.pth.tar` under `$PROJECT_ROOT/weights/vq_ufc/dinov3/rd_points/`. Each plan explicitly names all 16 checkpoint paths and runs them sequentially by default.

| Dataset / task | Plan in this branch |
| --- | --- |
| NYUv2 / depth | `examples/vq_ufc/dinov3/plan/nyuv2-val__dinov3-vitl16-slot24__VQUFC__depth.yaml` |
| ADE20K / semantic segmentation | `examples/vq_ufc/dinov3/plan/ade20k-val__dinov3-vitl16-slot24__VQUFC__semseg.yaml` |

```bash
export PROJECT_ROOT="$PWD"
PLAN="nyuv2-val__dinov3-vitl16-slot24__VQUFC__depth"
RUN_NAME="dataset-task"

cofai-eval --config-dir="$PROJECT_ROOT/examples/vq_ufc/dinov3/plan" --config-name="$PLAN" \
  args.cuda=true args.real=true \
  args.output_dir="$PROJECT_ROOT/logs/vq_ufc/$RUN_NAME"
```

Each plan evaluates all 16 checkpoints sequentially for its task. Results are written to `args.output_dir/<plan-name>/qT01_N20/result.json` (and similarly for the other points), with an aggregated `summary.json` in the plan directory. Set `args.multi_run=false` to run only the plan's default checkpoint, or override `model.dino_codec.checkpoint_path` to run another single point. `args.real=true` calls the codec's `compress()` and `decompress()` methods and counts the actual bitstream size. `bpp` is common to both plans; task metrics include depth RMSE/Abs Rel/δ₁ for NYUv2 and mIoU for ADE20K. Add `args.max_samples=1` for a one-image-per-point smoke test.

## Offline Training

The training image selections are in `dinov3/data_lists/`: `ade_1w.txt` lists ADE image filenames, while `nyu_train_1w.txt` lists the NYU RGB path, depth path, and scale on each line. These lists select source images; the VQ-UFC trainer does **not** read them directly. It scans pre-extracted DINOv3 `.npy` features instead.

For feature extraction, refer to ORFC's `examples/orfc_2446/dinov3/offline/extract_features_dinov3.py`: it uses DINOv3 ViT-L/16 slot24, retains the CLS/REG and patch tokens, and saves one `[tokens, 1024]` `.npy` array per image. Its ADE mode accepts the list directly:

```bash
export PROJECT_ROOT="$PWD"
python examples/orfc_2446/dinov3/offline/extract_features_dinov3.py \
  --dataset ade --slot 24 \
  --pathname_list examples/vq_ufc/dinov3/data_lists/ade_1w.txt \
  --output_dir "$PROJECT_ROOT/features/vq_ufc/dinov3/ade_1w"
```

The ORFC extractor has no NYU mode. For NYU, use the RGB path in the first column of `nyu_train_1w.txt` and follow the same backbone/slot24 and per-image `.npy` output pattern, with preprocessing appropriate for NYU. Put the resulting features under `$PROJECT_ROOT/features/vq_ufc/dinov3/nyu_1w`. The training scripts still default to the existing ORFC feature directories; set `FEATURE_DIR` to the corresponding VQ-UFC directory when using these outputs.

`train_vq_ufc_dinov3.py` is the configurable training program; both shell scripts call it with preset arguments. First run `all_token_rms.py` to produce an RMS artifact bound to the training split. `train_stage1.sh` trains the shared codebook and entropy prior without a token transform (NYU defaults). `train_stage2.sh <nyu|ade> <latent-tokens>` loads the Stage 1 checkpoint, freezes the codebook and prior, and trains the token transform. Its `BASE_CHECKPOINT` defaults to the NYU Stage 1 result even for ADE; override it when needed. RMS artifacts and checkpoints are generated files and are not committed.
