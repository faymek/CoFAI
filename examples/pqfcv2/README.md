# M2572 PQFCv2 CTC evaluation

Each of the 21 weights includes RMS, rotation, PQ codebooks, entropy tables
and both Stage 2 token transforms. The six plans evaluate 45 points.

| Backbone | Layer | PQ | Block tokens | Quality order (N) | Tasks |
|---|---|---|---:|---|---|
| DINOv3 ViT-L/16 | blk05 / slot 6 | K256 e32 | 241 | 20, 48, 72, 96, 120, 144, 192, 240 | ADE20K, NYUv2, COCO val 1k |
| DINOv3 ViT-L/16 | blk23 / slot 24 | K2048 e8 | 241 | 20, 48, 72, 96, 120, 144, 192, 240 | ADE20K, NYUv2 |
| Qwen3-VL 8B | blk08 / slot 9 | K256 e32 | 240 | 48, 72, 120, 192, 240 | MMStar |

## Running CTC

Prepare the [DINOv3](../ctc/README-DINOv3.md) and [Qwen3-VL](../ctc/README-QWEN3VL.md)
inputs. Extract `M2572_PQFCv2.zip` into the root containing `data/` and `weights/`.
Set `QWEN_MODEL_PATH` for a local Qwen3-VL-8B-Instruct model.

```bash
export PROJECT_ROOT="$PWD"
poetry run cofai-download examples/pqfcv2/pqfcv2.manifest.txt --verify
GPU_IDS=0,1 bash examples/pqfcv2/scripts/run_eval_ctc.sh
```

The M2446, M2507 and M2572 scripts accept `TASK=semseg|depth|both|det|vqa|all`
(`both` selects segmentation and depth), `BLOCK=blk05|blk23|blk08|all`,
`DRY_RUN=1` and `PYTHON_BIN`. They default to all plans on GPU 0.
They invoke CoFAI multi_run with real coding and restart MMStar per rate
to release GPU memory. Results go to `$OUTPUT_DIR/<plan>/q<quality>/result.json`
and `$OUTPUT_DIR/<plan>/summary.json`. The default output directory is `logs/`.

To run one DINOv3 plan directly, use the native CLI.

```bash
poetry run cofai-eval examples/pqfcv2/plan/dinov3/ade20k-val__dinov3-vitl16-slot6__PQFCv2__semseg.yaml args.multi_run=true
```

## Run the full comparison

Install the [M2446 ORFC](../orfc_2446/README.md) and [M2507 VQ-UFC](../vq_ufc/README.md)
weights alongside M2572. From the repository root, run the three methods and six Bypass baselines together.

```bash
GPU_IDS=0,1 bash examples/pqfcv2/scripts/run_all_ctc.sh
```

The [comparison script](scripts/run_all_ctc.sh) verifies all 76 weights and runs 152 compressed
points plus six baselines. Set `DRY_RUN=1` to preview the commands. Results default to
`$PROJECT_ROOT/logs/ctc_all_<timestamp>/` unless you set `OUTPUT_DIR`.
