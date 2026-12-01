# PQFCv2 DINOv3 blk05 / slot 6 stage 2

This workflow uses the original ADE 10k + NYU 10k image lists, seed-42 split
(19,950 train and 50 validation), and the slot-6 K256/e32/lambda-10/lr-1e-3
stage-1 artifact including its position-specific prefix and patch RMS. The
training code verifies the split hash against that artifact's RMS metadata.

`scripts/extract_slot6_20k.sh` extracts the images at their original resolution,
with the same centre padding and fp32 backbone as stage 1. On completion,
`scripts/run_stage2_slot6_20k.sh` builds a shared float32 teacher cache by
running blocks 6–23 and the final LayerNorm. Each process reads the shared
files through the operating-system page cache; no per-process full RAM copies
are needed. The teacher manifest binds the backbone hash, grid hash, split and
feature-file stats. A complete cache occupies approximately another 83 GiB.

The pipeline benchmarks N=72 and N=240 including peak GPU memory and prints
initial plus warmup rate/distortion ratios for lambda 10. The initial lambda
is the slot-6 stage-1 value (not the slot-24 baseline's 100). The eight runs
use N=20,48,72,96,120,144,192,240; defaults otherwise match the slot-24
baseline: block size 241, AdamW lr=1e-3, temperature 0.5, 8 epochs and gradient
clip 1.0. All stage-1 weights, prior and RMS remain fixed. `best.pt` minimizes
validation `bits + lambda * post-tail squared error` on the 50 held-out images.

Training uses batches bucketed by token count with per-image RoPE grids and
does not use gradient checkpointing. It lowers the sub-batch on CUDA OOM and
retries all samples. For a single very long image, it falls back to offloading
saved activations to CPU; an unrecoverable OOM fails explicitly. The physical
batch cap and token cap can be set with `BATCH_SIZE` and `MAX_BATCH_TOKENS`.
The existing slot-24 trainer remains unchanged.

Default locations (override `PROJECT_ROOT`, `OUTPUT_ROOT`, `LOG_DIR` as needed):

* Features and teacher: `$PROJECT_ROOT/features/pqfcv2/dinov3_slot6/`.
* Weights: `$PROJECT_ROOT/weights/pqfcv2/dinov3/stage2_slot6_20k/N<N>_L10/`.
* Logs: `$PROJECT_ROOT/logs/pqfcv2/stage2_slot6_20k/`.

To restart after an interruption, rerun the extraction script, then the stage-2
pipeline. Complete feature/teacher files are reused; `last.pt` resumes matching
training runs. Use an isolated output path for a changed lambda or configuration.
The eval script `scripts/eval_stage2_slot6.sh N` runs ADE, NYU and COCO CTC
plans using the matching `best.pt` and real rANS coding.

For several finished runs, `scripts/eval_completed_stage2_slot6.sh` performs
checkpoint/history/hash and real-feature rANS round-trip audits, then runs the
three full CTC datasets on separate GPUs. `POINTS` and `GPUS` select matching
lists; optional `TRAIN_PIDS` makes each worker wait for its trainer to exit
before auditing. An incomplete or failed eight-epoch run is rejected. The
default output is `$PROJECT_ROOT/logs/pqfcv2/stage2_slot6_20k/eval_completed`.
After evaluation, run `python -m examples.pqfcv2.summarize_stage2_slot6` to
write the high-N summary and its Stage 1 comparison.
