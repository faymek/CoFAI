# ORFC training for Qwen3-VL-8B slot 9

`train_slot9.py` trains the original ORFC rate/distortion objective on features
from the ninth visual slot (block 08 output, 1152 channels). It uses a learned
square Cayley rotation, grouped SoftPQ, per-image mean/std, and the original
ECVQ assignment when `lmbda > 0`. The default `delta_l_ref` distortion is
computed at the output of the remaining visual blocks, before merger norm,
matching the original ORFC Qwen training objective. To train against the
PQFCv2 post-normalization target instead, set `--tail-output post_norm` and
label the result accordingly. ORFC uses per-image mean/std and does not use
PQFCv2 RMS or RMSNorm; `post_norm` is optional and affects the tail loss only.

Run commands from the CoFAI repository root. `PROJECT_ROOT` defaults to this
checkout; set `ORFC_FEATURES_ROOT` and `ORFC_CHECKPOINTS_ROOT` to use external
data and checkpoint directories. Set `QWEN_MODEL_PATH` to a local model path if
the default model is not already in the Hugging Face cache. Extraction also
accepts `ORFC_IMAGENET_LIST` and `ORFC_IMAGENET_ROOT`.

Input folder defaults to
`$ORFC_FEATURES_ROOT/qwen3vl_8b_instruct/blk08`:

- `<name>.npy`: a float array with shape `[H*W, 1152]` for each image;
- `grid_thw.json`: image basename without `.npy` to `[1,H,W]`;
- `train.txt`, `val.txt`: disjoint bare basenames, 4800 and 200 respectively.

Every input feature is checked against its grid. Batches contain equal token
counts, with a separate `(H,W)` passed to the tail for each image's RoPE;
the default two-image batch uses at most 10000 tokens. No validation features
are used for codebook initialization or training. Image features are read from
disk on demand instead of preloading all 5000 images into memory.

After extraction is complete, run one configuration, e.g.:

```bash
GPU=3 K=64 EMBEDDING_DIM=32 LAMBDA=0.5 \
  bash examples/orfc_2446/qwen3vl/train_slot9.sh
```

Use `K=4`, `8`, `16`, `64`, or `256` to obtain multiple rate points. `--help`
shows the optional batch, epoch, learning rate, warm-start, and validation
settings. `--warm-start-npz` accepts a matching-dimension OPQ initialization
(`R`, `codebooks`, optionally `usage`); the default initializes codebooks by
k-means on a deterministic sample of training tokens with identity R. This
default differs from an OPQ warm start and should be recorded when comparing
training methods.

Checkpoints default to
`$ORFC_CHECKPOINTS_ROOT/qwen3vl_8b_instruct_slot9/`.
Each configuration directory contains `best.pt` (lowest validation distortion),
`last.pt`, `training_state.pt`, `history.jsonl`, and `run_config.json`.
`best.pt` and `last.pt` use the ORFC `save_codec` format with rotation,
codebooks, lambda, learned prior, and normalization metadata. The run config
and split hash prevent an incompatible resume or accidental overwrite. Pass
`--resume` with the original options to resume an interrupted run. Selection by
validation distortion alone does not ensure a rate budget; compare candidates
using actual downstream bitstreams.

The simple launcher defaults to GPU 3. To reproduce the 4B main-line settings,
`run_rate_queue.sh` builds an OPQ warm start on the 4800-image train split and
then trains each assigned point. OPQ alternates grouped k-means and orthogonal
Procrustes from the identity; unlike the old 4B initializer, it does not use
PCA. It saves a split hash in the warm start, which the trainer verifies.
For example, the following runs K4/e32 and then K2/e32 on physical GPU 0:

```bash
bash examples/orfc_2446/qwen3vl/run_rate_queue.sh 0 4:32 2:32
```

The launched comparison uses e32 with K=2,4,8,16,32,256 and an additional
K4/e64, lambda=0.5, lr=3e-4 and 100 epochs. K256/e32 also matches the
codebook configuration of the existing Qwen PQFCv2 point. Each queue stops on
an error; monitor its worker, OPQ and training logs under
`$PROJECT_ROOT/logs/orfc_2446/qwen3vl_slot9/`. The warm start is sampled solely from
the train split; its initial prior counts use the same sampled tokens, while
the original 4B code counted all training tokens.

The faster queue `run_rate_queue_cached.sh` uses batch size 4, a 10000-token
limit, and no gradient checkpointing. It consumes the shared training-set
teacher cache under `features/train/qwen3vl_8b_instruct/blk08_teacher_blocks_bf16_b4`.
The 25.1 GiB bf16 cache is memory mapped and shared via the OS page cache;
validation continues to use batch size 2 and computes its teacher online.
Cached teachers are used only when the batch width matches the width used to
build them; partial batches are recomputed to preserve bf16 behavior. Cache
creation, resumption and completeness checks are in `teacher_cache.py`.
The cache is a regenerable intermediate. If it has been cleaned, rebuild it
before running the cached queue (from the repository root):

```bash
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export ORFC_FEATURES_ROOT="${ORFC_FEATURES_ROOT:-$PROJECT_ROOT/features/train}"
export ORFC_CHECKPOINTS_ROOT="${ORFC_CHECKPOINTS_ROOT:-$PROJECT_ROOT/weights/orfc_2446}"
export PYTHONPATH="$PWD"
export PY="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
$PY -m examples.orfc_2446.qwen3vl.teacher_cache prepare
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$gpu" $PY -m examples.orfc_2446.qwen3vl.teacher_cache worker \
    --device cuda:0 --shard "$gpu" --shards 4 &
done
wait
$PY -m examples.orfc_2446.qwen3vl.teacher_cache finalize
```

Existing runs can resume with performance settings changed via
`--resume --resume-perf-override`; the checkpoint restores the model,
optimizer, scheduler, completed epoch, and best validation distortion. The
resume code checks the scheduler and recorded temperature against the completed
epoch before calculating the next exponential-schedule tau. Performance
changes are recorded in `resume_events.jsonl`. Batch size changes the number of
optimizer updates per epoch, and training resumes at the next whole epoch.

To launch all four GPU queues in an existing tmux session, use:

```bash
bash examples/orfc_2446/qwen3vl/start_all_cached.sh
```

The queues are GPU 0: K4/e32 then K2/e32; GPU 1: K8/e32 then K32/e32;
GPU 2: K16/e32 then K4/e64; GPU 3: K256/e32. Each queue restores its most
recent completed checkpoint if present, including the temperature schedule.
The launcher uses a lock to prevent a duplicate invocation. It waits for all
four queues; Ctrl-C stops them and keeps their completed checkpoints. Worker
logs are `$PROJECT_ROOT/logs/orfc_2446/qwen3vl_slot9/worker_gpu{0,1,2,3}_manual.log`.

To evaluate in CTC, export the selected checkpoint with the ECVQ export path,
keeping the assignment prior and lambda separate from the entropy coding PMF.
Use `per_image` normalization and `n_prefix=0`. The CTC bpp must include the
actual entropy stream and the transmitted per-image normalization statistics.

For a completed run, export the selected `.pt`, fit its coding PMF on the
**training split only**, and evaluate real rANS on MMStar with the same Qwen
preprocessing as the PQFCv2 plan:

```bash
export PROJECT_ROOT="${PROJECT_ROOT:-$PWD}"
export ORFC_FEATURES_ROOT="${ORFC_FEATURES_ROOT:-$PROJECT_ROOT/features/train}"
export ORFC_CHECKPOINTS_ROOT="${ORFC_CHECKPOINTS_ROOT:-$PROJECT_ROOT/weights/orfc_2446}"
export PYTHONPATH="$PWD"
export RUN_DIR="$ORFC_CHECKPOINTS_ROOT/qwen3vl_8b_instruct_slot9/<run-directory>"
export FEAT_DIR="$ORFC_FEATURES_ROOT/qwen3vl_8b_instruct/blk08"
export ORFC_QWEN_ARTIFACT="$RUN_DIR/best.npz"
PYTHON="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"

"$PYTHON" -m examples.orfc_2446.dinov3.offline.export_blk05_ecvq \
  --input-dir "$RUN_DIR" --output-dir "$RUN_DIR" --pattern best.pt \
  --norm-mode per_image --n-prefix 0 --backbone qwen3vl_8b_instruct \
  --layer blk08 --slot 9
"$PYTHON" -m examples.orfc_2446.dinov3.offline.fit_entropy_pmf \
  "$ORFC_QWEN_ARTIFACT" "$FEAT_DIR" --file-list "$FEAT_DIR/train.txt" --device cuda:3
CUDA_VISIBLE_DEVICES=3 "$PYTHON" -m cofai.engine.run_eval \
  --config-dir="$PYTHONPATH/examples/orfc_2446/qwen3vl" \
  --config-name=mmstar__qwen3vl-8b-ins-slot9__ORFC-ECVQ__vqa \
  args.cuda=true args.real=true
```

The evaluator derives its device from `args.cuda` and ignores an `args.device`
override; use `CUDA_VISIBLE_DEVICES` to select the physical GPU. The exporter
stores the learned assignment prior separately from the coding
PMF. The latter can be fitted on the train set without changing ECVQ labels.
The queue below automates export, training-only PMF fitting, source-checkpoint
hash checks, label/rANS round-trip verification, a one-sample smoke test, and
the complete 1500-sample MMStar evaluation. It uses the saved `best.pt` for
each configuration, writes fitted `ctc_imagenet4800/best.npz` in the matching
checkpoint directory, and stores outputs under
`$PROJECT_ROOT/logs/orfc_2446/qwen3vl_slot9/mmstar_ctc_imagenet4800/`.

```bash
bash examples/orfc_2446/qwen3vl/run_mmstar_best_queue.sh 0 4:32 2:32
bash examples/orfc_2446/qwen3vl/run_mmstar_best_queue.sh 1 8:32 32:32
bash examples/orfc_2446/qwen3vl/run_mmstar_best_queue.sh 2 16:32 4:64
bash examples/orfc_2446/qwen3vl/run_mmstar_best_queue.sh 3 256:32
python -m examples.orfc_2446.qwen3vl.summarize_mmstar_best
```

Run the first four commands in parallel on their assigned physical GPUs. The
summary command requires all seven complete results unless `--allow-partial`
is specified. The real-coded bpp includes per-image mean/std side information.

Using the plan's codec configuration, a synthetic K64 checkpoint exported to
NPZ was instantiated on CPU and tested with one real ImageNet feature of
shape `[1,2352,1152]`. The 36 actual rANS streams decoded to the same feature
as the codec forward path (maximum absolute error 0); per-image mean/std used
8 bytes. This verifies the codec path, not the MMStar task accuracy.

## Batch precision check

On two extracted ImageNet features with different 42×56 and 56×42 grids (both
2352 tokens), changing the other image in a packed batch left the first image's
bf16 output exactly unchanged. Comparing packed to single-image execution,
the 18-layer tail's bf16 relative RMS difference grew from 0.293% at block 09
to 1.817% at block 26; after merger normalization it was 2.93% for the two
images. With the same bf16 weights converted to fp32 for computation, the
block-26 relative RMS difference was approximately 1.93e-6. This is evidence
of batch-shape-dependent low-precision numerical accumulation, not cross-image
attention; it means bf16 training batch and single-image CTC inference should
not be described as elementwise identical.

One hot-cache GPU 3 smoke step at `K=64`, `e=32`, `lmbda=0.5`, 2×2352 tokens
and three tail-checkpoint segments took 0.604 seconds and used 2.166 GiB peak
allocated / 3.166 GiB peak reserved by PyTorch on that device. It excludes
model loading, k-means initialization, validation and disk loading and is not
a 100-epoch training-time estimate.
