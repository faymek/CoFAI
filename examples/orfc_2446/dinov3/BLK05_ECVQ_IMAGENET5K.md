# DINOv3 blk05 ImageNet5k ORFC reproduction

This evaluates the original ORFC `.pt` checkpoints, not the separate
ADE20K-trained release artifacts in `CoFAI/weights`. For `lambda > 0`,
assignment uses the checkpoint's learned log-prior and lambda. Coding uses a
separate PMF; the default export uses the learned prior. For the `lambda = 0`
checkpoint, fit a coding histogram from the training features before testing.
The saved normalization is `split_reg_cls_patch`, with four register tokens
pooled together and CLS and patch tokens pooled together (`n_prefix=5`).

```bash
# Run from the CoFAI repository root.
export PROJECT_ROOT="$PWD"
export ORFC_FEATURES_ROOT="${ORFC_FEATURES_ROOT:-$PROJECT_ROOT/features/train}"
export ORFC_CHECKPOINTS_ROOT="${ORFC_CHECKPOINTS_ROOT:-$PROJECT_ROOT/weights/orfc_2446}"
export PYTHONPATH="$PWD"
export PY="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
export SRC="$ORFC_CHECKPOINTS_ROOT/dinov3_vitl16"
export OUT="$SRC/ctc_ecvq_blk05"
export FEAT="$ORFC_FEATURES_ROOT/dinov3_vitl16/blk05"
export RESULT="$PROJECT_ROOT/logs/orfc_2446/dinov3_blk05_ecvq"

$PY examples/orfc_2446/dinov3/offline/export_blk05_ecvq.py \
  --input-dir "$SRC" --output-dir "$OUT"
CUDA_VISIBLE_DEVICES=1 $PY examples/orfc_2446/dinov3/offline/fit_entropy_pmf.py \
  "$OUT/blk05_K256_emb32_bt1024_ws_lmbda0.0_split_reg_cls_patch_tau0.5_lr0.0003_ep100_n5000_s42.npz" "$FEAT"
$PY examples/orfc_2446/dinov3/offline/verify_ecvq_export.py "$SRC" "$OUT" \
  "$FEAT/ILSVRC2012_val_00000002.npy"
bash examples/orfc_2446/dinov3/scripts/run_blk05_ecvq_ctc.sh 0 ade
bash examples/orfc_2446/dinov3/scripts/run_blk05_ecvq_ctc.sh 1 nyu
$PY examples/orfc_2446/dinov3/scripts/summarize_blk05_ecvq.py "$RESULT"
```

The two evaluation commands can run concurrently. They skip completed result
files, use CTC real bitstreams, and save both per-image records and aggregated
results. The reported bpp includes normalization-statistics bytes.

For corrected COCO val1k detection of these same 13 checkpoints, run four
workers concurrently on the assigned physical GPUs:

```bash
for gpu in 0 1 2 3; do
  bash examples/orfc_2446/dinov3/scripts/run_blk05_coco_ecvq.sh "$gpu" &
done
wait
"$PY" examples/orfc_2446/dinov3/scripts/summarize_blk05_ecvq.py "$RESULT"
```

Workers lock each checkpoint to avoid duplicate evaluation. A result is
accepted only when all 1000 COCO samples and the real-coded BPFP, BPP, AP and
AP50 metrics are present. The combined summary includes the previous ADE and
NYU runs. These ImageNet-trained checkpoints are distinct from the four
ADE-trained slot-6 release artifacts reported in the main README.

The `split_reg_cls_patch` name was temporarily redefined during September 2026.
ORFC commit `a900190` (2026-09-12) restored pooled-register semantics and
introduced the separate `split_per_reg_cls_patch` name. The e64/e128/e256
weights have October 10 file modification times and match the pooled name in
their sidecars; their checkpoints do not record a commit or a source snapshot,
so an uncommitted training-time change cannot be ruled out. The September 1
checkpoints predate the temporary redefinition. The verification script tests
source-vs-export assignment and rANS round-trip under the explicit pooled
normalization; it cannot establish the historical training-time code version.
