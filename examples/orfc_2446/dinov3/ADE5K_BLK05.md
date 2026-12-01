# ORFC-2446 DINOv3 blk05 on ADE 5k

The four trained checkpoints use the existing 5,000 ADE blk05 features at
`$ORFC_FEATURES_ROOT/dinov3_vitl16_ade/blk05`.
These images are native 512×683, padded on the bottom/right to 512×688;
each feature has 5 prefix tokens plus a 32×43 patch grid. This set is not the
same as the PQFCv2 ADE 10k list. The fixed seed-42 split has 4,950 training
images and 50 held out. Split metadata and the PMF training list are under
`features/train/dinov3_vitl16_ade5k_orfc_slot6/`.

The codec uses an orthogonal rotation and grouped SoftPQ, with register 2
normalized separately from CLS, the other registers, and all patches. Both
groups use per-image mean/std; RMSNorm is not used. The float32 frozen
DINOv3 tail supplies the post-LN distortion objective. Training uses batch 8,
no gradient checkpointing, Adam at 3e-4, 10 epochs, and exponential tau
0.5→0.005. The selected K/e/lambda values are 4/32/0.5, 8/32/3, 16/32/5,
and 256/32/40. Each best checkpoint is selected by held-out patch post-LN MSE.

From the CoFAI-dev repository root, regenerate the split and the shared
float32 teacher cache when needed (both the cache and OPQ token sample are
regenerable intermediates and may have been cleaned):

```bash
export PROJECT_ROOT="$PWD"
export ORFC_FEATURES_ROOT="${ORFC_FEATURES_ROOT:-$PROJECT_ROOT/features/train}"
export ORFC_CHECKPOINTS_ROOT="${ORFC_CHECKPOINTS_ROOT:-$PROJECT_ROOT/weights/orfc_2446}"
export PYTHONPATH="$PWD"
export PY="${PYTHON_BIN:-$PROJECT_ROOT/.venv/bin/python}"
$PY examples/orfc_2446/dinov3/scripts/prepare_ade5k_slot6.py
$PY examples/orfc_2446/dinov3/scripts/cache_ade5k_teacher.py prepare
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="$gpu" $PY examples/orfc_2446/dinov3/scripts/cache_ade5k_teacher.py \
    worker --shard "$gpu" --shards 4 &
done
wait
$PY examples/orfc_2446/dinov3/scripts/cache_ade5k_teacher.py finalize
```

The orthogonal OPQ warm starts are retained in
`$ORFC_CHECKPOINTS_ROOT/dinov3_vitl16_ade5k_slot6/`. To rebuild them,
first generate the shared token sample with `init_ade5k_slot6.py --K 256
--sample-only`, then run `init_ade5k_slot6.py --K K` for each K after moving
any existing warm start out of the destination. Training can be launched with
`run_ade5k_training.sh GPU K`; it resumes an existing compatible `last.pt`.
Archive existing checkpoints before a fresh independent run.

The four `best_train_pmf.npz` artifacts are the exact weights used for CTC:
the assignment prior is learned while the separate rANS PMF is fitted on the
4,950 training features only. Run `post_ade5k_training.sh GPU K` after all
four training runs have completed to fit PMFs and evaluate ADE, NYU and COCO.
Complete results and their per-image records are under
`$PROJECT_ROOT/logs/orfc_2446/dinov3_ade5k_slot6/eval/`.
