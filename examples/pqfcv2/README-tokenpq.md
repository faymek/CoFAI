# Token-axis PQ without rotation (DINOv3 slot 24)

This adds token-axis PQ Stage 1 and Stage 2 to the `pqfcv2` branch. It retains the five prefix tokens. Stage 1 learns 128 codebooks and PMFs, with K=2048 and eight-dimensional token vectors by default. Each group of eight channels shares a codebook. Stage 2 freezes the exported Stage 1 and trains shared linear token analysis/synthesis transforms. Inputs are handled in blocks of 241 tokens; padding symbols are encoded and counted in the rate.

## Files and dependencies

`tokenpq_model.py` implements the codec; `train_tokenpq_stage1.py` and `train_tokenpq_stage2.py` train it. The four `plan/*tokenpq*.yaml` files evaluate NYU depth and ADE segmentation with actual rANS; `scripts/tokenpq_*.sh` provide launchers. This requires the existing CoFAI package, DINOv3 model and task heads, training feature archives and lists, and NYU/ADE evaluation data. It is not a standalone Python package. Paths are supplied through environment variables; no private server paths are required.

## Evaluation

Place the supplied Stage 1 and Stage 2 weights under `weights/tokenpq/dinov3/`, with the supplied flat filenames. Set the following paths to local resources:

```bash
export DINOV3_WEIGHTS=/path/to/dinov3/weights
export NYU_ROOT=/path/to/NYU
export ADE_ROOT=/path/to/ADEChallengeData2016
bash examples/pqfcv2/scripts/tokenpq_eval_stage1.sh
bash examples/pqfcv2/scripts/tokenpq_eval_stage2.sh 72
```

`DINOV3_WEIGHTS` contains `backbone/`, `dpt_head/` and `semseg_head/`; see the scripts for filenames. `STAGE1`, `CHECKPOINT`, `EVAL_OUTPUT`, and `PYTHON_BIN` can override defaults. The provided codec weights do not include DINOv3 or task heads.

## Training

```bash
export BACKBONE=/path/to/dinov3_backbone.safetensors
export RMS_SOURCE=/path/to/tokenpq_stage1.npz
export ADE_INDEX=/path/to/ade_1w/features.index.json
export NYU_INDEX=/path/to/nyu_1w/features.index.json
bash examples/pqfcv2/scripts/tokenpq_train_stage1.sh
bash examples/pqfcv2/scripts/tokenpq_train_stage2.sh 72
```

`RMS_SOURCE` can be the supplied Token-PQ Stage 1 artifact, which contains the original experiment's prefix/patch RMS statistics, or a compatible PQFCv2 artifact containing `prefix_position_channel_rms` and `patch_channel_rms`. The original statistics' training-data provenance should be checked before strict held-out comparisons. A newly trained Stage 1 is exported to `weights/tokenpq/dinov3/stage1_K2048_e8/tokenpq_stage1.npz` by default; set `STAGE1` to that file before running Stage 2 or evaluation. Training writes checkpoints to a separate `stage2_N*/` directory; the train-and-evaluate script automatically evaluates its `best.pt`. The feature index archive directories must be named `ade_1w` and `nyu_1w`, matching the training split logic. Training defaults are K=2048, 8 epochs, λ=100, learning rate 0.001 and temperature 0.5; use `--help` for options. Stage 2 expects the Stage 1 artifact at the default location or in `STAGE1`.

The Stage 1 split digest includes absolute feature paths. Therefore relocating the same features changes the digest. Stage 2 stops on a mismatch by default: independently verify the original and new train/validation splits before explicitly passing `--allow-split-mismatch`. That option does not verify that the splits are equivalent. Backbone hashes are still checked. Sharing weights stripped of optimizer state supports inference, not resuming training.
