#!/usr/bin/env bash
# Run the three installed codec releases and their six uncompressed baselines.
set -euo pipefail
source "$(dirname "$0")/../../pqfc/scripts/_env.sh"
cd "$SOURCE_ROOT"
export GPU_IDS="${GPU_IDS:-0}" TASK=all BLOCK=all
export OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/logs/ctc_all_$(date +%Y%m%d_%H%M%S)}"
PYTHON_BIN="${PYTHON_BIN:-$(poetry run python -c 'import sys;print(sys.executable)')}"
export PYTHON_BIN
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
echo "Output: $OUTPUT_DIR"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
    for manifest in examples/{orfc_2446,vq_ufc}/ctc.manifest.txt examples/pqfcv2/pqfcv2.manifest.txt; do
        "$PYTHON_BIN" -m cofai.utils.download "$manifest" --verify
    done
fi
for method in orfc_2446 vq_ufc pqfcv2; do
    bash "examples/$method/scripts/run_eval_ctc.sh"
done
for plan in conf/plan/{ade20k-val,nyuv2-val}__dinov3-vitl16-slot{6,24}__Bypass__*.yaml \
            conf/plan/coco-val1k__dinov3-vitl16-slot6__Bypass__det.yaml \
            conf/plan/mmstar__qwen3vl-8b-ins-slot9__Bypass__vqa.yaml; do
    [[ -f "$plan" ]] || { echo "Missing $plan" >&2; exit 1; }
    cmd=("$PYTHON_BIN" -m cofai.engine.run_eval "$plan" args.real=false args.multi_run=false args.cuda=true "args.output_dir=$OUTPUT_DIR")
    if [[ "$plan" == *mmstar* ]]; then
        cmd+=(+model.qwen_backbone.patch_channels_last=true)
        if [[ -n "${QWEN_MODEL_PATH:-}" ]]; then cmd+=("model.qwen_backbone.model_path=$QWEN_MODEL_PATH"); fi
    fi
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
        printf 'CUDA_VISIBLE_DEVICES=%s ' "${GPU_IDS%%,*}"
        printf '%q ' "${cmd[@]}"
        printf '\n'
    else
        CUDA_VISIBLE_DEVICES="${GPU_IDS%%,*}" "${cmd[@]}"
    fi
done
