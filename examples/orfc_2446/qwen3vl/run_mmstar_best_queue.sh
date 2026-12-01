#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

# One physical GPU; each K:e is exported, fitted on train.txt, and evaluated.
gpu=${1:?usage: run_mmstar_best_queue.sh GPU K:e [K:e ...]}
shift
(($#)) || { echo 'At least one K:e configuration is required' >&2; exit 2; }
source_root="$ORFC_SOURCE_ROOT"
project_root="$PROJECT_ROOT"
weights="$ORFC_CHECKPOINTS_ROOT/qwen3vl_8b_instruct_slot9"
features="$ORFC_FEATURES_ROOT/qwen3vl_8b_instruct/blk08"
model="${QWEN_MODEL_PATH:-Qwen/Qwen3-VL-8B-Instruct}"
result_root="$project_root/logs/orfc_2446/qwen3vl_slot9/mmstar_ctc_imagenet4800"
plan="$source_root/examples/orfc_2446/qwen3vl/mmstar__qwen3vl-8b-ins-slot9__ORFC-ECVQ__vqa.yaml"
python="$PYTHON_BIN"
mkdir -p "$result_root/driver"
cd "$source_root"
export PROJECT_ROOT="$project_root" PYTHONPATH="$source_root" PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="$gpu" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True

for spec in "$@"; do
  IFS=: read -r K e <<< "$spec"
  [[ "$K" =~ ^[0-9]+$ && "$e" =~ ^[0-9]+$ ]] || { echo "Invalid configuration: $spec" >&2; exit 2; }
  run="$weights/blk08_K${K}_e${e}_lmbda0.5_lr0.0003_delta_l_ref_blocks_pf0.0_s42"
  checkpoint="$run/best.pt"
  artifact_dir="$run/ctc_imagenet4800"
  artifact="$artifact_dir/best.npz"
  name="mmstar__qwen3vl-8b-slot9__ORFC-K${K}e${e}-l0p5__vqa"
  [[ -f "$checkpoint" ]] || { echo "Missing checkpoint: $checkpoint" >&2; exit 1; }
  echo "[$(date -Is)] GPU=$gpu starting $name"

  "$python" -u -m examples.orfc_2446.dinov3.offline.export_blk05_ecvq \
    --input-dir "$run" --output-dir "$artifact_dir" --pattern best.pt \
    --norm-mode per_image --n-prefix 0 --backbone qwen3vl_8b_instruct --layer blk08 --slot 9

  # Do not fit twice after a successful interrupted/restarted evaluation.
  if ! "$python" - "$artifact" "$checkpoint" "$features/train.txt" <<'PY'
import hashlib,sys,numpy as np
a,c,l=sys.argv[1:]
def sha(path):
    with open(path,'rb') as f: return hashlib.sha256(f.read()).hexdigest()
try:
    with np.load(a,allow_pickle=False) as d:
        ok=(str(d['pmf_source'])=='training_histogram' and int(d['pmf_training_images'])==4800
            and str(d['source_pt_sha256'])==sha(c) and str(d['pmf_file_list_sha256'])==sha(l))
except (KeyError,ValueError,OSError): ok=False
sys.exit(0 if ok else 1)
PY
  then
    "$python" -u -m examples.orfc_2446.dinov3.offline.fit_entropy_pmf \
      "$artifact" "$features" --file-list "$features/train.txt" --device cuda:0
  fi

  "$python" -u -m examples.orfc_2446.qwen3vl.verify_best_artifact \
    "$checkpoint" "$artifact" "$features" "$features/train.txt"

  # Separate one-sample run catches model, rANS and generation incompatibilities.
  export ORFC_QWEN_ARTIFACT="$artifact"
  smoke_name="${name}__smoke"
  if [[ ! -f "$result_root/smoke/$smoke_name/result.json" ]]; then
    "$python" -u -m cofai.engine.run_eval "$plan" \
      "name=$smoke_name" args.real=true args.max_samples=1 \
      "args.output_dir=$result_root/smoke" "model.qwen_backbone.model_path=$model" \
      +model.qwen_backbone.local_files_only=true \
      2>&1 | tee "$result_root/driver/${name}_smoke.log"
  fi
  if "$python" - "$result_root/$name/result.json" <<'PY'
import json,math,sys
try:
    d=json.load(open(sys.argv[1])); r=d['results']
    ok=(len(d.get('records',[]))==1500 and math.isfinite(r['bpp']) and math.isfinite(r['vqa_accuracy']))
except (OSError,ValueError,KeyError,TypeError): ok=False
sys.exit(0 if ok else 1)
PY
  then
    echo "[skip] complete result: $name"
  else
    "$python" -u -m cofai.engine.run_eval "$plan" \
      "name=$name" args.real=true "args.output_dir=$result_root" \
      "model.qwen_backbone.model_path=$model" +model.qwen_backbone.local_files_only=true \
      2>&1 | tee "$result_root/driver/${name}.log"
    "$python" - "$result_root/$name/result.json" <<'PY'
import json,math,sys
d=json.load(open(sys.argv[1]));r=d['results']
assert len(d['records'])==1500 and math.isfinite(r['bpp']) and math.isfinite(r['vqa_accuracy'])
print('validated 1500 samples:',sys.argv[1])
PY
  fi
  echo "[$(date -Is)] GPU=$gpu completed $name"
done
