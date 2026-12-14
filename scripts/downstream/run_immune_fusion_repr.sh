#!/usr/bin/env bash
# Frozen fusion representation suite: T1 MLP retrain + T2 clustering + T3 few-shot.
# Usage: bash run_immune_fusion_repr.sh <ckpt_dir> <tag> [embed_batch_size]
set -euo pipefail

ROOT="/project_c20250601/251105016/project/dllm_test"
CKPT="${1:?usage: $0 <fusion_ckpt_dir> <tag> [embed_bs]}"
TAG="${2:?usage: $0 <fusion_ckpt_dir> <tag> [embed_bs]}"
EMBED_BS="${3:-16}"
T1_COMPLETION_MANIFEST="${T1_COMPLETION_MANIFEST:-${ROOT}/data/prepared/immune_v5_receptor_completion/dataset_manifest.json}"
T1_CDR3_FORMAT="${T1_CDR3_FORMAT:-junction}"
T1_TRACK="${T1_TRACK:-cdr3b}"
T1_MAX_LENGTH="${T1_MAX_LENGTH:-1024}"
SPEC="grammar:decoder:global:${CKPT}"
BENCH="${ROOT}/downstream/benchmark"
OUT="${ROOT}/output/downstream_generation"

# T2/T3 legacy protocols were retired on 2026-10-29. Paper-aligned TCR-VALID
# and SCEPTR require separate, verified inputs; this legacy suite runs T1 only.
REPR_STAGES="${REPR_STAGES:-t1}"
stage_enabled() { [[ ",${REPR_STAGES}," == *",$1,"* ]]; }
if [[ "${REPR_STAGES}" != "t1" ]]; then
  echo "Legacy T2/T3 stages retired: see downstream/benchmark/README.md section 0." >&2
  exit 2
fi

if [[ "${REPR_STAGES}" == "t1,t2,t3" ]]; then
  LOG="${OUT}/eval_${TAG}.log"
else
  LOG="${OUT}/eval_${TAG}_${REPR_STAGES//,/-}.log"
fi

test -f "${CKPT}/model.safetensors"
mkdir -p "${OUT}"
echo "=== fusion repr ${TAG} stages=${REPR_STAGES} start $(date -u +%Y-%m-%dT%H:%M:%SZ) ckpt=${CKPT} ===" | tee "${LOG}"

if stage_enabled t1; then
cd "${ROOT}"
python -u downstream/benchmark/tcr_binding/run_retrained_ours.py \
  --checkpoint "${CKPT}" \
  --tag "${TAG}" \
  --neg-source AS \
  --track "${T1_TRACK}" \
  --fold all \
  --eval-set all \
  --seed 0 \
  --completion-manifest "${T1_COMPLETION_MANIFEST}" \
  --cdr3-format "${T1_CDR3_FORMAT}" \
  --max-length "${T1_MAX_LENGTH}" \
  --embedding-batch-size "${EMBED_BS}" \
  --feature-chunk-size 2048 \
  --head-hidden 256 \
  --dropout 0.3 \
  --learning-rate 0.001 \
  --weight-decay 0.00001 \
  --head-batch-size 512 \
  --max-epochs 200 \
  --patience 15 \
  --val-fraction 0.1 2>&1 | tee -a "${LOG}"
fi

cd "${BENCH}"
if stage_enabled t2; then
echo "=== T2 embed-threshold ${TAG} $(date -u +%H:%M:%SZ) ===" | tee -a "${LOG}"
python -u tcr_clustering/run.py --method embed-threshold \
  --embedder "${SPEC}" --tag "${TAG}" 2>&1 | tee -a "${LOG}"

# T2B KMeans removed from benchmark scope on 2026-10-14.
fi

if stage_enabled t3; then
echo "=== T3 paper6 ${TAG} $(date -u +%H:%M:%SZ) ===" | tee -a "${LOG}"
python -u tcr_representation/run_paper6.py --method embed \
  --embedder "${SPEC}" --columns cdr3b cdr3a --tag "${TAG}" 2>&1 | tee -a "${LOG}"

echo "=== T3 broad ${TAG} $(date -u +%H:%M:%SZ) ===" | tee -a "${LOG}"
python -u tcr_representation/run.py --method embed \
  --embedder "${SPEC}" --columns cdr3b cdr3a --tag "${TAG}" 2>&1 | tee -a "${LOG}"
fi

echo "=== fusion repr ${TAG} stages=${REPR_STAGES} done $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" | tee -a "${LOG}"
