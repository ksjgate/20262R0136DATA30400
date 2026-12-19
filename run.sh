#!/usr/bin/env bash
# Reproduces the final submission. Run from the repository root, with catalog.json, train_gold.json and
# test_queries.json in the repository root (see README.md).
#
#   bash run.sh scores   # default: final ranking from the cross-encoder scores in final_model/scores/ (~10 min)
#   bash run.sh download # fetch the fine-tuned checkpoints from Google Drive (~11 GB, used by `infer`)
#   bash run.sh infer    # first stage + cross-encoder inference with the released checkpoints, then the final ranking
#   bash run.sh train    # everything from scratch: fine-tunes every model, then `infer` (several days on one GPU)
#
# Output: submission.csv in the repository root.
set -euo pipefail
MODE="${1:-scores}"
ROOT="$(cd "$(dirname "$0")" && pwd)"
CKPT_URL="https://drive.google.com/drive/folders/1nYbhi5ldwheCDg3jz1tzlfcyHLf0YxTq"   # Google Drive folder with the 12 checkpoint zips (also in README.md)
FM="$ROOT/final_model"
for f in catalog.json train_gold.json test_queries.json; do
  [ -f "$ROOT/$f" ] || { echo "missing $ROOT/$f (copy the competition data into the repository root)"; exit 1; }
done

# cross-encoders: tag  v1 checkpoint (cross_encoder.py)  review-aware checkpoint (ce_reviews.py)
CES=("d ce_deberta ce_rev_deberta" "r ce_roberta ce_rev_roberta" "l ce_bert_large ce_rev_bert_large"
     "e ce_electra ce_rev_electra" "b ce_bert ce_rev_bert")

train_models() {
  # 1. BM25 (config tuned on validation: baseline_BM25/results/bm25_best_config.json) -> top-100 lists
  (cd "$ROOT/baseline_BM25" && python run_bm25.py predict)
  # 2. LTR bi-encoder (bert-base-uncased, listwise loss, BM25 hard negatives)
  (cd "$ROOT/baseline_fine-tuning" && python train_ltr.py train --run_name runs/listwise_bm25neg)
  (cd "$ROOT/baseline_fine-tuning" && python train_ltr.py predict --run_name runs/listwise_bm25neg)
  # 3. dense retriever: contriever-msmarco + GPT-4o mini synthetic pairs (final_model/llm/*.jsonl)
  cd "$FM"
  python biencoder.py train --run runs/bi_contriever_syn --model facebook/contriever-msmarco --q_prefix "" --d_prefix "" \
      --synthetic llm/synthetic_val.jsonl llm/synthetic_nontrain.jsonl
  # 4. cross-encoders (v1: product text only; rev: + the product's own training reviews), hard negatives BM25 + LTR
  local CEARGS="--p_max 254 --r_max 64 --q_max 250"
  python cross_encoder.py train --run runs/ce_deberta --model microsoft/deberta-v3-large $CEARGS --lr 1e-5 --epochs 1
  python ce_reviews.py train --run runs/ce_rev_deberta --init runs/ce_deberta/checkpoint --lr 1e-5
  # RoBERTa: epoch 1 of a 2-epoch schedule (the run was stopped there), then one more epoch at lr 5e-6
  python cross_encoder.py train --run runs/ce_roberta_e1 --model roberta-large $CEARGS --lr 1e-5 --epochs 2 --stop_after_epoch 1
  python cross_encoder.py train --run runs/ce_roberta --model runs/ce_roberta_e1/checkpoint $CEARGS --lr 5e-6 --epochs 1
  python ce_reviews.py train --run runs/ce_rev_roberta --init runs/ce_roberta/checkpoint --lr 1e-5
  python cross_encoder.py train --run runs/ce_bert_large --model bert-large-uncased $CEARGS --lr 1.5e-5 --epochs 2
  python ce_reviews.py train --run runs/ce_rev_bert_large --init runs/ce_bert_large/checkpoint --lr 1.5e-5
  python cross_encoder.py train --run runs/ce_electra --model cross-encoder/ms-marco-electra-base $CEARGS --lr 3e-5 --epochs 2
  python ce_reviews.py train --run runs/ce_rev_electra --init runs/ce_electra/checkpoint --lr 2e-5
  python cross_encoder.py train --run runs/ce_bert --model bert-base-uncased $CEARGS --lr 3e-5 --epochs 2
  python ce_reviews.py train --run runs/ce_rev_bert --init runs/ce_bert/checkpoint --lr 2e-5
}

first_stage() {
  (cd "$ROOT/baseline_BM25" && python run_bm25.py predict)                                   # BM25 top-100
  (cd "$ROOT/baseline_fine-tuning" && python train_ltr.py predict --run_name runs/listwise_bm25neg)
  cd "$FM"
  python biencoder.py predict --run runs/bi_contriever_syn                                   # contriever+syn top-100
  python bm25_expand.py --dense ctrsyn          # test candidates: RRF(expanded BM25, LTR, contriever), 0.4/0.2/0.4, k=30
}

score_candidates() {
  cd "$FM"
  for spec in "${CES[@]}"; do
    set -- $spec
    for sp in val test; do
      out="outputs/ce_v1$1_${sp}_rrf3ctrsyn_k100.npz"
      if [ ! -f "$out" ]; then
        python ce_fill.py v1 --split "$sp" --ckpt "runs/$2/checkpoint" --dense ctrsyn
        mv "outputs/ce_v1_${sp}_rrf3ctrsyn_k100.npz" "$out"
      fi
      [ -f "outputs/ce_rev$1_${sp}_rrf3ctrsyn_k100.npz" ] || \
        python ce_fill.py rev --split "$sp" --ckpt "runs/$3/checkpoint" --tag "rev$1" --dense ctrsyn
    done
  done
}

final_ranking() {
  cd "$FM"
  f() { echo "outputs/ce_$1_{}_rrf3ctrsyn_k100.npz"; }
  python mlp_rerank.py --ce "$(f v1d)" --ce2 "$(f revd)" --name mlp_ctr_deberta
  python mlp_rerank.py --ce "$(f v1d)" --ce2 "$(f revd)" "$(f v1r)" "$(f revr)" --name mlp_ctr_deb_rob
  python mlp_rerank.py --ce "$(f v1d)" --ce2 "$(f revd)" "$(f v1r)" "$(f revr)" "$(f v1l)" "$(f revl)" \
      "$(f v1e)" "$(f reve)" "$(f v1b)" "$(f revb)" --name mlp_ctr_all10
  python sinkhorn_ensemble.py --names mlp_ctr_deberta mlp_ctr_deb_rob mlp_ctr_all10 --T 0.2 --iters 50 \
      --out ../submission.csv
}

download() {
  # each zip holds <repo path>/checkpoint (+ training logs), e.g. final_model/runs/ce_deberta/checkpoint
  python -m gdown --folder "$CKPT_URL" -O "$ROOT/checkpoint_zips" || echo "gdown failed (e.g. Drive quota):" \
    "download the 12 zips manually from $CKPT_URL into checkpoint_zips/ and rerun: bash run.sh download"
  python - "$ROOT" <<'PY'
import sys, zipfile
from pathlib import Path
root = Path(sys.argv[1])
for z in sorted((root / "checkpoint_zips").rglob("*.zip")):
    zipfile.ZipFile(z).extractall(root)
    print("unpacked", z.name)
PY
}

case "$MODE" in
  scores)
    mkdir -p "$FM/outputs" && cp "$FM"/scores/ce_*_rrf3ctrsyn_k100.npz "$FM/outputs/"
    final_ranking ;;
  download)
    download; exit 0 ;;
  infer)
    [ -d "$FM/runs/ce_deberta/checkpoint" ] || download
    first_stage; score_candidates; final_ranking ;;
  train)
    train_models; first_stage; score_candidates; final_ranking ;;
  *) echo "usage: bash run.sh [scores|download|infer|train]"; exit 1 ;;
esac
echo "wrote $ROOT/submission.csv"
