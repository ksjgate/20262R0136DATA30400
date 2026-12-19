# DATA304 final project: review-to-product retrieval

Given the five reviews of one Amazon product, return the 10 most likely products out of a 50,000-product catalog
(metric: Recall@10). Final Kaggle public score: **0.89384** (`submission.csv` produced by `bash run.sh`).

## Pipeline

```
reviews (query) ──► first stage: top-100 candidates
                    RRF( BM25 with review expansion        0.4
                         LTR bi-encoder (bert-base)        0.2
                         contriever-msmarco + synthetic    0.4 ), k = 30          val R@100 0.946
                ──► 10 cross-encoder scores per candidate
                    5 backbones (DeBERTa-v3-large, RoBERTa-large, BERT-large, ELECTRA-base, BERT-base)
                    x 2 inputs  (v1: product text; rev: product text + the product's own training reviews)
                ──► MLP ranker (listwise loss) on the scores + review-time / review-metadata features
                    3 MLPs over different score subsets, z-score average
                ──► Sinkhorn one-to-one assignment over the test queries (T = 0.2) ──► top-10
```

| file | role |
|---|---|
| `baseline_BM25/run_bm25.py` | BM25 (fields, k1, b tuned on validation) → top-100 lists |
| `baseline_fine-tuning/train_ltr.py` | bi-encoder (bert-base-uncased), listwise learning-to-rank loss, BM25 hard negatives |
| `final_model/llm_augment.py` | GPT-4o mini: synthetic reviews and search terms from catalog metadata (outputs in `final_model/llm/`) |
| `final_model/biencoder.py` | dense retriever fine-tuning (contriever-msmarco + real and synthetic pairs) |
| `final_model/bm25_expand.py` | BM25 whose product text is expanded with the product's training reviews; writes the test candidates |
| `final_model/fuse.py` | reciprocal-rank fusion (weights and k chosen on validation) |
| `final_model/cross_encoder.py` | cross-encoder (v1), listwise softmax loss over gold + 15 hard negatives |
| `final_model/ce_reviews.py` | review-aware cross-encoder (rev), continues from the v1 checkpoint |
| `final_model/ce_fill.py` | scores the top-100 candidates with a cross-encoder |
| `final_model/features.py`, `final_model/mlp_rerank.py` | review-metadata features and the MLP ranker |
| `final_model/sinkhorn_ensemble.py` | averages MLP scores, Sinkhorn post-processing, writes the submission |
| `MODELS.md` | every pretrained checkpoint, its lineage and fine-tuning data (no Amazon data in fine-tuning) |

Validation protocol: 2,000 training instances held out with seed 42 (`split_train_val` in `baseline_BM25/common.py`),
ranked against the full catalog. Validation answers are never training products, while about half of the test answers
are, so the second stage is evaluated on a proxy: for a random half of the validation queries 2 of the 5 reviews play
the answer's training reviews and the other 3 are the query (test-like R@10 = 0.49 × seen half + 0.51 × unseen half,
5-fold cross-validation). All random seeds are 42.

## Setup

```bash
pip install -r requirements.txt          # Python 3.13, one CUDA GPU with 16 GB
```

Copy the competition data into the repository root:

```
20262R0136DATA30400/
├── catalog.json
├── train_gold.json
├── test_queries.json
├── run.sh
└── ...
```

## Reproducing the submission

```bash
bash run.sh scores    # ~10 min: final ranking from the saved cross-encoder scores
bash run.sh infer     # inference with the released checkpoints (roughly 40 h on one RTX 5070 Ti, mostly cross-encoder scoring of ~2M test pairs)
bash run.sh train     # everything from scratch (roughly 3 days on one GPU: ~25 h of training plus the scoring above)
```

Each mode writes `submission.csv` in the repository root. The file we submitted to Kaggle (public R@10 0.89384) is
`final_model/submission_kaggle_final.csv`; `bash run.sh scores` reproduces it byte for byte
(`cmp submission.csv final_model/submission_kaggle_final.csv`).

- **scores** uses `final_model/scores/ce_*_rrf3ctrsyn_k100.npz`, the cross-encoder scores of the 100 candidates of
  every validation and test query (committed to this repository), and runs the MLP rankers and Sinkhorn step.
- **infer** recomputes the first-stage candidates and all cross-encoder scores from the fine-tuned checkpoints.
  Download them first (next section).
- **train** fine-tunes every model in the order of `run.sh` (`train_models`), then runs `infer`.

### Fine-tuned checkpoints (for `infer`)

The checkpoints (about 11 GB) are too large for GitHub. They are in one Google Drive folder as 12 zip files, one per
model; each zip contains the model's repository path, so unzipping it in the repository root puts it in place.

**Google Drive folder:** <https://drive.google.com/drive/folders/1nYbhi5ldwheCDg3jz1tzlfcyHLf0YxTq>

```bash
bash run.sh download   # gdown the folder into checkpoint_zips/ and unpack every zip into the repository root
```

(`bash run.sh infer` runs this step itself when the checkpoints are missing.) If `gdown` fails (for example, a
Google Drive download quota), download the 12 zips by hand from the folder above into `checkpoint_zips/` and run
`bash run.sh download` again; it unpacks every zip found there. Each zip also holds the training logs
(`train.log`, `train_log.jsonl`, `history.json`). The paths after unpacking:

| path (zip) | model |
|---|---|
| `baseline_fine-tuning/runs/listwise_bm25neg/checkpoint` | LTR bi-encoder (bert-base-uncased) |
| `final_model/runs/bi_contriever_syn/checkpoint` | contriever-msmarco + synthetic pairs |
| `final_model/runs/ce_deberta/checkpoint`, `final_model/runs/ce_rev_deberta/checkpoint` | DeBERTa-v3-large cross-encoders |
| `final_model/runs/ce_roberta/checkpoint`, `final_model/runs/ce_rev_roberta/checkpoint` | RoBERTa-large cross-encoders |
| `final_model/runs/ce_bert_large/checkpoint`, `final_model/runs/ce_rev_bert_large/checkpoint` | BERT-large cross-encoders |
| `final_model/runs/ce_electra/checkpoint`, `final_model/runs/ce_rev_electra/checkpoint` | ms-marco-electra-base cross-encoders |
| `final_model/runs/ce_bert/checkpoint`, `final_model/runs/ce_rev_bert/checkpoint` | BERT-base cross-encoders |

Cross-encoder training and scoring save their state regularly (`--save_every`, `outputs/*_partial.npz`); rerunning
the same command after a stop continues from there.

## LLM use (GPT-4o mini, at most 1,000 calls)

- Only catalog metadata (title, store, features, description) is sent. Review text from the dataset is never sent.
- 40 products per call; for each product the model returns search terms and three short reviews.
- Every request and response (prompt, output, token usage, status) is in `final_model/llm/calls.jsonl`:
  848 requests in total, of which 541 failed and produced nothing (540 with HTTP 401 after the key expired).
- Outputs used: `final_model/llm/synthetic_val.jsonl` (1,994 products) and `final_model/llm/synthetic_nontrain.jsonl`
  (10,000 products without training reviews). They are used only as extra training pairs for the dense retriever.

## Results

| stage | validation R@10 | Kaggle public |
|---|---|---|
| BM25 | 0.583 | 0.59008 |
| LTR bi-encoder | 0.466 | 0.53560 |
| contriever-msmarco + synthetic pairs | 0.684 | 0.69050 |
| RRF of the three (top-100 recall 0.946) | 0.716 | 0.73421 |
| MLP on DeBERTa cross-encoder scores + Sinkhorn | 0.855 (test-like proxy) | 0.89344 |
| **average of 3 MLPs + Sinkhorn (final)** | 0.855 (test-like proxy) | **0.89384** |
