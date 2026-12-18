# Pretrained checkpoints and their training data

Course rule: a pretrained model may be used only if its fine-tuning data, as listed in its official model card,
accompanying paper, etc., contains no Amazon data. Amazon data in *pre-training* corpora is allowed.

For every checkpoint we start from, we traced the lineage back to a pretrained-only model and checked each
training step in the official sources (Hugging Face model card body, repository files such as training scripts or
data configs, the cited paper, the authors' GitHub README). The Hugging Face `datasets:` front-matter tag was **not**
used as evidence: it is free-form (BERT lists its pre-training corpora there, ms-marco-electra-base its fine-tuning
data, roberta-large only 2 of its 5 pre-training corpora, and DeBERTa-v3, ELECTRA and Contriever have no tag at all).
Sources were read on 2026-12-17.

## Used

| checkpoint (Hugging Face id) | used for | lineage and data per step | Amazon in fine-tuning |
|---|---|---|---|
| `bert-base-uncased` | LTR bi-encoder (baseline), cross-encoder | pre-training only: BookCorpus + English Wikipedia (model card, "Training data") | none (no fine-tuning) |
| `bert-large-uncased` | cross-encoder | pre-training only: BookCorpus + English Wikipedia (model card) | none (no fine-tuning) |
| `roberta-large` | cross-encoder | pre-training only: BookCorpus, English Wikipedia, CC-News, OpenWebText, Stories, 160 GB (model card) | none (no fine-tuning) |
| `microsoft/deberta-v3-large` | cross-encoder | pre-training only (replaced-token detection), "160GB data, which is the same as DeBERTaV2 and RoBERTa" (arXiv:2111.09543, Sec. 4.1); no fine-tuning step in the card, paper or GitHub README | none (no fine-tuning) |
| `cross-encoder/ms-marco-electra-base` | cross-encoder | `google/electra-base-discriminator` (pre-training only: Wikipedia + BooksCorpus, arXiv:2003.10555, Sec. 3.1) → "trained on the MS Marco Passage Ranking task" (model card; `datasets: sentence-transformers/msmarco`) | no (MS MARCO only) |
| `facebook/contriever-msmarco` | dense retriever (first stage) | `bert-base-uncased` ("We initialize the network with the publicly available BERT base uncased model", arXiv:2112.09118, App. A.1) → unsupervised contrastive pre-training on Wikipedia + CCNet (App. A.1; GitHub README "without any supervised data") → fine-tuning on MS MARCO (App. A.2; model card "finetuned version of the pre-trained contriever model") | no (MS MARCO only) |

Sources:
- https://huggingface.co/bert-base-uncased, https://huggingface.co/bert-large-uncased, https://huggingface.co/roberta-large
- https://huggingface.co/microsoft/deberta-v3-large, https://arxiv.org/abs/2111.09543, https://github.com/microsoft/DeBERTa
- https://huggingface.co/cross-encoder/ms-marco-electra-base, https://huggingface.co/google/electra-base-discriminator,
  https://arxiv.org/abs/2003.10555, https://huggingface.co/datasets/sentence-transformers/msmarco
- https://huggingface.co/facebook/contriever-msmarco, https://huggingface.co/facebook/contriever,
  https://arxiv.org/abs/2112.09118, https://github.com/facebookresearch/contriever

## Checked and excluded

| checkpoint | reason |
|---|---|
| `intfloat/e5-base-v2`, `intfloat/e5-large-v2` | ruled out by the course staff (fine-tuning data not fully documented) |
| `sentence-transformers/all-mpnet-base-v2` | The card's training-data table lists no Amazon data, but the card's *Fine-tuning > Training data* section points to the repository's `data_config.json` for the dataset mix, and that file contains `amazon-qa-train-pairs.jsonl.gz` (2,448,839 lines). Amazon QA is therefore part of its fine-tuning data. |
| `sentence-transformers/msmarco-bert-base-dot-v5` | The card names MS MARCO, but the repository's `train_script.py` starts from an unpublished intermediate checkpoint (`final-models/co-condenser-margin_mse-sym_mnrl-mean-v1`) whose training data is not documented anywhere, so the absence of Amazon data cannot be shown. |

Both excluded models had been tried during development; the final pipeline and every submission selected for
grading use none of them.

## Other external resources

- GPT-4o mini (OpenAI API) generated synthetic reviews and search terms from **catalog metadata only** (title, store,
  features, description); review text from the dataset was never sent. Every request and response is in
  `final_model/llm/calls.jsonl` (848 requests within the 1,000-call limit; 541 failed and produced nothing, 540 of them with HTTP 401 after the
  key expired). The outputs used for training are `final_model/llm/synthetic_val.jsonl` (1,994 products) and
  `final_model/llm/synthetic_nontrain.jsonl` (10,000 products).
- No other external data is used.
