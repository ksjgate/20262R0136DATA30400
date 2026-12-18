"""Synthetic shopper reviews and search terms for catalog products, generated with GPT-4o mini.

    python llm_augment.py --subset val --max_calls 50        # pilot: the 2,000 validation products
    python llm_augment.py --subset nontrain --max_calls 250 --first 10000      # stage 1: first 10k products
    python llm_augment.py --subset nontrain --max_calls 30 --first 10000 --round 1  # retry skipped ones
    python llm_augment.py --subset nontrain --max_calls 500                    # stage 2: the rest (use --round 2 for retries)

Only product metadata (title, store, features, description) is sent. Review text from the dataset is never
sent, not even as an example: the style instructions in PROMPT are written by hand.

Every request is appended to llm/calls.jsonl (prompt, raw output, token usage, errors). The script counts all
records in that file, failed ones included, and refuses to exceed the project budget of 1,000 calls.
Batches that already succeeded are skipped, so the script can be re-run safely.
Parsed results: llm/synthetic_<subset>.jsonl, one line per product {item_id, search_terms, reviews}.
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "baseline_BM25"))
from common import DEFAULT_DATA_DIR, SEED, clean_text, load_data, split_train_val  # noqa: E402

MODEL = "gpt-4o-mini"
BUDGET = 1000
LLM_DIR = ROOT / "llm"
CALL_LOG = LLM_DIR / "calls.jsonl"

SYSTEM = ("You help build a product search engine for an online home-goods store. You only see catalog metadata. "
          "You write what real shoppers would plausibly say after buying each product, and the words they would "
          "use to look for it.")

PROMPT = """For EACH product below, return:
- "search_terms": 6-10 short comma-separated phrases a shopper might type or say for this product (everyday names,
  synonyms, product type, typical use or room). Not the brand.
- "reviews": exactly 3 customer reviews written by three different buyers:
    1) a happy buyer (5 stars), 2) a practical buyer (4 stars), 3) a disappointed or mixed buyer (2-3 stars).
  Each review is 15-60 words, first person, casual and specific: how they use it, size, color, material, look,
  quality, cleaning, assembly, value, who it was for. Mostly paraphrase; do not copy the title or marketing
  phrases word for word, and usually do not name the brand. Stay consistent with the metadata.

Return one JSON object: {"items": [{"id": ..., "search_terms": "...", "reviews": ["...", "...", "..."]}, ...]}
with exactly one entry per product id below, in the same order. No markdown.
"""


def api_key():
    key = os.environ.get("OPENAI_API_KEY")
    if not key and sys.platform == "win32":  # set with SetEnvironmentVariable(..., "User") after this shell started
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
            key = winreg.QueryValueEx(k, "OPENAI_API_KEY")[0]
    if not key:
        raise SystemExit("OPENAI_API_KEY is not set")
    return key


def product_record(item, feat_chars=500, desc_chars=300):
    def cut(s, n):
        s = clean_text(s or "")
        return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " ..."

    return {"id": item["item_id"], "title": clean_text(item.get("title") or ""), "store": clean_text(item.get("store") or ""),
            "features": cut(item.get("features"), feat_chars), "description": cut(item.get("description"), desc_chars)}


def calls_used():
    if not CALL_LOG.exists():
        return 0
    with open(CALL_LOG, encoding="utf-8") as f:
        return sum(1 for _ in f)


def done_batches():
    done = set()
    if CALL_LOG.exists():
        with open(CALL_LOG, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("status") == "ok":
                    done.add(r["batch_id"])
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset", choices=["val", "nontrain"], required=True)
    p.add_argument("--batch", type=int, default=40, help="products per call")
    p.add_argument("--max_calls", type=int, required=True, help="new requests allowed in this run")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--round", type=int, default=0, help="0 = all products of the subset, k > 0 = retry missing ones")
    p.add_argument("--first", type=int, default=0, help="only the first N products of the subset (staged runs)")
    p.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    a = p.parse_args()

    catalog, train, _ = load_data(a.data_dir)
    id2row = {it["item_id"]: i for i, it in enumerate(catalog)}
    _, val_idx = split_train_val(len(train), 2000, SEED)
    if a.subset == "val":
        rows = sorted(id2row[train[i]["item_id"]] for i in val_idx)
    else:
        train_rows = {id2row[t["item_id"]] for t in train}
        rows = [r for r in range(len(catalog)) if r not in train_rows]
    if a.first > 0:  # batch boundaries stay the same as in a full run, so a later full run skips these batches
        rows = rows[: a.first]
    out_path = LLM_DIR / f"synthetic_{a.subset}.jsonl"
    prefix = f"{a.subset}-" if a.round == 0 else f"{a.subset}-r{a.round}-"
    if a.round > 0:  # retry round: only products that are still missing from the output file
        have = set()
        if out_path.exists():
            with open(out_path, encoding="utf-8") as f:
                have = {json.loads(line)["item_id"] for line in f}
        rows = [r for r in rows if catalog[r]["item_id"] not in have]
    batches = [rows[s : s + a.batch] for s in range(0, len(rows), a.batch)]
    done = done_batches()
    todo = [(f"{prefix}{i:04d}", b) for i, b in enumerate(batches) if f"{prefix}{i:04d}" not in done]
    used = calls_used()
    allowed = min(a.max_calls, BUDGET - used)
    print(f"{len(batches)} batches, {len(batches) - len(todo)} done, {len(todo)} to do; calls used {used}/{BUDGET}, "
          f"allowed now {allowed}", flush=True)
    todo = todo[: max(allowed, 0)]
    if not todo:
        return

    from openai import OpenAI

    client = OpenAI(api_key=api_key(), max_retries=0)  # every request is logged and counted
    LLM_DIR.mkdir(exist_ok=True)
    lock = threading.Lock()
    stop = threading.Event()  # set by an error that would repeat on every request (expired key, no quota)

    def run(job):
        if stop.is_set():
            return {}
        batch_id, b = job
        products = [product_record(catalog[r]) for r in b]
        # the pilot (round 0 of the val subset) used the prompt without the count line
        count = "" if batch_id.startswith("val-0") else f"There are {len(products)} products; return all {len(products)}.\n"
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": PROMPT + count + "\nProducts:\n" + json.dumps(products, ensure_ascii=False)}]
        rec = {"batch_id": batch_id, "model": MODEL, "item_ids": [x["id"] for x in products], "messages": messages,
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        t = time.time()
        try:
            resp = client.chat.completions.create(model=MODEL, messages=messages, temperature=0.8, seed=SEED,
                                                  max_tokens=12000, response_format={"type": "json_object"})
            text = resp.choices[0].message.content
            rec.update(response=text, finish_reason=resp.choices[0].finish_reason,
                       usage=resp.usage.model_dump() if resp.usage else None)
            items = {x["id"]: x for x in json.loads(text)["items"]}
            parsed = [{"item_id": i, "search_terms": items[i].get("search_terms", ""),
                       "reviews": [str(r) for r in items[i].get("reviews", [])]} for i in rec["item_ids"] if i in items]
            rec["status"] = "ok" if len(parsed) == len(b) else f"partial {len(parsed)}/{len(b)}"
        except Exception as e:  # logged and counted; the batch can be retried later
            parsed, rec["status"], rec["error"] = [], "error", repr(e)[:500]
            if type(e).__name__ in ("AuthenticationError", "PermissionDeniedError", "RateLimitError"):
                stop.set()
        rec["seconds"] = round(time.time() - t, 1)
        with lock:
            with open(CALL_LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if parsed:
                with open(out_path, "a", encoding="utf-8") as f:
                    for x in parsed:
                        f.write(json.dumps(x, ensure_ascii=False) + "\n")
        u = rec.get("usage") or {}
        print(f"{batch_id} {rec['status']} {rec['seconds']}s in={u.get('prompt_tokens')} out={u.get('completion_tokens')}",
              flush=True)
        return u

    with ThreadPoolExecutor(a.workers) as ex:
        usages = list(ex.map(run, todo))
    pin = sum((u or {}).get("prompt_tokens", 0) for u in usages)
    pout = sum((u or {}).get("completion_tokens", 0) for u in usages)
    print(f"done: {len(todo)} calls, {pin} input + {pout} output tokens, "
          f"~${pin * 0.15e-6 + pout * 0.6e-6:.3f}; calls used {calls_used()}/{BUDGET}")


if __name__ == "__main__":
    main()
