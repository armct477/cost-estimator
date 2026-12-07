"""Step 2b (AI): Claude reads the messy Thai job / fabric text and returns structured attributes.

- Sends unique (job text, fabric text) pairs in batches of BATCH_SIZE, with the schema in
  schema.py enforced through structured outputs (Pydantic), so every answer is a valid category.
- Results are cached in data/private/llm_cache.json, so re-running costs nothing and the
  pipeline is reproducible from the cache.
- Error handling: rows the model skips are retried; a batch that errors or is refused is
  retried once; anything still missing falls back to the keyword rules and is flagged in
  the `source` column. A missing API key stops the run with a clear message.

Credentials: an `ant auth login` profile, or ANTHROPIC_API_KEY in the environment or in a
gitignored .env file at the repo root.

Usage: python src/extract_llm.py [--limit 80] [--workers 4]
       -> data/features_llm.csv (public, no free text)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import LLM_CACHE, LLM_FEATURES, ORDERS_PRIVATE, load_dotenv  # noqa: E402
from extract_regex import regex_extract  # noqa: E402
from schema import GUIDE, Attributes, Batch  # noqa: E402

MODEL = "claude-opus-5-5"
BATCH_SIZE = 40
OUT_FIELDS = list(Attributes.model_fields)

SYSTEM = f"""You structure order records for a Thai custom uniform and apparel factory.
Each record has a free-text job description (Thai, sometimes with English brand names) and a
fabric description. Return the attributes for every record, using its id.

Definitions of every attribute and its allowed values:
{GUIDE}

Rules:
- Judge from the text only. Brand, company, school or event names are not garment information;
  ignore them.
- Colour words (สี...) describe colour, not fabric.
- If the job text names several items, describe the main garment (the first one named).
- Use "unknown" rather than guessing when the text does not say."""

_lock = threading.Lock()


def key(job, fabric) -> str:
    return hashlib.sha1(f"{job}\x1f{fabric}".encode("utf-8")).hexdigest()[:16]


def load_cache() -> dict:
    return json.loads(LLM_CACHE.read_text(encoding="utf-8")) if LLM_CACHE.exists() else {}


def save_cache(cache: dict) -> None:
    with _lock:
        LLM_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")


def call_batch(client: anthropic.Anthropic, rows: list[dict]) -> dict[int, dict]:
    """One request for up to BATCH_SIZE records. Returns {local id: attributes}."""
    lines = "\n".join(
        json.dumps({"id": r["id"], "job": r["job"], "fabric": r["fabric"]}, ensure_ascii=False) for r in rows
    )
    resp = client.beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if the model declines, the API retries on a fallback model
        output_config={"effort": "medium"},
        system=SYSTEM,
        messages=[{"role": "user", "content": f"Records (one JSON object per line):\n{lines}"}],
        output_format=Batch,
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("model declined this batch")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("output truncated (max_tokens)")
    parsed = resp.parsed_output
    if parsed is None:
        raise RuntimeError("no parsed output")
    wanted = {r["id"] for r in rows}
    return {it.id: it.model_dump(exclude={"id"}) for it in parsed.items if it.id in wanted}


def main(limit: int | None, workers: int) -> None:
    load_dotenv()
    df = pd.read_csv(ORDERS_PRIVATE)
    df["job_text"] = df["job_text"].where(df["job_text"].notna(), "")
    df["fabric_text"] = df["fabric_text"].where(df["fabric_text"].notna(), "")
    df["k"] = [key(j, f) for j, f in zip(df["job_text"], df["fabric_text"])]

    uniq = df.drop_duplicates("k")[["k", "job_text", "fabric_text"]].reset_index(drop=True)
    cache = load_cache()
    todo = uniq[~uniq["k"].isin(cache)]
    if limit:
        todo = todo.head(limit)
    print(f"{len(uniq)} unique text pairs, {len(uniq) - len(uniq[~uniq['k'].isin(cache)])} cached, "
          f"{len(todo)} to send")

    if len(todo):
        client = anthropic.Anthropic()
        try:  # fail fast with a clear message if there are no credentials
            client.models.retrieve(MODEL)
        except (anthropic.AuthenticationError, TypeError) as e:
            sys.exit(f"No working Anthropic credentials ({e}). Run `ant auth login` or put "
                     f"ANTHROPIC_API_KEY=... in cost-estimator/.env (gitignored).")

        for attempt in (1, 2):  # second pass retries anything skipped or failed
            pending = todo[~todo["k"].isin(cache)].reset_index(drop=True)
            if pending.empty:
                break
            batches = []
            for start in range(0, len(pending), BATCH_SIZE):
                chunk = pending.iloc[start:start + BATCH_SIZE]
                batches.append([{"id": i, "k": r.k, "job": r.job_text, "fabric": r.fabric_text}
                                for i, r in enumerate(chunk.itertuples())])
            print(f"pass {attempt}: {len(pending)} records in {len(batches)} requests")
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(call_batch, client, b): b for b in batches}
                for n, fut in enumerate(as_completed(futs), 1):
                    b = futs[fut]
                    try:
                        got = fut.result()
                    except (anthropic.APIStatusError, anthropic.APIConnectionError, RuntimeError) as e:
                        print(f"  request failed ({type(e).__name__}: {e}); will retry / fall back")
                        continue
                    with _lock:
                        for r in b:
                            if r["id"] in got:
                                cache[r["k"]] = got[r["id"]]
                    save_cache(cache)
                    print(f"  {n}/{len(batches)} done, {len(got)}/{len(b)} records returned")

    # --- assemble features for every order; fall back to keyword rules where the LLM has no answer
    rows = []
    for r in df.itertuples():
        if r.k in cache:
            rows.append({"order_id": r.order_id, **cache[r.k], "source": "llm"})
        else:
            rows.append({"order_id": r.order_id, **regex_extract(r.job_text, r.fabric_text),
                         "source": "regex_fallback"})
    out = pd.DataFrame(rows)[["order_id", *OUT_FIELDS, "source"]]
    out.to_csv(LLM_FEATURES, index=False)
    print(out["source"].value_counts().to_string())
    print(out["garment_type"].value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only send the first N uncached pairs")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    main(a.limit, a.workers)
