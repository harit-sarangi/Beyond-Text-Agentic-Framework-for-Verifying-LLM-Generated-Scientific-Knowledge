"""
Which model should do the EVALUATION judging? (GPT-4o is from May 2024; user, Oct 16: prefer a newer,
cheaper model that balances reliability, speed and cost.)

Two evaluation tasks, every candidate on the same items:
  correctness   DocBench answer vs gold answer (the binary correctness judge's prompt), 296 answers of
                the full DocBench run D1
  image check   claim vs the original figure/table image (faithfulness image check), every image check
                made in earlier runs
Candidates must be independent of the pipeline's models (answering Z.ai, judging Google): OpenAI,
Anthropic, Alibaba, Mistral. Every model gets the same prompt and the same output budget (room for
reasoning models). Measured: agreement with the strong references and with each other, unusable
replies, seconds per call, billed cost. Items where the models disagree are written out for a human check.

    python experiments/judge_models/compare_eval_judges.py [--max-correctness 296] [--max-images 200]
Output: experiments/judge_models/results.json, experiments/judge_models/review_items.jsonl
"""
import argparse
import glob
import hashlib
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.stage2_evaluation.answer_judge import SYSTEM_PROMPT, USER_TEMPLATE, strip_citations  # noqa: E402
from src.stage2_evaluation.visual_support import PROMPT as VS_PROMPT  # noqa: E402
from src.utils.json_parser import safe_parse_llm_json  # noqa: E402
from src.utils.llm_cache import LLMCache  # noqa: E402

CANDIDATES = ["openai/gpt-6-luna", "openai/gpt-6-luna-pro", "anthropic/claude-haiku-5.5", "qwen/qwen3.8-omni-flash",
              "mistralai/mistral-large-4-0", "openai/gpt-6.1-sol", "anthropic/claude-sonnet-5.5", "openai/gpt-4o"]
STRONG = ["openai/gpt-6.1-sol", "anthropic/claude-sonnet-5.5", "openai/gpt-4o"]
VERSION = "eval-judge-comparison-v1"
VERSION_IN_USE = VERSION
PRICES = {}   # model -> (input $/token, output $/token), from OpenRouter's public model list


def load_prices():
    import urllib.request
    data = json.loads(urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=60).read())["data"]
    for m in data:
        p = m.get("pricing") or {}
        PRICES[m["id"]] = (float(p.get("prompt") or 0), float(p.get("completion") or 0))


def calibrate(items_c, items_i, n=10):
    """Token use per call, measured on n fresh (uncached) calls per model and task -> cost at list prices."""
    global VERSION_IN_USE
    VERSION_IN_USE = VERSION + "-calibration"
    out = {}
    for task, items, fn in (("correctness", items_c[:n], judge_correctness), ("image", items_i[:n], judge_image)):
        for m in CANDIDATES:
            with ThreadPoolExecutor(max_workers=5) as pool:
                rs = list(pool.map(lambda it: fn(m, it), items))
            pin, pout = PRICES.get(m, (0, 0))
            costs = [(t[0] or 0) * pin + (t[1] or 0) * pout for t in (r["tokens"] for r in rs)]
            out.setdefault(task, {})[m] = {"list_price_cost_per_100": round(100 * sum(costs) / len(costs), 4),
                                           "mean_prompt_tokens": round(statistics.mean((r["tokens"][0] or 0) for r in rs)),
                                           "mean_completion_tokens": round(statistics.mean((r["tokens"][1] or 0) for r in rs)),
                                           "median_seconds": round(statistics.median(r["seconds"] for r in rs if r["seconds"]), 2)}
    VERSION_IN_USE = VERSION
    return out
_cache = LLMCache()
_client = None


def client():
    global _client
    if _client is None:
        from src.utils.llm_client import LLMClientFactory
        _client = LLMClientFactory.create(timeout=120.0)
    return _client


def _parse(content: str):
    try:
        return safe_parse_llm_json(content or "{}")
    except Exception:            # a reply that is not JSON counts as unusable for that model
        return None


def call(model: str, messages: list, version: str = VERSION) -> dict:
    """One cached call; returns content, seconds, billed cost (seconds/cost from the first, uncached call)."""
    payload = {"model": model, "messages": messages, "temperature": 0.0, "max_tokens": 1500,
               "extra_body": {"reasoning": {"max_tokens": 600}}}
    key = json.dumps({"v": version, **payload}, sort_keys=True)
    hit = _cache.get(key)
    if hit:
        return json.loads(hit)
    t0 = time.time()
    try:
        r = client().chat.completions.create(**payload)
    except Exception as e:
        from src.utils.llm_client import raise_if_fatal
        raise_if_fatal(e)
        return {"content": "", "error": str(e)[:200], "seconds": round(time.time() - t0, 2), "cost": 0.0}
    out = {"content": r.choices[0].message.content or "", "seconds": round(time.time() - t0, 2),
           "cost": float(getattr(r.usage, "cost", 0) or 0) if getattr(r, "usage", None) else 0.0,
           "finish_reason": getattr(r.choices[0], "finish_reason", None),
           "prompt_tokens": getattr(r.usage, "prompt_tokens", 0) if getattr(r, "usage", None) else 0,
           "completion_tokens": getattr(r.usage, "completion_tokens", 0) if getattr(r, "usage", None) else 0}
    if out["content"]:
        _cache.set(key, json.dumps(out))
    return out


def correctness_items(n: int) -> list:
    items = []
    for f in sorted(glob.glob("reports/Stage_2_Reports/Stage_2_Report_2026-10-08_19-08-39/eval_*/pipeline_trace.json")):
        for q in json.load(open(f, encoding="utf-8"))["queries"]:
            if q.get("ground_truth") and q.get("answer"):
                items.append({"id": q["query_id"], "question": q["question"], "gold": q["ground_truth"], "answer": q["answer"]})
    return items[:n]


def image_items(n: int) -> list:
    from src.utils.vision import evidence_image
    seen, items = set(), []
    for f in sorted(glob.glob("reports/Stage_2_Reports/Stage_2_Report_*/eval_*/pipeline_trace.json")):
        t = json.load(open(f, encoding="utf-8"))
        doc = t.get("doc_id")
        for q in t.get("queries", []):
            for r in (q.get("metrics", {}).get("visual_support") or []):
                key = (doc, r.get("evidence_id"), r.get("claim"))
                if key in seen or not r.get("evidence_id"):
                    continue
                seen.add(key)
                mp = f"data/extracted_modalities/{doc}/extracted_manifest.json"
                if not os.path.exists(mp):
                    continue
                png = evidence_image(json.load(open(mp, encoding="utf-8")), mp, r["evidence_id"])
                if png:
                    items.append({"id": hashlib.sha1(repr(key).encode()).hexdigest()[:10], "doc": doc,
                                  "evidence_id": r["evidence_id"], "claim": r["claim"], "png": png,
                                  "gpt4o_earlier": r.get("verdict")})
    return items[:n]


def judge_correctness(model: str, it: dict) -> dict:
    user = USER_TEMPLATE.format(question=it["question"], gold=it["gold"], pred=strip_citations(it["answer"]))
    r = call(model, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}], VERSION_IN_USE)
    parsed = _parse(r.get("content"))
    v = parsed.get("correct") if isinstance(parsed, dict) else None
    if isinstance(v, str):
        v = v.strip().lower() == "true"
    return {"verdict": v if isinstance(v, bool) else None, "seconds": r.get("seconds"), "cost": r.get("cost", 0),
            "tokens": (r.get("prompt_tokens"), r.get("completion_tokens"))}


def judge_image(model: str, it: dict) -> dict:
    from src.utils.vision import image_part
    text = VS_PROMPT.format(claim=it["claim"][:1000])
    r = call(model, [{"role": "user", "content": [{"type": "text", "text": text}, image_part(it["png"])]}], VERSION_IN_USE)
    parsed = _parse(r.get("content"))
    v = str(parsed.get("verdict", "")).upper() if isinstance(parsed, dict) else ""
    return {"verdict": v if v in ("SUPPORTED", "CONTRADICTED", "NOT_SHOWN") else None,
            "seconds": r.get("seconds"), "cost": r.get("cost", 0), "tokens": (r.get("prompt_tokens"), r.get("completion_tokens"))}


def run_task(name, items, fn, workers=8):
    res = {}
    for m in CANDIDATES:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            out = list(pool.map(lambda it: fn(m, it), items))
        res[m] = {it["id"]: o for it, o in zip(items, out)}
        n_bad = sum(1 for o in out if o["verdict"] is None)
        print(f"[{name}] {m}: {len(out)} items, unusable {n_bad}, billed ${sum(o['cost'] for o in out):.3f}", flush=True)
    return res


def summarise(items, res):
    ids = [it["id"] for it in items]
    # reference = majority of the strong models where at least 2 of them agree
    ref = {}
    for i in ids:
        votes = [res[m][i]["verdict"] for m in STRONG if res[m][i]["verdict"] is not None]
        top = max(set(votes), key=votes.count) if votes else None
        if top is not None and votes.count(top) >= 2:
            ref[i] = top
    out = {}
    for m in CANDIDATES:
        v = res[m]
        usable = [i for i in ids if v[i]["verdict"] is not None]
        agree = [v[i]["verdict"] == ref[i] for i in usable if i in ref]
        secs = [v[i]["seconds"] for i in ids if v[i].get("seconds") is not None]
        out[m] = {"agreement_with_strong_majority": round(sum(agree) / len(agree), 3) if agree else None,
                  "n_compared": len(agree), "unusable": len(ids) - len(usable),
                  "median_seconds": round(statistics.median(secs), 2) if secs else None,
                  "cost_per_100_items": round(100 * sum(v[i]["cost"] for i in ids) / len(ids), 4)}
    disputed = [i for i in ids if i not in ref or len({res[m][i]["verdict"] for m in CANDIDATES} - {None}) > 1]
    return out, ref, disputed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-correctness", type=int, default=296)
    ap.add_argument("--max-images", type=int, default=200)
    args = ap.parse_args()
    corr = correctness_items(args.max_correctness)
    imgs = image_items(args.max_images)
    print(f"{len(corr)} correctness items, {len(imgs)} image items", flush=True)
    r_corr = run_task("correctness", corr, judge_correctness)
    r_img = run_task("image", imgs, judge_image, workers=4)
    s_corr, ref_c, dis_c = summarise(corr, r_corr)
    s_img, ref_i, dis_i = summarise(imgs, r_img)
    load_prices()
    cal = calibrate(corr, imgs)
    for task, s in (("correctness", s_corr), ("image", s_img)):
        for m in s:
            s[m]["cost_per_100_items"] = cal[task][m]["list_price_cost_per_100"]
            s[m]["median_seconds_fresh"] = cal[task][m]["median_seconds"]
            s[m]["tokens_per_call"] = (cal[task][m]["mean_prompt_tokens"], cal[task][m]["mean_completion_tokens"])
    json.dump({"candidates": CANDIDATES, "strong_references": STRONG,
               "correctness": {"n": len(corr), "summary": s_corr, "disputed": len(dis_c)},
               "image_check": {"n": len(imgs), "summary": s_img, "disputed": len(dis_i)},
               "verdicts": {"correctness": {m: {i: o["verdict"] for i, o in r.items()} for m, r in r_corr.items()},
                            "image_check": {m: {i: o["verdict"] for i, o in r.items()} for m, r in r_img.items()}}},
              open("experiments/judge_models/results.json", "w", encoding="utf-8"), indent=1)
    with open("experiments/judge_models/review_items.jsonl", "w", encoding="utf-8") as f:
        for it in corr:
            if it["id"] in dis_c:
                f.write(json.dumps({"task": "correctness", "id": it["id"], "question": it["question"], "gold": it["gold"],
                                    "answer": strip_citations(it["answer"]),
                                    "verdicts": {m: r_corr[m][it["id"]]["verdict"] for m in CANDIDATES}}, ensure_ascii=False) + "\n")
        for it in imgs:
            if it["id"] in dis_i:
                f.write(json.dumps({"task": "image", "id": it["id"], "doc": it["doc"], "evidence_id": it["evidence_id"],
                                    "claim": it["claim"], "verdicts": {m: r_img[m][it["id"]]["verdict"] for m in CANDIDATES}},
                                   ensure_ascii=False) + "\n")
    for name, s in (("CORRECTNESS", s_corr), ("IMAGE CHECK", s_img)):
        print(f"\n{name}")
        for m, x in s.items():
            print(f"  {m:30s} agreement {x['agreement_with_strong_majority']}  (n={x['n_compared']})  unusable {x['unusable']}"
                  f"  {x['median_seconds_fresh']} s/call  ${x['cost_per_100_items']} per 100  tokens {x['tokens_per_call']}")
    print(f"\ndisputed: correctness {len(dis_c)}, image {len(dis_i)} -> experiments/judge_models/review_items.jsonl")


if __name__ == "__main__":
    main()
