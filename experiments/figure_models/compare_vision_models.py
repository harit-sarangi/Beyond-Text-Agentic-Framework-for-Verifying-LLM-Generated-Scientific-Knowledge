"""
Figure-description models compared on the same figures (choice of a vision model from a third vendor).

The judge (gemini-3.8-flash) and the CMCI adjudicator only read figure DESCRIPTIONS, never the images,
so the description model should not be from the judge's family (Google). This script describes a sample
of extracted figures with several vision models (same prompt as the pipeline, VisionSidecarParser),
records cost and time per figure, and writes blind labelling items for experiments/labeling/figure_labeling.py.
Manifests are not modified.

Usage:
    python experiments/figure_models/compare_vision_models.py --n 30 \
        --models google/gemini-3.5-flash-lite qwen/qwen3.7-flash openai/gpt-6-luna
"""
import argparse
import glob
import json
import os
import random
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

from src.stage1_extraction.figure_verbalizer import _figure_key, _source_hash  # noqa: E402
from src.stage2_evaluation.vision_llm_sidecar import VisionSidecarParser  # noqa: E402
from src.utils.cost_tracker import tracker  # noqa: E402

DEV_DOCS = ["docbench_0_P19-1598", "docbench_2_P19-1164", "docbench_3_D19-1539", "docbench_5_C18-1117",
            "docbench_10_N18-2084", "docbench_11_D18-1360", "docbench_15_P18-1125", "docbench_16_2020.acl-main.423",
            "docbench_17_N19-1421", "docbench_18_D18-1003", "docbench_19_D18-1034", "docbench_32_N18-1187",
            "orkg_R113067", "orkg_R193920", "orkg_R211380", "orkg_R280375", "orkg_R583205", "orkg_R605881",
            "2402.07527v3", "2405.17070v2", "2408.07618v3", "2410.14077v2", "2412.18252v2"]


def sample_figures(n: int, seed: int) -> list:
    figs = []
    for doc in DEV_DOCS:
        mp = os.path.join("data", "extracted_modalities", doc, "extracted_manifest.json")
        if not os.path.exists(mp):
            continue
        m = json.load(open(mp, encoding="utf-8"))
        doc_hash = _source_hash(m.get("source_file"))
        for img in m.get("modalities", {}).get("images", []):
            path = (img.get("image_path") or "").replace("\\", "/")
            if not os.path.exists(path):
                path = os.path.join("data", "extracted_modalities", doc, "images", os.path.basename(path))
            if os.path.exists(path):
                caption = img.get("caption", "")
                figs.append({"doc_id": doc, "figure_id": img["id"], "image_path": path,
                             "caption": "" if caption.startswith("Fallback") else caption,
                             "figure_key": _figure_key(doc_hash, img)})
    rnd = random.Random(seed)
    # stratified by dataset: about a third each
    by_ds = {}
    for f in figs:
        ds = "docbench" if f["doc_id"].startswith("docbench") else "orkg" if f["doc_id"].startswith("orkg") else "vectara"
        by_ds.setdefault(ds, []).append(f)
    picked = []
    for ds, items in sorted(by_ds.items()):
        rnd.shuffle(items)
        picked += items[:max(1, n // len(by_ds))]
    return picked[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--models", nargs="+", default=["google/gemini-3.5-flash-lite", "qwen/qwen3.7-flash", "openai/gpt-6-luna"])
    ap.add_argument("--out", default="experiments/figure_models/review")
    args = ap.parse_args()
    figs = sample_figures(args.n, args.seed)
    print(f"{len(figs)} figures from {len({f['doc_id'] for f in figs})} papers")
    os.makedirs(args.out, exist_ok=True)

    results = {f"{f['doc_id']}::{f['figure_id']}": {**f, "descriptions": {}} for f in figs}
    stats = {}
    for model in args.models:
        parser = VisionSidecarParser(model_name=model)
        tracker.reset()
        t0 = time.time()
        errors = 0
        for f in figs:
            d = parser.parse_figure(f["image_path"], existing_caption=f["caption"], figure_key=f["figure_key"])
            errors += d.get("figure_type") == "parse_error"
            results[f"{f['doc_id']}::{f['figure_id']}"]["descriptions"][model] = d
        stats[model] = {"figures": len(figs), "errors": errors, "seconds": round(time.time() - t0, 1),
                        "nominal_usd": round(tracker.total_cost_usd, 5), "billed_usd": round(tracker.billed_cost_usd, 5),
                        "usd_per_100_figures": round(tracker.total_cost_usd / max(len(figs), 1) * 100, 4)}
        print(model, stats[model])

    json.dump({"models": args.models, "stats": stats, "figures": results},
              open(os.path.join(args.out, "descriptions.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    # blind labelling items: one item per (figure, model), in random order, model hidden
    rnd = random.Random(args.seed)
    items = []
    for key, r in results.items():
        for model, d in r["descriptions"].items():
            items.append({"item_id": f"{key}::{len(items)}", "figure": key, "doc_id": r["doc_id"],
                          "image_path": r["image_path"], "caption": r["caption"], "model": model, "description": d})
    rnd.shuffle(items)
    with open(os.path.join(args.out, "review_items.jsonl"), "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{len(items)} labelling items -> {args.out}/review_items.jsonl")
    from src.utils import cost_ledger
    cost_ledger.record({"kind": "experiment:figure_models", "run": args.out, "figures": len(figs), "models": args.models,
                        "billed_usd": round(sum(v["billed_usd"] for v in stats.values()), 6),
                        "nominal_usd": round(sum(v["nominal_usd"] for v in stats.values()), 6), "by_model": stats})


if __name__ == "__main__":
    main()
