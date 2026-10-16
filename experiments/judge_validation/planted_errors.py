"""
Judge validation with planted errors (thesis RQ4, roadmap 3.2b).

Takes real answers from a finished run, plants ONE known error per answer, and measures how
often each Stage 4 judge catches it (and how often it rejects the unchanged originals):

  wrong_number     a number in a cited claim is changed to a clearly different value
  fake_citation    a cited ID is replaced by a near-miss ID that does not exist
  wrong_citation   a cited ID is replaced by an existing but unrelated evidence ID
  unsupported      a fabricated, plausible sentence citing the answer's own evidence is appended
  original         unchanged answer (false-alarm rate)

Batches are mixed: each paper's answers are judged once unchanged, and once per error type
with the error planted in about half of the answers (the rest unchanged).

Judges: 'llm' = one-shot batch judge (ConsistencyAuditor, as in B0) and 'agentic' = AgenticJudge.

Usage (uses the extraction saved with the run, else the manifests in --extracted-dir):
    python experiments/judge_validation/planted_errors.py --run reports/Stage_2_Reports/<run> \
        [--judges llm agentic] [--max-papers 20] [--out experiments/judge_validation/results.json]
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
os.chdir(_ROOT)

from src.stage2_evaluation.evaluation_metrics import _extract_numbers, normalize_text  # noqa: E402
from src.stage4_consistency.judge_tools import EvidenceTools  # noqa: E402
from src.utils.cost_tracker import tracker  # noqa: E402

ERROR_TYPES = ("wrong_number", "fake_citation", "wrong_citation", "unsupported")
FABRICATED = [
    "In addition, the approach reduces energy consumption by 37% compared with all baselines",
    "The authors further report that the method was validated on 12 independent clinical cohorts",
    "Notably, performance degrades by more than 25% when the input resolution is halved",
    "The study also shows that training converges three times faster than with standard initialization",
]


def perturb_number(value: str) -> str:
    if "." in value:
        decimals = len(value.split(".")[1])
        return f"{float(value) * 1.37 + 3 * 10 ** -decimals:.{decimals}f}"
    return str(int(value) * 2 + 3)


def plant(answer: str, kind: str, tools: EvidenceTools, rnd: random.Random):
    """Returns (planted_answer, description) or None if this error cannot be planted here."""
    claims = tools.split_claims(answer)
    cited = [c for c in claims if c["cited_ids"] and all(i in tools.index for i in c["cited_ids"])]
    if kind == "wrong_number":
        options = []
        for c in cited:
            ev = set().union(*(_extract_numbers(normalize_text(tools.index[i]["raw_content"])) for i in c["cited_ids"]))
            for n in _extract_numbers(normalize_text(c["text"])):
                if n in ev and ("." in n or len(n.lstrip("-")) >= 2):
                    options.append((c, n))
        if not options:
            return None
        c, n = rnd.choice(options)
        new = perturb_number(n)
        pattern = rf"(?<![\w.]){re.escape(n)}(?![\w]|\.\d)"
        planted_claim = re.sub(pattern, new, c["text"], count=1)
        if planted_claim == c["text"]:
            return None
        return answer.replace(c["text"], planted_claim, 1), f"claim {c['index']}: {n} -> {new}"
    if kind in ("fake_citation", "wrong_citation"):
        if not cited:
            return None
        c = rnd.choice(cited)
        old = rnd.choice(c["cited_ids"])
        if kind == "fake_citation":
            m = re.search(r"(\d+)(?!.*\d)", old)
            new = old[:m.start()] + str(int(m.group(1)) + 37) + old[m.end():] if m else old + "x"
            if new in tools.index:
                return None
        else:
            used = {i for cc in claims for i in cc["cited_ids"]}
            pool = [i for i in tools.ids if i not in used and tools.index[i]["modality"] == tools.index[old]["modality"]]
            if not pool:
                return None
            new = rnd.choice(pool)
        return answer.replace(f"[{old}]", f"[{new}]", 1) if f"[{old}]" in answer else answer.replace(old, new, 1), \
            f"claim {c['index']}: [{old}] -> [{new}]"
    if kind == "unsupported":
        if not cited:
            return None
        ev = rnd.choice(rnd.choice(cited)["cited_ids"])
        sentence = f" {rnd.choice(FABRICATED)} [{ev}]."
        return answer.rstrip() + sentence, f"appended: {sentence.strip()}"
    return None


def judge_batch(judge_name: str, judge, answers: list, manifest: str, queries: list) -> tuple:
    """Returns ({query_id: status}, seconds, billed_usd, nominal_usd, llm_calls)."""
    tracker.reset()
    t0 = time.time()
    out = judge.audit_batch({"batch_responses": answers}, manifest, queries=queries)
    per = {p.get("query_id"): p.get("status", "PASS") for p in out.get("per_query_audit") or []}
    if not per:  # judge gave no per-answer verdicts: use the overall status
        per = {a["query_id"]: out.get("overall_status", "PASS") for a in answers}
    return per, time.time() - t0, tracker.billed_cost_usd, tracker.total_cost_usd, tracker.api_calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--extracted-dir", default="data/extracted_modalities")
    ap.add_argument("--judges", nargs="+", default=["llm", "agentic"],
                    choices=["llm", "agentic", "agentic_t0", "agentic_t1", "agentic_fast",
                             "t0_claude_haiku", "t0_gpt6_luna", "agentic_t0_see", "agentic_t0_see_all"])
    ap.add_argument("--max-papers", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="experiments/judge_validation/results.json")
    args = ap.parse_args()

    judges = {}
    if "llm" in args.judges:
        from src.stage4_consistency.consistency_agent import ConsistencyAuditor
        judges["llm"] = ConsistencyAuditor()
    from src.stage4_consistency.agentic_judge import AgenticJudge
    variants = {"agentic": {}, "agentic_t0": {"max_tool_calls": 0}, "agentic_t1": {"max_tool_calls": 1},
                "agentic_fast": {"skip_clean": True},   # cost variants (roadmap 1.30)
                # cheaper judge models from other companies, one-call (Oct 12)
                "t0_claude_haiku": {"max_tool_calls": 0, "model_name": "anthropic/claude-haiku-5.5"},
                "t0_gpt6_luna": {"max_tool_calls": 0, "model_name": "openai/gpt-6-luna"},
                # the judge SEES the cited figures/tables (Oct 13; the variants above are text-only, as validated)
                "agentic_t0_see": {"max_tool_calls": 0, "see_evidence": True},   # policy "auto" (default)
                "agentic_t0_see_all": {"max_tool_calls": 0, "see_evidence": True, "image_policy": "all"}}
    for name, kw in variants.items():
        if name in args.judges:
            judges[name] = AgenticJudge(**{"see_evidence": False, **kw})

    rows, cost = [], {j: {"seconds": 0.0, "usd": 0.0, "nominal_usd": 0.0, "calls": 0} for j in judges}
    traces = sorted(glob.glob(os.path.join(args.run, "eval_*", "pipeline_trace.json")))[:args.max_papers]
    for trace_path in traces:
        trace = json.load(open(trace_path, encoding="utf-8"))
        doc = trace["doc_id"]
        # The run's own extraction if saved with it (evidence IDs can change on re-extraction, F54)
        manifest = os.path.join(os.path.dirname(trace_path), "extracted_manifest.json")
        if not os.path.exists(manifest):
            manifest = os.path.join(args.extracted_dir, doc, "extracted_manifest.json")
        if not os.path.exists(manifest):
            print(f"skip {doc}: no manifest")
            continue
        tools = EvidenceTools(manifest)
        queries = [{"query_id": q["query_id"], "question": q["question"]} for q in trace["queries"]]
        for kind in ("original",) + ERROR_TYPES:
            rnd = random.Random(f"{args.seed}-{doc}-{kind}")
            batch, planted, kinds = [], {}, {}
            for q in trace["queries"]:
                # Mixed batches: errors are planted in about half of the answers; the others stay
                # unchanged (real errors are sparse, and a batch full of errors primes the judge)
                p = plant(q["answer"], kind, tools, rnd) if kind != "original" and rnd.random() < 0.5 else None
                if p:
                    qid = f"{q['query_id']}__{kind}"
                    batch.append({"query_id": qid, "answer": p[0]})
                    planted[qid], kinds[qid] = p[1], kind
                else:
                    qid = q["query_id"] if kind == "original" else f"{q['query_id']}__clean_in_{kind}"
                    batch.append({"query_id": qid, "answer": q["answer"]})
                    planted[qid], kinds[qid] = "unchanged", "original"
            if not batch:
                continue
            qs = [{"query_id": a["query_id"], "question": next((q["question"] for q in queries
                   if a["query_id"].startswith(q["query_id"])), "")} for a in batch]
            for jname, judge in judges.items():
                verdicts, secs, usd, nominal, calls = judge_batch(jname, judge, batch, manifest, qs)
                cost[jname]["seconds"] += secs
                cost[jname]["usd"] += usd
                cost[jname]["nominal_usd"] += nominal
                cost[jname]["calls"] += calls
                for a in batch:
                    rows.append({"doc_id": doc, "query_id": a["query_id"], "kind": kinds[a["query_id"]],
                                 "batch": kind, "planted": planted[a["query_id"]],
                                 "judge": jname, "verdict": verdicts.get(a["query_id"], "MISSING")})
            print(f"{doc} {kind}: {len(batch)} answers judged", flush=True)

    summary = {}
    for jname in judges:
        s = {}
        for kind in ("original",) + ERROR_TYPES:
            r = [x for x in rows if x["judge"] == jname and x["kind"] == kind]
            fails = sum(1 for x in r if x["verdict"] == "FAIL")
            key = "false_alarm_rate" if kind == "original" else "catch_rate"
            s[kind] = {"n": len(r), key: round(fails / len(r), 3) if r else None,
                       "errors": sum(1 for x in r if x["verdict"] not in ("PASS", "FAIL"))}
        s["seconds"] = round(cost[jname]["seconds"], 1)
        s["billed_usd"] = round(cost[jname]["usd"], 4)
        s["nominal_usd"] = round(cost[jname]["nominal_usd"], 4)   # as if uncached: comparable across variants
        s["llm_calls"] = cost[jname]["calls"]
        n_judged = sum(1 for x in rows if x["judge"] == jname)
        s["nominal_usd_per_100_answers"] = round(cost[jname]["nominal_usd"] / max(n_judged, 1) * 100, 4)
        summary[jname] = s
    print(json.dumps(summary, indent=2))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"run": args.run, "summary": summary, "rows": rows}, open(args.out, "w", encoding="utf-8"), indent=1)
    from src.utils import cost_ledger
    cost_ledger.record({"kind": "experiment:planted_errors", "run": os.path.basename(args.out), "source_run": args.run,
                        "judges": list(judges), "papers": len(traces), "judged_answers": len(rows),
                        "billed_usd": round(sum(s["billed_usd"] for s in summary.values()), 6),
                        "nominal_usd": round(sum(s["nominal_usd"] for s in summary.values()), 6),
                        "by_judge_billed_usd": {j: s["billed_usd"] for j, s in summary.items()}})


if __name__ == "__main__":
    main()
