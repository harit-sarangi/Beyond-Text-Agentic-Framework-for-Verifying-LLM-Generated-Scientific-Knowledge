"""Data for the Results page (no Streamlit code here): one run's results, read from its folder.

Everything comes from what the run wrote: run_config.json (settings, models, sessions, progress) and, per
finished paper, eval_<paper>/eval_summary.json and pipeline_trace.json. Nothing is recomputed with models and
nothing in the run folder is written. Groups are the datasets of the papers (as on the New run page); papers of
no dataset form "Your own files", and a run made only of own files is shown paper by paper.
"""
import glob
import json
import os
import random
import re
from collections import Counter, defaultdict
from statistics import mean

from ui import corpus, runs

GROUP_ORDER = ["orkg", "docbench", "vectara", "vectara_noq", "own"]
GROUP_LABEL = {"orkg": "ORKG EmpiRE", "docbench": "DocBench", "vectara": "Vectara with questions",
               "vectara_noq": "Vectara general questions", "own": "Your own files",
               "qasper": "QASPER", "spiqa": "SPIQA", "mmlongbench": "MMLongBench-Doc"}   # E10 test sets
STAGE_BUCKETS = [("Judge", "Stage 4"), ("Answering", "Stage 3"), ("Evaluation", "Stage 2"),
                 ("Figure descriptions", "Stage 1")]
ROLE_LABEL = [("vision_model", "Figure descriptions"), ("reasoning_model", "Answering"), ("auditor_model", "Judge"),
              ("answer_judge_model", "Correctness judge"), ("visual_support_model", "Image check"),
              ("cmci_model", "CMCI check")]
MARKS_FILE = os.path.join("data", "annotations", "cmci_marks.json")
BOOT = 2000                 # bootstrap resamples, as in the analysis plan and analyze_runs.py


def _pct(v):
    if isinstance(v, (int, float)):
        return float(v)
    m = re.match(r"^\s*(-?[\d.]+)\s*%?\s*$", str(v)) if v is not None else None
    return float(m.group(1)) if m else None


def _load(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def boot_ci(groups, n=BOOT, seed=7):
    """Mean over all values and its 95% range, resampling papers (values of one paper are not independent)."""
    groups = [g for g in groups if g]
    if not groups:
        return None
    flat = [x for g in groups for x in g]
    if len(groups) < 2:
        return {"mean": mean(flat), "lo": None, "hi": None, "n": len(flat)}
    rnd = random.Random(seed)
    ms = []
    for _ in range(n):
        pick = [groups[rnd.randrange(len(groups))] for _ in groups]
        vals = [x for g in pick for x in g]
        ms.append(sum(vals) / len(vals))
    ms.sort()
    return {"mean": mean(flat), "lo": ms[int(0.025 * n)], "hi": ms[int(0.975 * n)], "n": len(flat)}


# ------------------------------------------------------------------------------------------- groups
def group_of(doc_id: str, dataset_map: dict, summary: dict = None) -> str:
    """Dataset key of a paper: the New run page's assignment (question banks), else the dataset its
    questions name, else own files."""
    key = dataset_map.get(doc_id)
    named = (summary or {}).get("dataset")
    if key in GROUP_LABEL and not (key == "own" and named):   # the corpus calls every unknown paper 'own'
        return key
    if named:
        return {"orkg_empire": "orkg"}.get(named, named)
    return "own"


def question_origin(q: dict, group: str) -> str:
    qid = str(q.get("query_id", ""))
    if re.match(r"^g\d+_", qid):
        return "general"
    if group in ("orkg", "docbench", "vectara") and qid.startswith(("orkg_", "docbench_", "vectara_")):
        return "dataset"
    if group not in ("own", "vectara_noq") and q.get("ground_truth") and not qid.startswith(("cli_", "custom", "ui_")):
        return "dataset"
    return "own"


def label_of(group: str) -> str:
    return GROUP_LABEL.get(group) or str(group)


# --------------------------------------------------------------------------------------------- load
def load(folder: str, dataset_map: dict = None, runner_state=None) -> dict:
    """The whole run: meta (settings, models, sessions), papers and questions."""
    run = runs.load_run(folder, runner_state)
    cfg = run.config
    dataset_map = dataset_map or {}
    seconds = {d.get("doc_id"): d.get("seconds") for d in (run.progress or {}).get("done", [])
               if d.get("status") in ("PASS", "FAIL")}
    papers, questions = [], []
    for f in sorted(glob.glob(os.path.join(folder, "eval_*", "pipeline_trace.json"))):
        t = _load(f) or {}
        s = _load(f.replace("pipeline_trace.json", "eval_summary.json"), {}) or {}
        doc = t.get("doc_id") or os.path.basename(os.path.dirname(f))[5:]
        grp = group_of(doc, dataset_map, s)
        rounds = judge_rounds(s)
        qrows = []
        for q in t.get("queries", []):
            m = q.get("metrics") or {}
            correct = {"YES": 1.0, "NO": 0.0}.get(m.get("answer_correct"))
            kind = "judge"
            if correct is None:
                correct = {"YES": 1.0, "NO": 0.0}.get(m.get("label_correct"))
                kind = "label" if correct is not None else None
            abstained = q.get("answerable") is False or m.get("abstention") == "YES"
            rm = q.get("resource_matching") or {}
            yes = lambda k: {"YES": 1.0, "NO": 0.0, "PASS": 1.0, "FAIL": 0.0}.get(m.get(k))
            qrows.append({
                "doc": doc, "group": grp, "qid": q.get("query_id"), "question": q.get("question", ""),
                "answer": q.get("answer") or "", "gold": q.get("ground_truth"), "origin": question_origin(q, grp),
                "correct": correct, "correct_kind": kind, "label_f1": _pct(m.get("label_f1")),
                "faith": _pct(m.get("faithfulness_score")), "faith_text": _pct(m.get("faithfulness_text")),
                "faith_nli": _pct(m.get("faithfulness_nli_only")), "faith_lenient": _pct(m.get("faithfulness_lenient")),
                "cit_p": _pct(m.get("citation_precision")), "cit_r": _pct(m.get("citation_recall")),
                "cit_f1": _pct(m.get("citation_f1")), "valid": _pct(m.get("grounding_rate")),
                "cmci": _pct(m.get("cmci_score")), "cmci_status": m.get("cmci_status"),
                "abstained": abstained, "gold_none": (m.get("gold_is_none") == "YES") if "gold_is_none" in m else None,
                "audit": q.get("audit_status"), "route": q.get("reasoner_route"),
                "tools": [c.get("tool") for c in q.get("reasoner_tool_calls") or []],
                "cited": q.get("cited_evidence") or [], "visual": m.get("visual_support") or [],
                "cmci_details": q.get("cmci_details") or [], "feedback": q.get("audit_feedback"),
                "field": str(q.get("query_id", ""))[len(doc) + 1:] if str(q.get("query_id", "")).startswith(doc + "_") else "",
                # reference-based (with gold answers)
                "judge_reason": m.get("answer_judge_reasoning"), "label_p": _pct(m.get("label_precision")),
                "label_r": _pct(m.get("label_recall")), "labels": m.get("predicted_labels"),
                "em": yes("exact_match"), "contains": yes("answer_containment"), "token_f1": _pct(m.get("token_f1")),
                "semantic_f1": _pct(m.get("semantic_f1")), "bertscore": _pct(m.get("bertscore_f1")),
                "neural": _pct(m.get("neural_similarity")),
                # reference-free (no gold answers needed)
                "alignment": _pct(m.get("evidence_alignment")), "contradiction": _pct(m.get("contradiction_rate")),
                "grounding_status": m.get("grounding_status"), "faith_status": m.get("faithfulness_status"),
                "cmci_v1": _pct(m.get("cmci_v1_score")),
                "expected_mod": rm.get("expected_modality"), "cited_mods": rm.get("cited_modalities") or [],
                "mod_status": rm.get("status"),
                "claims": m.get("claims"), "framed_claims": m.get("framed_claims"),
                "frame_supported": m.get("frame_supported_claims"),
                # how it was made
                "cost": _pct(str(m.get("query_cost") or "").lstrip("$")), "tokens": m.get("query_tokens"),
                "trajectory": q.get("reasoning_trajectory") or "",
                "rounds": rounds.get(q.get("query_id"), []),
            })
        questions += qrows
        cs = s.get("cost_summary") or {}
        info = s.get("run_info") or {}
        cv = [r["correct"] for r in qrows if r["correct"] is not None]
        fv = [r["faith"] for r in qrows if r["faith"] is not None]
        sl = s.get("spatial_localization") or {}
        papers.append({
            "citations": sl.get("total_citations"), "grounded": sl.get("grounded_citations"),
            "modality_acc": modality_accuracy(qrows),
            "wrong": sum(1 for r in qrows if r["correct"] == 0),
            "doc": doc, "group": grp, "questions": len(qrows),
            "correct": mean(cv) * 100 if cv else None, "faith": mean(fv) if fv else None,
            "cit_f1": (lambda v: mean(v) if v else None)([r["cit_f1"] for r in qrows if r["cit_f1"] is not None]),
            "judge": {"PASS": "all accepted", "FAIL": "some rejected", "NO_AUDIT": "no judge",
                      "AUDIT_ERROR": "judge error"}.get(info.get("final_status"), info.get("final_status") or ""),
            "conflicts": sum(1 for r in qrows if r["cmci"] and r["cmci"] > 0),
            "billed": cs.get("billed_cost_usd") or 0.0, "nominal": cs.get("total_cost_usd") or 0.0,
            "tokens": cs.get("total_tokens") or 0, "seconds": seconds.get(doc),
            "api_calls": cs.get("total_api_calls") or 0, "cached_calls": cs.get("cached_api_calls") or 0,
            "by_stage": cs.get("by_stage") or {}, "by_model": cs.get("by_model") or {},
            "models_used": s.get("models_used") or {},
        })
    return {"run": run, "config": cfg, "papers": papers, "questions": questions}


def judge_rounds(summary: dict) -> dict:
    """query id -> [{'round', 'status', 'issues'}] from the paper's judge history (one entry per attempt the
    question was judged in; any number of attempts). The trace keeps only the last round's feedback."""
    out = defaultdict(list)
    for h in ((summary or {}).get("run_info") or {}).get("audit_history") or []:
        for p in (h.get("audit") or {}).get("per_query_audit") or []:
            issues = p.get("issues") or []
            dismissed = [d for d in (p.get("dismissed_flags") or []) if isinstance(d, dict)]
            flagged = sum(len(t.get("flags") or []) for t in (p.get("tool_report") or []) if isinstance(t, dict))
            out[p.get("query_id")].append({
                "round": h.get("attempt"), "status": p.get("status"),
                "issues": [str(i) for i in issues] if isinstance(issues, list) else [str(issues)],
                # flags the automatic checks raised, and the judge's reasons for overruling a flag
                "flagged": flagged,
                "overruled": [(d.get("claim"), str(d.get("flag", "")).replace("_", " "), str(d.get("reason", ""))) for d in dismissed]})
    return dict(out)


# ------------------------------------------------------------------------------------------ summary
def groups_in(data: dict) -> list:
    present = {p["group"] for p in data["papers"]}
    return [g for g in GROUP_ORDER if g in present] + sorted(present - set(GROUP_ORDER))


def modality_accuracy(rows: list):
    """Share of answers that cite the kind of evidence the question expects (text, table, figure), over the
    answers with citations; None if no answer cites anything."""
    checked = [r for r in rows if r["mod_status"] in ("CORRECT", "MISMATCH")]
    return 100 * sum(r["mod_status"] == "CORRECT" for r in checked) / len(checked) if checked else None


def _avg(rows, key):
    v = [r[key] for r in rows if r.get(key) is not None]
    return mean(v) if v else None


def _clusters(rows, key):
    by = defaultdict(list)
    for r in rows:
        if r[key] is not None:
            by[r["doc"]].append(r[key])
    return list(by.values())


def glance_row(rows: list) -> dict:
    """Headline measures of a set of questions."""
    corr = boot_ci([[x * 100 for x in g] for g in _clusters(rows, "correct")])
    kinds = Counter(r["correct_kind"] for r in rows if r["correct_kind"])
    applies = [r for r in rows if r["cmci"] is not None]
    gold_known = [r for r in rows if r["gold_none"] is not None]
    gn = [r for r in gold_known if r["gold_none"]]
    ab = [r for r in gold_known if r["abstained"]]
    with_gold = [r for r in rows if r["correct"] is not None]
    return {
        "papers": len({r["doc"] for r in rows}), "questions": len(rows),
        "correct": corr, "correct_kind": kinds.most_common(1)[0][0] if kinds else None,
        "faith": boot_ci(_clusters(rows, "faith")), "cit_f1": boot_ci(_clusters(rows, "cit_f1")),
        "cmci_applies": (len(applies) / len(rows)) if rows else 0.0, "cmci_applies_n": len(applies),
        "conflicts": sum(1 for r in applies if r["cmci"] > 0),
        "decline_caught": (sum(1 for r in gn if r["abstained"]) / len(gn)) if gn else None,
        "decline_precision": (sum(1 for r in ab if r["gold_none"]) / len(ab)) if ab else None,
        "gold_none": len(gn), "mod_acc": modality_accuracy(rows),
        # counts behind the shares, so every value can be read as 'x of n'
        "correct_yes": sum(1 for r in with_gold if r["correct"] == 1), "correct_n": len(with_gold),
        "caught": sum(1 for r in gn if r["abstained"]), "declined_n": len(ab),
        "declined_right": sum(1 for r in ab if r["gold_none"]),
        "answered": sum(1 for r in rows if r["faith"] is not None),
    }


def glance(data: dict) -> list:
    """Rows of 'Results at a glance': one per group. The same view for every run: a dataset is a group, own
    files are the group 'Your own files' (papers one by one are in the papers table and Paper detail)."""
    qs = data["questions"]
    return [{"label": label_of(g), "key": g, **glance_row([r for r in qs if r["group"] == g])} for g in groups_in(data)]


def models(data: dict) -> list:
    """(role label, model or None) for the six roles; None = not recorded by this run."""
    cfg = data["config"]
    rec = dict(cfg.get("models") or {})
    if not rec:                                  # runs before Oct 17 recorded two models
        rec = {"reasoning_model": cfg.get("reasoning_model"), "auditor_model": cfg.get("auditor_model")}
    used = Counter(json.dumps(p["models_used"], sort_keys=True) for p in data["papers"] if p["models_used"])
    if not cfg.get("models") and used:
        rec.update({k: v for k, v in json.loads(used.most_common(1)[0][0]).items() if v})
    return [(label, rec.get(role)) for role, label in ROLE_LABEL]


def unused_models(data: dict) -> dict:
    """role label -> why the run's settings left that model unused (a run records every model, used or not).
    Only from recorded settings: the image check and CMCI are switched in .env and not recorded, so never here."""
    c = data["config"]
    out = {}
    if c.get("audit_mode") == "none":
        out["Judge"] = "not used (no judge)"
    if c.get("verbalize_figures") is False:
        out["Figure descriptions"] = "not used (figure descriptions off)"
    return out


def _seeing(c: dict):
    """Who looks at figure and table images: only the answering agent (agentic, routed, hybrid answering)
    and the agentic judge can; batch answering and the one-shot judge read text only."""
    see = c.get("see_evidence")
    if see is None:
        return None
    if not see:
        return "off: text only"
    agent = c.get("reasoner_mode") in ("agentic", "routed", "hybrid")
    judge = c.get("audit_mode") == "agentic"
    if agent and judge:
        return "on: the answering agent and the judge"
    if agent:
        return "on: the answering agent (no agentic judge)"
    if judge:
        return "on: the judge only (batch answering reads text)"
    return "no part looks at images (batch answering, no agentic judge)"


def settings(data: dict) -> list:
    """(label, value or None) of the run's settings; None = not recorded."""
    c = data["config"]
    mode = {"routed": "routed: the agent for document-level and figure questions", "batch": "batch: all questions in one prompt",
            "agentic": "agentic: every question with tools", "hybrid": "hybrid: batch, the agent for 'not found' answers"}
    judge = {"agentic": "agentic, one call per answer", "llm": "one-shot judge for all answers", "none": "no judge"}
    j = judge.get(c.get("audit_mode"), c.get("audit_mode"))
    if j and c.get("max_retries") is not None and c.get("audit_mode") != "none":
        j += f", up to {c['max_retries']} attempts"
    onoff = lambda v: None if v is None else ("on" if v else "off")
    rep = c.get("repeat")
    return [("Answering", mode.get(c.get("reasoner_mode"), c.get("reasoner_mode"))), ("Judge", j),
            ("Agents see images", _seeing(c)), ("Figure descriptions", onoff(c.get("verbalize_figures"))),
            ("Repeat", None if rep is None else ("no (normal run)" if not rep else f"repeat {rep}"))]


def cost_split(data: dict) -> list:
    """(bucket, nominal $) by pipeline stage, largest first."""
    tot = Counter()
    for p in data["papers"]:
        for stage, v in p["by_stage"].items():
            bucket = next((b for b, prefix in STAGE_BUCKETS if stage.startswith(prefix)), "Other")
            tot[bucket] += (v or {}).get("cost_usd", 0) if isinstance(v, dict) else 0
    return [(b, tot[b]) for b, _ in STAGE_BUCKETS if tot[b] > 0] + ([("Other", tot["Other"])] if tot["Other"] else [])


def run_summary(data: dict) -> dict:
    run, papers, qs = data["run"], data["papers"], data["questions"]
    secs = [p["seconds"] for p in papers if p["seconds"]]
    processing = sum(secs) if secs else ((run.ended - run.started) if run.ended and run.started else None)
    origins = Counter(r["origin"] for r in qs)
    failed = [r for r in runs.paper_rows(run, {}) if r["State"] == "failed"]
    return {
        "papers": len(papers), "total": run.total, "questions": len(qs), "origins": dict(origins),
        "groups": len(groups_in(data)), "processing": processing,
        "per_question_s": (sum(secs) / sum(p["questions"] for p in papers if p["seconds"])) if secs else None,
        "billed": sum(p["billed"] for p in papers), "nominal": sum(p["nominal"] for p in papers),
        "tokens": sum(p["tokens"] for p in papers), "failed": failed,
        "rejected": sum(1 for r in qs if r["audit"] == "FAIL"),
        "rejected_papers": sum(1 for p in papers if p["judge"] == "some rejected"),
        "judge_errors": sum(1 for r in qs if r["audit"] == "AUDIT_ERROR"),
        "sessions": data["config"].get("sessions") or [],
    }


# ----------------------------------------------------------------------------------------- measures
_VEC_PHYSICS = ("astro-ph", "cond-mat", "hep-", "quant-ph", "physics", "gr-qc", "nucl-", "nlin")


def _vectara_subject(doc: str, cats: dict) -> str:
    cat = cats.get(doc) or ""
    head = cat.split(".")[0]
    return "physics" if cat.startswith(_VEC_PHYSICS) else head or "other"


def breakdown(data: dict, group: str) -> list:
    """(category, correct %, n, extra) inside one group: DocBench domain, ORKG question field, Vectara subject,
    else the question type."""
    rows = [r for r in data["questions"] if r["group"] == group and r["correct"] is not None]
    if not rows:
        return []
    by = defaultdict(list)
    if group == "docbench":
        from src.datasets.docbench_adapter import domain_of
        key = lambda r: domain_of(int(r["doc"].split("_")[1])).capitalize()
    elif group == "orkg":
        names = {"rq": "Research questions", "validity": "Validity threats", "data_type": "Data type",
                 "data_collection": "Data collection", "paradigm": "Paradigm", "data_analysis": "Data analysis"}
        key = lambda r: names.get(r["field"], r["field"] or "other")
    elif group == "vectara":
        cats = _load(os.path.join("experiments", "generalisation", "vectara_arxiv_categories.json"), {}) or {}
        key = lambda r: _vectara_subject(r["doc"], cats)
    else:
        key = lambda r: r["origin"]
    for r in rows:
        by[key(r)].append(r)
    out = []
    for k, rs in by.items():
        f1 = [r["label_f1"] for r in rs if r["label_f1"] is not None]
        out.append((k, 100 * mean(r["correct"] for r in rs), len(rs), mean(f1) if f1 else None))
    return sorted(out, key=lambda x: -x[1])


def _rows_of(data: dict, row: dict) -> list:
    """The questions behind one 'at a glance' row (a group, a paper, or all papers)."""
    if row.get("total"):
        return data["questions"]
    return [r for r in data["questions"] if r["group"] == row["key"]]


def evidence_measures(data: dict) -> list:
    """Reference-free measures per row: no gold answer needed."""
    out = []
    for row in glance(data):
        rs = _rows_of(data, row)
        m = lambda k: _avg(rs, k)
        out.append({"label": row["label"], "valid": m("valid"), "faith": row["faith"], "cit_p": m("cit_p"),
                    "cit_r": m("cit_r"), "cit_f1": row["cit_f1"], "faith_text": m("faith_text"),
                    "faith_nli": m("faith_nli"), "faith_lenient": m("faith_lenient"), "alignment": m("alignment"),
                    "contradiction": m("contradiction"), "mod_acc": row["mod_acc"],
                    "answered": sum(1 for r in rs if r["faith"] is not None),
                    "declined": sum(1 for r in rs if r["abstained"])})
    return out


def reference_measures(data: dict) -> list:
    """Reference-based measures per row (only rows with gold answers): the main 'correct' plus the
    word-overlap and similarity measures, and label precision/recall/F1 where the gold is a set of labels."""
    out = []
    for row in glance(data):
        rs = [r for r in _rows_of(data, row) if r["gold"]]
        if not rs or not row["correct"]:
            continue
        def m(k):
            v = _avg(rs, k)
            return 100 * v if v is not None and k in ("em", "contains") else v
        out.append({"label": row["label"], "kind": row["correct_kind"], "correct": row["correct"], "n": len(rs),
                    "em": m("em"), "contains": m("contains"), "token_f1": m("token_f1"), "semantic_f1": m("semantic_f1"),
                    "bertscore": m("bertscore"), "neural": m("neural"),
                    "label_p": m("label_p"), "label_r": m("label_r"), "label_f1": m("label_f1")})
    return out


def cmci_funnel(data: dict) -> list:
    """CMCI step by step per row: answers whose evidence could be compared, statement pairs the first pass
    (v2: NLI and number checks) flagged, what the adjudicator (v2.2) decided, and the v1 baseline."""
    out = []
    for row in glance(data):
        rs = _rows_of(data, row)
        details = [d for r in rs for d in r["cmci_details"]]
        verdicts = Counter((d.get("adjudication") or {}).get("verdict") or ("CONFLICT" if d.get("status") == "CONFLICT" else "none")
                           for d in details)
        v1 = [r["cmci_v1"] for r in rs if r["cmci_v1"] is not None]
        out.append({"label": row["label"], "answers": len(rs), "compared": row["cmci_applies_n"],
                    "candidates": len(details), "verdicts": verdicts, "confirmed": sum(d.get("status") == "CONFLICT" for d in details),
                    "answers_conflict": row["conflicts"], "v1_mean": mean(v1) if v1 else None, "v1_n": len(v1)})
    return out


def conflicts(data: dict) -> list:
    """Every CMCI conflict: the two clashing statements, their evidence and pages."""
    out = []
    for r in data["questions"]:
        if not (r["cmci"] and r["cmci"] > 0):
            continue
        for d in r["cmci_details"]:
            if d.get("status") != "CONFLICT":
                continue
            adj = d.get("adjudication") or {}
            sides = [(k, d[k]) for k in ("text", "table", "image") if isinstance(d.get(k), dict)]
            pages = {c.get("asset_id"): c.get("page") for c in r["cited"]}
            out.append({"doc": r["doc"], "qid": r["qid"], "pair": d.get("modality_pair"),
                        "a": adj.get("statement_a") or (sides[0][1].get("evidence") if sides else ""),
                        "b": adj.get("statement_b") or (sides[1][1].get("evidence") if len(sides) > 1 else ""),
                        "why": adj.get("rationale", ""),
                        "assets": [(k, v.get("asset_id"), pages.get(v.get("asset_id"))) for k, v in sides]})
            break
    return out


KIND_WORD = {"text": "Text", "table": "Table", "image": "Figure"}


def conflict_view(r: dict) -> dict | None:
    """The first confirmed CMCI conflict of a question, ready to show: the two pieces of evidence (A and B, in the
    order of the pair the adjudicator compared: A is the first kind named) with their page and position, the two
    statements it compared, its reason, and the numbers it named (to highlight in the statements). None without one."""
    d = next((x for x in r.get("cmci_details") or [] if x.get("status") == "CONFLICT"), None)
    if not d:
        return None
    adj = d.get("adjudication") or {}
    cited = {c.get("asset_id"): c for c in r.get("cited") or []}
    order = [w.strip() for w in (d.get("modality_pair") or "").split(" vs ")]
    kinds = [k for k in order if isinstance(d.get(k), dict)] or [k for k in KIND_WORD if isinstance(d.get(k), dict)]
    sides = []
    for k, statement in zip(kinds[:2], (adj.get("statement_a"), adj.get("statement_b"))):
        ev = d[k]
        c = cited.get(ev.get("asset_id"), {})
        sides.append({"kind": KIND_WORD.get(k, k), "asset_id": ev.get("asset_id"), "page": c.get("page"),
                      "bbox": c.get("bbox"), "statement": statement or ev.get("evidence") or ""})
    why = adj.get("rationale", "")
    return {"pair": d.get("modality_pair") or "", "sides": sides, "why": why,
            "numbers": sorted(set(re.findall(r"\d+(?:\.\d+)?", why)), key=len, reverse=True)}


def page_crop_png(pdf_path: str, page: int, bbox, label: str, zoom: float = 2.0, pad: float = 36):
    """PNG of the part of a page around one piece of evidence, the piece outlined in the conflict colour; the whole
    page if the piece has no position; None if the page cannot be drawn."""
    try:
        import io
        from PIL import Image
        png = page_png(pdf_path, int(page), [(bbox, "conflict", label)] if bbox and len(bbox) == 4 else [], zoom)
        if not png or not bbox or len(bbox) != 4:
            return png
        img = Image.open(io.BytesIO(png))
        x0, y0, x1, y1 = [v * zoom for v in bbox]
        p = pad * zoom
        box = (max(0, x0 - p), max(0, y0 - p - 24), min(img.width, x1 + p), min(img.height, y1 + p))
        buf = io.BytesIO()
        img.crop(tuple(int(v) for v in box)).save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None


def dismissed_sample(data: dict, n: int = 20, seed: int = 7) -> list:
    """A fixed random sample of statement pairs the adjudicator dismissed (agree / not the same point / different
    scope), for a hand check of conflicts CMCI may have missed. Same seed, same sample."""
    pool = []
    for r in data["questions"]:
        for i, d in enumerate(r["cmci_details"]):
            if d.get("status") == "CONFLICT":
                continue
            adj = d.get("adjudication") or {}
            if not adj.get("verdict"):
                continue
            sides = [(k, d[k]) for k in ("text", "table", "image") if isinstance(d.get(k), dict)]
            pool.append({"doc": r["doc"], "qid": r["qid"], "idx": i, "pair": d.get("modality_pair"),
                         "verdict": adj["verdict"], "why": adj.get("rationale", ""), "claim": d.get("claim", ""),
                         "a": adj.get("statement_a") or (sides[0][1].get("evidence") if sides else ""),
                         "b": adj.get("statement_b") or (sides[1][1].get("evidence") if len(sides) > 1 else "")})
    pool.sort(key=lambda x: (x["doc"], x["qid"], x["idx"]))
    random.Random(seed).shuffle(pool)
    return pool[:n]


def declines(data: dict) -> dict:
    gk = [r for r in data["questions"] if r["gold_none"] is not None]
    return {"wrongly_declined": [r for r in gk if r["abstained"] and not r["gold_none"]],
            "wrongly_answered": [r for r in gk if r["gold_none"] and not r["abstained"]],
            "rightly_declined": [r for r in gk if r["gold_none"] and r["abstained"]]}


def system(data: dict) -> dict:
    out = {}
    for g in groups_in(data):
        rs = [r for r in data["questions"] if r["group"] == g]
        if not rs:
            continue
        retry = [r for r in rs if r["route"] == "retry"]
        rest = [r for r in rs if r["route"] != "retry"]
        c = lambda xs: (lambda v: 100 * mean(v) if v else None)([r["correct"] for r in xs if r["correct"] is not None])
        mods = Counter(c2.get("modality") for r in rs for c2 in r["cited"])
        tools = Counter(t for r in rs for t in r["tools"])
        out[g] = {"n": len(rs), "sent_back": len(retry) / len(rs), "still_rejected": sum(r["audit"] == "FAIL" for r in rs) / len(rs),
                  "retry_correct": c(retry), "rest_correct": c(rest),
                  "routes": Counter(r["route"] for r in rs), "cited": mods,
                  "looked_pages": tools.get("view_page", 0), "looked_items": tools.get("view_evidence", 0),
                  "image_checks": sum(len(r["visual"]) for r in rs)}
    return out


def cost_by_model(data: dict) -> list:
    tot = Counter()
    for p in data["papers"]:
        for m, v in p["by_model"].items():
            tot[m] += (v or {}).get("cost_usd", 0) if isinstance(v, dict) else (v or 0)
    return tot.most_common()


def cost_per_group(data: dict) -> list:
    out = []
    for row in glance(data):
        if row.get("total"):
            continue
        ps = [p for p in data["papers"] if p["group"] == row["key"]]
        nq = sum(p["questions"] for p in ps) or 1
        secs = [p for p in ps if p["seconds"]]
        out.append({"label": row["label"], "billed_q": sum(p["billed"] for p in ps) / nq,
                    "seconds_q": (sum(p["seconds"] for p in secs) / (sum(p["questions"] for p in secs) or 1)) if secs else None,
                    "correct": row["correct"], "faith": row["faith"], "papers": len(ps), "questions": nq,
                    "billed": sum(p["billed"] for p in ps)})
    return out


# ------------------------------------------------------------------------------------ CMCI hand marks
def load_marks(run_id: str) -> dict:
    return (_load(MARKS_FILE, {}) or {}).get(run_id, {})


def save_mark(run_id: str, doc: str, qid: str, value: str):
    """'real' | 'false' | None (clear). Kept outside the run folders (a running run is never touched)."""
    allm = _load(MARKS_FILE, {}) or {}
    marks = allm.setdefault(run_id, {})
    key = f"{doc}|{qid}"
    if value:
        marks[key] = value
    else:
        marks.pop(key, None)
    os.makedirs(os.path.dirname(MARKS_FILE), exist_ok=True)
    tmp = MARKS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(allm, f, indent=1)
    os.replace(tmp, MARKS_FILE)


# ------------------------------------------------------------------------------------- show on page
VERDICT_COLOR = {"supports": (14, 122, 85), "not supported": (194, 97, 15), "contradicts": (180, 35, 53),
                 "cited": (107, 111, 118), "conflict": (180, 35, 53),
                 # kinds of evidence (evidence viewer), as in the charts: text blue, table orange, figure green
                 "Text": (42, 120, 214), "Table": (235, 104, 52), "Figure": (27, 175, 122)}


def citation_verdicts(q: dict) -> dict:
    """asset id -> supports | not supported | contradicts | cited, from what the run recorded: the image checks
    of figures/tables and the CMCI comparisons. Other citations are 'cited' (no per-citation record)."""
    out = {c.get("asset_id"): "cited" for c in q["cited"]}
    for d in q["cmci_details"]:
        conflict = d.get("status") == "CONFLICT"
        for k in ("text", "table", "image"):
            side = d.get(k)
            if isinstance(side, dict) and side.get("asset_id") in out:
                if (side.get("entail") or 0) >= 0.5:
                    out[side["asset_id"]] = "supports"
                elif conflict and out[side["asset_id"]] != "supports":
                    out[side["asset_id"]] = "contradicts"
    for v in q["visual"]:
        eid, verdict = v.get("evidence_id"), str(v.get("verdict") or "").upper()
        if eid in out and out[eid] == "cited":
            out[eid] = {"SUPPORTED": "supports", "CONTRADICTED": "contradicts", "NOT_SHOWN": "not supported"}.get(verdict, "cited")
    return out


def page_png(pdf_path: str, page: int, boxes: list, zoom: float = 1.5):
    """PNG of one PDF page with boxes [(bbox in PDF points, verdict, label)] outlined; None if unavailable."""
    try:
        import io
        import fitz
        from PIL import Image, ImageDraw
        with fitz.open(pdf_path) as doc:
            if not 1 <= page <= doc.page_count:
                return None
            pix = doc[page - 1].get_pixmap(matrix=fitz.Matrix(zoom, zoom))
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        draw = ImageDraw.Draw(img)
        try:
            from PIL import ImageFont
            font = ImageFont.load_default(size=15)
        except Exception:
            font = None
        for box in boxes:                       # (bbox, verdict or kind, label[, line width]); no label: no tag
            bbox, verdict, label = box[:3]
            if not bbox or len(bbox) != 4:
                continue
            x0, y0, x1, y1 = [v * zoom for v in bbox]
            color = VERDICT_COLOR.get(verdict, VERDICT_COLOR["cited"])
            draw.rectangle([x0 - 3, y0 - 3, x1 + 3, y1 + 3], outline=color, width=box[3] if len(box) > 3 else 4)
            if not label:
                continue
            text = f"{label} · {verdict}" if verdict not in ("Text", "Table", "Figure") else label
            tx, ty = x0 - 3, max(0, y0 - 24)
            box = draw.textbbox((tx, ty), text, font=font)
            draw.rectangle([box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2], fill=(255, 255, 255), outline=color)
            draw.text((tx, ty), text, fill=color, font=font)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return None


def source_pdf(doc: str):
    """The paper's PDF on this machine: the path recorded at extraction (Windows or Linux separators), else the
    same file name under data/raw_inputs (same rule as the answering agent's page view)."""
    man = _load(os.path.join(corpus.EXTRACTED_DIR, doc, "extracted_manifest.json"), {}) or {}
    src = str(man.get("source_file") or "").replace("\\", "/")
    if src and os.path.exists(src):
        return src
    name = os.path.basename(src) if src else f"{doc}.pdf"
    hits = glob.glob(os.path.join("data", "raw_inputs", "**", name), recursive=True)
    return hits[0] if hits else None
