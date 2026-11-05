"""Data for the Compare page: what differs between two runs (models and settings), their measures per dataset side
by side with the difference, the papers both runs did, and the table of all runs from the run history. The measures
are the ones of the Results page (results_data), so both pages show the same numbers. No Streamlit here."""
import json
import math
import os

import numpy as np

from ui import results_data as rd

HISTORY = os.path.join("reports", "run_history.jsonl")
BOOT = 2000                 # bootstrap resamples, as in the analysis plan (section 4)
MIN_SHARED = 5              # papers in common needed for a paired comparison

# The measures a change of one setting can move, per question (None = not applicable to this question).
# (key, label, value of a question, higher is better)
EFFECTS = [
    ("correct", "Correct", lambda q: None if q["correct"] is None else 100.0 * q["correct"], True),
    ("faith", "Faithfulness", lambda q: q["faith"], True),
    ("cit_f1", "Citation F1", lambda q: q["cit_f1"], True),
    ("valid", "Valid citations", lambda q: q["valid"], True),
    ("contradiction", "Contradiction rate", lambda q: q["contradiction"], False),
    ("decline", "Declined correctly", lambda q: None if not q["gold_none"] else (100.0 if q["abstained"] else 0.0), True),
    ("decline_prec", "Declines that were right",
     lambda q: None if not q["abstained"] or q["gold_none"] is None else (100.0 if q["gold_none"] else 0.0), True),
]



def differences(a: list, b: list) -> list:
    """(label, value in A, value in B, same?) for two lists of (label, value), in the order of A then new labels of B.
    A value not recorded by a run is None and never counts as a difference."""
    da, db = dict(a), dict(b)
    labels = [k for k, _ in a] + [k for k, _ in b if k not in da]
    return [(k, da.get(k), db.get(k), da.get(k) is None or db.get(k) is None or da.get(k) == db.get(k))
            for k in labels]


def shared_papers(data_a: dict, data_b: dict) -> set:
    return {p["doc"] for p in data_a["papers"]} & {p["doc"] for p in data_b["papers"]}


def restrict(data: dict, docs: set) -> dict:
    """The run reduced to some of its papers (for the like-for-like comparison)."""
    return {**data, "papers": [p for p in data["papers"] if p["doc"] in docs],
            "questions": [q for q in data["questions"] if q["doc"] in docs]}


def history_table(path: str = HISTORY) -> list:
    """One row per run from the run history (the latest row per paper counts): date, models, papers, questions,
    mean faithfulness, citation F1 and CMCI over its papers, nominal cost. Newest first. The measures changed during
    development, so early and late runs are not directly comparable."""
    if not os.path.exists(path):
        return []
    latest = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("run_id") and r.get("doc_id"):
                latest[(r["run_id"], r["doc_id"])] = r
    runs = {}
    for (rid, _), r in latest.items():
        o = runs.setdefault(rid, {"run": rid, "date": r.get("timestamp", ""), "answering": r.get("reasoner_model"),
                                  "judge": r.get("auditor_model"), "papers": 0, "questions": 0, "cost": 0.0,
                                  "_f": [], "_c": [], "_m": []})
        o["date"] = max(o["date"], r.get("timestamp", ""))
        o["papers"] += 1
        o["questions"] += int(r.get("queries_count") or 0)
        o["cost"] += float(r.get("cost_usd") or 0)
        for k, key in (("_f", "nli_faithfulness"), ("_c", "citation_f1"), ("_m", "cmci")):
            if r.get(key) is not None:
                o[k].append(float(r[key]))
    mean = lambda v: sum(v) / len(v) if v else None
    out = [{**{k: v for k, v in o.items() if not k.startswith("_")},
            "faithfulness": mean(o["_f"]), "citation_f1": mean(o["_c"]), "cmci": mean(o["_m"])}
           for o in runs.values()]
    return sorted(out, key=lambda o: o["date"], reverse=True)


def from_cache(data: dict) -> bool:
    """True when a run was answered from the cache: it was billed almost nothing although its calls had a price."""
    billed = sum(p.get("billed") or 0 for p in data["papers"])
    nominal = sum(p.get("nominal") or 0 for p in data["papers"])
    return nominal > 0 and billed < 0.02 * nominal


def code_version(data: dict) -> str | None:
    env = (data["config"] or {}).get("environment") or {}
    c = env.get("code_commit")
    if not c:
        return None
    return (env.get("code_tag") or c[:7]) + (" + uncommitted changes" if env.get("code_uncommitted_changes") else "")


def _follows(group: str, row: tuple, data_a: dict, data_b: dict) -> bool:
    """A difference that only follows from another one, so it is shown but not counted: a model the settings left
    unused (no judge -> judge model not used), and who sees images when only answering or judge changed."""
    if group == "Models" and any(isinstance(v, str) and v.startswith("not used") for v in row[1:3]):
        return True
    if row[0] == "Agents see images":
        sa, sb = data_a["config"].get("see_evidence"), data_b["config"].get("see_evidence")
        return sa is not None and sa == sb
    return False


def comparability(data_a: dict, data_b: dict) -> dict:
    """What kind of comparison the two runs allow.
    effect:       the same papers, one or more settings differ -> paired differences (K1-K5 vs the default)
    repeat:       the same papers and the same setup (the repeat number may differ) -> the differences show chance
    cached:       as repeat, but one run was answered from the cache -> the same answers again, nothing to compare
    replication:  the same setup, different papers -> unpaired differences (half A vs half B)
    none:         different setups on different papers -> not comparable
    """
    groups = [("Models", differences(model_rows(data_a), model_rows(data_b))),
              ("Settings", differences(rd.settings(data_a), rd.settings(data_b))),
              ("Code", differences([("Code version", code_version(data_a))], [("Code version", code_version(data_b))]))]
    changed = [(g, d) for g, rows in groups for d in rows if not d[3]]
    follows = [(g, d) for g, d in changed if _follows(g, d, data_a, data_b)]
    # the repeat number is not a change of the setup: it only asks the models again (same setup -> a repeat)
    repeat = [(g, d) for g, d in changed if d[0] == "Repeat"]
    changed = [x for x in changed if x not in follows and x not in repeat]
    shared = shared_papers(data_a, data_b)
    na, nb = len(data_a["papers"]), len(data_b["papers"])
    paired = len(shared) >= MIN_SHARED and len(shared) >= 0.5 * min(na, nb)
    mode = ("effect" if changed else "repeat") if paired else ("none" if changed else "replication")
    if mode == "repeat" and (from_cache(data_a) or from_cache(data_b)):
        mode = "cached"     # one run reused the other's stored answers: identical by construction, not a repeat
    return {"mode": mode, "groups": groups, "changed": changed, "follows": follows, "repeat": repeat, "shared": shared,
            "papers": (na, nb)}


def _sums(questions, get):
    """paper -> (sum, count) of a measure over the paper's questions."""
    out = {}
    for q in questions:
        v = get(q)
        if v is not None:
            s, n = out.get(q["doc"], (0.0, 0))
            out[q["doc"]] = (s + v, n + 1)
    return out


def paired_effect(qa: list, qb: list, get, seed: int = 7, n_boot: int = BOOT) -> dict | None:
    """B - A on the papers where both runs have the measure: the difference of the two means over all their
    questions, and its 95% range resampling papers (the values of one paper are not independent)."""
    sa, sb = _sums(qa, get), _sums(qb, get)
    docs = sorted(set(sa) & set(sb))
    if not docs:
        return None
    a_s, a_n = np.array([sa[d][0] for d in docs]), np.array([sa[d][1] for d in docs])
    b_s, b_n = np.array([sb[d][0] for d in docs]), np.array([sb[d][1] for d in docs])
    out = {"a": a_s.sum() / a_n.sum(), "b": b_s.sum() / b_n.sum(), "lo": None, "hi": None, "papers": len(docs)}
    out["diff"] = out["b"] - out["a"]
    if len(docs) >= 2:
        idx = np.random.default_rng(seed).integers(0, len(docs), (n_boot, len(docs)))
        ds = np.sort(b_s[idx].sum(1) / b_n[idx].sum(1) - a_s[idx].sum(1) / a_n[idx].sum(1))
        out["lo"], out["hi"] = float(ds[int(0.025 * n_boot)]), float(ds[int(0.975 * n_boot)])
    out.update(a=float(out["a"]), b=float(out["b"]), diff=float(out["diff"]))
    return out


def unpaired_effect(qa: list, qb: list, get, seed: int = 7, n_boot: int = BOOT) -> dict | None:
    """B - A for runs on different papers: each run's papers resampled on their own."""
    sa, sb = list(_sums(qa, get).values()), list(_sums(qb, get).values())
    if not sa or not sb:
        return None
    a_s, a_n = np.array([x for x, _ in sa]), np.array([n for _, n in sa])
    b_s, b_n = np.array([x for x, _ in sb]), np.array([n for _, n in sb])
    ma, mb = float(a_s.sum() / a_n.sum()), float(b_s.sum() / b_n.sum())
    out = {"a": ma, "b": mb, "diff": mb - ma, "lo": None, "hi": None, "papers": (len(sa), len(sb))}
    if len(sa) >= 2 and len(sb) >= 2:
        rng = np.random.default_rng(seed)
        ia, ib = rng.integers(0, len(sa), (n_boot, len(sa))), rng.integers(0, len(sb), (n_boot, len(sb)))
        ds = np.sort(b_s[ib].sum(1) / b_n[ib].sum(1) - a_s[ia].sum(1) / a_n[ia].sum(1))
        out["lo"], out["hi"] = float(ds[int(0.025 * n_boot)]), float(ds[int(0.975 * n_boot)])
    return out


def clear(e) -> bool:
    """A difference is clear when its 95% range does not include 0."""
    return bool(e) and e["lo"] is not None and (e["lo"] > 0 or e["hi"] < 0)


def mcnemar(qa: list, qb: list) -> dict | None:
    """Right/wrong answers to the same questions: how many became wrong (A right, B wrong) and how many became
    right (A wrong, B right), and the exact two-sided McNemar p-value."""
    ra = {(q["doc"], q["qid"]): q["correct"] for q in qa if q["correct"] is not None}
    pairs = [(ra[(q["doc"], q["qid"])], q["correct"]) for q in qb
             if q["correct"] is not None and (q["doc"], q["qid"]) in ra]
    if not pairs:
        return None
    worse = sum(1 for a, b in pairs if a == 1 and b == 0)
    better = sum(1 for a, b in pairs if a == 0 and b == 1)
    n, k = worse + better, min(worse, better)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"questions": len(pairs), "became_wrong": worse, "became_right": better, "p": p}


def per_question_cost(data: dict) -> dict:
    """Nominal cost (without the cache, so runs compare) and seconds per question, over the run's papers."""
    ps = data["papers"]
    nq = sum(p["questions"] for p in ps)
    timed = [p for p in ps if p["seconds"]]
    return {"cost": sum(p["nominal"] for p in ps) / nq if nq else None,
            "secs": sum(p["seconds"] for p in timed) / (sum(p["questions"] for p in timed) or 1) if timed else None}


def short_model(m):
    """'z-ai/glm-5.3-flash' -> 'glm-5.3-flash'; anything else (none, NaN of a table) unchanged."""
    return m.split("/")[-1] if isinstance(m, str) else m


def model_rows(data: dict) -> list:
    unused = rd.unused_models(data)
    return [(label, unused.get(label) or short_model(m)) for label, m in rd.models(data)]
