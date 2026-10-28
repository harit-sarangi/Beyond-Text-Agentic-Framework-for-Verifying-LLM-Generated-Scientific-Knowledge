"""Data for the Compare page: what differs between two runs (models and settings), their measures per dataset side
by side with the difference, the papers both runs did, and the table of all runs from the run history. The measures
are the ones of the Results page (results_data), so both pages show the same numbers. No Streamlit here."""
import json
import os

from ui import results_data as rd

HISTORY = os.path.join("reports", "run_history.jsonl")

# (key, label, how to read a value from a glance row, higher is better?)
MEASURES = [
    ("correct", "Correct", lambda g: (g.get("correct") or {}).get("mean"), True),
    ("faith", "Faithfulness", lambda g: (g.get("faith") or {}).get("mean"), True),
    ("cit_f1", "Citation F1", lambda g: (g.get("cit_f1") or {}).get("mean"), True),
    ("decline", "Declined correctly",
     lambda g: None if g.get("decline_caught") is None else 100 * g["decline_caught"], True),
]


def differences(a: list, b: list) -> list:
    """(label, value in A, value in B, same?) for two lists of (label, value), in the order of A then new labels of B.
    A value not recorded by a run is None and never counts as a difference."""
    da, db = dict(a), dict(b)
    labels = [k for k, _ in a] + [k for k, _ in b if k not in da]
    return [(k, da.get(k), db.get(k), da.get(k) is None or db.get(k) is None or da.get(k) == db.get(k))
            for k in labels]


def side_by_side(glance_a: list, glance_b: list, cost_a: list = (), cost_b: list = ()) -> list:
    """One row per dataset in either run: papers and questions of each, every measure as (A, B, B - A), CMCI
    conflicts as counts, and the cost and time per question."""
    ga, gb = {g["label"]: g for g in glance_a}, {g["label"]: g for g in glance_b}
    ca, cb = {c["label"]: c for c in cost_a}, {c["label"]: c for c in cost_b}
    labels = [g["label"] for g in glance_a] + [g["label"] for g in glance_b if g["label"] not in ga]
    rows = []
    for lab in labels:
        x, y = ga.get(lab, {}), gb.get(lab, {})
        row = {"label": lab, "papers": (x.get("papers"), y.get("papers")),
               "questions": (x.get("questions"), y.get("questions"))}
        for key, _, get, _ in MEASURES:
            va, vb = get(x) if x else None, get(y) if y else None
            row[key] = (va, vb, None if va is None or vb is None else vb - va)
        row["conflicts"] = ((x.get("conflicts"), x.get("cmci_applies_n")) if x else None,
                            (y.get("conflicts"), y.get("cmci_applies_n")) if y else None)
        row["cost_q"] = ((ca.get(lab) or {}).get("billed_q"), (cb.get(lab) or {}).get("billed_q"))
        row["secs_q"] = ((ca.get(lab) or {}).get("seconds_q"), (cb.get(lab) or {}).get("seconds_q"))
        rows.append(row)
    return rows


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
    billed = sum(p["billed"] for p in data["papers"])
    nominal = sum(p["nominal"] for p in data["papers"])
    return nominal > 0 and billed < 0.02 * nominal


def short_model(m):
    """'z-ai/glm-5.3-flash' -> 'glm-5.3-flash'; anything else (none, NaN of a table) unchanged."""
    return m.split("/")[-1] if isinstance(m, str) else m


def model_rows(data: dict) -> list:
    return [(label, short_model(m)) for label, m in rd.models(data)]
