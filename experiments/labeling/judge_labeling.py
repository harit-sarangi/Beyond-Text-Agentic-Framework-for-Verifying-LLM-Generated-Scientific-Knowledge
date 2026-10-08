"""Page 8: Judge Labeling - human ground truth for the agentic judge's precision.

Loads a review folder produced by experiments/judge_validation/judge_rejection_review.py: issues
the agentic judge raised on answers that were NOT modified. A human decides whether each issue
is a real problem in the answer or a false alarm. Labels go to <review folder>/labels.jsonl
(one line per labelling action; the latest label per item_id counts).
"""
import glob
import json
import os
import sys
from collections import Counter
from datetime import datetime

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

st.set_page_config(page_title="Judge Labeling", page_icon="⚖️", layout="wide")

from src.utils.ui_common import render_sidebar_status  # noqa: E402
render_sidebar_status()

REVIEW_ROOT = "experiments/judge_validation"
LABELS = {"real": "Real problem", "false_alarm": "False alarm", "unsure": "Can't tell"}
ISSUE_HELP = {
    "invalid_citation": "a cited evidence ID does not exist",
    "wrong_value": "a number or fact differs from the cited evidence",
    "contradicted": "the cited evidence says the opposite",
    "unsupported": "neither the cited evidence nor the paper supports the claim",
    "uncited": "a factual claim without any citation",
}

st.title("⚖️ Judge Labeling")
st.caption("Is the agentic judge right? Issues it raised on answers that were not modified (thesis RQ4: judge precision)")

with st.expander("📖 Labelling guide: read before you start", expanded=False):
    st.markdown("""
Each item is **one issue the agentic judge raised** about a claim in an answer that was **not** modified.
Read the claim and the evidence, then decide whether the judge is right:

- **Real problem:** the issue is genuine. The citation really doesn't exist or points to the wrong evidence;
  the value really differs; the claim really isn't supported by the cited evidence (or anywhere in the paper);
  a factual claim really has no citation.
- **False alarm:** the claim is fine as written. The cited evidence does support it (perhaps paraphrased, or
  rounded), or the "missing" thing isn't actually required.
- **Can't tell:** the evidence shown is too fragmentary to decide.

Judge the answer against the paper's evidence, not against your own knowledge of the topic.
A *wrong but existing* citation counts as a real problem even if the claim itself is true elsewhere in the paper.
""")

review_dirs = sorted(d for d in glob.glob(os.path.join(REVIEW_ROOT, "review_judge*")) if os.path.isdir(d)
                     and os.path.exists(os.path.join(d, "review_items.jsonl")))
if not review_dirs:
    st.info("No review folders found. Create one with:\n\n"
            "`python experiments/judge_validation/judge_rejection_review.py --results "
            "experiments/judge_validation/results_20papers_R3none.json --out experiments/judge_validation/review_judge_R3none`")
    st.stop()

c_sel, c_name = st.columns([3, 1])
review_dir = c_sel.selectbox("Review set", review_dirs, index=len(review_dirs) - 1)
labeler = c_name.text_input("Your name / initials", value=st.session_state.get("judge_labeler", ""), key="judge_labeler")
items_path = os.path.join(review_dir, "review_items.jsonl")
labels_path = os.path.join(review_dir, "labels.jsonl")

with open(items_path, encoding="utf-8") as f:
    items = [json.loads(line) for line in f if line.strip()]
labels = {}
if os.path.exists(labels_path):
    with open(labels_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                labels[rec["item_id"]] = rec

n_done = sum(1 for it in items if it["item_id"] in labels)
st.progress(n_done / len(items) if items else 0.0, text=f"{n_done} / {len(items)} labelled")
decided = [labels[it["item_id"]]["label"] for it in items if it["item_id"] in labels and labels[it["item_id"]]["label"] != "unsure"]
if decided:
    c = Counter(decided)
    with st.expander(f"📊 Judge precision so far ({len(decided)} decided labels)"):
        m1, m2, m3 = st.columns(3)
        m1.metric("Precision", f"{c['real'] / len(decided):.2f}", help="Share of the judge's issues that are real problems")
        m2.metric("Real problems", c["real"])
        m3.metric("False alarms", c["false_alarm"])
        by_type = Counter((next(i for i in items if i["item_id"] == k)["issue_type"], v["label"])
                          for k, v in labels.items() if v["label"] != "unsure" and any(i["item_id"] == k for i in items))
        st.caption("By issue type: " + ", ".join(f"{t} {l}: {n}" for (t, l), n in sorted(by_type.items())))

only_open = st.checkbox("Only unlabelled items", value=True)
pool = [it for it in items if not only_open or it["item_id"] not in labels]
if not pool:
    st.success("Nothing left to label. 🎉")
    st.stop()

pos = st.session_state.get("judge_pos", 0) % len(pool)
item = pool[pos]
n1, n2, n3 = st.columns([1, 4, 1])
if n1.button("◀ Previous"):
    st.session_state["judge_pos"] = (pos - 1) % len(pool)
    st.rerun()
n2.markdown(f"<div style='text-align:center'>Item {pos + 1} of {len(pool)} · <code>{item['item_id']}</code></div>",
            unsafe_allow_html=True)
if n3.button("Next ▶"):
    st.session_state["judge_pos"] = (pos + 1) % len(pool)
    st.rerun()

st.markdown(f"**Paper:** `{item['doc_id']}` · **Question:** {item['question']}")
st.markdown(f"#### Claim {item.get('claim_index')} of the answer")
st.info(item["claim"] or "(claim text not recorded)")
with st.expander("Full answer"):
    st.write(item["answer"])

st.markdown(f"#### The judge says: **{item['issue_type']}** ({ISSUE_HELP.get(item['issue_type'], '')})")
st.warning(item["explanation"])
if item.get("fix"):
    st.caption(f"Suggested fix: {item['fix']}")

st.markdown("#### Evidence (cited by the claim, and any evidence the fix names)")
for ev in item.get("evidence", []):
    if not ev.get("exists", True):
        st.error(f"`{ev['evidence_id']}` does not exist in the extraction. Closest valid IDs: "
                 f"{', '.join(ev.get('closest_valid_ids') or []) or 'none'}")
        continue
    with st.expander(f"`{ev['evidence_id']}` ({ev.get('modality')}, page {ev.get('page')})", expanded=True):
        st.text(ev.get("content", ""))

st.markdown("### Is the judge right?")
note = st.text_input("Note (optional)", key=f"note_{item['item_id']}")
current = labels.get(item["item_id"], {}).get("label")
if current:
    st.caption(f"Current label: **{LABELS[current]}** (by {labels[item['item_id']].get('labeler') or 'unknown'})")
cols = st.columns(3)
for col, (value, text) in zip(cols, LABELS.items()):
    if col.button(text, key=f"btn_{value}_{item['item_id']}", use_container_width=True):
        if not labeler.strip():
            st.warning("Enter your name or initials first, so labels from different people can be compared.")
        else:
            rec = {"item_id": item["item_id"], "issue_type": item["issue_type"], "label": value, "note": note,
                   "labeler": labeler.strip(), "timestamp": datetime.now().isoformat(timespec="seconds")}
            with open(labels_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            st.session_state["judge_pos"] = pos if only_open else (pos + 1) % len(pool)
            st.rerun()
