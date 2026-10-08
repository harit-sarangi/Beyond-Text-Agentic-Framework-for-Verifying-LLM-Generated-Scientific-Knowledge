"""Page 7: CMCI Labeling - human ground truth for validating the Cross-Modal Conflict Index.

Loads a review folder produced by experiments/cmci_validation/real_data_review.py and lets a
human label each item. Labels go to <review folder>/labels.jsonl (one line per labelling
action; the latest label per item_id counts), so the review file itself is never modified.
"""
import glob
import json
import os
import sys
from datetime import datetime

import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

st.set_page_config(page_title="CMCI Labeling", page_icon="🏷️", layout="wide")

from src.utils.ui_common import render_sidebar_status  # noqa: E402
render_sidebar_status()

REVIEW_ROOT = "experiments/cmci_validation"
EXTRACTED_DIR = "data/extracted_modalities"
HUMAN_LABELS = {"conflict": "Real conflict", "no_conflict": "Not a conflict", "unsure": "Can't tell"}

st.title("🏷️ CMCI Labeling")
st.caption("Human ground truth for validating the Cross-Modal Conflict Index (thesis experiment E3, real-data part)")

with st.expander("📖 Labelling guide: read before you start", expanded=False):
    st.markdown("""
**Question for each item:** do two pieces of evidence from *different modalities* make **incompatible statements
about the same thing**?

- **Real conflict:** same quantity, entity or relation under the **same condition**, but incompatible values,
  trends or winners. *Text: "latency stays below 1 ms under high load" vs figure: "latency reaches 58 ms under high load".*
- **Not a conflict:**
  - different settings, conditions, subsets, time windows or figures (*scope difference*);
  - one piece just doesn't mention the detail, e.g. a short caption (*coverage difference*);
  - rounding or formatting differences of the same value;
  - both pieces agree.
- **Can't tell:** the evidence is too fragmentary to decide (e.g. a broken table extraction).

Judge the **evidence**, not whether the answer is correct. Label **before** looking at the system's verdict;
the verdict is hidden by default so it doesn't bias you.
""")

review_dirs = sorted(d for d in glob.glob(os.path.join(REVIEW_ROOT, "review*")) if os.path.isdir(d)
                     and os.path.exists(os.path.join(d, "review_items.jsonl")))
if not review_dirs:
    st.info("No review folders found. Create one with:\n\n"
            "`python experiments/cmci_validation/real_data_review.py --run reports/Stage_2_Reports/<run> --adjudicate --out experiments/cmci_validation/review_v21`")
    st.stop()

c_sel, c_name = st.columns([3, 1])
review_dir = c_sel.selectbox("Review set", review_dirs, index=len(review_dirs) - 1)
labeler = c_name.text_input("Your name / initials", value=st.session_state.get("cmci_labeler", ""), key="cmci_labeler")

items_path = os.path.join(review_dir, "review_items.jsonl")
labels_path = os.path.join(review_dir, "labels.jsonl")


def load_items(path):
    with open(path, encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    for idx, it in enumerate(items):  # older review files have no item_id
        it.setdefault("item_id", f"{it.get('doc_id')}::{it.get('query_id')}::{idx}")
    return items


def load_labels(path):
    latest = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    latest[rec["item_id"]] = rec
    return latest


def save_label(item, label, note):
    rec = {"item_id": item["item_id"], "kind": item.get("kind"), "label": label, "note": note,
           "labeler": labeler.strip(), "timestamp": datetime.now().isoformat(timespec="seconds")}
    with open(labels_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


@st.cache_data(show_spinner=False)
def asset_lookup(doc_id):
    """asset_id -> displayable file (figure image or table screenshot) for a document."""
    manifest_path = os.path.join(EXTRACTED_DIR, doc_id, "extracted_manifest.json")
    out = {}
    if not os.path.exists(manifest_path):
        return out
    with open(manifest_path, encoding="utf-8") as f:
        mods = json.load(f).get("modalities", {})
    doc_dir = os.path.join(EXTRACTED_DIR, doc_id)
    for kind, key, sub in (("images", "image_path", "images"), ("tables", "screenshot_path", "tables")):
        for a in mods.get(kind, []):
            raw = (a.get(key) or "").replace("\\", "/")
            for cand in (raw, os.path.join(doc_dir, sub, os.path.basename(raw))):
                if raw and os.path.exists(cand):
                    out[a["id"]] = cand
                    break
    return out


def system_says_conflict(item):
    if item.get("kind") in ("flagged_pair", "v2_flagged_pair"):
        return item["detail"].get("status", "CONFLICT") == "CONFLICT"
    return False  # consistent_query: the system found no conflict


def render_evidence(doc_id, modality, side):
    asset_id = side.get("asset_id", "")
    st.markdown(f"**{modality.upper()}** `{asset_id or 'id not recorded'}`")
    path = asset_lookup(doc_id).get(asset_id) if asset_id else None
    if path:
        st.image(path, use_container_width=True)
    st.text_area("Extracted text", side.get("evidence", ""), height=180, disabled=True,
                 key=f"ev_{doc_id}_{asset_id}_{modality}_{id(side)}", label_visibility="collapsed")


items = load_items(items_path)
labels = load_labels(labels_path)

# ---- Progress and agreement ----
n_done = sum(1 for it in items if it["item_id"] in labels)
st.progress(n_done / len(items) if items else 0.0, text=f"{n_done} / {len(items)} labelled")

decided = [(system_says_conflict(it), labels[it["item_id"]]["label"]) for it in items
           if it["item_id"] in labels and labels[it["item_id"]]["label"] != "unsure"]
if decided:
    tp = sum(1 for s, h in decided if s and h == "conflict")
    fp = sum(1 for s, h in decided if s and h == "no_conflict")
    fn = sum(1 for s, h in decided if not s and h == "conflict")
    tn = sum(1 for s, h in decided if not s and h == "no_conflict")
    with st.expander(f"📊 System vs. human so far ({len(decided)} decided labels)"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Precision", f"{tp / (tp + fp):.2f}" if tp + fp else "—", help="Of items the system calls conflict, share humans agree with")
        c2.metric("Recall (in sample)", f"{tp / (tp + fn):.2f}" if tp + fn else "—", help="Of human-labelled conflicts in this sample, share the system caught")
        c3.metric("Agreement", f"{(tp + tn) / len(decided):.2f}")
        c4.metric("Human conflicts", tp + fn)
        st.caption(f"TP={tp} FP={fp} FN={fn} TN={tn}. 'System' = CMCI's final status for the item "
                   "(confirmed conflict for flagged pairs; no conflict for consistent queries).")

# ---- Item selection ----
f1, f2 = st.columns([1, 1])
only_open = f1.checkbox("Only unlabelled items", value=True)
kind_filter = f2.selectbox("Item type", ["all", "flagged pairs", "consistent queries"])
pool = [it for it in items
        if (not only_open or it["item_id"] not in labels)
        and (kind_filter == "all"
             or (kind_filter == "flagged pairs" and "pair" in it.get("kind", ""))
             or (kind_filter == "consistent queries" and "query" in it.get("kind", "")))]
if not pool:
    st.success("Nothing left to label with these filters. 🎉")
    st.stop()

pos = st.session_state.get("cmci_pos", 0) % len(pool)
item = pool[pos]
nav1, nav2, nav3 = st.columns([1, 4, 1])
if nav1.button("◀ Previous"):
    st.session_state["cmci_pos"] = (pos - 1) % len(pool)
    st.rerun()
nav2.markdown(f"<div style='text-align:center'>Item {pos + 1} of {len(pool)} · <code>{item['item_id']}</code></div>",
              unsafe_allow_html=True)
if nav3.button("Next ▶"):
    st.session_state["cmci_pos"] = (pos + 1) % len(pool)
    st.rerun()

st.markdown(f"**Paper:** `{item['doc_id']}` · **Question:** {item.get('question') or item['query_id']}")

if "pair" in item.get("kind", ""):
    d = item["detail"]
    st.markdown("#### Claim from the answer")
    st.info(d.get("claim", ""))
    sides = [k for k, v in d.items() if isinstance(v, dict) and "evidence" in v]
    cols = st.columns(len(sides) or 1)
    for col, mod in zip(cols, sides):
        with col:
            render_evidence(item["doc_id"], mod, d[mod])
    prompt = "Do these two pieces of evidence conflict about the claim?"
else:
    st.markdown("#### Answer")
    st.info(item.get("answer", ""))
    st.markdown("#### Cited evidence by modality")
    for mod, evs in item.get("evidence_by_modality", {}).items():
        with st.expander(f"{mod.upper()} ({len(evs)} cited)", expanded=True):
            for ev in evs:
                render_evidence(item["doc_id"], mod, ev)
    prompt = "Do any two modalities in this evidence conflict about a claim in the answer?"

st.markdown(f"### {prompt}")
note = st.text_input("Note (optional)", key=f"note_{item['item_id']}")
current = labels.get(item["item_id"], {}).get("label")
if current:
    st.caption(f"Current label: **{HUMAN_LABELS[current]}** (by {labels[item['item_id']].get('labeler') or 'unknown'})")

b1, b2, b3 = st.columns(3)
for col, (value, text) in zip((b1, b2, b3), HUMAN_LABELS.items()):
    if col.button(text, key=f"btn_{value}_{item['item_id']}", use_container_width=True,
                  type="primary" if value == "conflict" else "secondary"):
        if not labeler.strip():
            st.warning("Enter your name or initials first, so labels from different people can be compared.")
        else:
            save_label(item, value, note)
            if only_open:
                st.session_state["cmci_pos"] = pos  # the labelled item drops out of the pool
            else:
                st.session_state["cmci_pos"] = (pos + 1) % len(pool)
            st.rerun()

with st.expander("🔒 Show the system's verdict (only after you have labelled)"):
    if "pair" in item.get("kind", ""):
        d = item["detail"]
        st.write({"final status": d.get("status"), "NLI conflict probability": d.get("nli_conflict_probability", d.get("conflict_probability")),
                  "judge": d.get("adjudication", "no adjudication (CMCI v2)")})
    else:
        st.write({"CMCI status": item.get("v2_status"), "CMCI score": item.get("v2_score")})
