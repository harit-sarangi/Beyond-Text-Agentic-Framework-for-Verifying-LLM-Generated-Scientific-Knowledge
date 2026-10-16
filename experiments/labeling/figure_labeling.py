"""
Blind human check of figure descriptions (which vision model describes scientific figures correctly).

One figure per screen with its descriptions from several models, shown as A/B/C in a random order per
figure; the model names stay hidden until the figure is labelled. Labels are appended to labels.jsonl
next to the review items (written by experiments/figure_models/compare_vision_models.py).

    streamlit run experiments/labeling/figure_labeling.py
"""
import json
import os
import random
from datetime import datetime

import streamlit as st

REVIEW_DIR = os.path.join("experiments", "figure_models", "review")
ITEMS = os.path.join(REVIEW_DIR, "review_items.jsonl")
LABELS = os.path.join(REVIEW_DIR, "labels.jsonl")
CHOICES = {"correct": "Correct", "partly": "Partly correct / incomplete", "wrong": "Wrong (misreads the figure)"}

st.set_page_config(page_title="Figure description check", layout="wide")
st.title("Figure description check")
st.caption("For each description: does it state what the figure actually shows? Values that cannot be read "
           "in the figure but are given anyway count as wrong. The models are hidden until you save.")

if not os.path.exists(ITEMS):
    st.error(f"No review items at {ITEMS}. Run experiments/figure_models/compare_vision_models.py first.")
    st.stop()

items = [json.loads(l) for l in open(ITEMS, encoding="utf-8") if l.strip()]
by_fig = {}
for it in items:
    by_fig.setdefault(it["figure"], []).append(it)
figures = sorted(by_fig)
labels = {}
if os.path.exists(LABELS):
    for l in open(LABELS, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            labels[r["item_id"]] = r

done = [f for f in figures if all(it["item_id"] in labels for it in by_fig[f])]
st.progress(len(done) / max(len(figures), 1), text=f"{len(done)} of {len(figures)} figures labelled")
labeler = st.sidebar.text_input("Your initials", value=st.session_state.get("labeler", ""))
st.session_state["labeler"] = labeler
only_open = st.sidebar.checkbox("Show only unlabelled figures", value=True)
pool = [f for f in figures if not (only_open and f in done)] or figures
idx = st.sidebar.number_input("Figure", min_value=1, max_value=len(pool), value=1, step=1) - 1
fig = pool[idx]
group = sorted(by_fig[fig], key=lambda it: it["item_id"])
random.Random(fig).shuffle(group)             # stable per-figure order, independent of the model

first = group[0]
left, right = st.columns([1, 1])
with left:
    st.subheader(fig.split("::")[-1])
    st.caption(first["doc_id"])
    if os.path.exists(first["image_path"]):
        st.image(first["image_path"], use_container_width=True)
    st.markdown(f"**Caption:** {first['caption'] or '(none)'}")
with right:
    choices = {}
    for letter, it in zip("ABCDEFG", group):
        d = it["description"]
        st.markdown(f"#### Description {letter}")
        st.markdown(f"**Type:** {d.get('figure_type', '')}  \n**Labels:** {', '.join(map(str, d.get('chart_labels') or []))}")
        st.markdown(f"**Summary:** {d.get('key_trend', '')}")
        if d.get("numerical_data"):
            st.markdown("**Values:** " + "; ".join(map(str, d["numerical_data"]))[:1200])
        prev = labels.get(it["item_id"], {}).get("label")
        choices[it["item_id"]] = st.radio(f"Description {letter}", list(CHOICES), format_func=CHOICES.get,
                                          index=list(CHOICES).index(prev) if prev in CHOICES else None,
                                          key=f"r_{it['item_id']}", horizontal=True)
        st.divider()
    note = st.text_input("Note (optional)", key=f"n_{fig}")
    if st.button("Save labels for this figure", type="primary", disabled=not labeler or None in choices.values()):
        with open(LABELS, "a", encoding="utf-8") as fh:
            for item_id, lab in choices.items():
                fh.write(json.dumps({"item_id": item_id, "figure": fig, "label": lab, "note": note,
                                     "labeler": labeler, "timestamp": datetime.now().isoformat(timespec="seconds")}) + "\n")
        st.success("Saved. Models: " + ", ".join(f"{l} = {it['model']}" for l, it in zip("ABCDEFG", group)))

if done:
    st.sidebar.markdown("### Results so far")
    tally = {}
    for it in items:
        if it["item_id"] in labels:
            t = tally.setdefault(it["model"], {"correct": 0, "partly": 0, "wrong": 0})
            t[labels[it["item_id"]]["label"]] += 1
    for model, t in sorted(tally.items()):
        n = sum(t.values())
        st.sidebar.markdown(f"**{model}**: {t['correct']}/{n} correct, {t['partly']} partly, {t['wrong']} wrong")
