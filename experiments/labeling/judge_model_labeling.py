"""
Blind human check of the cases where the candidate evaluation judges disagree
(experiments/judge_models/compare_eval_judges.py). The models' verdicts stay hidden.

  correctness  question, gold answer, predicted answer -> is the predicted answer correct?
  image        claim + the original figure/table image -> does the image support the claim?
All disputed correctness items are shown; image items are a seeded sample (default 30).
Labels are appended to experiments/judge_models/human_labels.jsonl.

    streamlit run experiments/labeling/judge_model_labeling.py
"""
import json
import os
import random
import sys
from datetime import datetime

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

ITEMS = "experiments/judge_models/review_items.jsonl"
LABELS = "experiments/judge_models/human_labels.jsonl"
N_IMAGE = 30
CHOICES = {"correctness": {"correct": "Correct", "incorrect": "Incorrect", "unsure": "Can't tell"},
           "image": {"SUPPORTED": "Supported by the image", "CONTRADICTED": "Contradicted by the image",
                     "NOT_SHOWN": "Not shown in the image", "unsure": "Can't tell"}}

st.set_page_config(page_title="Evaluation judge check", layout="wide")
st.title("Evaluation judge check")
st.caption("Cases where the candidate judge models disagree. Decide yourself; the models' verdicts are hidden.")

items = [json.loads(l) for l in open(ITEMS, encoding="utf-8") if l.strip()]
corr = [it for it in items if it["task"] == "correctness"]
imgs = sorted([it for it in items if it["task"] == "image"], key=lambda it: it["id"])
random.Random(7).shuffle(imgs)
pool = corr + imgs[:N_IMAGE]
labels = {}
if os.path.exists(LABELS):
    for l in open(LABELS, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            labels[(r["task"], r["id"])] = r

done = sum(1 for it in pool if (it["task"], it["id"]) in labels)
st.progress(done / len(pool), text=f"{done} of {len(pool)} labelled ({len(corr)} answers, {min(N_IMAGE, len(imgs))} images)")
labeler = st.sidebar.text_input("Your initials", value=st.session_state.get("labeler", ""))
st.session_state["labeler"] = labeler
only_open = st.sidebar.checkbox("Show only unlabelled", value=True)
todo = [it for it in pool if not (only_open and (it["task"], it["id"]) in labels)] or pool
idx = st.sidebar.number_input("Item", min_value=1, max_value=len(todo), value=1) - 1
it = todo[idx]

if it["task"] == "correctness":
    st.subheader("Is the answer correct?")
    st.markdown(f"**Question:** {it['question']}")
    st.success(f"**Gold answer:** {it['gold']}")
    st.info(f"**Answer to judge:** {it['answer']}")
    st.caption("Correct = it gives the essential information of the gold answer; extra detail that does not "
               "contradict the gold answer is fine.")
else:
    st.subheader("Does the image support the claim?")
    st.info(f"**Claim:** {it['claim']}")
    from src.utils.vision import evidence_image
    mp = f"data/extracted_modalities/{it['doc']}/extracted_manifest.json"
    png = evidence_image(json.load(open(mp, encoding="utf-8")), mp, it["evidence_id"]) if os.path.exists(mp) else None
    if png:
        st.image(png, caption=f"{it['doc']} - {it['evidence_id']}")
    st.caption("Supported = the image shows what the claim states (rounding is fine). Contradicted = the image shows "
               "something incompatible. Not shown = the image does not show the claim's content.")

choice = st.radio("Your decision", list(CHOICES[it["task"]]), format_func=CHOICES[it["task"]].get, index=None,
                  key=f"c_{it['task']}_{it['id']}", horizontal=True)
note = st.text_input("Note (optional)", key=f"n_{it['task']}_{it['id']}")
if st.button("Save", disabled=choice is None):
    with open(LABELS, "a", encoding="utf-8") as f:
        f.write(json.dumps({"task": it["task"], "id": it["id"], "label": choice, "note": note,
                            "labeler": labeler, "timestamp": datetime.now().isoformat(timespec="seconds")}) + "\n")
    st.rerun()
