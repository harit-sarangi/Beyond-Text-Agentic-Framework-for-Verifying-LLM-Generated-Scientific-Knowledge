"""Glossary: every term the pages use, in one place, with the same words as the info icons (ui/glossary.py)."""
import streamlit as st

from ui import kit
from ui.glossary import GLOSSARY

kit.header("Glossary", "Every term the pages use, with the same words as the info icons.", eyebrow="Look up a term")

MODELS = {"vision_model", "reasoning_model", "auditor_model", "answer_judge_model", "visual_support_model", "cmci_model"}
DATASETS = {"orkg", "docbench", "vectara", "vectara_noq", "own"}
ORDER = ["Reading the numbers", "Measure families", "Reference-based", "Reference-free", "Abstention",
         "How the system worked", "Reference-based · baselines", "Reference-free · baselines", "Cost",
         "Run settings", "Models", "Datasets"]


def group_of(key, entry):
    if entry.get("group"):
        return entry["group"]
    return "Models" if key in MODELS else ("Datasets" if key in DATASETS else "Run settings")


find = st.text_input("Find a term", placeholder="e.g. faithfulness, CMCI, judge", label_visibility="collapsed").strip().lower()
groups = {}
for key, e in GLOSSARY.items():
    text = " ".join([e.get("term", ""), e.get("short", ""), e.get("long", "")]).lower()
    if not find or find in text:
        groups.setdefault(group_of(key, e), []).append(e)
if not groups:
    st.info("No term matches.", icon=":material/search_off:")
for g in sorted(groups, key=lambda x: ORDER.index(x) if x in ORDER else len(ORDER)):
    st.subheader(g, anchor=False)
    for e in groups[g]:
        with st.container(border=True):
            st.markdown(f"**{e['term']}**")
            st.write(e.get("short", ""))
            if e.get("long"):
                st.caption(e["long"])
