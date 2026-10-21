"""Dataset adapters (convert a benchmark into the common question format) and dataset naming for reports."""
from .vectara_adapter import VectaraAdapter

__all__ = ["VectaraAdapter", "dataset_of"]


# one name per dataset in reports, whichever way its question file spells it
_ALIASES = {"orkg_empire": "orkg"}


def dataset_of(doc_id: str, summary: dict = None, other: str = "other") -> str:
    """Dataset name for grouping results: the "dataset" a paper's questions name (recorded in its
    eval_summary.json), else the paper-ID convention of the three development datasets (runs before
    Oct 21 and question files without the field), else `other`. Reporting only, never used for scoring."""
    if summary and summary.get("dataset"):
        name = str(summary["dataset"])
        return _ALIASES.get(name, name)
    doc_id = doc_id or ""
    return "docbench" if doc_id.startswith("docbench_") else "orkg" if doc_id.startswith("orkg_") else other
