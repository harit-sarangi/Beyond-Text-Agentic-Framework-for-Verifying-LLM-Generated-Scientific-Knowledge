"""
Stage 3, hybrid reasoner: cheap batch answering where it suffices, tool-using agent where it pays off.

Two variants (CLI --reasoner hybrid | routed):

hybrid  1. All questions in one batch prompt (ReasoningAgent: broad shared context, cheapest).
        2. Questions the batch pass declares unanswerable (answerable == false) or leaves without an
           answer are escalated to the agentic reasoner (tools: page text, sections, counts, search).
routed  1. Each question is routed by its wording BEFORE answering (route_question): questions about
           the document as a whole (counts, pages, words, authors, institutions, sections, references,
           first sentence of a page) and questions about a specific figure go to the agent; all others
           to the batch prompt.
        2. As in hybrid, batch answers declared unanswerable are escalated to the agent.
Both    3. Judge retries (feedback from Stage 4) are answered by the agent, with the judge's feedback.

Evidence (dev set, 2026-10-08/12): the agent gained 7 DocBench questions over batch — 5 document-level
(word/term counts, institutions, last reference, ConceptNet via page text) and 2 figure questions
(question-specific context) — and lost 1–2 text/table questions; on ORKG/Vectara it was not better and
its answers were less well cited. "hybrid" recovered only 2 of the 7 gains because most of them were
answered (wrongly) by the batch pass instead of declared unanswerable. Each response records its path
("route": batch | agent | escalated | retry).
"""
import re

from src.stage3_reasoning.agentic_reasoner import AgenticReasoner
from src.stage3_reasoning.reasoning_agent import ReasoningAgent

# Questions about the document as a whole: retrieval of a few passages cannot answer them
_DOCUMENT_LEVEL = re.compile(
    r"\bhow\s+many\s+(?:times|pages|words|authors|institutions|affiliations|references|citations|footnotes|"
    r"figures|tables|sections|equations|datasets|appendi)"
    r"|\b(?:number|count)\s+of\s+(?:pages|words|authors|institutions|references|footnotes|figures|tables|sections)"
    r"|\b(?:first|last|second|final)\s+(?:sentence|paragraph|reference|author|word)\b"
    r"|\bon\s+(?:which|what)\s+page\b|\bpage\s+\d+\b"
    r"|\b(?:section|subsection|appendix)\s+\d+(?:\.\d+)*\b"
    r"|\bmention(?:s|ed)?\b.*\b(?:times|often)\b|\bhow\s+often\b"
    r"|\b(?:title|authors?|affiliations?|institutions?|venue|published|conference|journal)\b.*\b(?:paper|document)\b"
    r"|\bmost\s+(?:common|frequent)\s+(?:abbreviation|word|term)\b",
    re.IGNORECASE)
# Questions about a specific figure: the agent's question-specific context (figure descriptions) helps
_FIGURE = re.compile(r"\b(?:figure|fig\.?)\s*\d+", re.IGNORECASE)


def route_question(question: str) -> str:
    """'agent' for document-level and figure-specific questions, else 'batch'."""
    q = question or ""
    if _DOCUMENT_LEVEL.search(q) or _FIGURE.search(q):
        return "agent"
    return "batch"


class HybridReasoner:
    def __init__(self, model_name: str = None, max_tool_calls: int = 4, route_by_question: bool = False,
                 see_evidence: bool = True):
        self.batch = ReasoningAgent(model_name=model_name)
        self.agent = AgenticReasoner(model_name=self.batch.model_name, max_tool_calls=max_tool_calls,
                                     see_evidence=see_evidence)
        self.model_name = self.batch.model_name
        self.route_by_question = route_by_question
        self.mode = "routed" if route_by_question else "hybrid"

    @staticmethod
    def _needs_agent(r: dict) -> bool:
        return r.get("answerable") is False or not str(r.get("answer") or "").strip()

    @staticmethod
    def _add_usage(total: dict, usage: dict):
        for k, v in (usage or {}).items():
            total[k] = total.get(k, 0) + v

    def run_multi_query(self, queries: list, manifest_path: str, feedback: dict = None) -> dict:
        if feedback:  # judge retry: the failed questions go to the tool-using agent
            out = self.agent.run_multi_query(queries, manifest_path, feedback=feedback)
            for r in out["batch_responses"]:
                r["route"] = "retry"
            # an empty retry answer is dropped, so the previous answer is kept (pipeline merge)
            out["batch_responses"] = [r for r in out["batch_responses"] if str(r.get("answer") or "").strip()]
            out["reasoner"] = self.mode
            return out

        if self.route_by_question:
            to_agent = [q for q in queries if q.get("route") == "agent"
                        or route_question(q.get("question", "")) == "agent"]
        else:
            to_agent = []
        agent_ids = {q.get("query_id") for q in to_agent}
        to_batch = [q for q in queries if q.get("query_id") not in agent_ids]

        by_id, usage, first = {}, {}, {}
        if to_batch:
            first = self.batch.run_multi_query(to_batch, manifest_path)
            for r in first.get("batch_responses", []) or []:
                r["route"] = "batch"
                by_id[r.get("query_id")] = r
            self._add_usage(usage, first.get("usage"))
        escalate = [q for q in to_batch if q.get("query_id") not in by_id or self._needs_agent(by_id[q.get("query_id")])]

        agent_qs = to_agent + escalate
        if agent_qs:
            print(f"    [Stage 3] {self.mode}: {len(to_agent)} routed + {len(escalate)} escalated of "
                  f"{len(queries)} question(s) to the tool-using agent")
            second = self.agent.run_multi_query(agent_qs, manifest_path)
            for r in second["batch_responses"]:
                qid = r.get("query_id")
                if not str(r.get("answer") or "").strip() and qid in by_id:
                    continue                          # empty escalation: keep the batch answer
                r["route"] = "agent" if qid in agent_ids else "escalated"
                if qid in by_id:
                    r["batch_answer"] = by_id[qid].get("answer", "")
                by_id[qid] = r
            self._add_usage(usage, second.get("usage"))
            if not first:
                first = {k: v for k, v in second.items() if k != "batch_responses"}

        ordered = [by_id[q.get("query_id")] for q in queries if q.get("query_id") in by_id]
        return {**first, "queries": queries, "batch_responses": ordered, "usage": usage, "reasoner": self.mode,
                "routed": sorted(agent_ids), "escalated": [q.get("query_id") for q in escalate]}
