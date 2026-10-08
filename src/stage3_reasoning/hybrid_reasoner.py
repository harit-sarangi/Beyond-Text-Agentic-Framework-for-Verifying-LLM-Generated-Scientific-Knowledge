"""
Stage 3, hybrid reasoner: cheap batch answering first, tool-using agent only where needed.

  1. All questions are answered in one batch prompt (ReasoningAgent: broad shared context, cheapest).
  2. Escalation to the agentic reasoner (AgenticReasoner, tools) for the questions the batch pass
     declares unanswerable (answerable == false) or leaves without an answer: the agent checks with
     tools (page text, section list, counts, search) whether the document really lacks the answer.
  3. Judge retries (feedback from Stage 4): the failed questions are answered again by the agent,
     with the judge's feedback.

Dev comparison (2026-10-08, no judge): agentic alone +7.8 points on DocBench at ~4x the reasoning
cost, but worse on ORKG; the batch pass declared 15 "not found" for 8 truly unanswerable questions.
Each response records which path produced it ("route": batch | escalated | retry).
"""
from src.stage3_reasoning.agentic_reasoner import AgenticReasoner
from src.stage3_reasoning.reasoning_agent import ReasoningAgent


class HybridReasoner:
    def __init__(self, model_name: str = None, max_tool_calls: int = 4):
        self.batch = ReasoningAgent(model_name=model_name)
        self.agent = AgenticReasoner(model_name=self.batch.model_name, max_tool_calls=max_tool_calls)
        self.model_name = self.batch.model_name
        self.mode = "hybrid"

    @staticmethod
    def _needs_agent(r: dict) -> bool:
        return r.get("answerable") is False or not str(r.get("answer") or "").strip()

    def run_multi_query(self, queries: list, manifest_path: str, feedback: dict = None) -> dict:
        if feedback:  # judge retry: the failed questions go to the tool-using agent
            out = self.agent.run_multi_query(queries, manifest_path, feedback=feedback)
            for r in out["batch_responses"]:
                r["route"] = "retry"
            out["reasoner"] = "hybrid"
            return out

        first = self.batch.run_multi_query(queries, manifest_path)
        responses = first.get("batch_responses", []) or []
        for r in responses:
            r["route"] = "batch"
        by_id = {r.get("query_id"): r for r in responses}
        escalate = [q for q in queries if q.get("query_id") not in by_id or self._needs_agent(by_id[q.get("query_id")])]
        usage = dict(first.get("usage") or {})
        if escalate:
            print(f"    [Stage 3] Hybrid: escalating {len(escalate)}/{len(queries)} question(s) to the tool-using agent")
            second = self.agent.run_multi_query(escalate, manifest_path)
            for r in second["batch_responses"]:
                r["route"] = "escalated"
                r["batch_answer"] = (by_id.get(r.get("query_id")) or {}).get("answer", "")
                by_id[r.get("query_id")] = r
            for k, v in (second.get("usage") or {}).items():
                usage[k] = usage.get(k, 0) + v
        ordered = [by_id[q.get("query_id")] for q in queries if q.get("query_id") in by_id]
        return {**first, "batch_responses": ordered, "usage": usage, "reasoner": "hybrid",
                "escalated": [q.get("query_id") for q in escalate]}
