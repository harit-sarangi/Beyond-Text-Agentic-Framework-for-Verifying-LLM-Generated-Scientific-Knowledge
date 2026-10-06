"""Per-question retrieval: every question's own best passage reaches the reasoner context,
even when one question is about a niche topic that a blended query would drown out."""
from src.utils.vector_store import DocumentVectorStore


def test_each_question_gets_its_own_best_passage():
    common = [{"id": f"txt_p1_b{i}", "page": 1, "content": f"Transformer language models achieve strong accuracy on benchmark {i}."}
              for i in range(30)]
    niche = {"id": "txt_p9_b99", "page": 9, "content": "The soil samples were dried at 105 degrees Celsius for 24 hours."}
    manifest = {"doc_id": "d", "modalities": {"text": common + [niche], "tables": [], "images": []}}
    questions = [f"How accurate are transformer language models on benchmark {i}?" for i in range(9)]
    questions.append("At what temperature were the soil samples dried?")
    ids = {item["id"] for item in DocumentVectorStore(manifest).retrieve(questions, top_k=10)}
    assert "txt_p9_b99" in ids
