"""Offline tests for treatment isolation; no real API calls."""
from pathlib import Path
from types import SimpleNamespace
from rdflib import Literal, URIRef, RDFS, SKOS
from app.config import Settings
from app.knowledge_graph.graph_builder import GraphStore
from app.indexing.vector_store import MemoryConceptIndex, make_vectors
from evaluation.semantic_enrichment_ablation import (
    ARMS, concept_index_view, ablated_index_id, ablated_vectors, run_pair, summarize,
)
from test_pipeline import toy, HashEmbedder, MockLLM


class CountingEmbedder(HashEmbedder):
    def __init__(self):
        self.batches = []
    def embed(self, texts):
        self.batches.append(list(texts))
        return super().embed(texts)


def setup_case(tmp_path):
    graph, profile, u = toy(tmp_path)
    # Alias sorted before primary label exercises display-name leakage
    # through a neighbouring edge's descriptor.
    graph.add((URIRef(u("rule1")), SKOS.altLabel, Literal("Aardvark alias")))
    graph.add((URIRef(u("rule1")), RDFS.comment, Literal("Description must stay")))
    s = Settings(_env_file=None, index_backend="memory", evidence_ranking_mode="graph_only",
                 semantic_traversal_enabled=True, paired_semantic_ablation=False)
    st = GraphStore(graph, profile, s)
    return st, s, u


def test_concept_index_isolation_and_selective_embeddings(tmp_path):
    st, _, u = setup_case(tmp_path)
    original = set(st.rdf)
    view, audit = concept_index_view(st)
    assert set(st.rdf) == original
    assert view.rdf is st.rdf
    assert view.edges is st.edges and view.sources is st.sources and view.evidence is st.evidence
    assert view.profile is st.profile and set(view.descriptors) == set(st.descriptors)
    assert audit["removed_alternative_label_assertions"] == 2
    assert audit["concepts_with_alternative_labels"] == 1
    assert "Aardvark alias" in st.descriptors[u("rule1")]
    assert "Aardvark alias" in st.descriptors[u("e1")]
    assert all("Aardvark alias" not in text for text in view.descriptors.values())
    assert "Description must stay" in view.descriptors[u("rule1")]
    emb = CountingEmbedder()
    base = make_vectors(st, emb)
    iid = ablated_index_id("base", view)
    assert iid != "base"
    p = tmp_path / "vectors.json"
    cut, hit, n = ablated_vectors(st, view, base, emb, p, iid)
    assert not hit and n == len(emb.batches[-1])
    assert set(base) == set(cut)
    assert cut["concept:" + u("rule1")] != base["concept:" + u("rule1")]
    assert all(v == cut[k] for k, v in base.items() if not k.startswith("concept:"))
    assert all(not text.startswith("concept:") for text in emb.batches[-1])
    calls = len(emb.batches)
    cached, hit, n = ablated_vectors(st, view, base, emb, p, iid)
    assert hit and n == 0 and len(emb.batches) == calls and cached == cut


class MockJudge:
    def generate_structured(self, **kwargs):
        excerpt = "Qualified applicants may receive a grant"
        return SimpleNamespace(data={"facts": [{"fact_id": 1, "present": True,
            "answer_excerpts": [excerpt], "reason": "test"}], "material_error": False,
            "faithful": True, "correct_abstention": False, "reason": "test"})


def test_full_pair_uses_one_plan_one_query_embedding_and_real_paths(tmp_path):
    st, s, u = setup_case(tmp_path)
    view, _ = concept_index_view(st)
    embed = CountingEmbedder()
    base = make_vectors(st, embed)
    cut, _, _ = ablated_vectors(st, view, base, embed, tmp_path / "ablation.json", "test-id")
    indices = {ARMS[0]: MemoryConceptIndex(st, base), ARMS[1]: MemoryConceptIndex(view, cut)}
    calls = len(embed.batches)
    llm = MockLLM()
    q = {"id": "q1", "question": "Can qualified applicants receive a grant?",
         "expected_status": "answerable", "required_source_groups": [[u("p1")]],
         "required_facts": ["Qualified applicants may receive a grant."]}
    pair = run_pair(q, st, s, indices, base, llm, embed, MockJudge(), tuple(reversed(ARMS)))
    assert len(embed.batches) == calls + 1
    assert llm.stages.count("adaptive_legal_query") == 1
    for arm in ARMS:
        row = pair["arms"][arm]
        assert "error" not in row, row
        assert row["result"]["retrieval"]["plan"] == pair["shared"]["plan"]
        assert row["graph_provenance_valid"]
        assert row["judge"]["correct"]
        assert row["result"]["retrieval"]["evidence_ranking_mode"] == "graph_only"
        assert row["result"]["retrieval"]["semantic_traversal_enabled"]
    assert summarize([pair])["strict_answer_outcomes_including_errors"]["both_correct"] == 1


def test_errors_do_not_disappear_from_answer_accuracy(tmp_path):
    st, s, u = setup_case(tmp_path)
    # Both arms fail before retrieval; the aggregate must still include the question.
    class Failed:
        def generate_structured(self, **kwargs):
            raise RuntimeError("simulated planner failure")
    pair = run_pair({"id": "q", "question": "Test question"}, st, s, {}, {}, Failed(), None, None)
    summary = summarize([pair])
    assert summary["attempted_pairs"] == 1 and summary["completed_qa_pairs"] == 0
    assert all(summary["per_arm"][arm]["judge_correct"] == 0 for arm in ARMS)
    assert summary["strict_answer_outcomes_including_errors"]["both_not_correct"] == 1
