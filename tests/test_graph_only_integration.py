"""Full integration test with the existing offline fixtures; no provider calls."""
from rdflib import URIRef
from test_pipeline import toy, HashEmbedder, MockLLM
from app.config import Settings
from app.knowledge_graph.graph_builder import GraphStore
from app.indexing.vector_store import make_vectors, index_identity, MemoryConceptIndex
from app.pipeline import LegalGraphRAG

def test_graph_only_end_to_end_and_cache_reuse(tmp_path,monkeypatch):
    g,p,u=toy(tmp_path);hybrid=Settings(index_backend="memory")
    graph_only=hybrid.model_copy(update={"evidence_ranking_mode":"graph_only"})
    st=GraphStore(g,p,hybrid);em=HashEmbedder();vs=make_vectors(st,em)
    assert index_identity(st,hybrid,em.name)==index_identity(st,graph_only,em.name)
    # No source embeddings even exist in this inference test. Concept/edge vectors remain.
    vs={k:v for k,v in vs.items() if not k.startswith("evidence:")}
    def forbidden(*args,**kwargs):raise AssertionError("Graph-only called source-text scoring")
    monkeypatch.setattr("app.retrieval.evidence_retrieval.cosine",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_ranking.cosine",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_ranking.bm25_scores",forbidden)
    model=LegalGraphRAG(graph_only,st,MemoryConceptIndex(st,vs),vs,em,MockLLM())
    result=model.ask("Can qualified applicants receive a grant?",True)
    ret=result["retrieval"]
    assert ret["evidence_ranking_mode"]=="graph_only"
    assert result["claims"] and result["citations"]
    assert all(c["paths"] and c["source_uri"]!=u("p3") for c in result["citations"])
    assert all(c["paths"] and c["evidence"]["source_uri"]!=u("p3") for c in ret["candidate_pool"])
    for c in ret["candidate_pool"]:
        for path in c["paths"]:
            assert path["steps"]
            for step in path["steps"]:
                assert (URIRef(step["subject"]),URIRef(step["predicate"]),URIRef(step["object"])) in g
