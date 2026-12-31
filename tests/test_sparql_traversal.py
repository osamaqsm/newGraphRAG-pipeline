"""Offline execution tests: real RDFLib SPARQL, no external models or index."""
from rdflib import BNode, RDF, RDFS, URIRef
import pytest
from test_pipeline import toy, HashEmbedder, MockLLM, ROOT
from app.config import Settings
from app.knowledge_graph.graph_builder import GraphStore
from app.knowledge_graph.rdf_loader import load_rdf, ident
from app.knowledge_graph.ontology_profiler import read_profile
from app.indexing.vector_store import make_vectors, MemoryConceptIndex, index_identity
from app.pipeline import LegalGraphRAG
from app.retrieval.graph_traversal import graph_search
from app.retrieval.dependency_expansion import expand_dependencies
from app.retrieval.evidence_retrieval import discover_evidence
from app.retrieval.sparql_traversal import SparqlTraversalView, diverse_frontier
from app.knowledge_graph.models import Path
from evaluation.provenance import validate_paths

CATS=("semantic_edges","dependencies","anchors","children","parents","references")


def settings(**kw):
    return Settings(index_backend="memory",evidence_ranking_mode="graph_only",**kw)


def test_backend_default_and_cache_identity(tmp_path):
    g,p,u=toy(tmp_path)
    s=settings();st=GraphStore(g,p,s)
    assert s.traversal_backend=="python"
    assert s.model_copy(update={"traversal_backend":"sparql"}).traversal_backend=="sparql"
    assert index_identity(st,s,"hash")==index_identity(st,s.model_copy(update={"traversal_backend":"sparql"}),"hash")


@pytest.mark.parametrize("renamed",[False,True])
def test_real_queries_match_all_existing_adjacency_roles(tmp_path,renamed):
    g,p,u=toy(tmp_path,namespace="https://different.test/" if renamed else "https://opaque.test/",
              names=["Q9","Z8","Y7","X6","W5","r6","t7","n8","m9","p0","q1","s2"] if renamed else None)
    st=GraphStore(g,p,settings())
    sv=SparqlTraversalView(st,adaptive=False)
    sv.prefetch(st.nodes)
    for node in st.nodes:
        for cat in CATS:
            assert getattr(sv,cat)[node]==getattr(st,cat)[node],(node,cat)
    assert sv.query_count>0 and sv.result_rows>0
    calls=sv.query_count
    sv.prefetch(st.nodes)
    assert sv.query_count==calls


def test_blank_nodes_and_reverse_assertions(tmp_path):
    g,p,u=toy(tmp_path)
    blank=BNode("actual_blank")
    g.add((blank,RDF.type,URIRef(u("B"))))
    g.add((blank,RDFS.label,URIRef("https://unrelated.test/meta")))
    g.add((URIRef(u("rule1")),URIRef(u("j")),blank))
    g.add((blank,URIRef(u("i")),URIRef(u("p2"))))
    st=GraphStore(g,p,settings())
    v=SparqlTraversalView(st,adaptive=False)
    v.prefetch([u("rule1")]);v.prefetch([ident(blank)])
    assert ident(blank) in st.nodes
    for node in [u("rule1"),ident(blank)]:
        for cat in CATS:
            assert getattr(v,cat)[node]==getattr(st,cat)[node],(node,cat)
    assert any(e.object==ident(blank) for e in v.semantic_edges[u("rule1")])
    assert any(e.subject==u("rule1") for e in v.semantic_edges[ident(blank)])


def test_parity_full_retrieval_same_plan_and_vectors(tmp_path):
    g,p,u=toy(tmp_path);s=settings()
    st=GraphStore(g,p,s);em=HashEmbedder();vec=make_vectors(st,em)
    q=em.embed(["grant eligibility"])[0];seeds=[(u("rule1"),1.)]
    def run(store):
        paths,_=graph_search(store,vec,q,seeds,s)
        deps,_=expand_dependencies(store,paths,s)
        evidence,debug=discover_evidence(store,vec,q,[*paths,*deps],"I1",s)
        return paths,deps,evidence,debug
    assert run(st)==run(SparqlTraversalView(st,adaptive=False))


def test_diverse_frontier_keeps_weaker_seed_and_new_destinations():
    paths=[Path("a","x",.99),Path("a","y",.98),Path("a","z",.97),
           Path("b","x",.80),Path("b","w",.60),Path("c","q",.50)]
    chosen=diverse_frontier(paths,3)
    assert {p.seed_uri for p in chosen}=={"a","b","c"}
    assert {p.node_uri for p in chosen}=={"x","w","q"}
    assert len(chosen)==3 and all(p in paths for p in chosen)
    assert diverse_frontier(paths,3)==diverse_frontier(list(reversed(paths)),3)


def test_sparql_graph_only_never_uses_python_adjacency_or_source_similarity(tmp_path,monkeypatch):
    g,p,u=toy(tmp_path);s=settings(traversal_backend="sparql")
    st=GraphStore(g,p,s);em=HashEmbedder();vec=make_vectors(st,em)
    index=MemoryConceptIndex(st,vec)
    vec={k:v for k,v in vec.items() if not k.startswith("evidence:")}
    def forbidden(*a,**k):raise AssertionError("Source-text search or Python adjacency called")
    class Forbidden:
        def __getitem__(self,key):return forbidden()
        def get(self,*a,**k):return forbidden()
    for cat in (*CATS,"adj"):
        monkeypatch.setattr(st,cat,Forbidden())
    monkeypatch.setattr("app.retrieval.evidence_retrieval.cosine",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_ranking.cosine",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_ranking.bm25_scores",forbidden)
    model=LegalGraphRAG(s,st,index,vec,em,MockLLM())
    result=model.ask("Can qualified applicants receive a grant?",True)
    ret=result["retrieval"]
    assert ret["traversal_backend"]=="sparql" and ret["traversal_method"]=="ontology_guided_sparql_v1"
    assert sum(d["sparql_query_count"] for d in ret["diagnostics"]["issues"].values())>0
    assert result["claims"] and result["citations"]
    assert all(x["evidence"]["source_uri"]!=u("p3") for x in ret["candidate_pool"])
    assert all((URIRef(t["subject"]),URIRef(t["predicate"]),URIRef(t["object"])) in g
               for c in ret["candidate_pool"] for path in c["paths"] for t in path["steps"])
    assert all(v is True for v in validate_paths(st,result).values())


def test_query_error_propagates_without_fallback(tmp_path,monkeypatch):
    g,p,u=toy(tmp_path);st=GraphStore(g,p,settings())
    def fail(*a,**kw):raise RuntimeError("SPARQL failed")
    monkeypatch.setattr(g,"query",fail)
    with pytest.raises(RuntimeError,match="SPARQL failed"):
        SparqlTraversalView(st).semantic_edges[u("rule1")]


def test_no_semantic_mode_retrieves_only_direct_anchors(tmp_path):
    g,p,u=toy(tmp_path);s=settings(traversal_backend="sparql",semantic_traversal_enabled=False)
    st=GraphStore(g,p,s);v=SparqlTraversalView(st);em=HashEmbedder();vec=make_vectors(st,em)
    q=em.embed(["grant"])[0];paths,_=graph_search(v,vec,q,[(u("rule1"),1.)],s)
    deps,_=expand_dependencies(v,paths,s)
    found,_=discover_evidence(v,vec,q,paths,"I1",s)
    assert not deps and {c.evidence.source_uri for c in found.values()}=={u("p1")}
    assert all(x.kind not in {"semantic","legal_dependency"} for c in found.values() for p in c.paths for x in p.steps)


def test_pilot_exact_assertion_neighbourhoods():
    s=settings()
    g,fp=load_rdf(ontology=ROOT/"data/pilot/ontology.ttl",abox=ROOT/"data/pilot/abox.ttl")
    p=read_profile(ROOT/"data/pilot/profile.json",g,fp)
    st=GraphStore(g,p,s);v=SparqlTraversalView(st,adaptive=False)
    # All instance nodes, including containers, reverse edges and placeholders.
    v.prefetch(st.nodes)
    for uri in st.nodes:
        for cat in CATS:
            # Self loops are immaterial to traversal and never used as paths.
            def canonical(items):
                return set((x[0],x[1].id) if isinstance(x,tuple) else x.id for x in items)
            assert canonical(getattr(v,cat)[uri])==canonical(getattr(st,cat)[uri]),(uri,cat)
    assert v.query_count>1


def test_both_backends_keep_already_examined_paths(tmp_path):
    g,p,u=toy(tmp_path)
    q2=URIRef(u("q2"))
    g.add((q2,RDF.type,URIRef(u("B"))))
    g.add((q2,RDFS.label,URIRef(u("new"))))
    g.add((URIRef(u("rule1")),URIRef(u("j")),q2))
    s=settings(max_edges_per_issue=1)
    st=GraphStore(g,p,s);em=HashEmbedder();vec=make_vectors(st,em)
    q=em.embed(["grant"])[0];seeds=[(u("rule1"),1.)]
    old,old_debug=graph_search(st,vec,q,seeds,s)
    new,new_debug=graph_search(SparqlTraversalView(st),vec,q,seeds,s)
    assert old_debug["traversal_budget_exhausted"] and new_debug["traversal_budget_exhausted"]
    assert len(old)==len(new)==2
    assert new_debug["examined_semantic_edges"]==1


def test_evaluation_cli_records_backend_and_preserves_provenance(tmp_path,monkeypatch):
    import sys,json
    from evaluation import run
    g,p,u=toy(tmp_path);s=settings()
    st=GraphStore(g,p,s);em=HashEmbedder();vec=make_vectors(st,em)
    def build(config):
        assert config.traversal_backend=="sparql" and config.evidence_ranking_mode=="graph_only"
        return LegalGraphRAG(config,st,MemoryConceptIndex(st,vec),vec,em,MockLLM())
    monkeypatch.setattr(run.LegalGraphRAG,"from_settings",staticmethod(build))
    bench=tmp_path/"benchmark.json";out=tmp_path/"out.json"
    bench.write_text(json.dumps({"questions":[{"id":"Q1","question":"Can qualified applicants receive a grant?",
                 "expected_status":"answerable","required_source_groups":[[u("p1")]]}]}),encoding="utf8")
    monkeypatch.setattr(sys,"argv",["evaluation.run","--benchmark",str(bench),"--output",str(out),
                                   "--mode","graph_only","--traversal","sparql","--results-format","full"])
    run.main()
    d=json.loads(out.read_text(encoding="utf8"))
    assert d["traversal_backend"]=="sparql" and d["retrieval_config"]["traversal_backend"]=="sparql"
    assert d["summary"]["completed"]==1 and d["rows"][0]["graph_provenance_valid"] is True
