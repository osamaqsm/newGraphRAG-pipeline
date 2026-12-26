import hashlib,json
from pathlib import Path
from app.config import Settings
from app.knowledge_graph.rdf_loader import load_rdf
from app.knowledge_graph.ontology_profiler import read_profile
from app.knowledge_graph.graph_builder import GraphStore
from app.knowledge_graph.graph_validator import validate_graph
from evaluation.historical_metrics import project_sources,article_scores,historical_metrics

ROOT=Path(__file__).resolve().parents[1]
def test_original_graph_and_frozen_questions():
    root=ROOT/"data/original"
    g,fp=load_rdf(combined=root/"jordan_labor_law_full_knowledge_graph.ttl")
    p=read_profile(root/"profile_reviewed.json",g,fp)
    st=GraphStore(g,p,Settings())
    report=validate_graph(st)
    assert report["triple_count"]==4758
    assert report["sources_with_text"]==report["reachable_text_sources"]==523
    raw=ROOT/"data/benchmarks/jordan_labor_law_fresh_final_40_v3_1.json"
    converted=json.loads((ROOT/"data/benchmarks/original_40_adapted.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(raw.read_bytes()).hexdigest()==converted["original_benchmark_sha256"]
    assert fp==converted["expected_kg_fingerprint"]
    original=json.loads(raw.read_text(encoding="utf-8"))["questions"]
    assert len(original)==len(converted["questions"])==40
    for a,b in zip(original,converted["questions"],strict=True):
        assert all(b[k]==v for k,v in a.items())
        assert all(x in st.sources and st.sources[x].texts for group in b["required_source_groups"] for x in group)
    assert len(set(converted["article_source_map"].values()))==142
    assert set(converted["article_source_map"])=={x for x,s in st.sources.items() if s.texts}

def test_projection_deduplicates_article_and_children():
    mapping={"sourceA":1,"childA":1,"sourceB":2,"childB":2,"sourceC":3}
    actual=project_sources(["sourceA","childA","sourceB","childB","sourceC","unknown"],mapping)
    assert actual==[1,2,3,"unknown"]
    metrics=article_scores([1,2],[1,2,3],actual)
    assert metrics["article_recall_at_5"]==1
    assert metrics["article_precision"]==0.75
    assert metrics["hit_at_1"]

def test_historical_scoring_keeps_candidate_and_selected_distinct():
    case={"question":"Test","required_articles":[1,2],"acceptable_articles":[1,2],"required_citations":[1,2]}
    def ev(u):return {"evidence":{"source_uri":u,"text":"example"}}
    result={"status":"partial","answer":"Example","claims":[{"text":"Example"}],"citations":[{"source_uri":"a"}],
            "retrieval":{"candidate_pool":[ev("a"),ev("b")],"selected":[ev("a")]}}
    m=historical_metrics(case,result,{"a":1,"b":2})
    assert m["candidate"]["article_recall_at_5"]==1
    assert m["selected"]["article_recall_at_5"]==.5
    assert m["citation_recall"]==.5
    assert m["end_to_end_pass_proxy"] is None
