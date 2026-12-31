"""Coverage/packing tests, entirely offline and independent of legal vocabulary."""
from dataclasses import replace
import json
import pytest
from app.config import Settings
from app.knowledge_graph.models import Candidate, Path
from app.knowledge_graph.graph_builder import GraphStore
from app.indexing.vector_store import MemoryConceptIndex,make_vectors
from app.retrieval.evidence_packing import pack_evidence,packed_cost
from app.retrieval.evidence_ranking import evidence_payload,shortlist
from app.retrieval.query_planner import Plan
from app.pipeline import LegalGraphRAG
from evaluation import compare_traversal,compare_evidence
from test_pipeline import toy,HashEmbedder,MockLLM
from test_sparql_traversal import settings


def unpack(fragment,key):
    table=fragment.get("source_metadata_dictionary",{})
    out=[]
    for obj in fragment[key]:
        item=dict(obj)
        for ref in item.pop("source_metadata_refs",[]):
            entry=table[ref];item["source_metadata"]={**item["source_metadata"],entry["qualified_key"]:entry["values"]}
        out.append(item)
    return out


def test_lossless_shared_metadata_and_subset(tmp_path):
    g,p,u=toy(tmp_path);s=settings(evidence_policy="compact");st=GraphStore(g,p,s)
    ev=next(iter(st.evidence.values()))
    ancestor="A long source locator and ancestor document / detailed metadata property name"
    same_values=tuple((ancestor,str(n)) for n in range(500))
    candidates=[Candidate(replace(ev,id=f"x{i}",source_metadata=same_values+((f"unique-{i}","value"),)))
                for i in range(3)]
    original=[evidence_payload(c,f"E{i}") for i,c in enumerate(candidates,1)]
    for field in ("candidates","selected_evidence","evidence"):
        packed=pack_evidence(original,field,s)
        assert packed["source_metadata_dictionary"]
        assert unpack(packed,field)==original
        assert unpack(pack_evidence(original[1:],field,s),field)==original[1:]
    assert pack_evidence(original,"candidates",s.model_copy(update={"evidence_policy":"legacy"}))=={"candidates":original}
    assert packed_cost(original,s)<sum(packed_cost([e],s) for e in original)
    assert "source_metadata_refs" not in original[0]


def test_different_values_not_shared(tmp_path):
    s=settings(evidence_policy="compact")
    a={"evidence_id":"E1","text":"rule","source_metadata":{"key":["1"]}}
    b={"evidence_id":"E2","text":"other rule","source_metadata":{"key":["2"]}}
    out=pack_evidence([a,b],"candidates",s)
    assert unpack(out,"candidates")==[a,b]
    assert not out.get("source_metadata_dictionary")


def test_compact_budget_and_coverage_policy_represent_issue_and_sources(tmp_path):
    g,p,u=toy(tmp_path);s=settings(evidence_policy="coverage",evidence_candidates=4,evidence_context_budget=2000)
    st=GraphStore(g,p,s);ev=next(iter(st.evidence.values()))
    cs=[]
    for n,(uri,issue,score,seed,priority) in enumerate([
        ("urn:a","I1",1., "urn:seed1",False),("urn:a","I1",.99,"urn:seed1",False),
        ("urn:b","I1",.90,"urn:seed2",False),("urn:c","I2",.80,"urn:seed3",False),
        ("urn:d","I2",.60,"urn:seed4",True)]):
        ev2=replace(ev,id=f"test-{n}",source_uri=uri,source_metadata=())
        cs.append(Candidate(ev2,[Path(seed,uri,score)],{issue},{issue:score},score,priority))
    result,used=shortlist(cs,s,{"I1":None,"I2":None})
    assert len(result)==4
    assert {c.evidence.source_uri for _,c,_ in result}=={"urn:a","urn:b","urn:c","urn:d"}
    assert used==packed_cost([v for _,_,v in result],s)<=s.evidence_context_budget
    assert all(c in cs for _,c,_ in result)
    assert [c.evidence.id for _,c,_ in shortlist(cs,s,{"I1":None,"I2":None})[0]]==[c.evidence.id for _,c,_ in result]
    with pytest.raises(ValueError,match="graph_only"):
        shortlist(cs,s.model_copy(update={"evidence_ranking_mode":"hybrid"}))


def test_compact_keeps_more_candidates_with_same_budget(tmp_path):
    g,p,u=toy(tmp_path);s=settings(evidence_policy="compact",evidence_candidates=6,evidence_context_budget=3000)
    st=GraphStore(g,p,s);ev=next(iter(st.evidence.values()))
    metadata=tuple(("A long common source-qualified property",f"value {n}") for n in range(400))
    cs=[Candidate(replace(ev,id=f"test-{i}",source_uri=f"urn:source{i}",source_metadata=metadata)) for i in range(6)]
    old,old_used=shortlist(cs,s.model_copy(update={"evidence_policy":"legacy"}))
    new,new_used=shortlist(cs,s)
    assert len(old)<len(new)<=s.evidence_candidates
    assert new_used==packed_cost([p for _,_,p in new],s)<=s.evidence_context_budget
    assert unpack(pack_evidence([p for _,_,p in new],"candidates",s),"candidates")==[p for _,_,p in new]


def test_coverage_end_to_end_and_offline_replay(tmp_path,monkeypatch):
    g,p,u=toy(tmp_path);s=settings(evidence_policy="coverage",traversal_backend="sparql")
    st=GraphStore(g,p,s);em=HashEmbedder();vec=make_vectors(st,em)
    def forbidden(*a,**k):raise AssertionError("Global source similarity used")
    monkeypatch.setattr("app.retrieval.evidence_ranking.cosine",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_ranking.bm25_scores",forbidden)
    monkeypatch.setattr("app.retrieval.evidence_retrieval.cosine",forbidden)
    model=LegalGraphRAG(s,st,MemoryConceptIndex(st,vec),vec,em,MockLLM())
    r=model.ask("Can qualified applicants receive a grant?",True)
    assert r["retrieval"]["evidence_policy"]=="coverage" and r["citations"]
    from evaluation.provenance import validate_paths
    assert all(v is True for v in validate_paths(st,r).values())
    plan=Plan.model_validate(r["retrieval"]["plan"])
    issues={f"I{i}":v for i,v in enumerate(plan.atomic_issues,1)}
    seeds={i:list(r["retrieval"]["diagnostics"]["issues"][i]["seed_scores"].items()) for i in issues}
    vectors=dict(zip(issues,em.embed([compare_traversal.issue_text(i) for i in issues.values()])))
    inputs={"plan":plan.model_dump(),"seeds":seeds,"query_vectors":vectors}
    trace=compare_traversal.run_method("C_adaptive_sparql",st,vec,s,issues,seeds,vectors)
    archived={"id":"Q1",**inputs,"frozen_input_sha256":compare_traversal.sha(inputs),"methods":{"C_adaptive_sparql":trace}}
    q={"id":"Q1","question":r["question"],"required_source_groups":[[u("p1")]],"category":"direct"}
    # Offline comparison must not execute SPARQL, even when replaying SPARQL.
    monkeypatch.setattr(g,"query",forbidden)
    result,audit=compare_evidence.run_one(q,archived,st,s)
    assert all(x["shortlist"]["recall"]==1 for x in result["methods"].values())
    assert result["ranked_pool_sha256"]==trace["ranked_digest"]
    assert compare_evidence.summarize([result],1)["complete_pairs"]==1
    assert all(x["candidate_provenance_valid"] for x in result["methods"].values())
    archived["methods"]["C_adaptive_sparql"]["shortlist_tokens"]+=1
    with pytest.raises(ValueError,match="token budget"):
        compare_evidence.run_one(q,archived,st,s)


def test_offline_comparison_cli(tmp_path,monkeypatch):
    import sys
    from evaluation.result_format import write_json,digest,details_path
    g,p,u=toy(tmp_path);s=settings(traversal_backend="sparql")
    st=GraphStore(g,p,s);em=HashEmbedder();vec=make_vectors(st,em)
    model=LegalGraphRAG(s,st,MemoryConceptIndex(st,vec),vec,em,MockLLM())
    question="Can qualified applicants receive a grant?"
    r=model.ask(question,True)
    plan=Plan.model_validate(r["retrieval"]["plan"])
    issues={f"I{i}":v for i,v in enumerate(plan.atomic_issues,1)}
    seeds={i:list(r["retrieval"]["diagnostics"]["issues"][i]["seed_scores"].items()) for i in issues}
    query_vectors=dict(zip(issues,em.embed([compare_traversal.issue_text(i) for i in issues.values()])))
    inputs={"plan":plan.model_dump(),"seeds":seeds,"query_vectors":query_vectors}
    trace=compare_traversal.run_method("C_adaptive_sparql",st,vec,s,issues,seeds,query_vectors)
    sha=compare_traversal.sha(inputs)
    bench=tmp_path/"bench.json";replay=tmp_path/"previous.json";side=details_path(replay);output=tmp_path/"evidence.json"
    write_json(bench,{"questions":[{"id":"Q1","question":question,"category":"direct","required_source_groups":[[u("p1")]]}]})
    meta={"schema_version":"legal-graphrag-retrieval-comparison.v1","mode":"graph_only",
          "dataset_fingerprint":st.profile.fingerprint,"index_id":"test-index","embedding_model":s.openai_embedding_model,
          "benchmark":{"sha256":digest(bench)},
          "frozen_comparison_settings":{k:getattr(s,k) for k in compare_traversal.CONFIG_KEYS}}
    write_json(side,{**meta,"rows":[{"id":"Q1",**inputs,"frozen_input_sha256":sha,"methods":{"C_adaptive_sparql":trace}}]})
    write_json(replay,{**meta,"execution_integrity":{"status":"complete"},"audit":{"details_file":side.name,"sha256":digest(side)},
                       "results":[{"id":"Q1","question":question,"frozen_input_sha256":sha}]})
    monkeypatch.setattr(compare_evidence,"Settings",lambda **kwargs:s)
    monkeypatch.setattr(compare_evidence,"prepare_graph",lambda settings:(st,{"usable":True},tmp_path))
    monkeypatch.setattr(compare_evidence,"index_identity",lambda *args:"test-index")
    monkeypatch.setattr(sys,"argv",["evaluation.compare_evidence","--benchmark",str(bench),
        "--replay",str(replay),"--output",str(output)])
    compare_evidence.main()
    out=json.loads(output.read_bytes())
    assert out["summary"]["complete_pairs"]==1 and out["replay"]["llm_calls"]==0
    assert out["audit"]["sha256"]==digest(details_path(output))
    assert out["summary"]["shortlist_recall_delta"]["coverage_minus_legacy"]==0
    side.write_text("{}",encoding="utf8")
    with pytest.raises(ValueError,match="checksum"):
        compare_evidence.load_comparison(replay)
