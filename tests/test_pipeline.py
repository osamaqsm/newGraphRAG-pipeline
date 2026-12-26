"""Offline contract tests. Mock LLMs and hashing embeddings exercise logic, NOT model accuracy."""
import hashlib,json
from pathlib import Path
from types import SimpleNamespace
from dataclasses import asdict
import pytest
from rdflib import Graph,URIRef
from app.config import Settings
from app.knowledge_graph.rdf_loader import load_rdf
from app.knowledge_graph.ontology_profiler import build_profile,read_profile,validate_profile
from app.knowledge_graph.models import OntologyProfile,ClassMapping,PropertyMapping
from app.knowledge_graph.graph_builder import GraphStore
from app.knowledge_graph.graph_validator import validate_graph
from app.indexing.vector_store import make_vectors,MemoryConceptIndex,index_identity,save_vectors,load_vectors
from app.indexing.search import tokens,ranks_fusion
from app.indexing.representation import windows
from app.pipeline import LegalGraphRAG
from app.retrieval.graph_traversal import graph_search
from app.retrieval.dependency_expansion import expand_dependencies
from app.retrieval.evidence_retrieval import discover_evidence
from app.retrieval.evidence_ranking import rank_and_merge
from app.retrieval.query_planner import Issue
ROOT=Path(__file__).resolve().parents[1]

class HashEmbedder:
    """Deterministic test double, not a deployable embedding model."""
    name="test-hash-only"
    def embed(self,texts):
        result=[]
        for s in texts:
            v=[0.]*128
            for w in tokens(s):v[int(hashlib.md5(w.encode()).hexdigest(),16)%128]+=1
            result.append(v)
        return result
    def close(self):pass

def toy(tmp_path,namespace="https://unknown.test/alpha/",names=None):
    names=names or ["A","B","C","D","E","g","h","i","j","k","m","z"]
    rule,qualifier,source,container,unrelated,labeltext,identifier,anchor,qualifies,parent,ref,semantic=names
    u=lambda s:namespace+s
    # Opaque ontology names with human-readable labels and semantic descriptions.
    ttl=f"""
@prefix x: <{namespace}> .
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix skos: <http://www.w3.org/2004/02/skos/core#> .
x:{rule} a owl:Class ; rdfs:label "Eligibility rule" .
x:{qualifier} a owl:Class ; rdfs:label "Exception to rule" .
x:{source} a owl:Class ; rdfs:label "Provision" .
x:{container} a owl:Class ; rdfs:label "Code" .
x:{unrelated} a owl:Class ; rdfs:label "Topic" .
x:{labeltext} a owl:DatatypeProperty ; rdfs:label "Verbatim legal source text" .
x:{identifier} a owl:DatatypeProperty ; rdfs:label "Printed identifier" .
x:{anchor} a owl:ObjectProperty ; rdfs:label "Evidence for" .
x:{qualifies} a owl:ObjectProperty ; rdfs:label "Has qualifying exception" .
x:{parent} a owl:ObjectProperty ; rdfs:label "Contains provision" .
x:{ref} a owl:ObjectProperty ; rdfs:label "Refers to" .
x:{semantic} a owl:ObjectProperty ; rdfs:label "Related topic" .
x:rule1 a x:{rule} ; rdfs:label "Grant eligibility" ; skos:altLabel "funding grant" ; x:{anchor} x:p1 ; x:{qualifies} x:e1 .
x:e1 a x:{qualifier} ; rdfs:label "Excluded entity" ; x:{anchor} x:p2 .
x:p1 a x:{source} ; x:{labeltext} "Qualified applicants may receive a grant." ; x:{identifier} "A-7" ; x:{ref} x:missing .
x:p2 a x:{source} ; x:{labeltext} "Excluded entities cannot receive the grant." ; x:{identifier} "B-2" .
x:p3 a x:{source} ; x:{labeltext} "Isolated exact-match funding grant text must not be directly retrieved." ; x:{identifier} "C-3" .
x:missing a x:{source} ; x:{identifier} "D-9" .
x:code a x:{container} ; x:{parent} x:p1,x:p2,x:p3,x:missing .
"""
    path=tmp_path/"graph.ttl";path.write_text(ttl)
    g,fp=load_rdf(combined=path)
    cm=[ClassMapping(uri=u(n),roles=roles,legal_roles=legal) for n,roles,legal in [
        (rule,["semantic_entity"],["rule"]),(qualifier,["semantic_entity"],["exception"]),(source,["source"],[]),(container,["source","container"],[]),(unrelated,["semantic_entity"],[])]]
    pm=[PropertyMapping(uri=u(n),roles=[role],legal_roles=legal,direction=direction,dependency_direction=dep) for n,role,legal,direction,dep in [
        (labeltext,"source_text",[],"forward","none"),(identifier,"identifier",[],"forward","none"),
        (anchor,"evidence",[],"forward","none"),(qualifies,"semantic",["exception"],"forward","forward"),
        (parent,"structural",[],"forward","none"),(ref,"reference",[],"forward","none"),(semantic,"semantic",[],"forward","none"),
        ]]
    pm.extend(PropertyMapping(uri=n,roles=[r],legal_roles=[]) for n,r in [("http://www.w3.org/2000/01/rdf-schema#label","label"),("http://www.w3.org/2004/02/skos/core#altLabel","label")])
    p=OntologyProfile(fingerprint=fp,domain_context="Hypothetical grant rules.",classes=cm,properties=pm)
    validate_profile(p,g,fp)
    return g,p,u

class MockLLM:
    def __init__(self,profile=None,invalid_quote=False,invalid_id=False,refuse=False):
        self.profile=profile;self.invalid_quote=invalid_quote;self.invalid_id=invalid_id;self.refuse=refuse;self.stages=[]
    def generate_structured(self,**kw):
        stage=kw["schema_name"];p=kw["payload"];self.stages.append(stage)
        if stage=="legal_ontology_profile_batch":
            cm={q.uri:q.model_dump() for q in self.profile.classes};pm={q.uri:q.model_dump() for q in self.profile.properties}
            d={"classes":[cm[q["uri"]] for q in p["requested_classes"]],"properties":[pm[q["uri"]] for q in p["requested_properties"]],"domain_context":self.profile.domain_context}
        elif stage=="adaptive_legal_query":
            d={"language":"en","atomic_issues":[{"issue":"grant","semantic_query":"funding grant eligibility","lexical_query":"grant eligibility","legal_intent":"eligibility","provided_facts":[],"constraints":[],"required_evidence":["rule and exception"]}]}
        elif stage=="legal_evidence_selection":
            ids=[c["evidence_id"] for c in p["candidates"]]
            if self.invalid_id:ids.append("INVENTED")
            d={"selected_evidence_ids":ids,"issues":[{"issue_id":"I1","evidence_ids":ids,"missing":[]}]}
        elif stage=="grounded_legal_claims":
            c=next(x for x in p["selected_evidence"] if "Qualified applicants may receive" in x["text"])
            d={"claims":[{"claim_id":"C1","issue_id":"I1","text":"Qualified applicants may receive a grant, subject to the rule's limits.",
                         "supporting_quotes":[{"evidence_id":c["evidence_id"],"quote":"fabricated" if self.invalid_quote else "Qualified applicants may receive a grant."}]}],
               "applicability":"informational","limitations":[]}
        elif stage=="legal_claim_verification":
            d={"verdicts":[{"claim_id":x["claim_id"],"supported":not self.refuse,"reason":"simulated approval" if not self.refuse else "simulated rejection"} for x in p["claims"]],
               "issue_assessments":[{"issue_id":x["issue_id"],"completion":"complete" if not self.refuse else "unsupported",
                       "applicability":"informational","missing":[],"caveats":[]} for x in p["issues"]]}
        else:raise AssertionError(stage)
        return SimpleNamespace(data=kw["response_model"].model_validate(d).model_dump(),usage=SimpleNamespace(input_tokens=0,output_tokens=0))

def test_rrf_and_exact_windows():
    s=ranks_fusion([["a","b"],["a","c"]],60)
    assert s["a"]>s["b"]==s["c"]
    text="test العربية "*400
    for start,end,value in windows(text,100,20):assert text[start:end]==value

@pytest.mark.parametrize("name_set", [None,["Q9","Z8","Y7","X6","W5","r6","t7","n8","m9","p0","q1","s2"]])
def test_schema_adaptation_end_to_end(tmp_path,name_set):
    g,p,u=toy(tmp_path,namespace="https://renamed.test/" if name_set else "https://unknown.test/alpha/",names=name_set)
    settings=Settings(index_backend="memory",max_semantic_hops=0)
    # Use the actual automatic profile function with a test-double provider, not a static runtime mapping.
    llm=MockLLM(p);profile=build_profile(g,p.fingerprint,llm,settings)
    store=GraphStore(g,profile,settings);embed=HashEmbedder();vectors=make_vectors(store,embed)
    assert set(store.descriptors)=={u("rule1"),u("e1")}
    assert store.sources[u("p1")].identifiers==("A-7",)
    assert u("p3") in validate_graph(store)["unreachable_text_sources"]
    model=LegalGraphRAG(settings,store,MemoryConceptIndex(store,vectors),vectors,embed,llm)
    result=model.ask("Can qualified applicants receive a grant?",True)
    assert result["claims"] and result["citations"]
    assert result["status"]=="answered"
    assert all(c["paths"] for c in result["citations"])
    assert all(c["source_uri"]!=u("p3") for c in result["citations"])
    assert all(x["evidence"]["source_uri"]!=u("p3") for x in result["retrieval"]["candidate_pool"])
    assert "legal_claim_verification" in llm.stages
    # All traversed edges are exact RDF assertions, including reverse moves.
    for c in result["citations"]:
        for pth in c["paths"]:
            for step in pth["steps"]:assert (URIRef(step["subject"]),URIRef(step["predicate"]),URIRef(step["object"])) in g
    json.dumps(result,ensure_ascii=False)

def test_legal_dependency_even_when_similarity_low(tmp_path):
    g,p,u=toy(tmp_path);s=Settings(index_backend="memory",max_semantic_hops=0,dependency_depth=2)
    st=GraphStore(g,p,s);em=HashEmbedder();v=make_vectors(st,em);q=em.embed(["funding grant"])[0]
    paths,_=graph_search(st,v,q,[(u("rule1"),1.)],s)
    deps,_=expand_dependencies(st,paths,s)
    assert any(x.node_uri==u("e1") and x.dependency for x in deps)
    found,debug=discover_evidence(st,v,q,[*paths,*deps],"I1",s)
    assert {c.evidence.source_uri for c in found.values()}=={u("p1"),u("p2")}
    assert u("missing") in debug["missing_reference_sources"]
    assert any(c.priority for c in found.values() if c.evidence.source_uri==u("p2"))
    no_deps,_=expand_dependencies(st,paths,s.model_copy(update={"legal_mode":False}));assert not no_deps

@pytest.mark.parametrize("flag",["invalid_quote","refuse","invalid_id"])
def test_fabricated_or_unsupported_claim_rejected(tmp_path,flag):
    g,p,u=toy(tmp_path);s=Settings(index_backend="memory")
    st=GraphStore(g,p,s);em=HashEmbedder();v=make_vectors(st,em)
    model=LegalGraphRAG(s,st,MemoryConceptIndex(st,v),v,em,MockLLM(**{flag:True}))
    if flag=="invalid_id":
        with pytest.raises(ValueError,match="invented"):model.ask("Can qualified applicants receive a grant?")
    else:
        result=model.ask("Can qualified applicants receive a grant?")
        assert not result["claims"] and not result["citations"] and result["status"]=="insufficient_evidence"

def test_pilot_and_combined():
    s=Settings(index_backend="memory")
    for mode in ("split","combined"):
        g,fp=(load_rdf(ontology=ROOT/"data/pilot/ontology.ttl",abox=ROOT/"data/pilot/abox.ttl") if mode=="split" else load_rdf(combined=ROOT/"data/pilot/combined.ttl"))
        p=read_profile(ROOT/"data/pilot"/("profile.json" if mode=="split" else "profile_combined.json"),g,fp)
        st=GraphStore(g,p,s);rep=validate_graph(st)
        assert rep["usable"];assert len(g)==2338;assert len(st.descriptors)==203
        assert len(rep["reference_placeholders"])==3
        assert rep["sources_with_text"]==163
        assert rep["reachable_text_sources"]==163
        assert len(st.evidence)>163
        assert not any(x in st.descriptors for x in st.sources)
        for e in st.evidence.values():assert st.sources[e.source_uri].texts[e.source_text_index][e.start:e.end]==e.text

def test_cache_and_profile_fingerprint(tmp_path):
    g,p,u=toy(tmp_path);s=Settings(index_backend="memory")
    st=GraphStore(g,p,s);em=HashEmbedder();v=make_vectors(st,em)
    identity=index_identity(st,s,em.name);path=tmp_path/"v.json";save_vectors(path,identity,v)
    assert v==load_vectors(path,st,identity)
    with pytest.raises(ValueError):load_vectors(path,st,"wrong")
    with pytest.raises(ValueError):validate_profile(p,g,"bad")

def test_no_legal_specific_literals_in_runtime():
    for p in (ROOT/"app").rglob("*.py"):
        text = p.read_text(encoding="utf-8")
        assert "http://example.org/jordan-labor-law#" not in text
        assert "range(1, 143)" not in text
        assert "ARTICLE_URI_PATTERN" not in text

def test_real_pilot_graph_only_retrieval():
    s=Settings(index_backend="memory")
    g,fp=load_rdf(ontology=ROOT/"data/pilot/ontology.ttl",abox=ROOT/"data/pilot/abox.ttl")
    p=read_profile(ROOT/"data/pilot/profile.json",g,fp)
    st=GraphStore(g,p,s);em=HashEmbedder();v=make_vectors(st,em)
    # These exact labels come from the uploaded graph; only local test embeddings are used.
    from app.retrieval.concept_linking import link_concepts
    for phrase,expected in [
        ("نفاذ القانون مرور ستين يوما النشر الجريدة الرسمية","https://example.org/kg/source/main/article/1"),
        ("معالجة الصوف الشعر الجلود الخام الحيوانات المصابة","https://example.org/kg/source/scope_0001/entry/01")]:
        issue=Issue(issue=phrase,semantic_query=phrase,lexical_query=phrase,legal_intent="",provided_facts=[],constraints=[],required_evidence=[])
        q=em.embed([phrase])[0];seeds,_=link_concepts(MemoryConceptIndex(st,v),issue,q,s)
        paths,_=graph_search(st,v,q,seeds,s);deps,_=expand_dependencies(st,paths,s)
        found,_=discover_evidence(st,v,q,[*paths,*deps],"I1",s)
        assert expected in {c.evidence.source_uri for c in found.values()}
        assert all(c.paths for c in found.values())

def test_api_contract_offline(tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    g,p,u=toy(tmp_path);s=Settings(index_backend="memory")
    st=GraphStore(g,p,s);em=HashEmbedder();vs=make_vectors(st,em)
    pipeline=LegalGraphRAG(s,st,MemoryConceptIndex(st,vs),vs,em,MockLLM())
    monkeypatch.setattr(LegalGraphRAG,"from_settings",classmethod(lambda cls,settings:pipeline))
    with TestClient(app) as client:
        assert client.get("/health").json()["status"]=="ready"
        req={"question":"Can qualified applicants receive a grant?","include_debug":True}
        assert client.post("/retrieve",json=req).json()["candidate_pool"]
        response=client.post("/ask",json=req)
        assert response.status_code==200
        assert response.json()["citations"][0]["paths"]

def test_evaluation_text_search_is_isolated(tmp_path):
    from evaluation.text_baselines import TextBaseline
    from evaluation.run import score_sources
    g,p,u=toy(tmp_path);s=Settings(index_backend="memory")
    st=GraphStore(g,p,s);em=HashEmbedder();vs=make_vectors(st,em)
    pipe=TextBaseline(s,st,MemoryConceptIndex(st,vs),vs,em,MockLLM())
    result=pipe.retrieve("funding grant eligibility",True)
    assert u("p3") in {c["evidence"]["source_uri"] for c in result["candidate_pool"]}
    assert all(not c["paths"] for c in result["candidate_pool"])
    assert score_sources([[u("p1")]],[])["recall"]==0
    assert score_sources([[u("p1")]],[])["precision"]==0
