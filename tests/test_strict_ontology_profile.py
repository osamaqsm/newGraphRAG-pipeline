"""No API calls; opaque schema names preserve generic behavior."""
import json
import pytest
from rdflib import URIRef, Literal, RDF, OWL
from app.knowledge_graph.models import ClassMapping, PropertyMapping
from app.knowledge_graph.profile_constraints import EndpointInventory, audit_projection
from app.knowledge_graph.ontology_profiler import build_profile
from app.knowledge_graph.graph_builder import GraphStore
from app.knowledge_graph.preparation import prepare_graph
from test_automatic_profile import fixture_settings
from test_pipeline import MockLLM


@pytest.mark.parametrize("orientation",["forward","reverse","both"])
def test_endpoint_direction_is_not_a_model_decision(tmp_path,orientation):
    g,p,u,s=fixture_settings(tmp_path)
    pred=URIRef(u("i"))
    if orientation=="reverse":
        for a,b in list(g.subject_objects(pred)):
            g.remove((a,pred,b));g.add((b,pred,a))
    elif orientation=="both":
        g.add((URIRef(u("p1")),pred,URIRef(u("rule1"))))
    row=next(r for r in p.properties if r.uri==str(pred))
    row.direction="none"
    info={}
    got=build_profile(g,p.fingerprint,MockLLM(p),s,audit=info)
    mapped=next(r for r in got.properties if r.uri==str(pred))
    assert mapped.direction==orientation
    store=GraphStore(g,got,s)
    assert audit_projection(store)["passed"]
    assert audit_projection(store)["concepts_with_evidence_anchor"]==2
    assert any(r["uri"]==str(pred) for r in info["deterministic_corrections"])


def test_numeric_literal_never_needs_model_and_is_searchable(tmp_path):
    g,p,u,s=fixture_settings(tmp_path)
    uri=URIRef(u("opaque_value"))
    g.add((uri,RDF.type,OWL.DatatypeProperty))
    g.add((URIRef(u("rule1")),uri,Literal("17.75",datatype=URIRef("http://www.w3.org/2001/XMLSchema#decimal"))))
    audit={}
    got=build_profile(g,p.fingerprint,MockLLM(p),s,audit=audit)
    assert str(uri) in audit["properties_determined_programmatically"]
    assert str(uri) not in audit["properties_delegated_to_llm"]
    store=GraphStore(g,got,s)
    assert ("opaque_value","17.75") in store.nodes[u("rule1")].facts
    assert "17.75" in store.descriptors[u("rule1")]


def test_custom_text_enrichment_remains_model_role_but_cannot_be_evidence(tmp_path):
    g,p,u,s=fixture_settings(tmp_path)
    uri=URIRef(u("opaque_text"))
    g.add((uri,RDF.type,OWL.DatatypeProperty))
    g.add((URIRef(u("rule1")),uri,Literal("another expression")))
    bad=PropertyMapping(uri=str(uri),roles=["source_text"],legal_roles=[])
    inv=EndpointInventory(g,p.classes)
    with pytest.raises(ValueError,match="contradict actual"):
        inv.normalize(bad)
    p.properties.append(bad.model_copy(update={"roles":["label"]}))
    got=build_profile(g,p.fingerprint,MockLLM(p),s)
    assert "another expression" in GraphStore(g,got,s).nodes[u("rule1")].labels


def test_relation_roles_constrained_and_no_silent_fallback(tmp_path):
    g,p,u,s=fixture_settings(tmp_path)
    inv=EndpointInventory(g,p.classes)
    row=next(r for r in p.properties if r.uri==u("j"))
    with pytest.raises(ValueError,match="contradict actual"):
        inv.normalize(row.model_copy(update={"roles":["evidence"]}))
    row.roles=["unknown"]
    normalized,_=inv.normalize(row)
    assert normalized.roles==["ignore"]
    got=build_profile(g,p.fingerprint,MockLLM(p),s)
    assert not GraphStore(g,got,s).semantic_edges[u("rule1")]


def test_dependency_unique_qualifier_not_a_guess_on_ambiguity(tmp_path):
    g,p,u,s=fixture_settings(tmp_path)
    row=next(r for r in p.properties if r.uri==u("j"))
    row.dependency_direction="reverse"
    inv=EndpointInventory(g,p.classes)
    corrected,_=inv.normalize(row)
    assert corrected.dependency_direction=="forward"
    # Both endpoints now share that qualifier role; the same rule no longer applies.
    next(r for r in p.classes if r.uri==u("A")).legal_roles=["exception"]
    inv=EndpointInventory(g,p.classes)
    original,_=inv.normalize(row)
    assert original.dependency_direction=="reverse"


def test_bad_cached_auto_profile_is_rejected_without_rewriting(tmp_path):
    g,p,u,s=fixture_settings(tmp_path)
    _,report,root=prepare_graph(s,llm=MockLLM(p),allow_profile_build=True)
    assert report["usable"]
    assert (root/"profile_audit.json").exists()
    path=root/"profile.json"
    obj=json.loads(path.read_text(encoding="utf8"))
    next(r for r in obj["properties"] if r["uri"]==u("i"))["direction"]="reverse"
    path.write_text(json.dumps(obj),encoding="utf8")
    bytes_before=path.read_bytes()
    with pytest.raises(ValueError,match="Cached automatic profile fails strict validation"):
        prepare_graph(s,llm=MockLLM(p),allow_profile_build=True)
    assert bytes_before==path.read_bytes()


def test_inverse_orientation_is_derived_from_explicit_axiom(tmp_path):
    g,p,u,s=fixture_settings(tmp_path)
    inverse=URIRef(u("unused_inverse"))
    g.add((inverse,RDF.type,OWL.ObjectProperty))
    g.add((inverse,OWL.inverseOf,URIRef(u("i"))))
    got=build_profile(g,p.fingerprint,MockLLM(p),s)
    row=next(r for r in got.properties if r.uri==str(inverse))
    assert row.roles==["evidence"] and row.direction=="reverse"


def test_projection_audit_detects_lost_evidence_anchor(tmp_path):
    g,p,u,s=fixture_settings(tmp_path)
    store=GraphStore(g,p,s)
    store.anchors[u("rule1")].clear()
    report=audit_projection(store)
    assert report["blocked_evidence_edges"]==1 and not report["passed"]


def test_declared_datatype_violation_fails_before_property_llm(tmp_path):
    g,p,u,s=fixture_settings(tmp_path)
    g.add((URIRef(u("g")),RDF.type,OWL.ObjectProperty))
    with pytest.raises(ValueError,match="Declared object property"):
        build_profile(g,p.fingerprint,MockLLM(p),s)
