"""Lossless RDF loading, schema discovery and stable identity."""
from __future__ import annotations
import hashlib
from pathlib import Path
from rdflib import Graph, URIRef, BNode, Literal, RDF, RDFS, OWL, SKOS
from rdflib.compare import to_canonical_graph

STANDARD_NS = (str(RDF),str(RDFS),str(OWL),str(SKOS))
SCHEMA_TYPES = {OWL.Class,RDFS.Class,RDF.Property,OWL.ObjectProperty,OWL.DatatypeProperty,OWL.AnnotationProperty,OWL.Ontology,OWL.Restriction,OWL.FunctionalProperty,OWL.InverseFunctionalProperty,OWL.TransitiveProperty,OWL.SymmetricProperty,OWL.AsymmetricProperty,OWL.ReflexiveProperty,OWL.IrreflexiveProperty,RDFS.Datatype}
LABEL_PROPERTIES=(RDFS.label,SKOS.prefLabel,SKOS.altLabel,SKOS.hiddenLabel)
DESCRIPTION_PROPERTIES=(RDFS.comment,SKOS.definition,SKOS.note,SKOS.scopeNote)
def is_standard(term): return str(term).startswith(STANDARD_NS)
def resource(term): return isinstance(term,(URIRef,BNode))
def ident(term): return "_:"+str(term) if isinstance(term,BNode) else str(term)
def local_label(term):
    # Display fallback only; never use this to classify or identify a resource.
    from urllib.parse import unquote
    return unquote(str(term).rstrip("/").rsplit("#",1)[-1].rsplit("/",1)[-1])
def literals(g,s,props):
    return tuple(sorted({str(o) for p in props for o in g.objects(s,p) if isinstance(o,Literal) and str(o).strip()}))
def term_label(g,t):
    return " / ".join(literals(g,t,(RDFS.label,SKOS.prefLabel))) or local_label(t)
def load_rdf(*,combined=None,ontology=None,abox=None):
    paths=[Path(combined)] if combined else [Path(x) for x in (ontology,abox) if x]
    if not combined and len(paths)!=2: raise ValueError("Provide a combined TTL or both ontology and ABox paths.")
    digest=hashlib.sha256()
    g=Graph()
    for p in paths:
        data=p.read_bytes()
        digest.update(len(data).to_bytes(8,"big"));digest.update(data)
        g.parse(p,format="turtle")
    if not len(g): raise ValueError("RDF graph is empty")
    # Canonicalize blank nodes for repeatable per-package identity, not URI parsing.
    if any(isinstance(t,BNode) for triple in g for t in triple):
        g=to_canonical_graph(g)
    return g,digest.hexdigest()

def schema_terms(g):
    classes={s for s,o in g.subject_objects(RDF.type) if resource(s) and o in (OWL.Class,RDFS.Class)}
    for s,o in g.subject_objects(RDFS.subClassOf):
        if resource(s): classes.add(s)
        if resource(o): classes.add(o)
    for s,o in g.subject_objects(RDF.type):
        if resource(o) and o not in SCHEMA_TYPES and not is_standard(o): classes.add(o)
    for pred in (RDFS.domain,RDFS.range):
        for o in g.objects(None,pred):
            if isinstance(o,URIRef) and not is_standard(o) and not str(o).startswith("http://www.w3.org/2001/XMLSchema#"): classes.add(o)
    props={p for p in g.predicates() if not is_standard(p)}
    for s,o in g.subject_objects(RDF.type):
        if isinstance(s,URIRef) and (o in SCHEMA_TYPES- {OWL.Class,RDFS.Class,OWL.Ontology,OWL.Restriction,RDFS.Datatype}): props.add(s)
    props.update(p for p in g.predicates() if p in (*LABEL_PROPERTIES,*DESCRIPTION_PROPERTIES))
    # Include standards used as instance-level semantic relations (e.g. SKOS),
    # without mistaking schema axioms for assertion edges.
    for s,p,o in g:
        if p==RDF.type or p in (RDFS.subClassOf,RDFS.subPropertyOf,RDFS.domain,RDFS.range,OWL.inverseOf,OWL.equivalentClass,OWL.equivalentProperty):continue
        if resource(s) and s not in classes and not is_standard(s) and resource(o) and o not in classes and not is_standard(o):
            if is_standard(p):props.add(p)
    return classes,props

def schema_resources(g):
    classes,props=schema_terms(g)
    known=classes|props|{s for s,o in g.subject_objects(RDF.type) if o in SCHEMA_TYPES}
    # Anonymous OWL restrictions/list structures belong to schema, not the retrieval graph.
    frontier=list(known)
    while frontier:
        term=frontier.pop()
        for p,o in g.predicate_objects(term):
            if isinstance(o,BNode) and o not in known and (is_standard(p) or isinstance(term,BNode)):
                known.add(o);frontier.append(o)
    return known

def instance_terms(g):
    schema=schema_resources(g)
    return {t for s,p,o in g for t in (s,o) if resource(t) and t not in schema and not is_standard(t) and (p!=RDF.type or t==s)}

def ancestors(g,types):
    seen=set(); todo=list(types)
    while todo:
        t=todo.pop()
        if t in seen: continue
        seen.add(t)
        todo.extend(x for x in g.objects(t,RDFS.subClassOf) if isinstance(x,URIRef))
        todo.extend(x for x in g.objects(t,OWL.equivalentClass) if isinstance(x,URIRef))
        todo.extend(x for x in g.subjects(OWL.equivalentClass,t) if isinstance(x,URIRef))
    return seen

def superproperties(g,p):
    seen=set(); todo=[p]
    while todo:
        x=todo.pop()
        if x in seen: continue
        seen.add(x)
        todo.extend(o for o in g.objects(x,RDFS.subPropertyOf) if isinstance(o,URIRef))
        todo.extend(o for o in g.objects(x,OWL.equivalentProperty) if isinstance(o,URIRef))
        todo.extend(o for o in g.subjects(OWL.equivalentProperty,x) if isinstance(o,URIRef))
    return seen
