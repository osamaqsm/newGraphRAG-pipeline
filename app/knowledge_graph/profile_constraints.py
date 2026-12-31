"""Dataset-derived operational constraints. No application ontology names are used."""
from collections import Counter, defaultdict
from rdflib import RDF, OWL, XSD, URIRef, Literal
from app.knowledge_graph.rdf_loader import instance_terms, ancestors, schema_terms, is_standard, LABEL_PROPERTIES, DESCRIPTION_PROPERTIES
from app.knowledge_graph.models import PropertyMapping

RELATION = {"semantic", "evidence", "structural", "reference"}
LITERAL = {"source_text", "identifier", "order", "label", "description", "metadata", "literal"}
QUALIFIER = {"condition", "exception", "definition", "applicability", "temporal"}
FLIP = {"forward": "reverse", "reverse": "forward", "both": "both", "none": "none"}
DIRECTIONS = {"forward": {"forward"}, "reverse": {"reverse"}, "both": {"forward", "reverse"}, "none": set()}


class EndpointInventory:
    """Complete assertion census, using the same named-class inheritance as GraphStore.

    A class's legal meaning is not inferred from its URI, a number, or text length.
    Unclassified endpoints stay unknown in this census (no guessed role).
    """
    def __init__(self, graph, classes):
        self.graph = graph
        self.classes = {r.uri: r for r in classes}
        self.terms = instance_terms(graph)
        self.kind = {}
        self.legal = {}
        self.types = {}
        self.rows = defaultdict(list)
        self.class_roles = {}
        for uri in self.classes:
            self.class_roles[uri] = self._roles(ancestors(graph, [URIRef(uri)]))
        for node in self.terms:
            closure = ancestors(graph, [t for t in graph.objects(node, RDF.type) if isinstance(t, URIRef)])
            roles, legal = self._roles(closure)
            source = bool(roles & {"source", "container"})
            semantic = "semantic_entity" in roles
            if source and semantic:
                raise ValueError(f"Conflicting inherited source/concept roles for observed instance: {node}")
            self.kind[node] = "source" if source else "semantic" if semantic else "unknown"
            self.legal[node] = legal
            self.types[node] = {str(t) for t in closure}
        for s,p,o in graph:
            if s in self.terms and p != RDF.type:
                self.rows[str(p)].append((s,o))

    def _roles(self, closure):
        mappings = [self.classes[str(c)] for c in closure if str(c) in self.classes]
        return ({r for m in mappings for r in m.roles if r != "unknown"},
                {r for m in mappings for r in m.legal_roles if r != "unknown"})

    def describe(self, uri):
        literal_owners = Counter()
        pairs = Counter()
        for s,o in self.rows[uri]:
            if isinstance(o, Literal):
                literal_owners[self.kind[s]] += 1
            else:
                pairs[(self.kind[s], self.kind.get(o, "unknown"))] += 1
        # Counts describe all actual assertions, not just the sampled examples.
        known = set(pairs)
        allowed = {"ignore", "unknown"}
        if literal_owners:
            allowed |= {"literal", "label", "description"}
            if literal_owners["source"] or literal_owners["unknown"]:
                allowed |= {"source_text", "identifier", "order", "metadata"}
            elif not pairs and set(literal_owners)=={"semantic"}:
                # Preserve every semantic literal, while allowing custom lexical
                # properties to be identified as labels/descriptions.
                allowed = {"literal", "label", "description"}
        if ("semantic", "semantic") in known:
            allowed.add("semantic")
        if {("semantic", "source"), ("source", "semantic")} & known:
            allowed |= {"evidence", "reference"}
        if ("source", "source") in known:
            allowed |= {"structural", "reference"}
        return literal_owners, pairs, allowed

    def payload(self, uri):
        owners, pairs, roles = self.describe(uri)
        endpoint_classes=set()
        for s,o in self.rows[uri]:
            endpoint_classes.update(self.types.get(s,set()))
            endpoint_classes.update(self.types.get(o,set()))
        return {"resolved_endpoint_classes":[{"uri":c,"roles":sorted(self.class_roles[c][0]),
                    "legal_roles":sorted(self.class_roles[c][1])} for c in sorted(endpoint_classes & self.classes.keys())],
                "literal_subject_roles": dict(owners),
                "resource_endpoint_roles": [{"subject": a, "object": b, "count": n}
                    for (a,b),n in sorted(pairs.items())],
                "allowed_roles": sorted(roles)}

    def automatic_mapping(self, uri):
        """Only mappings determined without interpreting legal vocabulary."""
        term = URIRef(uri)
        owners,pairs,_ = self.describe(uri)
        if term in LABEL_PROPERTIES and not pairs:
            return PropertyMapping(uri=uri, roles=["label"], legal_roles=[],
                rationale="RDF/SKOS standard label; deterministic.")
        if not owners and not pairs:
            return PropertyMapping(uri=uri, roles=["unknown"], legal_roles=[],
                rationale="No observed ABox assertions; unused mapping.")
        if not pairs and set(owners)=={"semantic"}:
            # Arbitrary textual predicates can be aliases, definitions or facts.
            # Standard annotations and typed non-text values need no model.
            if term in DESCRIPTION_PROPERTIES:
                role="description"
            elif all(isinstance(o,Literal) and o.datatype is not None
                     and o.datatype not in (XSD.string,RDF.langString) for _,o in self.rows[uri]):
                role="literal"
            else:
                return None
            return PropertyMapping(uri=uri, roles=[role], legal_roles=[],
                rationale="Standard description or typed non-text semantic value; preserve as descriptor/fact.")
        return None

    def declared_kind_check(self, uri):
        owners,pairs,_ = self.describe(uri)
        p = URIRef(uri)
        if owners and (p,RDF.type,OWL.ObjectProperty) in self.graph:
            raise ValueError(f"Declared object property has actual literal values: {uri}")
        if pairs and (p,RDF.type,OWL.DatatypeProperty) in self.graph:
            raise ValueError(f"Declared datatype property has actual resource values: {uri}")

    def qualifier_direction(self, row):
        """Only decide orientation of an already selected legal dependency.

        A relation's role and whether it is a dependency still require semantics.
        If roles overlap at both ends or do not resolve every observed pair,
        there is no deterministic direction.
        """
        target_roles = set(row.legal_roles) & QUALIFIER
        if not target_roles or row.dependency_direction == "none":
            return None
        directions = set()
        saw = False
        for s,o in self.rows[row.uri]:
            if self.kind.get(s) != "semantic" or self.kind.get(o) != "semantic":
                continue
            saw = True
            a,b = bool(self.legal[s] & target_roles),bool(self.legal[o] & target_roles)
            if a == b:
                return None
            directions.add("reverse" if a else "forward")
        return next(iter(directions)) if saw and len(directions)==1 else None

    def normalize(self, row):
        """Return constrained mapping + explicit field changes, or reject ambiguity.

        A topology-compatible role is not a proof of legal meaning. Never promote
        a non-evidence role into evidence merely because endpoints differ.
        """
        self.declared_kind_check(row.uri)
        owners,pairs,allowed = self.describe(row.uri)
        roles = set(row.roles)
        if owners or pairs:
            if not roles <= allowed:
                raise ValueError(f"Role(s) {sorted(roles-allowed)} contradict actual endpoint/value kinds: {row.uri}; allowed={sorted(allowed)}")
        # 'unknown' on a classified concept-concept relation would trigger
        # GraphStore's generic semantic fallback. Abstain explicitly instead.
        if "unknown" in roles and pairs:
            row = row.model_copy(update={"roles":["ignore"]})
            roles = {"ignore"}
            changes = [{"uri": row.uri, "field":"roles","before":["unknown"],"after":["ignore"],
                        "reason":"explicit abstention; no implicit concept relation"}]
        else:
            changes = []
        updates = {}
        def set_field(field, value, why):
            before = getattr(row, field)
            if before != value:
                updates[field] = value
                changes.append({"uri":row.uri,"field":field,"before":before,"after":value,"reason":why})

        cross=set()
        if pairs.get(("semantic","source")): cross.add("forward")
        if pairs.get(("source","semantic")): cross.add("reverse")
        # Evidence and cross-layer reference navigation has an exact runtime
        # contract: concept -> source. No LLM decision is needed for direction.
        if cross and roles & {"evidence","reference"}:
            expected = "both" if len(cross)==2 else next(iter(cross))
            # One global direction must also serve source-to-source roles.
            if pairs.get(("source","source")) and roles & {"structural","reference"}:
                if not cross <= DIRECTIONS[row.direction]:
                    raise ValueError(f"Mixed source-source and cross-layer navigation needs an explicit consistent direction: {row.uri}")
            else:
                set_field("direction", expected, "actual semantic/source endpoint orientation")
        if roles & {"structural","reference","evidence"} and updates.get("direction",row.direction)=="none":
            raise ValueError(f"Missing navigation direction: {row.uri}")
        if "semantic" not in roles:
            set_field("dependency_direction","none","only semantic relations may have legal dependency traversal")
        else:
            d = self.qualifier_direction(row)
            if d:
                set_field("dependency_direction",d,"unique qualifying endpoint direction for declared dependency")
        if "source_text" in roles:
            if owners and not owners["source"]:
                raise ValueError(f"Original evidence text is not on a classified source: {row.uri}")
            for c in row.source_text_classes:
                cr = self.class_roles.get(c, (set(),set()))[0]
                if not cr & {"source","container"} or "semantic_entity" in cr:
                    raise ValueError(f"Source text scope must identify a source class: {row.uri}: {c}")
            if owners["semantic"]:
                if not row.source_text_classes:
                    raise ValueError(f"Mixed semantic/source literal values require explicit source text class scope: {row.uri}")
                for s,o in self.rows[row.uri]:
                    if isinstance(o,Literal) and self.kind[s]=="semantic" and set(row.source_text_classes)&self.types[s]:
                        raise ValueError(f"Source text scope includes a semantic owner: {row.uri}")
                if not roles & {"description","label"}:
                    raise ValueError(f"Mixed source text and semantic values require a compatible descriptor role; cannot discard semantic values: {row.uri}")
        if owners["semantic"] and roles & {"metadata","identifier","order"} and not roles & {"label","description","source_text"}:
            raise ValueError(f"Source-only metadata mapping would discard semantic literal facts: {row.uri}")
        return row.model_copy(update=updates),changes

    def complete_unused_inverses(self, mappings):
        """Inherit only exact OWL inverse/equivalent semantics for unused properties."""
        by_uri={r.uri:r for r in mappings}
        observed={uri for uri in by_uri if self.rows[uri]}
        for uri,r in list(by_uri.items()):
            if uri in observed or r.roles!=["unknown"]:
                continue
            term=URIRef(uri)
            candidates=[]
            for pred, flip in ((OWL.inverseOf,True),(OWL.equivalentProperty,False)):
                for peer in set(self.graph.objects(term,pred))|set(self.graph.subjects(pred,term)):
                    other=by_uri.get(str(peer))
                    if str(peer) not in observed or not other or not set(other.roles)&RELATION:
                        continue
                    candidates.append((tuple(other.roles),tuple(other.legal_roles),
                        FLIP[other.direction] if flip else other.direction,
                        FLIP[other.dependency_direction] if flip else other.dependency_direction,str(peer)))
            signatures={x[:4] for x in candidates}
            if len(signatures)==1:
                roles,legal,d,dep=next(iter(signatures))
                by_uri[uri]=r.model_copy(update={"roles":list(roles),"legal_roles":list(legal),
                    "direction":d,"dependency_direction":dep,"rationale":"Unused property; derived from explicit OWL inverse/equivalent assertion."})
        return [by_uri[r.uri] for r in mappings]

    def validate_schema_links(self, mappings):
        by_uri={r.uri:r for r in mappings}
        for a,p,b in self.graph:
            if p not in (OWL.inverseOf, OWL.equivalentProperty):
                continue
            x,y=by_uri.get(str(a)),by_uri.get(str(b))
            if not x or not y or not self.rows[x.uri] or not self.rows[y.uri]:
                continue
            shared=set(x.roles)&set(y.roles)&RELATION
            if shared & {"evidence","reference","structural"}:
                yd=FLIP[y.direction] if p==OWL.inverseOf else y.direction
                if not DIRECTIONS[x.direction]&DIRECTIONS[yd]:
                    raise ValueError(f"Incompatible observed inverse/equivalent navigation: {a} / {b}")
            if "semantic" in shared and x.dependency_direction!="none" and y.dependency_direction!="none":
                yd=FLIP[y.dependency_direction] if p==OWL.inverseOf else y.dependency_direction
                if not DIRECTIONS[x.dependency_direction]&DIRECTIONS[yd]:
                    raise ValueError(f"Incompatible observed inverse/equivalent dependencies: {a} / {b}")


def validate_operational_profile(graph, profile):
    """Check a previously saved automatic profile without changing it."""
    classes,props=schema_terms(graph)
    if {r.uri for r in profile.classes}!={str(c) for c in classes if isinstance(c,URIRef) and not is_standard(c)}:
        raise ValueError("Cached automatic profile does not cover the exact discovered class inventory.")
    if {r.uri for r in profile.properties}!={str(p) for p in props if isinstance(p,URIRef)}:
        raise ValueError("Cached automatic profile does not cover the exact discovered property inventory.")
    inventory=EndpointInventory(graph,profile.classes)
    for row in profile.properties:
        if not inventory.rows[row.uri]:
            continue
        automatic=inventory.automatic_mapping(row.uri)
        if automatic and set(row.roles)!=set(automatic.roles):
            raise ValueError(f"Cached profile conflicts with deterministic literal/label policy: {row.uri}")
        _,changes=inventory.normalize(row)
        if changes:
            raise ValueError(f"Cached profile violates deterministic navigation or role contract: {row.uri}: {changes}")
    inventory.validate_schema_links(profile.properties)
    return inventory


def audit_projection(store):
    """Every classified evidence assertion between actual concept/source endpoints
    must survive projection as a direct anchor. No fixed coverage percentage."""
    admitted={e.id for u in store.descriptors for _,e in store.anchors[u] if "evidence" in e.roles}
    reference={e.id for u in store.descriptors for _,e in store.anchors[u] if "reference" in e.roles}
    eligible=set()
    all_cross=set()
    for e in store.edges.values():
        a,b=e.subject,e.object
        if ((a in store.descriptors and b in store.sources) or
                (b in store.descriptors and a in store.sources)):
            all_cross.add(e.id)
            if "evidence" in e.roles:
                eligible.add(e.id)
    blocked=eligible-admitted
    per_predicate=defaultdict(Counter)
    for eid in all_cross:
        e=store.edges[eid]
        per_predicate[e.predicate]["cross_layer_assertions"]+=1
        if eid in admitted:per_predicate[e.predicate]["evidence_anchors"]+=1
        elif eid in reference:per_predicate[e.predicate]["reference_anchors"]+=1
        else:per_predicate[e.predicate]["without_anchor"]+=1
    return {"eligible_evidence_edges":len(eligible),
            "admitted_evidence_edges":len(admitted),
            "blocked_evidence_edges":len(blocked),
            "reference_anchor_edges":len(reference),
            "all_cross_layer_edges":len(all_cross),
            "cross_layer_edges_without_anchor":len(all_cross-admitted-reference),
            "concepts_with_evidence_anchor":sum(any("evidence" in e.roles for _,e in store.anchors[u]) for u in store.descriptors),
            "by_cross_layer_property":{p:dict(c) for p,c in sorted(per_predicate.items())},
            "passed":not blocked and admitted==eligible}
