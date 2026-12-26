"""Build an immutable, role-aware graph view without modifying RDF assertions."""
from collections import defaultdict,deque
from dataclasses import replace
from rdflib import RDF,RDFS,OWL,URIRef,Literal
from app.knowledge_graph.rdf_loader import instance_terms,ident,ancestors,superproperties,term_label,local_label,resource,is_standard,literals,LABEL_PROPERTIES,DESCRIPTION_PROPERTIES
from app.knowledge_graph.models import Node,Edge,Source,EvidenceUnit,PropertyMapping
from app.indexing.representation import stable_id,windows,describe_node

def direction_flip(d): return {"forward":"reverse","reverse":"forward"}.get(d,d)
def follow(direction,edge,node):
    return (node==edge.subject and direction in ("forward","both")) or (node==edge.object and direction in ("reverse","both"))
def other(edge,node): return edge.object if edge.subject==node else edge.subject
def value_str(g,t): return term_label(g,t) if resource(t) else str(t)

class GraphStore:
    def __init__(self,g,profile,settings):
        self.rdf=g;self.profile=profile;self.settings=settings
        self.nodes={};self.edges={};self.adj=defaultdict(list)
        self.sources={};self.evidence={};self.evidence_by_source=defaultdict(list)
        self.children=defaultdict(list);self.parents=defaultdict(list)
        self.references=defaultdict(list);self.anchors=defaultdict(list)
        self.semantic_edges=defaultdict(list);self.dependencies=defaultdict(list)
        self.descriptors={};self.warnings=[]
        self._build()

    def _build(self):
        g=self.rdf; cm={x.uri:x for x in self.profile.classes};pm={x.uri:x for x in self.profile.properties}
        terms=sorted(instance_terms(g),key=ident)
        term_by_id={ident(t):t for t in terms}
        prop_cache={}
        def property_map(p):
            if p in prop_cache: return prop_cache[p]
            d=pm.get(str(p))
            if d and "unknown" not in d.roles:
                prop_cache[p]=d;return d
            for parent in sorted(superproperties(g,p)-{p},key=str):
                x=pm.get(str(parent))
                if x and "unknown" not in x.roles:
                    prop_cache[p]=x;return x
            for inv in sorted(set(g.objects(p,OWL.inverseOf))|set(g.subjects(OWL.inverseOf,p)),key=str):
                x=pm.get(str(inv))
                if x and "unknown" not in x.roles:
                    found=x.model_copy(update={"uri":str(p),"direction":direction_flip(x.direction),"dependency_direction":direction_flip(x.dependency_direction)})
                    prop_cache[p]=found;return found
            # Standard annotations are technical fallbacks, not legal semantic role guesses.
            role="label" if p in LABEL_PROPERTIES else "description" if p in DESCRIPTION_PROPERTIES else "unknown"
            found=PropertyMapping(uri=str(p),roles=[role],legal_roles=[])
            prop_cache[p]=found;return found
        self.property_map=property_map
        raw={}
        for t in terms:
            u=ident(t);types=tuple(sorted(str(x) for x in g.objects(t,RDF.type) if isinstance(x,URIRef)))
            closure=ancestors(g,[URIRef(x) for x in types])
            mapped=[cm[str(x)] for x in closure if str(x) in cm]
            roles={r for x in mapped for r in x.roles if r!="unknown"}
            legal={r for x in mapped for r in x.legal_roles if r!="unknown"}
            labels=set(literals(g,t,LABEL_PROPERTIES));descriptions=set(literals(g,t,DESCRIPTION_PROPERTIES))
            texts=[];ids=[];order="";metadata=[];facts=[]
            values=sorted(g.predicate_objects(t),key=lambda x:(str(x[0]),str(x[1])))
            for p,o in values:
                if not isinstance(o,Literal): continue
                m=property_map(p);rs=set(m.roles);val=str(o)
                if "source_text" in rs:
                    scope=m.source_text_classes
                    if (not scope or set(scope)&{str(t) for t in closure}) and val.strip():
                        texts.append(val)
                if "identifier" in rs: ids.append(val)
                if "order" in rs: order=val
                if "label" in rs: labels.add(val)
                if "description" in rs and ("source_text" not in rs or "semantic_entity" in roles): descriptions.add(val)
                if "metadata" in rs: metadata.append((term_label(g,p),val))
                if not rs&{"source_text","label","description","identifier","order","metadata","ignore"}:
                    facts.append((term_label(g,p),val))
            if "source" in roles or "container" in roles or (texts and "semantic_entity" not in roles):
                roles.discard("semantic_entity");roles.add("source")
            elif "semantic_entity" not in roles:
                # ABox individuals are candidates if they have actual semantic descriptors;
                # unknown or opaque/unanchored individuals cannot generate evidence by themselves.
                if labels or descriptions or facts or types: roles.add("semantic_entity")
            if "source" not in roles: texts=[]
            # Prevent literal source text from leaking into semantic descriptors.
            descriptions.difference_update(texts)
            display=next(iter(sorted(labels)),None) or local_label(t)
            node=Node(u,types,tuple(sorted(labels)),tuple(sorted(descriptions)),frozenset(roles),frozenset(legal),tuple(facts),display)
            self.nodes[u]=node
            raw[u]=(tuple(dict.fromkeys(texts)),tuple(dict.fromkeys(ids)),order,tuple(metadata))
        # Structurally classify actual endpoints and keep actual direction/provenance.
        for s,p,o in sorted(g,key=lambda t:tuple(ident(x) for x in t)):
            if not resource(s) or not resource(o) or p==RDF.type: continue
            su,ou=ident(s),ident(o)
            if su not in self.nodes or ou not in self.nodes: continue
            a,b=self.nodes[su],self.nodes[ou]
            m=property_map(p);roles=set(m.roles)
            both_semantic="semantic_entity" in a.roles and "semantic_entity" in b.roles
            if "unknown" in roles:
                # No inferred source links; ordinary instance edges between semantic nodes stay traversable.
                roles={"semantic"} if both_semantic else {"unknown"}
            if "semantic" in roles and not both_semantic: roles.remove("semantic")
            eid=stable_id(su,str(p),ou)
            relation_description=" / ".join(literals(g,p,DESCRIPTION_PROPERTIES))[:500]
            relation_text=f"{a.display} — {term_label(g,p)} — {b.display}"
            if relation_description:relation_text+=" | "+relation_description
            edge=Edge(eid,su,str(p),ou,frozenset(roles),frozenset(m.legal_roles),m.direction,m.dependency_direction,
                relation_text)
            self.edges[eid]=edge;self.adj[su].append(edge);self.adj[ou].append(edge)
            if "semantic" in roles:
                self.semantic_edges[su].append(edge);self.semantic_edges[ou].append(edge)
                for n in (su,ou):
                    if follow(edge.dependency_direction,edge,n):
                        self.dependencies[n].append(edge)
            if "structural" in roles:
                for parent,child in ((su,ou),(ou,su)):
                    if follow(edge.direction,edge,parent) and "source" in self.nodes[parent].roles and "source" in self.nodes[child].roles:
                        self.children[parent].append((child,edge));self.parents[child].append((parent,edge))
            if roles&{"evidence","reference"}:
                for start,end in ((su,ou),(ou,su)):
                    if not follow(edge.direction,edge,start): continue
                    if "semantic_entity" in self.nodes[start].roles and "source" in self.nodes[end].roles:
                        self.anchors[start].append((end,edge))
                    elif "reference" in roles and "source" in self.nodes[start].roles and "source" in self.nodes[end].roles:
                        self.references[start].append((end,edge))
        for u,n in self.nodes.items():
            if "source" in n.roles:
                texts,ids,order,metadata=raw[u]
                tlabels=tuple(term_label(g,URIRef(t)) for t in n.types)
                self.sources[u]=Source(u,ids," / ".join(n.labels),tlabels,texts,tuple(x for x,_ in self.parents[u]),order,metadata)
        for u,s in self.sources.items():
            if not s.texts and not self.children[u]:
                self.warnings.append(f"Source has no original text or children: {u}")
            for i,text in enumerate(s.texts):
                if not text.strip(): continue
                for start,end,raw_text in windows(text,self.settings.evidence_window_tokens,self.settings.evidence_window_overlap):
                    if not raw_text.strip(): continue
                    e=EvidenceUnit(stable_id(u,i,start,end),u,raw_text,i,start,end,self.locator(u),self.source_context(u),s.identifiers,self.nodes[u].legal_roles,self.source_metadata(u))
                    self.evidence[e.id]=e;self.evidence_by_source[u].append(e.id)
        for u,n in self.nodes.items():
            if "semantic_entity" in n.roles:
                self.descriptors[u]=describe_node(n,self.semantic_edges[u],self.nodes,self.settings.descriptor_char_budget,tuple(term_label(g,URIRef(t)) for t in n.types))
        if not self.descriptors: self.warnings.append("No searchable semantic entities.")
        if not self.evidence: self.warnings.append("No citable original text units.")

    def direct_locator(self,u):
        source=self.sources[u]
        base=" / ".join(source.type_labels) or "Source"
        return " ".join(x for x in [base," / ".join(source.identifiers),source.label or (u if not source.identifiers else "")] if x)

    def locator(self,u):
        # The hierarchy is data-driven; retain one deterministic ancestry path and the exact URI separately.
        parts=[self.direct_locator(u)];seen={u};current=u
        while self.parents[current]:
            parent=next((v for v,_ in sorted(self.parents[current],key=lambda x:x[0]) if v not in seen),None)
            if not parent: break
            parts.append(self.direct_locator(parent));seen.add(parent);current=parent
        return " > ".join(reversed(parts))

    def source_context(self,u):
        return self.locator(u)
    def source_metadata(self,u):
        values=[];visited=set();todo=[u]
        while todo:
            v=todo.pop(0)
            if v in visited:continue
            visited.add(v)
            for k,value in self.sources[v].metadata:values.append((self.direct_locator(v)+" / "+k,value))
            todo.extend(p for p,_ in self.parents[v])
        return tuple(dict.fromkeys(values))

    def reachable_sources(self):
        # Unbounded structural reachability audit. Parent navigation is allowed for
        # context, but reaching a parent from a child may not fan out across siblings.
        q=deque((u,True) for u in self.descriptors);seen=set(q);sources=set()
        while q:
            u,descend=q.popleft()
            if u in self.sources:
                sources.add(u)
                neighbors=[(v,False) for v,_ in self.parents[u]]
                neighbors.extend((v,True) for v,_ in self.references[u])
                if descend:neighbors.extend((v,True) for v,_ in self.children[u])
            else:
                neighbors=[(other(e,u),True) for e in self.semantic_edges[u]]+[(v,True) for v,_ in self.anchors[u]]
            for state in neighbors:
                if state not in seen:seen.add(state);q.append(state)
        return sources
