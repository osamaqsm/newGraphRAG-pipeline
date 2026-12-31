"""Request-local RDF/SPARQL traversal, using the profiled instance-edge contract.

No Python adjacency lookup or global text search is used in this backend.
The existing edge and node records are only metadata for triples returned by
SPARQL. Reads are batched and cached within one retrieval request.
"""
from collections import defaultdict
from time import perf_counter
from rdflib import BNode, URIRef
from app.indexing.representation import stable_id
from app.knowledge_graph.rdf_loader import ident
from app.knowledge_graph.graph_builder import follow, other
from app.retrieval.graph_traversal import best_paths

_VERSION = "ontology_guided_sparql_v1"
_BATCH_SIZE = 64
# Explicit adjacent triples preserve actual predicate and intermediate nodes.
# No SERVICE, inference, update, inferred inverse triples, or wildcard paths.
_QUERY = """SELECT DISTINCT ?current ?predicate ?next ?direction WHERE {
  __FRONTIER__
  {
    ?current ?predicate ?next .
    BIND("forward" AS ?direction)
  } UNION {
    ?next ?predicate ?current .
    BIND("reverse" AS ?direction)
  }
  FILTER(isIRI(?next) || isBlank(?next))
}"""
_CATEGORIES = ("semantic_edges", "dependencies", "anchors", "children",
               "parents", "references")


def _term(uri):
    return BNode(uri[2:]) if uri.startswith("_:") else URIRef(uri)


def _path_key(p):
    return (p.seed_uri, p.node_uri, tuple(s.edge_id for s in p.steps))


def diverse_frontier(paths, limit, *, seen_nodes=()):
    """Bounded, rank-preserving coverage of distinct seeds and destinations.

    Use the original path score. First reserve one best path per seed, preferring
    a new destination where available, then distinct destinations, then fill by
    score. A weaker path can survive, but no scores or candidate budgets change.
    """
    if limit <= 0:
        return []
    ranked = best_paths(paths, len(paths))
    selected, used, targets = [], set(), set()
    previous = set(seen_nodes)

    def take(p):
        key = _path_key(p)
        if len(selected) < limit and key not in used:
            selected.append(p)
            used.add(key)
            targets.add(p.node_uri)

    # Seed order is determined by the highest-scoring path, never a domain ID.
    by_seed = defaultdict(list)
    for p in ranked:
        by_seed[p.seed_uri].append(p)
    for candidates in by_seed.values():
        if len(selected) >= limit:
            break
        take(next((p for p in candidates
                   if p.node_uri not in targets and p.node_uri not in previous),
                  next((p for p in candidates if p.node_uri not in targets), candidates[0])))
    for p in ranked:
        if p.node_uri not in targets and p.node_uri not in previous:
            take(p)
    for p in ranked:
        if p.node_uri not in targets:
            take(p)
    for p in ranked:
        take(p)
    # The original order/tie-breaking also controls processing within budgets.
    return best_paths(selected, limit)


class _Adjacency:
    """Expose only SPARQL-discovered neighbours via the existing read contract."""
    def __init__(self, view, category):
        self.view, self.category = view, category

    def __getitem__(self, uri):
        self.view.prefetch([uri])
        return self.view._cache[uri][self.category]


class SparqlTraversalView:
    version = _VERSION

    def __init__(self, store, *, adaptive=True):
        self._store = store
        self.adaptive = adaptive
        self._cache = {}
        self._seen_edges = set()
        self.query_count = 0
        self.result_rows = 0
        self.query_seconds = 0.0
        for key in _CATEGORIES:
            setattr(self, key, _Adjacency(self, key))

    def __getattr__(self, key):
        # Only metadata and exact original text are delegated. Adjacency and
        # graph traversal are deliberately not available as a fallback.
        if key in {"nodes", "edges", "descriptors", "sources", "evidence",
                   "evidence_by_source", "profile", "settings", "rdf"}:
            return getattr(self._store, key)
        raise AttributeError(key)

    def select_frontier(self, paths, limit, *, seen_nodes=()):
        if not self.adaptive:
            return best_paths(paths, limit)
        return diverse_frontier(paths, limit, seen_nodes=seen_nodes)

    def diagnostics(self):
        return {"sparql_query_count": self.query_count,
                "sparql_result_rows": self.result_rows,
                "sparql_query_seconds": self.query_seconds,
                "sparql_cached_nodes": len(self._cache),
                "sparql_asserted_edges": len(self._seen_edges)}

    def prefetch_if_uncached(self, uri, pending):
        if uri not in self._cache:
            self.prefetch([uri, *pending])

    def prefetch(self, uris):
        missing = sorted(set(uris) - self._cache.keys())
        if not missing:
            return
        for uri in missing:
            if uri not in self.nodes:
                raise ValueError("SPARQL frontier contains an unknown instance node")
        named = [u for u in missing if not u.startswith("_:")]
        for start in range(0, len(named), _BATCH_SIZE):
            batch = named[start:start + _BATCH_SIZE]
            values = "VALUES ?current { " + " ".join(_term(u).n3() for u in batch) + " }"
            self._execute(batch, _QUERY.replace("__FRONTIER__", values))
        # SPARQL syntax cannot name existing RDF blank nodes in VALUES.
        # RDFLib initial bindings address the actual blank node identity.
        for uri in missing:
            if uri.startswith("_:"):
                self._execute([uri], _QUERY.replace("__FRONTIER__", ""),
                              {"current": _term(uri)})

    def _execute(self, batch, query, bindings=None):
        buckets = {u: [] for u in batch}
        start = perf_counter()
        self.query_count += 1
        # Any query failure propagates. Never substitute the Python backend.
        rows = self.rdf.query(query, initBindings=bindings or {})
        for row in rows:
            self.result_rows += 1
            current = ident(row.current)
            target = ident(row.next)
            direction = str(row.direction)
            if current not in buckets or direction not in {"forward", "reverse"}:
                raise ValueError("Unexpected SPARQL frontier binding")
            subject, obj = (current, target) if direction == "forward" else (target, current)
            # Exact asserted instance edge, with existing role/profile metadata.
            eid = stable_id(subject, str(row.predicate), obj)
            edge = self.edges.get(eid)
            if edge is None:
                # Schema, type, and non-instance RDF triples are not traversal edges.
                continue
            if (edge.subject, edge.predicate, edge.object) != (subject, str(row.predicate), obj):
                raise ValueError("SPARQL triple and profiled edge differ")
            self._seen_edges.add(eid)
            buckets[current].append((edge, direction))
        self.query_seconds += perf_counter() - start
        for uri, incident in buckets.items():
            self._cache[uri] = self._classify(uri, incident)

    def _classify(self, uri, incident):
        out = {key: [] for key in _CATEGORIES}
        # Match the original GraphStore ordering, independent of engine order.
        for edge, direction in sorted(incident, key=lambda x: (
                x[0].subject, x[0].predicate, x[0].object, x[1])):
            target = other(edge, uri)
            roles = edge.roles
            here, there = self.nodes[uri].roles, self.nodes[target].roles
            if "semantic" in roles:
                out["semantic_edges"].append(edge)
                if edge.dependency_direction in (direction, "both"):
                    out["dependencies"].append(edge)
            if "structural" in roles and "source" in here and "source" in there:
                if follow(edge.direction, edge, uri):
                    out["children"].append((target, edge))
                if follow(edge.direction, edge, target):
                    out["parents"].append((target, edge))
            if roles & {"evidence", "reference"} and follow(edge.direction, edge, uri):
                if "semantic_entity" in here and "source" in there:
                    out["anchors"].append((target, edge))
                elif "reference" in roles and "source" in here and "source" in there:
                    out["references"].append((target, edge))
        return out
