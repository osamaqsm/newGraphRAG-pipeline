"""Ablation tests: source text cannot influence graph-only discovery or ranking."""
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

from app.config import Settings
from app.knowledge_graph.models import Candidate, Edge, EvidenceUnit, Path
from app.retrieval.evidence_retrieval import discover_evidence
from app.retrieval.evidence_ranking import rank_and_merge
from app.retrieval.graph_traversal import graph_search


def evidence(uri, text):
    return EvidenceUnit(uri, uri, text, 0, 0, len(text), uri, uri, ())


def anchor(seed, source):
    return Edge(seed + ">" + source, seed, "https://example.test/evidence",
                source, frozenset({"evidence"}), frozenset(), "forward", "none", "")


class NoSourceVectors(dict):
    """Fail immediately if inference tries to read a source embedding."""
    def __getitem__(self, key):
        assert not key.startswith("evidence:"), key
        return super().__getitem__(key)


class GraphOnlyTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(_env_file=None, legal_mode=True,
                                 max_source_expansions=1,
                                 evidence_ranking_mode="graph_only")
        self.embed = [1., 0.]
        self.strong = evidence("strong", "not related")
        self.weak = evidence("weak", "exact match topic")
        self.isolated = evidence("isolated", "exact match topic")
        self.edges = [anchor("A", "strong"), anchor("B", "weak")]
        self.store = SimpleNamespace(
            anchors=defaultdict(list, {"A": [("strong", self.edges[0])],
                                       "B": [("weak", self.edges[1])]}),
            sources={e.source_uri: object() for e in (self.strong, self.weak, self.isolated)},
            evidence={e.id: e for e in (self.strong, self.weak, self.isolated)},
            evidence_by_source=defaultdict(list, {e.source_uri: [e.id] for e in (self.strong, self.weak, self.isolated)}),
            children=defaultdict(list), parents=defaultdict(list), references=defaultdict(list),
            nodes={u: SimpleNamespace(legal_roles=frozenset())
                   for u in ("A", "B", "strong", "weak", "isolated")},
            edges={e.id: e for e in self.edges},
            descriptors={"A": "topic", "B": "another topic"},
            semantic_edges=defaultdict(list),
        )
        self.paths = [Path("A", "A", 1., visited=("A",)), Path("B", "B", .9, visited=("B",))]
        self.vectors = {"evidence:strong": [-1., 0.],
                        "evidence:weak": [1., 0.], "evidence:isolated": [1., 0.]}

    def discover(self, settings, vectors):
        return discover_evidence(self.store, vectors, self.embed, self.paths, "I1", settings)[0]

    def test_frontier_uses_only_graph_score_under_same_budget(self):
        with patch("app.retrieval.evidence_retrieval.cosine", side_effect=AssertionError("source cosine")):
            found = self.discover(self.settings, NoSourceVectors())
        self.assertEqual(set(found), {"strong"})
        self.assertEqual(found["strong"].paths[0].visited, ("A", "strong"))
        hybrid = self.discover(self.settings.model_copy(update={"evidence_ranking_mode": "hybrid"}), self.vectors)
        self.assertEqual(set(hybrid), {"weak"})

    def test_ranking_uses_only_graph_score_and_keeps_reachability(self):
        settings = self.settings.model_copy(update={"max_source_expansions": 20})
        found = self.discover(settings, NoSourceVectors())
        self.assertEqual(set(found), {"strong", "weak"})
        issue = SimpleNamespace(lexical_query="exact match topic")
        with patch("app.retrieval.evidence_ranking.cosine", side_effect=AssertionError("source cosine")), \
             patch("app.retrieval.evidence_ranking.bm25_scores", side_effect=AssertionError("source BM25")):
            ranked = rank_and_merge({"I1": found}, {"I1": issue}, {"I1": self.embed}, NoSourceVectors(), settings)
        self.assertEqual([c.evidence.id for c in ranked], ["strong", "weak"])
        self.assertTrue(all(c.paths and c.paths[0].steps for c in ranked))

        # The identical candidate set is ranked differently in the existing hybrid mode.
        found = self.discover(settings, NoSourceVectors())
        hybrid = rank_and_merge({"I1": found}, {"I1": issue}, {"I1": self.embed}, self.vectors,
                                settings.model_copy(update={"evidence_ranking_mode": "hybrid"}))
        self.assertEqual([c.evidence.id for c in hybrid], ["weak", "strong"])

    def test_semantic_relation_scoring_preserved(self):
        relation = Edge("AB", "A", "https://example.test/related", "B",
                        frozenset({"semantic"}), frozenset(), "both", "none", "related")
        self.store.semantic_edges["A"] = [relation]
        self.store.semantic_edges["B"] = [relation]
        vectors = NoSourceVectors({"edge:AB": [1., 0.]})
        for mode in ("hybrid", "graph_only"):
            paths, _ = graph_search(self.store, vectors, self.embed, [("A", 1.)],
                                    self.settings.model_copy(update={"evidence_ranking_mode": mode}))
            self.assertTrue(any(p.node_uri == "B" and p.steps[0].kind == "semantic" for p in paths))
        self.assertEqual(Settings(_env_file=None).evidence_ranking_mode, "hybrid")


if __name__ == "__main__":
    unittest.main()
