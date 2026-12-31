"""Rank-preserving graph-path coverage improvement under the compact budget.

Only the already-reached, rank_and_merge output is eligible. No gold, query
text, similarity, graph queries, additional paths, model calls or vocabulary.
"""
from collections import defaultdict
from dataclasses import dataclass
from heapq import nlargest
from math import log1p, log2, isfinite

from app.retrieval.evidence_packing import packed_cost


@dataclass
class State:
    rank_sum: float
    sources: dict
    issue_sums: dict
    seeds: dict
    branches: dict
    score: float


def merge_max(dst, src):
    for key, value in src.items():
        dst[key] = max(dst.get(key, 0.), value)


class GraphCoverageObjective:
    """Equal-weight rank utility, issue/source coverage, and path coverage.

    Scores/paths are those retained by graph retrieval, not gold or extracted
    textual relevance. Merged paths are not attributed to specific issues.
    """

    def __init__(self, candidates, limit):
        self.candidates = list(candidates)
        candidates = self.candidates
        self.rank_weights = [1./log2(i+2) for i in range(len(candidates))]
        self.rank_den = sum(self.rank_weights[:limit])
        maxima = {}
        for c in candidates:
            for i, v in c.per_issue_scores.items():
                if not isfinite(v) or v < 0:
                    raise ValueError("Invalid graph score")
                maxima[i] = max(maxima.get(i, 0.), v)
        self.sources = []
        self.seeds = []
        self.branches = []
        pool_sources, pool_seeds, pool_branches = {}, {}, {}
        path_max = max((p.score for c in candidates for p in c.paths), default=0.)
        for c in candidates:
            q = {(i, c.evidence.source_uri): v/maxima[i]
                 for i, v in c.per_issue_scores.items() if maxima[i] > 0 and v > 0}
            seed, branch = {}, {}
            for p in c.paths:
                if not isfinite(p.score) or p.score < 0:
                    raise ValueError("Invalid path score")
                if not path_max or p.score == 0:
                    continue
                v = p.score/path_max
                seed[p.seed_uri] = max(seed.get(p.seed_uri, 0.), v)
                if p.steps:
                    # The first outgoing branch plus meaningful downstream
                    # semantic/reference/dependency transitions. The kinds
                    # are runtime graph roles, not ontology predicates.
                    # Spread the path's mass across its distinct transitions
                    # so a long path does not automatically earn more utility.
                    transitions = {(p.seed_uri, step.edge_id, step.direction)
                                   for pos, step in enumerate(p.steps)
                                   if pos == 0 or step.kind in
                                   {"semantic","legal_dependency","reference","source_reference","legal_context"}}
                    weight = v/len(transitions)
                    for k in sorted(transitions):
                        branch[k] = max(branch.get(k, 0.), weight)
            self.sources.append(q)
            self.seeds.append(seed)
            self.branches.append(branch)
            merge_max(pool_sources, q)
            merge_max(pool_seeds, seed)
            merge_max(pool_branches, branch)
        grouped = defaultdict(list)
        for (i, _), q in pool_sources.items():
            grouped[i].append(q)
        # At most K distinct sources per issue can be selected. Saturation
        # and per-issue normalization prevent prolific issues from dominating.
        self.issue_den = {i: log1p(sum(nlargest(limit, qs))) for i, qs in grouped.items()}
        self.seed_den = sum(pool_seeds.values())
        self.branch_den = sum(pool_branches.values())
        self.families = int(self.rank_den > 0) + int(bool(self.issue_den)) + int(self.seed_den > 0 or self.branch_den > 0)
        self.path_families = int(self.seed_den > 0) + int(self.branch_den > 0)

    def _value(self, rank, issue_sums, seeds, branches):
        if not self.families:
            return 0.
        value = rank/self.rank_den if self.rank_den else 0.
        if self.issue_den:
            value += sum(log1p(issue_sums.get(i, 0.))/d for i, d in self.issue_den.items())/len(self.issue_den)
        if self.path_families:
            value += ((sum(seeds.values())/self.seed_den if self.seed_den else 0.) +
                      (sum(branches.values())/self.branch_den if self.branch_den else 0.))/self.path_families
        return value/self.families

    def state(self, indices):
        source, seed, branch = {}, {}, {}
        rank = 0.
        for j in sorted(indices):
            rank += self.rank_weights[j]
            merge_max(source, self.sources[j])
            merge_max(seed, self.seeds[j])
            merge_max(branch, self.branches[j])
        issue_sums = defaultdict(float)
        for (i, _), q in source.items():
            issue_sums[i] += q
        return State(rank, source, dict(issue_sums), seed, branch,
                     self._value(rank, issue_sums, seed, branch))

    def value_after(self, state, j):
        """Exact objective of adding j to this base state, without copying maps."""
        delta = self.rank_weights[j]/self.rank_den if self.rank_den else 0.
        if self.issue_den:
            changes = defaultdict(float)
            for key, q in self.sources[j].items():
                changes[key[0]] += max(0., q-state.sources.get(key, 0.))
            delta += sum((log1p(state.issue_sums.get(i, 0.)+v) -
                          log1p(state.issue_sums.get(i, 0.)))/self.issue_den[i]
                         for i, v in changes.items())/len(self.issue_den)
        if self.path_families:
            ds = (sum(max(0., v-state.seeds.get(k, 0.)) for k, v in self.seeds[j].items())/
                  self.seed_den if self.seed_den else 0.)
            db = (sum(max(0., v-state.branches.get(k, 0.)) for k, v in self.branches[j].items())/
                  self.branch_den if self.branch_den else 0.)
            delta += (ds+db)/self.path_families
        return state.score + delta/self.families if self.families else 0.

    def protected(self, baseline, legal_mode):
        """Keep the strongest baseline support (and reached qualifier) per issue."""
        keep = set()
        for i in sorted({i for j in baseline for i in self.candidates[j].per_issue_scores}):
            options = [j for j in baseline if i in self.candidates[j].per_issue_scores]
            keep.add(max(options, key=lambda j:(self.candidates[j].per_issue_scores[i], -j)))
            if legal_mode:
                deps = [j for j in options if self.candidates[j].priority]
                if deps:
                    keep.add(max(deps, key=lambda j:(self.candidates[j].per_issue_scores[i], -j)))
        return keep


def _indices(candidates, selected):
    lookup = {c.evidence.id: j for j, c in enumerate(candidates)}
    if len(lookup) != len(candidates):
        raise ValueError("Duplicate evidence id in ranked pool")
    return {lookup[c.evidence.id] for _, c, _ in selected}


def shortlist_diagnostics(candidates, baseline, improved, settings):
    """Explain the selection without gold and without running another search."""
    objective = GraphCoverageObjective(candidates, settings.evidence_candidates)
    a, b = _indices(candidates, baseline), _indices(candidates, improved)
    keep = objective.protected(a, settings.legal_mode)
    return {"baseline_objective": objective.state(a).score,
            "improved_objective": objective.state(b).score,
            "protected_evidence_ids": [candidates[j].evidence.id for j in sorted(keep)],
            "protected_retained": keep <= b,
            "added_evidence_ids": [candidates[j].evidence.id for j in sorted(b-a)],
            "removed_evidence_ids": [candidates[j].evidence.id for j in sorted(a-b)]}


def path_coverage_shortlist(candidates, baseline, baseline_used, settings, make_payload):
    """Improve the feasible compact set by bounded, deterministic local search.

    A move adds one candidate or exchanges one unprotected candidate against
    one candidate from the pool. Only strict objective improvements are tried,
    in descending gain order. Actual packed JSON cost decides feasibility;
    neither cost nor a graph proxy claims to predict gold relevance.
    All retained candidates are output in original rank order.
    """
    if settings.evidence_ranking_mode != "graph_only":
        raise ValueError("Path coverage evidence policy requires graph_only ranking")
    candidates = list(candidates)
    limit = settings.evidence_candidates
    if not candidates:
        return [], 0
    objective = GraphCoverageObjective(candidates, limit)
    chosen = _indices(candidates, baseline)
    if len(chosen) > limit or baseline_used > settings.evidence_context_budget:
        raise ValueError("Infeasible compact baseline")
    keep = objective.protected(chosen, settings.legal_mode)
    used = baseline_used
    current = baseline
    templates = [make_payload(c, "E1") for c in candidates]

    def materialize(indices):
        return [(alias, candidates[j], {**templates[j], "evidence_id": alias})
                for pos, j in enumerate(sorted(indices), 1) for alias in [f"E{pos}"]]

    # Bounds scale with the existing shortlist cap, not the corpus size.
    # At most K accepted moves and 2K actual packing trials per move.
    # Surrogate scores are cheap; exact packing is only done for the best moves.
    for _ in range(limit):
        original = objective.state(chosen).score
        remaining = [j for j in range(len(candidates)) if j not in chosen]
        if not remaining:
            break

        def proposals():
            removals = sorted(chosen-keep)
            if len(chosen) < limit:
                removals = [None, *removals]
            for drop in removals:
                base = chosen if drop is None else chosen-{drop}
                state = objective.state(base)
                for add in remaining:
                    value = objective.value_after(state, add)
                    if value > original + 1e-12:
                        # Stable tie: higher-ranked addition, prefer removing
                        # a lower-ranked item, then retain existing evidence.
                        yield (value, -add, len(candidates) if drop is None else drop)

        accepted = False
        for _, neg_add, encoded_drop in nlargest(2*limit, proposals()):
            add = -neg_add
            drop = None if encoded_drop == len(candidates) else encoded_drop
            trial = (chosen if drop is None else chosen-{drop}) | {add}
            limited = materialize(trial)
            cost = packed_cost([p for _, _, p in limited], settings)
            if cost <= settings.evidence_context_budget:
                # Recompute using the exact feature state so floating-point
                # arithmetic never accepts a non-improving set.
                if objective.state(trial).score <= original + 1e-12:
                    continue
                chosen, current, used = trial, limited, cost
                accepted = True
                break
        if not accepted:
            break
    return current, used
