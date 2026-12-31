"""Source-aware, graph-constrained ordering of an immutable reached pool.

No graph expansion, index, model, embeddings, gold, legal identifiers or URI
patterns. The original order is an explicit control. Scores below are ranking
signals, not legal confidence or proof of a proposition.
"""
from collections import defaultdict
from math import isfinite

from app.indexing.search import bm25_scores

ORDERINGS = ("original", "source_graph", "source_hybrid")


def ordering_metadata(ordering):
    if ordering not in ORDERINGS:
        raise ValueError("Unknown evidence ordering")
    return {
        "method": ordering,
        "uses_source_text": ordering == "source_hybrid",
        "only_graph_reached_candidates": True,
        "additional_api_calls": 0,
        "version": "source-ordering.v1" if ordering != "original" else None,
    }


def _ranks(scores):
    """Competition ranks: exact ties have equal rank, no artificial URI bias."""
    result = {}
    previous = None
    for pos, (key, score) in enumerate(sorted(scores.items(), key=lambda x: -x[1]), 1):
        if pos == 1 or score != previous:
            rank = pos
        result[key] = rank
        previous = score
    return result


def _rrf(signals, keys, k):
    ranks = [_ranks(x) for x in signals if x]
    return {key: sum(1.0 / (k + r[key]) for r in ranks if key in r) for key in keys}


def _positive_scores(scores):
    return {key: val for key, val in scores.items() if val > 0}


def _check_score(score):
    if not isfinite(score) or score < 0:
        raise ValueError("Non-finite or negative graph relevance")


def reorder_candidates(candidates, issues, settings, audit=None):
    """Return a full permutation; never modify any Candidate or its paths.

    Source graph quality = max per-issue path score over its reached windows.
    Global corroboration = sum of strongest retained path per distinct seed
    across the source's reached windows. It is a source prior, NOT independent
    legal proof, and does not assign merged paths to a specific issue.

    Source graph RRF combines these two signals. Hybrid adds a single lexical
    rank (BM25 over the issue's reached windows, max per source) to the graph
    rank. Missing lexical scores get no lexical vote. For within-source ordering
    use per-window graph scores (hybrid: graph + positive lexical RRF).
    Interleave sources/windows by source_position * window_position, preferring
    the earlier window on a tie. This softly delays repetitions without banning
    second windows or grouping unrelated URI/parent/child nodes together.
    """
    candidates = list(candidates)
    method = getattr(settings, "evidence_ordering", "original")
    metadata = ordering_metadata(method)
    if audit is not None:
        audit.update(metadata)
    if method == "original":
        return candidates
    if settings.evidence_ranking_mode != "graph_only" or settings.evidence_policy != "compact":
        raise ValueError("Source ordering requires graph_only source discovery and compact packing")
    if not candidates:
        return []
    if not issues:
        raise ValueError("Source ordering requires the actual query issues")
    original_pos = {c.evidence.id: j for j, c in enumerate(candidates)}
    if len(original_pos) != len(candidates):
        raise ValueError("Duplicate graph-reached evidence ID")
    by_id = {c.evidence.id: c for c in candidates}
    by_issue = {i: defaultdict(list) for i in issues}
    source_seed = defaultdict(dict)
    for c in candidates:
        if not c.issue_ids or set(c.per_issue_scores) != c.issue_ids or not c.issue_ids <= set(issues):
            raise ValueError("Missing or inconsistent graph issue provenance")
        u = c.evidence.source_uri
        for i, score in c.per_issue_scores.items():
            _check_score(score)
            by_issue[i][u].append(c.evidence.id)
        for p in c.paths:
            _check_score(p.score)
            source_seed[u][p.seed_uri] = max(source_seed[u].get(p.seed_uri, 0.), p.score)
    corroboration = {u: sum(x[k] for k in sorted(x)) for u, x in source_seed.items()}
    k = settings.rrf_k
    per_issue_order = {}
    details = {}
    for issue_id, groups in by_issue.items():
        if not groups:
            per_issue_order[issue_id] = []
            continue
        windows = [eid for eids in groups.values() for eid in eids]
        graph_window = {eid: by_id[eid].per_issue_scores[issue_id] for eid in windows}
        graph_source = {u: max(graph_window[e] for e in eids) for u, eids in groups.items()}
        support_source = _positive_scores({u: corroboration.get(u, 0.) for u in groups})
        graph_fused = _rrf([graph_source, support_source], groups, k)
        lexical = {}
        lexical_source = {}
        if method == "source_hybrid":
            # This is the only point where the original source text is read for
            # relevance. BM25 corpus is issue-specific graph-reached evidence;
            # not an article index, and cannot introduce a new candidate.
            lexical = _positive_scores({eid: round(score, 12) for eid, score in bm25_scores(
                issues[issue_id].lexical_query,
                {eid: by_id[eid].evidence.text for eid in windows}).items()})
            lexical_source = _positive_scores({
                u: max((lexical.get(e, 0.) for e in eids), default=0.)
                for u, eids in groups.items()})
        final_source = (_rrf([graph_fused, lexical_source], groups, k)
                        if lexical_source else graph_fused)
        source_order = sorted(groups, key=lambda u: (-final_source[u], -graph_fused[u],
                              min(original_pos[eid] for eid in groups[u])))
        scheduled = []
        for source_pos, uri in enumerate(source_order, 1):
            eids = groups[uri]
            gs = {e: graph_window[e] for e in eids}
            ls = {e: lexical[e] for e in eids if e in lexical}
            # Within-source ranks only compare that source's windows;
            # between-source competition was already decided above.
            if method == "source_hybrid" and ls:
                ws = _rrf([gs, ls], eids, k)
                eids = sorted(eids, key=lambda e: (-ws[e], -gs[e], original_pos[e]))
            else:
                eids = sorted(eids, key=lambda e: (-gs[e], original_pos[e]))
            for window_pos, eid in enumerate(eids, 1):
                scheduled.append((source_pos * window_pos, window_pos,
                                  source_pos, original_pos[eid], eid))
        per_issue_order[issue_id] = [r[-1] for r in sorted(scheduled)]
        if audit is not None:
            details[issue_id] = {
                "source_order": [
                    {"source_uri": u, "max_graph_score": graph_source[u],
                     "distinct_seed_count": len(source_seed.get(u, {})),
                     "seed_support": corroboration.get(u, 0.),
                     "graph_fusion_score": graph_fused[u],
                     "bm25_max": lexical_source.get(u, 0.) if method == "source_hybrid" else None,
                     "final_source_rank_score": final_source[u]}
                    for u in source_order],
                "ordered_evidence_ids": per_issue_order[issue_id],
            }
    # Retain the original legal architecture: best representative and one
    # reached dependency per issue, then balanced interleaving. Skip already
    # emitted IDs without consuming that issue's next turn.
    ordered = []
    seen = set()
    def add(eid):
        if eid not in seen:
            ordered.append(eid)
            seen.add(eid)
    for ids in per_issue_order.values():
        if ids:
            add(ids[0])
    if settings.legal_mode:
        for ids in per_issue_order.values():
            dep = next((eid for eid in ids if by_id[eid].priority), None)
            if dep is not None:
                add(dep)
    iters = [iter(ids) for ids in per_issue_order.values()]
    while iters:
        active = []
        for it in iters:
            for eid in it:
                if eid not in seen:
                    add(eid)
                    active.append(it)
                    break
        iters = active
    if len(ordered) != len(candidates) or set(ordered) != set(by_id):
        raise ValueError("Source ordering changed the graph-reached pool")
    if audit is not None:
        audit["issues"] = details
        audit["ordered_evidence_ids"] = ordered
    return [by_id[eid] for eid in ordered]
