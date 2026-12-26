"""One bounded, same-evidence attempt to repair incomplete verified answers."""
from app.generation.answer_generator import generate_draft
from app.generation.citation_verifier import verify_claims
from app.generation.answer_status import finalize_status


def _quality(details, accepted, rejected):
    status,_,_,_,issues=details
    return (status=="answered",sum(x["completion"]=="complete" for x in issues),
            len({c.issue_id for c in accepted}),-len(rejected),len(accepted))


def repair_if_needed(question,plan,issues,draft,selected,selection,llm,settings,arabic,
                     accepted,rejected,assessments):
    initial=finalize_status(issues,accepted,rejected,assessments,arabic)
    info={"attempted":False,"adopted":False,"initial_status":initial[0]}
    original=(accepted,rejected,assessments,info)
    # Do not turn a genuine no-claim abstention into pressure to manufacture an answer.
    if not settings.answer_repair_enabled or initial[0]=="answered" or not draft.claims:
        return original
    supported_issues={item.issue_id for item in selection.issues if item.evidence_ids}
    incomplete={a["issue_id"] for a in initial[4] if a["completion"]!="complete"} & supported_issues
    if not incomplete:
        return original
    info.update(attempted=True,initial_rejected_claims=rejected,
                incomplete_issue_ids=sorted(incomplete))
    context={"incomplete_issue_ids":sorted(incomplete),
             "accepted_claims":[c.model_dump() for c in accepted],
             "rejected_claims":[c.model_dump() for c in draft.claims
                                 if c.claim_id in {r.get("claim_id") for r in rejected}],
             "rejection_reasons":rejected,"issue_assessments":initial[4]}
    try:
        extra=generate_draft(question,plan,selected,selection,llm,settings,repair_context=context)
        # Preserve all accepted claims. Canonicalize new IDs and discard duplicate claims.
        seen={(c.issue_id," ".join(c.text.split())) for c in accepted}
        ids={c.claim_id for c in accepted};new=[]
        for c in extra.claims:
            key=(c.issue_id," ".join(c.text.split()))
            if c.issue_id not in incomplete or key in seen:
                continue
            seen.add(key)
            cid=f"repair-{len(new)+1}"
            while cid in ids:cid+="-"
            ids.add(cid);new.append(c.model_copy(update={"claim_id":cid}))
        if not new:
            info["outcome"]="no_new_claims";return original
        combined=draft.model_copy(update={"claims":[*accepted,*new],
                         "limitations":extra.limitations,"applicability":extra.applicability})
        a,r,v=verify_claims(question,issues,combined,selected,selection,llm,settings)
        final=finalize_status(issues,a,r,v,arabic)
        info["repair_status"]=final[0]
        # A second audit must retain every previously verified claim; no destructive retry.
        if (not {c.claim_id for c in accepted}<={c.claim_id for c in a}
                or _quality(final,a,r)<=_quality(initial,accepted,rejected)):
            info["outcome"]="no_verified_improvement";return original
        info.update(adopted=True,outcome="verified_improvement")
        return a,r,v,info
    except Exception as exc:
        # A failed optional retry never discards the verified initial answer.
        info.update(outcome="repair_failed",error_type=type(exc).__name__)
        return original
