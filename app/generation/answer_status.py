"""Question-relative completeness and applicability, independent of retrieval warnings."""
from typing import Literal
from app.knowledge_graph.models import StrictModel

Applicability = Literal["applicable","not_applicable","undetermined","informational"]

class IssueAssessment(StrictModel):
    issue_id: str
    completion: Literal["complete","partial","unsupported"]
    applicability: Applicability
    missing: list[str]
    caveats: list[str]

def unique_messages(messages):
    """Exact whitespace-normalized deduplication; semantic consolidation belongs to audit."""
    output=[];seen=set()
    for message in messages:
        key=" ".join(message.split())
        if key and key not in seen:
            output.append(key);seen.add(key)
    return output

def finalize_status(issues, accepted, rejected, assessments, arabic):
    """An LLM assessment is necessary, not sufficient: enforce deterministic gates."""
    by_issue={a.issue_id:a for a in assessments}
    supported={claim.issue_id for claim in accepted}
    rejected_issues={r.get("issue_id") for r in rejected}
    assessed=[];missing=[];caveats=[]
    no_claim=("لا توجد إجابة مدعومة لهذا الجزء من السؤال." if arabic else "No supported answer for this issue.")
    no_audit=("لم يكتمل التحقق من تغطية هذا الجزء." if arabic else "Issue coverage was not verified.")
    need_app=("لم يثبت انطباق الحكم على الحالة المطلوبة." if arabic else "Applicability to the requested case remains undetermined.")
    rejected_msg=("لم تُقبل بعض الادعاءات بعد التحقق." if arabic else "Some claims did not pass verification.")
    for issue_id,issue in issues.items():
        a=by_issue.get(issue_id)
        question_type=issue.question_type
        if a is None:
            a=IssueAssessment(issue_id=issue_id,completion="partial" if issue_id in supported else "unsupported",
                              applicability="undetermined",missing=[no_audit],caveats=[])
        blockers=list(a.missing)
        completion=a.completion
        applicability=a.applicability
        # A question about the general rule does not ask for an individual eligibility verdict.
        if question_type=="informational":applicability="informational"
        if question_type=="applicability" and applicability not in ("applicable","not_applicable"):
            applicability="undetermined"
            blockers.append(need_app)
        # For calculations the semantic audit must check the specific result, inputs, and arithmetic.
        if issue_id not in supported:
            completion="unsupported";blockers.append(no_claim)
            if question_type!="informational":applicability="undetermined"
        elif completion!="complete" or blockers or issue_id in rejected_issues:
            completion="partial"
            if issue_id in rejected_issues:
                blockers.append(rejected_msg)
                if question_type!="informational":applicability="undetermined"
            if not blockers:blockers.append(no_audit)
        blockers=unique_messages(blockers)
        caution=unique_messages(a.caveats)
        missing.extend(blockers);caveats.extend(caution)
        assessed.append({"issue_id":issue_id,"question_type":question_type,"completion":completion,
                         "applicability":applicability,"missing":blockers,"caveats":caution})
    if rejected:missing.append(rejected_msg)
    all_complete=bool(assessed) and all(a["completion"]=="complete" for a in assessed)
    status="answered" if accepted and all_complete and not rejected else "partial" if accepted else "insufficient_evidence"
    # Aggregate applicability only for non-informational issues; per-issue assessments are authoritative.
    values={a["applicability"] for a in assessed if a["question_type"]!="informational"}
    applicability=next(iter(values)) if len(values)==1 else "undetermined" if values else "informational"
    return status,applicability,unique_messages(missing),unique_messages(caveats),assessed
