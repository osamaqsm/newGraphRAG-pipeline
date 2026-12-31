"""Lossless, request-local sharing of exactly repeated source metadata."""
from collections import Counter
import json
from app.indexing.representation import token_count

PACKING_HINT = (
    "\nEvidence may contain source_metadata_refs. Each ID refers to the matching "
    "entry in source_metadata_dictionary, containing the original qualified_key "
    "and all values. Combine these entries with the item's own source_metadata. "
    "The dictionary is identification/context only, never legal proof or a "
    "separate source to cite. Cite only the evidence IDs and original text.\n"
)


def policy(settings):
    return getattr(settings, "evidence_policy", "legacy")


def _pack_and_count(items, field, settings):
    """Return the outgoing evidence field and optional shared metadata dictionary.

    Only identical (qualified key, ordered values) pairs are shared. Different
    source-qualified names or different values remain distinct. All candidate
    text, locator, URI and other fields remain byte-for-byte unchanged.
    The input items are never mutated; selected subsets are repacked independently.
    """
    if policy(settings) == "legacy":
        original={field:items}
        return original,token_count(json.dumps(original,ensure_ascii=False))
    counts=Counter()
    for item in items:
        counts.update((k,tuple(v)) for k,v in item.get("source_metadata",{}).items())
    refs={};dictionary={};packed=[]
    for item in items:
        out=dict(item);local={};shared=[]
        for k,v in item.get("source_metadata",{}).items():
            pair=(k,tuple(v))
            if counts[pair]>1:
                if pair not in refs:
                    ref=f"M{len(refs)+1}"
                    refs[pair]=ref
                    dictionary[ref]={"qualified_key":k,"values":list(v)}
                shared.append(refs[pair])
            else:
                local[k]=list(v)
        if "source_metadata" in item:
            out["source_metadata"]=local
        if shared:
            out["source_metadata_refs"]=shared
        packed.append(out)
    fields={field:packed}
    if dictionary:
        fields["source_metadata_dictionary"]=dictionary
    # A shared encoding is not always smaller for tiny metadata. Retain the
    # original representation when it is cheaper rather than inflate the budget.
    original={field:items}
    packed_tokens=token_count(json.dumps(fields,ensure_ascii=False))
    original_tokens=token_count(json.dumps(original,ensure_ascii=False))
    if packed_tokens>=original_tokens:
        return original,original_tokens
    return fields,packed_tokens


def pack_evidence(items, field, settings):
    if policy(settings)=="legacy":return {field:items}
    return _pack_and_count(items,field,settings)[0]


def packed_cost(items, settings):
    """Evidence-only budget: the exact packed JSON fragment + per-item margin."""
    if not items:
        return 0
    _,tokens=_pack_and_count(items,"candidates",settings)
    return tokens+8*len(items)


def packing_hint(settings):
    return PACKING_HINT if policy(settings)!="legacy" else ""
