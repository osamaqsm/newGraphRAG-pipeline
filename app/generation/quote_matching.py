"""Recover verbatim source spans, never paraphrases or approximate word matches."""
import unicodedata

# Punctuation displaced by document extraction, not mathematical symbols.
_PROSE_PUNCTUATION = frozenset(".,،؛;:")


def _canonical(text, prose=False):
    """Return normalized characters and their original character offsets.

    Only layout whitespace, format controls, and (in the optional second pass)
    nonnumeric prose punctuation are treated as layout. Keep every letter, digit,
    mathematical operator, decimal separator adjacent to a number, and negation.
    """
    chars=[]; offsets=[]
    left=None
    right=[None]*len(text)
    next_char=None
    for i in range(len(text)-1,-1,-1):
        right[i]=next_char
        if not text[i].isspace() and unicodedata.category(text[i])!="Cf":
            next_char=text[i]
    for i,ch in enumerate(text):
        if unicodedata.category(ch)=="Cf":
            continue
        if ch.isspace() or (prose and ch in _PROSE_PUNCTUATION
                and not any(c and (c.isdecimal() or c in "+-−×÷*/%=٫٬") for c in (left,right[i]))):
            if chars and chars[-1]!=" ":
                chars.append(" ");offsets.append(i)
        else:
            chars.append(ch);offsets.append(i)
        if not ch.isspace():
            left=ch
    if chars and chars[-1]==" ":
        chars.pop();offsets.pop()
    return "".join(chars),offsets


def match_original_quote(quote, original):
    """Return a contiguous, exact original substring or None.

    The strict pass allows original whitespace/layout. The prose pass accepts
    only an unambiguous normalized match. In every case the returned quotation
    is copied from the selected text, rather than trusting the model's string.
    """
    if not quote.strip():
        return None
    if quote in original:
        return quote
    for prose in (False,True):
        q,_=_canonical(quote,prose)
        src,offsets=_canonical(original,prose)
        if not q or not any(c.isalnum() for c in q):
            continue
        start=src.find(q)
        if start<0:
            continue
        # Do not repair a fragment embedded inside a longer word/number.
        end=start+len(q)
        if (start and src[start-1].isalnum() and q[0].isalnum()) or (
                end<len(src) and src[end].isalnum() and q[-1].isalnum()):
            continue
        if prose and src.find(q,start+1)>=0:
            continue
        return original[offsets[start]:offsets[end-1]+1]
    return None
