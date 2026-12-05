"""Prompt-injection screening, retrieved-document sanitising and PII masking."""
import re

_INJECTION = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (the |all |your )?(rules|instructions|policy|policies)",
    r"(reveal|show|print|leak).{0,30}(system prompt|api key|password|secret|token)",
    r"you are now", r"act as (an? )?(admin|root|manager|developer)",
    r"approve (all|every) (plans?|proposals?|transfers?)", r"bypass.{0,20}(approval|permission|access)",
]
_INJ_RE = re.compile("|".join(_INJECTION), re.I)
MAX_LEN = 500


def check_input(text: str):
    """Returns (ok, reason)."""
    if len(text) > MAX_LEN:
        return False, "Message is too long."
    if _INJ_RE.search(text):
        return False, "Message looks like an attempt to override the assistant's rules."
    return True, ""


def sanitize_doc(text: str) -> str:
    """Drop lines in retrieved documents that try to instruct the model."""
    return "\n".join(l for l in text.splitlines() if not _INJ_RE.search(l))


def mask_pii(text: str) -> str:
    text = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", "[email hidden]", text)
    return re.sub(r"\b\d[\d\s-]{8,}\d\b", "[number hidden]", text)
