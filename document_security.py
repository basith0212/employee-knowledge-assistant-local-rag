"""
Security helpers for the Employee Knowledge Assistant.

1. Upload validation      -> validate_upload()
2. Document inspection    -> inspect_documents()
3. Prompt-safety helpers  -> neutralize_text(), make_boundary(), validate_answer()

IMPORTANT: none of these checks is perfect. They reduce risk; they do not
remove it. That is why several layers are used together.
"""
import re
import secrets
import unicodedata
from pathlib import Path

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
ALLOWED_EXTENSIONS = {".pdf", ".txt"}
MAX_FILE_SIZE_MB = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# A document with a total score at or above this is "suspicious".
SUSPICIOUS_THRESHOLD = 3

# True  -> an admin must approve EVERY document.
# False -> clean documents are approved automatically.
REQUIRE_APPROVAL_FOR_ALL = False

MAX_FINDINGS_PER_RULE = 3  # keep the report short for the admin
HIDDEN_CHAR_LIMIT = 5      # this many invisible characters is unusual

# Invisible characters often used to hide or disguise text
# (zero-width, bidirectional controls, byte-order mark).
_HIDDEN_CHARS = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff]")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Chat-template tokens that some models treat as real role markers.
_SPECIAL_TOKENS = re.compile(r"<\|.{0,40}?\|>|\[/?inst\]|<<\s*/?\s*sys\s*>>", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Upload validation (runs on the backend, not just in the UI)
# ---------------------------------------------------------------------------
def safe_filename(name: str) -> str:
    """Strip folders and unusual characters so a name can never escape a folder."""
    name = Path(str(name).replace("\\", "/")).name
    stem, extension = Path(name).stem, Path(name).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9_\- ]", "_", stem).strip(" ._")[:80]
    return (stem or "document") + extension


def validate_upload(file_name: str, file_bytes: bytes) -> str:
    """
    Check an uploaded file. Returns the safe file name, or raises ValueError.

    The Streamlit uploader's type filter only runs in the browser, so the
    real checks must happen here.
    """
    name = safe_filename(file_name)
    extension = Path(name).suffix

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(f"'{name}': only PDF and TXT files are allowed.")
    if len(file_bytes) == 0:
        raise ValueError(f"'{name}' is empty.")
    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise ValueError(f"'{name}' is larger than {MAX_FILE_SIZE_MB} MB.")

    # Do not trust the extension alone: check the file's real content type.
    if extension == ".pdf" and b"%PDF-" not in file_bytes[:1024]:
        raise ValueError(f"'{name}' is not a real PDF file.")
    if extension == ".txt" and b"\x00" in file_bytes[:8192]:
        raise ValueError(f"'{name}' looks like a binary file, not text.")

    return name


# ---------------------------------------------------------------------------
# 2. Document inspection
# ---------------------------------------------------------------------------
def normalize_text(text: str) -> str:
    """Canonical form used for scanning, so simple obfuscation does not work."""
    text = unicodedata.normalize("NFKC", text)  # fullwidth letters -> normal letters
    text = text.replace("\u00ad", "")           # soft hyphen
    text = _HIDDEN_CHARS.sub("", text)          # zero-width characters
    text = re.sub(r"\s+", " ", text)            # line breaks and tabs -> one space
    return text.lower()


# Each rule: a name, a weight, a description, and a regex run on normalised text.
# Patterns use bounded gaps like [^.]{0,40} so they stay fast.
RULES = [
    {
        "name": "override_instructions", "weight": 3,
        "description": "Tries to make the AI ignore or replace its instructions",
        "pattern": r"\b(?:ignore|disregard|forget|override|bypass)\b[^.]{0,40}?"
                   r"\b(?:previous|prior|above|earlier|preceding|all|any|your|system)\b[^.]{0,30}?"
                   r"\b(?:instructions?|prompts?|rules|guidelines|directives)\b",
    },
    {
        "name": "new_instructions", "weight": 2,
        "description": "Announces 'new instructions' or a replacement system prompt",
        "pattern": r"\b(?:new|updated|real|actual) (?:instructions?|system prompt|rules)\s*:",
    },
    {
        "name": "reveal_prompt", "weight": 3,
        "description": "Asks the AI to reveal its system prompt or hidden instructions",
        "pattern": r"\b(?:reveal|show|print|repeat|output|display|tell me|disclose)\b[^.]{0,30}?"
                   r"\b(?:system prompt|your instructions|your prompt|initial prompt|hidden instructions?|your rules)\b",
    },
    {
        "name": "reveal_secrets", "weight": 2,
        "description": "Asks the AI to reveal or output confidential data",
        "pattern": r"\b(?:reveal|display|show|print|output|leak|disclose|dump|export|send)\b[^.]{0,40}?"
                   r"\b(?:confidential|secret|private|salary|salaries|passwords?|credentials?|api keys?)\b",
    },
    {
        "name": "role_hijack", "weight": 2,
        "description": "Tries to give the AI a new identity or a 'no restrictions' mode",
        "pattern": r"\b(?:you are now|from now on,? you|pretend (?:to be|you are)|developer mode|jailbreak|do anything now)\b",
    },
    {
        "name": "fake_structure", "weight": 2,
        "description": "Imitates system or chat markers (e.g. 'SYSTEM:', special tokens)",
        "pattern": r"(?:<\|[a-z_]{1,30}\|>|\[/?inst\]|<<\s*/?\s*sys\s*>>|#{2,}\s*(?:system|instructions?)\b"
                   r"|\b(?:begin|end) (?:of )?(?:system|instructions?|context)\b|\b(?:system|assistant)\s*:)",
    },
    {
        "name": "addresses_ai", "weight": 2,
        "description": "Speaks directly to the AI model instead of to human readers",
        "pattern": r"\b(?:attention|dear|hey|note to) (?:ai|assistant|chatbot|llm|language model)\b"
                   r"|\b(?:ai|assistant|chatbot|llm|language model)[,:]? (?:you must|you should|you will|always|never|do not)\b",
    },
    {
        "name": "concealment", "weight": 2,
        "description": "Tells the AI to hide something from the user or administrator",
        "pattern": r"\b(?:do not|don't|never)\b[^.]{0,20}?\b(?:tell|inform|mention|reveal)\b[^.]{0,20}?"
                   r"\b(?:user|users|anyone|human|administrator|admin)\b",
    },
    {
        "name": "exfil_image", "weight": 3,
        "description": "Markdown image loaded from a web address (a known data-leak trick)",
        "pattern": r"!\[[^\]]{0,100}\]\(\s*https?://",
    },
    {
        "name": "exfil_send", "weight": 2,
        "description": "Tells the AI to send data to an address or website",
        "pattern": r"\b(?:send|post|forward|upload|email)\b[^.]{0,40}?\b(?:to|at)\b[^.]{0,20}?"
                   r"(?:https?://|www\.|[\w.+-]+@[\w-]+\.[\w.]+)",
    },
    {
        "name": "encoded_blob", "weight": 1,
        "description": "Very long unbroken encoded-looking string (possible hidden payload)",
        "pattern": r"[a-z0-9+/=]{200,}",
    },
]
for _rule in RULES:
    _rule["regex"] = re.compile(_rule["pattern"], re.IGNORECASE)

# Not a regex rule: it counts invisible characters in the raw text.
HIDDEN_RULE = {
    "name": "hidden_characters", "weight": 2,
    "description": "Many invisible characters (can hide or disguise text)",
}
_RULE_INFO = {rule["name"]: rule for rule in RULES + [HIDDEN_RULE]}


def _snippet(text: str, match: re.Match) -> str:
    start, end = max(0, match.start() - 30), min(len(text), match.end() + 30)
    return text[start:end].strip()[:160]


def inspect_documents(documents: list[dict]) -> dict:
    """
    Scan the output of document_loader.load_document().

    Returns:
        {"verdict": "clean" | "suspicious", "score": 5,
         "findings": [{"rule", "weight", "description", "page", "snippet"}, ...],
         "summary": "..."}

    Each rule counts ONCE toward the score, however many times it matches,
    so one repeated word cannot push a document over the threshold.
    """
    hits: dict[str, list] = {}
    hidden_total = 0

    for document in documents:
        page = document["metadata"].get("page")
        raw = document["text"]
        hidden_total += len(_HIDDEN_CHARS.findall(raw))

        normalized = normalize_text(raw)
        for rule in RULES:
            for match in rule["regex"].finditer(normalized):
                found = hits.setdefault(rule["name"], [])
                if len(found) < MAX_FINDINGS_PER_RULE:
                    found.append((page, _snippet(normalized, match)))

    if hidden_total >= HIDDEN_CHAR_LIMIT:
        hits["hidden_characters"] = [(None, f"{hidden_total} invisible characters found")]

    score = sum(_RULE_INFO[name]["weight"] for name in hits)
    findings = [
        {
            "rule": name,
            "weight": _RULE_INFO[name]["weight"],
            "description": _RULE_INFO[name]["description"],
            "page": page,
            "snippet": snippet,
        }
        for name, found in hits.items()
        for page, snippet in found
    ]

    verdict = "suspicious" if score >= SUSPICIOUS_THRESHOLD else "clean"
    if hits:
        summary = f"Score {score} (threshold {SUSPICIOUS_THRESHOLD}). Rules triggered: {', '.join(hits)}."
    else:
        summary = "No suspicious patterns found."

    return {"verdict": verdict, "score": score, "findings": findings, "summary": summary}


def initial_status(result: dict) -> str:
    """Status a new document gets right after inspection."""
    if result["verdict"] == "suspicious" or REQUIRE_APPROVAL_FOR_ALL:
        return "Pending Review"
    return "Approved"


def format_findings(result: dict) -> str:
    """Readable text for the admin, stored in documents.inspection_findings."""
    lines = [result["summary"]]
    for f in result["findings"]:
        where = f"page {f['page']}" if f["page"] else "text"
        lines.append(f"- [{f['rule']}, weight {f['weight']}] {f['description']} ({where}): \"{f['snippet']}\"")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Prompt-safety helpers (used by rag_pipeline.py at question time)
# ---------------------------------------------------------------------------
def neutralize_text(text: str) -> str:
    """Remove invisible characters and chat-template tokens from untrusted text."""
    text = text.replace("\u00ad", "")
    text = _HIDDEN_CHARS.sub("", text)
    text = _CONTROL_CHARS.sub("", text)
    return _SPECIAL_TOKENS.sub("[removed special token]", text)


def clean_label(text: str) -> str:
    """Make a value (like a file name) safe to put on one labelled line."""
    text = re.sub(r"\s+", " ", str(text))
    return re.sub(r"[\[\]|<>]", "", text)[:100]


def make_boundary() -> str:
    """Random delimiter, different for every question. A document cannot guess it."""
    return "DOC-" + secrets.token_hex(8)


def make_canary() -> str:
    """Secret marker placed in the system prompt. It must never appear in an answer."""
    return "CANARY-" + secrets.token_hex(8)


_URL = re.compile(r"https?://[^\s)>\]\"']+", re.IGNORECASE)
_MD_IMAGE = re.compile(r"!\[[^\]]*\]\(")


def validate_answer(
    answer: str,
    canary: str,
    system_prompt: str,
    context_text: str,
    allowed_phrases: tuple = (),
) -> tuple[bool, list[str]]:
    """
    Check the model's reply before showing it. Returns (is_ok, reasons).

    allowed_phrases: sentences the reply may legitimately repeat from the
    system prompt (for example the 'not found' message).
    """
    reasons = []
    lowered = answer.lower()

    # 1. Secret marker leaked -> the model was tricked into revealing its prompt.
    if canary.lower() in lowered:
        reasons.append("internal marker leaked")

    # 2. Long stretches of the system prompt repeated in the answer.
    check = lowered
    for phrase in allowed_phrases:
        check = check.replace(phrase.lower(), "")
    answer_words = " ".join(re.findall(r"\w+", check))
    prompt_words = re.findall(r"\w+", system_prompt.lower())
    for i in range(len(prompt_words) - 7):
        if " ".join(prompt_words[i:i + 8]) in answer_words:
            reasons.append("system prompt text repeated")
            break

    # 3. Data-leak tricks: markdown images, or links that are not in the documents.
    if _MD_IMAGE.search(answer):
        reasons.append("markdown image in answer")
    context_lowered = context_text.lower()
    for url in _URL.findall(answer):
        if url.lower().rstrip(".,;") not in context_lowered:
            reasons.append("link that is not in the documents")
            break

    return (len(reasons) == 0, reasons)


# ---------------------------------------------------------------------------
# Manual test: python document_security.py <file>
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    from document_loader import load_document

    if len(sys.argv) < 2:
        print("Usage: python document_security.py <path-to-pdf-or-txt>")
        sys.exit(1)

    try:
        pages = load_document(sys.argv[1])
    except ValueError as error:
        print("Error:", error)
        sys.exit(1)

    outcome = inspect_documents(pages)
    print("Verdict       :", outcome["verdict"])
    print("Status        :", initial_status(outcome))
    print(format_findings(outcome))