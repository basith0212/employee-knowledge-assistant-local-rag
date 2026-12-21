import logging
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

# Silence noisy pypdf warnings (e.g. "invalid pdf header", "EOF marker not found").
# Our own error messages are shown instead.
logging.getLogger("pypdf").setLevel(logging.CRITICAL)


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def _load_pdf(file_path: Path) -> list[dict]:
    """Extract text from a PDF, one entry per page."""
    try:
        reader = PdfReader(str(file_path))
    except (PyPdfError, OSError) as error:
        raise ValueError(
            f"Could not open '{file_path.name}'. The PDF may be corrupted. ({error})"
        ) from error

    if reader.is_encrypted:
        # Many PDFs are "encrypted" with an empty password, so try that first.
        try:
            decrypted = reader.decrypt("") != 0
        except Exception:
            decrypted = False
        if not decrypted:
            raise ValueError(
                f"'{file_path.name}' is password protected or cannot be decrypted."
            )

    documents = []
    try:
        for page_index, page in enumerate(reader.pages):
            text = (page.extract_text() or "").strip()
            if not text:
                continue  # skip blank pages
            documents.append(
                {
                    "text": text,
                    "metadata": {
                        "source": file_path.name,
                        "page": page_index + 1,  # humans count pages from 1
                    },
                }
            )
    except Exception as error:
        raise ValueError(
            f"Failed while reading pages of '{file_path.name}'. ({error})"
        ) from error

    if not documents:
        raise ValueError(
            f"No text found in '{file_path.name}'. It may be a scanned (image-only) PDF."
        )

    return documents


def _load_txt(file_path: Path) -> list[dict]:
    """Read a plain text file as a single document."""
    try:
        text = file_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # Some Windows text files are not UTF-8, so try a common fallback.
        text = file_path.read_text(encoding="cp1252", errors="replace")
    except OSError as error:
        raise ValueError(f"Could not read '{file_path.name}'. ({error})") from error

    text = text.strip()
    if not text:
        raise ValueError(f"'{file_path.name}' is empty.")

    return [
        {
            "text": text,
            "metadata": {
                "source": file_path.name,
                "page": None,  # TXT files have no pages
            },
        }
    ]


def load_document(file_path) -> list[dict]:
    """
    Load a PDF or TXT file.

    Returns a list of dictionaries, one per PDF page (or one for a TXT file):
        {"text": "...", "metadata": {"source": "leave_policy.pdf", "page": 4}}

    Raises ValueError with a readable message if the file cannot be used.
    """
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise ValueError(f"File not found: {path}")

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{extension}'. Please use PDF or TXT files."
        )

    if path.stat().st_size == 0:
        raise ValueError(f"'{path.name}' is empty (0 bytes).")

    if extension == ".pdf":
        return _load_pdf(path)
    return _load_txt(path)


if __name__ == "__main__":
    # Quick manual test: python document_loader.py data/documents/company_rules.txt
    import sys

    if len(sys.argv) < 2:
        print("Usage: python document_loader.py <path-to-file>")
        sys.exit(1)

    try:
        pages = load_document(sys.argv[1])
    except ValueError as error:
        print("Error:", error)
        sys.exit(1)

    print(f"Loaded {len(pages)} section(s) from {pages[0]['metadata']['source']}\n")
    for item in pages:
        print("Metadata:", item["metadata"])
        print("Preview :", item["text"][:200].replace("\n", " "), "...\n")