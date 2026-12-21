from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def split_documents(
    documents: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split loaded documents into smaller chunks.

    Input  (from document_loader.load_document):
        [{"text": "...", "metadata": {"source": "leave_policy.pdf", "page": 4}}, ...]

    Output:
        [{"text": "...", "metadata": {"source": "leave_policy.pdf", "page": 4, "chunk_index": 0}}, ...]
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    next_index = {}  # running chunk number for each document name

    for document in documents:
        source = document["metadata"]["source"]
        page = document["metadata"]["page"]

        for piece in splitter.split_text(document["text"]):
            piece = piece.strip()
            if not piece:
                continue  # skip empty chunks

            index = next_index.get(source, 0)
            next_index[source] = index + 1

            chunks.append(
                {
                    "text": piece,
                    "metadata": {
                        "source": source,
                        "page": page,
                        "chunk_index": index,
                    },
                }
            )

    return chunks


if __name__ == "__main__":
    # Quick manual test: python text_chunker.py data\documents\your_file.pdf
    import sys

    from document_loader import load_document

    if len(sys.argv) < 2:
        print("Usage: python text_chunker.py <path-to-file>")
        sys.exit(1)

    try:
        docs = load_document(sys.argv[1])
    except ValueError as error:
        print("Error:", error)
        sys.exit(1)

    chunks = split_documents(docs)
    lengths = [len(c["text"]) for c in chunks]

    print(f"Sections loaded : {len(docs)}")
    print(f"Chunks created  : {len(chunks)}")
    print(f"Chunk length    : min={min(lengths)}, max={max(lengths)}, avg={sum(lengths) // len(lengths)}")
    print("\nFirst 3 chunks:")
    for chunk in chunks[:3]:
        print("-" * 60)
        print("Metadata:", chunk["metadata"])
        print(chunk["text"])