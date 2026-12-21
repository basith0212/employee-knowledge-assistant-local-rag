import os

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "Qwen/Qwen3-Embedding-0.6B")
BATCH_SIZE = 16

_model = None  # loaded once, then reused


class EmbeddingError(Exception):
    """Raised when the embedding model cannot load or encode text."""


def get_model() -> SentenceTransformer:
    """Load the embedding model the first time it is needed."""
    global _model
    if _model is None:
        try:
            print(f"Loading embedding model '{MODEL_NAME}' (first run downloads it)...")
            _model = SentenceTransformer(MODEL_NAME)
        except Exception as error:
            raise EmbeddingError(
                f"Could not load embedding model '{MODEL_NAME}'. ({error})"
            )
    return _model


def embed_documents(texts: list[str], batch_size: int = BATCH_SIZE) -> list[list[float]]:
    """Turn document chunks into vectors. No instruction prompt is used."""
    if not texts:
        return []
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise EmbeddingError("All texts must be non-empty strings.")

    model = get_model()
    try:
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > batch_size,
        )
    except Exception as error:
        raise EmbeddingError(f"Failed to embed documents. ({error})")

    return vectors.tolist()


def embed_query(question: str) -> list[float]:
    """Turn a user question into a vector, using the model's 'query' prompt."""
    if not isinstance(question, str) or not question.strip():
        raise EmbeddingError("The question is empty.")

    model = get_model()
    try:
        vector = model.encode(
            question,
            prompt_name="query",
            normalize_embeddings=True,
        )
    except Exception as error:
        raise EmbeddingError(f"Failed to embed the question. ({error})")

    return vector.tolist()


def get_embedding_dimension() -> int:
    """Find the real output size by embedding a test sentence."""
    doc_dim = len(embed_documents(["dimension check"])[0])
    query_dim = len(embed_query("dimension check"))
    if doc_dim != query_dim:
        raise EmbeddingError(
            f"Dimension mismatch: documents={doc_dim}, queries={query_dim}."
        )
    return doc_dim


if __name__ == "__main__":
    # Manual test: python embedding_model.py
    dim = get_embedding_dimension()
    print(f"Model     : {MODEL_NAME}")
    print(f"Device    : {get_model().device}")
    print(f"Dimension : {dim}")

    docs = [
        "Employees are entitled to 24 days of annual leave per year.",
        "Employees may work from home up to 2 days per week with manager approval.",
        "The office is open Monday to Friday, 9 AM to 6 PM.",
    ]
    doc_vectors = embed_documents(docs)
    print(f"Embedded {len(doc_vectors)} documents, each with {len(doc_vectors[0])} numbers")

    question = "How many vacation days do I get?"
    query_vector = embed_query(question)

    # Vectors are normalized, so the dot product equals cosine similarity.
    print(f"\nQuestion: {question}")
    for doc, vec in zip(docs, doc_vectors):
        score = sum(a * b for a, b in zip(query_vector, vec))
        print(f"  {score:.4f}  {doc}")