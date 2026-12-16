import io
import math
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from typing import Literal

from docx import Document

SimilarityMethod = Literal["jaccard", "cosine"]


def extract_text(filename: str, content: bytes) -> str:
    """Extract plain text from .txt or .docx file bytes."""
    lower_name = filename.lower()
    if lower_name.endswith(".txt"):
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError:
            return content.decode("latin-1", errors="replace")

    if lower_name.endswith(".docx"):
        doc = Document(io.BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)

    raise ValueError(f"Format file tidak didukung: {filename}")


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def jaccard_similarity(tokens_a: list[str], tokens_b: list[str]) -> float:
    """Compute Jaccard similarity percentage (0-100) between two token lists."""
    set_a = set(tokens_a)
    set_b = set(tokens_b)
    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    if not union:
        return 0.0
    return (len(set_a & set_b) / len(union)) * 100.0


def cosine_similarity(tokens_a: list[str], tokens_b: list[str]) -> float:
    """Compute Cosine similarity percentage (0-100) between two token lists."""
    if not tokens_a or not tokens_b:
        return 0.0

    freq_a = Counter(tokens_a)
    freq_b = Counter(tokens_b)

    common_words = set(freq_a.keys()) & set(freq_b.keys())
    dot_product = sum(freq_a[w] * freq_b[w] for w in common_words)

    norm_a = math.sqrt(sum(v * v for v in freq_a.values()))
    norm_b = math.sqrt(sum(v * v for v in freq_b.values()))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return (dot_product / (norm_a * norm_b)) * 100.0


def _compute_pair(
    task: tuple[str, list[str], str, list[str], SimilarityMethod],
) -> tuple[str, str, float]:
    """Top-level worker function for ProcessPoolExecutor (picklable on Windows)."""
    name_a, tokens_a, name_b, tokens_b, method = task
    if method == "cosine":
        score = cosine_similarity(tokens_a, tokens_b)
    else:
        score = jaccard_similarity(tokens_a, tokens_b)
    return name_a, name_b, round(score, 2)


def compute_all_pairs(
    documents: list[tuple[str, str]],
    method: SimilarityMethod = "jaccard",
    max_workers: int | None = None,
) -> list[dict[str, object]]:
    """
    Compute similarity for all unique document pairs in parallel using ProcessPoolExecutor.

    Args:
        documents: List of (filename, text_content) tuples.
        method: 'jaccard' or 'cosine'.
        max_workers: Number of worker processes (defaults to os.cpu_count()).

    Returns:
        List of dicts sorted by similarity descending.
    """
    tokenized_docs = [(name, tokenize(text)) for name, text in documents]
    tasks = [
        (name_a, tokens_a, name_b, tokens_b, method)
        for (name_a, tokens_a), (name_b, tokens_b) in combinations(tokenized_docs, 2)
    ]

    if not tasks:
        return []

    chunksize = max(1, len(tasks) // ((max_workers or 1) * 4))
    results: list[dict[str, object]] = []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for name_a, name_b, score in executor.map(_compute_pair, tasks, chunksize=chunksize):
            results.append(
                {
                    "File 1": name_a,
                    "File 2": name_b,
                    "Kemiripan (%)": score,
                }
            )

    results.sort(key=lambda row: float(row["Kemiripan (%)"]), reverse=True)
    return results
