"""
Parent-Child Chunk splitting strategy.

- Parent Chunks: larger chunks (e.g., 1024 tokens) preserving full paragraph semantics,
  used as the context provided to the LLM.
- Child Chunks: smaller chunks (e.g., 256 tokens) for precise vector retrieval.
- Mapping: Child hit → return the corresponding Parent chunk.

Uses tiktoken for accurate token counting when available, falls back to
character-based estimation (~4 chars/token).
"""

import logging
from typing import List, Tuple, Optional
from dataclasses import dataclass, field

from .loader import Document

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A text chunk with metadata."""

    content: str
    chunk_id: str
    chunk_type: str  # "parent" or "child"
    parent_id: Optional[str] = None  # For child chunks, reference the parent
    metadata: dict = field(default_factory=dict)
    token_count: int = 0


class ParentChildChunker:
    """
    Splits documents into parent (large) and child (small) chunks.

    Each child chunk belongs to exactly one parent chunk. During retrieval,
    child chunks are used for matching; the corresponding parent is returned
    as context.
    """

    def __init__(
        self,
        parent_chunk_size: int = 1024,
        parent_chunk_overlap: int = 128,
        child_chunk_size: int = 256,
        child_chunk_overlap: int = 32,
    ):
        self.parent_chunk_size = parent_chunk_size
        self.parent_chunk_overlap = parent_chunk_overlap
        self.child_chunk_size = child_chunk_size
        self.child_chunk_overlap = child_chunk_overlap

        # Try to load tiktoken for accurate counting
        self._encoder = self._load_encoder()

    @staticmethod
    def _load_encoder():
        try:
            import tiktoken
            return tiktoken.get_encoding("cl100k_base")
        except Exception:
            return None

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self._encoder:
            return len(self._encoder.encode(text))
        # Fallback: ~4 chars per token
        return len(text) // 4

    def chunk_documents(self, documents: List[Document]) -> Tuple[List[Chunk], List[Chunk]]:
        """
        Process a list of documents and return (parent_chunks, child_chunks).

        Returns:
            Tuple of (parent_chunks, child_chunks)
        """
        all_parents = []
        all_children = []

        for doc_idx, doc in enumerate(documents):
            parents, children = self._chunk_single(doc, doc_idx)
            all_parents.extend(parents)
            all_children.extend(children)

        logger.info(
            f"Chunked {len(documents)} docs → "
            f"{len(all_parents)} parents, {len(all_children)} children"
        )
        return all_parents, all_children

    def _chunk_single(self, doc: Document, doc_idx: int) -> Tuple[List[Chunk], List[Chunk]]:
        """
        Chunk a single document into parent and child chunks.

        Strategy:
        1. Split text into parent-sized chunks (with overlap).
        2. For each parent, further split into child-sized chunks.
        3. Each child references its parent by parent_id.
        """
        text = doc.content
        parents = []
        children = []

        # ---- Step 1: Create parent chunks ----
        parent_texts = self._sliding_window(
            text, self.parent_chunk_size, self.parent_chunk_overlap
        )

        for p_idx, p_text in enumerate(parent_texts):
            parent_id = f"doc{doc_idx}_p{p_idx}"
            token_count = self.count_tokens(p_text)

            parent_chunk = Chunk(
                content=p_text,
                chunk_id=parent_id,
                chunk_type="parent",
                parent_id=None,
                metadata={
                    **doc.metadata,
                    "doc_index": doc_idx,
                    "parent_index": p_idx,
                },
                token_count=token_count,
            )
            parents.append(parent_chunk)

            # ---- Step 2: Create child chunks for this parent ----
            child_texts = self._sliding_window(
                p_text, self.child_chunk_size, self.child_chunk_overlap
            )

            for c_idx, c_text in enumerate(child_texts):
                child_chunk = Chunk(
                    content=c_text,
                    chunk_id=f"{parent_id}_c{c_idx}",
                    chunk_type="child",
                    parent_id=parent_id,
                    metadata={
                        **doc.metadata,
                        "doc_index": doc_idx,
                        "parent_index": p_idx,
                        "child_index": c_idx,
                    },
                    token_count=self.count_tokens(c_text),
                )
                children.append(child_chunk)

        return parents, children

    def _sliding_window(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """
        Split text using a sliding window based on token count.

        Tries to split on natural boundaries (paragraphs, then sentences,
        then fixed-size fallback).
        """
        if not text.strip():
            return []

        # First try paragraph-level splitting
        paragraphs = text.split("\n\n")
        chunks = []
        current = ""
        current_tokens = 0

        for para in paragraphs:
            para_tokens = self.count_tokens(para)

            if current_tokens + para_tokens <= chunk_size:
                current = (current + "\n\n" + para).strip() if current else para
                current_tokens = self.count_tokens(current)
            else:
                # Save current chunk if non-empty
                if current:
                    chunks.append(current)

                # If a single paragraph exceeds chunk_size, split by sentences
                if para_tokens > chunk_size:
                    sub_chunks = self._split_long_paragraph(para, chunk_size, overlap)
                    chunks.extend(sub_chunks)
                    current = ""
                    current_tokens = 0
                else:
                    # Start a new chunk with overlap from previous
                    current = self._apply_overlap(chunks, para, overlap)
                    current_tokens = self.count_tokens(current)

        if current:
            chunks.append(current)

        return chunks

    def _split_long_paragraph(self, text: str, chunk_size: int, overlap: int) -> List[str]:
        """Split a long paragraph that exceeds chunk_size."""
        # Split by sentences
        import re
        sentences = re.split(r"(?<=[。！？.!?])\s*", text)
        sentences = [s for s in sentences if s.strip()]

        if len(sentences) <= 1:
            # Fallback: fixed-size character split
            return self._fixed_size_split(text, chunk_size, overlap)

        chunks = []
        current = ""
        current_tokens = 0

        for sent in sentences:
            sent_tokens = self.count_tokens(sent)
            if current_tokens + sent_tokens <= chunk_size:
                current = (current + " " + sent).strip() if current else sent
                current_tokens = self.count_tokens(current)
            else:
                if current:
                    chunks.append(current)
                if sent_tokens > chunk_size:
                    # Extremely long sentence → force split
                    sub = self._fixed_size_split(sent, chunk_size, overlap)
                    chunks.extend(sub)
                    current = ""
                    current_tokens = 0
                else:
                    current = sent
                    current_tokens = sent_tokens

        if current:
            chunks.append(current)

        return chunks

    @staticmethod
    def _fixed_size_split(text: str, chunk_size: int, overlap: int) -> List[str]:
        """Fallback: fixed-size character-level split."""
        # Convert token sizes to approximate char sizes (4 chars ≈ 1 token)
        char_size = chunk_size * 4
        char_overlap = overlap * 4
        step = char_size - char_overlap

        chunks = []
        start = 0
        while start < len(text):
            end = min(start + char_size, len(text))
            chunks.append(text[start:end])
            start += step
        return chunks

    @staticmethod
    def _apply_overlap(previous_chunks: List[str], new_text: str, overlap: int) -> str:
        """Create a chunk with overlap from the previous chunk's end."""
        if not previous_chunks:
            return new_text
        # Simple approach: no explicit overlap stitching for paragraph-level
        return new_text
