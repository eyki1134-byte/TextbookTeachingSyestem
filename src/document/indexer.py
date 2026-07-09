"""
Index builder: FAISS vector index + BM25 corpus.

Builds both indexes from the Parent-Child chunk collection:
- Child chunks → FAISS vector index (for dense retrieval)
- Child chunks → BM25 corpus (for sparse retrieval)
- Maintains child→parent mapping for context retrieval.
"""

import logging
import pickle
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np

from .chunker import Chunk

logger = logging.getLogger(__name__)


class DocumentIndex:
    """
    Holds both FAISS vector index and BM25 corpus.

    All indexing is done on child chunks; the parent mapping
    is used to retrieve full context during search.
    """

    def __init__(self, index_dir: Path, embedding_dimension: int = 1536):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_dimension = embedding_dimension

        # Core data structures
        self.child_chunks: List[Chunk] = []
        self.parent_chunks: List[Chunk] = []
        self.child_to_parent: Dict[str, str] = {}  # child_id → parent_id

        # BM25 corpus: tokenized texts
        self.bm25_corpus: List[List[str]] = []

        # FAISS index (built lazily)
        self.faiss_index = None
        self.embeddings_matrix: Optional[np.ndarray] = None

    def build(
        self,
        parent_chunks: List[Chunk],
        child_chunks: List[Chunk],
        embedding_function,
    ) -> "DocumentIndex":
        """
        Build both FAISS and BM25 indexes.

        Args:
            parent_chunks: Parent chunks from the chunker.
            child_chunks: Child chunks from the chunker.
            embedding_function: Callable that takes List[str] → np.ndarray of embeddings.
        """
        self.parent_chunks = parent_chunks
        self.child_chunks = child_chunks

        # Build child → parent mapping
        for child in child_chunks:
            if child.parent_id:
                self.child_to_parent[child.chunk_id] = child.parent_id

        # ---- Build BM25 corpus ----
        logger.info("Building BM25 corpus...")
        self.bm25_corpus = [self._tokenize(c.content) for c in child_chunks]
        logger.info(f"BM25 corpus: {len(self.bm25_corpus)} documents")

        # ---- Build FAISS index ----
        logger.info("Building FAISS index...")
        child_texts = [c.content for c in child_chunks]
        self.embeddings_matrix = embedding_function(child_texts)
        self._build_faiss_index(self.embeddings_matrix)

        logger.info(
            f"Index built: {len(self.child_chunks)} children, "
            f"{len(self.parent_chunks)} parents, "
            f"embedding dim={self.embeddings_matrix.shape[1]}"
        )
        return self

    def _build_faiss_index(self, embeddings: np.ndarray):
        """Create and populate a FAISS index."""
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu is required. Install: pip install faiss-cpu")

        embeddings = embeddings.astype(np.float32)

        # Normalize for cosine similarity (inner product on normalized vectors)
        faiss.normalize_L2(embeddings)

        dim = embeddings.shape[1]
        # Create IndexIDMap wrapping empty flat index, then add with IDs
        base_index = faiss.IndexFlatIP(dim)
        self.faiss_index = faiss.IndexIDMap(base_index)
        id_array = np.arange(len(embeddings), dtype=np.int64)
        self.faiss_index.add_with_ids(embeddings, id_array)

        logger.info(f"FAISS index: {self.faiss_index.ntotal} vectors")

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Simple tokenization for BM25."""
        import re
        # Lowercase and split on non-alphanumeric (preserving CJK chars)
        # For Chinese text, use character-level tokenization
        has_cjk = bool(re.search(r'[一-鿿]', text))

        if has_cjk:
            # Mixed: extract words and individual CJK chars
            tokens = []
            for char in text:
                if re.match(r'[一-鿿]', char):
                    tokens.append(char)
                elif char.isalnum():
                    if tokens and tokens[-1].isalnum() and not re.match(r'[一-鿿]', tokens[-1]):
                        tokens[-1] += char.lower()
                    else:
                        tokens.append(char.lower())
            return [t for t in tokens if t.strip()]
        else:
            return re.findall(r'\w+', text.lower())

    def get_parent_for_child(self, child_id: str) -> Optional[Chunk]:
        """Retrieve the parent chunk for a given child chunk ID."""
        parent_id = self.child_to_parent.get(child_id)
        if parent_id:
            for parent in self.parent_chunks:
                if parent.chunk_id == parent_id:
                    return parent
        return None

    def get_parents_for_child_ids(self, child_ids: List[str]) -> List[Chunk]:
        """Retrieve unique parent chunks for a list of child IDs (deduplicated)."""
        seen = set()
        parents = []
        for child_id in child_ids:
            parent = self.get_parent_for_child(child_id)
            if parent and parent.chunk_id not in seen:
                seen.add(parent.chunk_id)
                parents.append(parent)
        return parents

    def save(self):
        """Persist index metadata and BM25 corpus to disk."""
        self.index_dir.mkdir(parents=True, exist_ok=True)

        # Save child chunks
        with open(self.index_dir / "child_chunks.pkl", "wb") as f:
            pickle.dump(self.child_chunks, f)

        # Save parent chunks
        with open(self.index_dir / "parent_chunks.pkl", "wb") as f:
            pickle.dump(self.parent_chunks, f)

        # Save child-to-parent mapping
        with open(self.index_dir / "child_to_parent.json", "w", encoding="utf-8") as f:
            json.dump(self.child_to_parent, f, ensure_ascii=False)

        # Save BM25 corpus
        with open(self.index_dir / "bm25_corpus.pkl", "wb") as f:
            pickle.dump(self.bm25_corpus, f)

        # Save FAISS index
        if self.faiss_index is not None:
            try:
                import faiss
                faiss.write_index(self.faiss_index, str(self.index_dir / "faiss.index"))
            except Exception as e:
                logger.error(f"Failed to save FAISS index: {e}")

        # Save embeddings
        if self.embeddings_matrix is not None:
            np.save(self.index_dir / "embeddings.npy", self.embeddings_matrix)

        logger.info(f"Index saved to {self.index_dir}")

    @classmethod
    def load(cls, index_dir: Path) -> Optional["DocumentIndex"]:
        """Load a previously saved index from disk."""
        index_dir = Path(index_dir)
        required = ["child_chunks.pkl", "parent_chunks.pkl", "bm25_corpus.pkl"]

        for fname in required:
            if not (index_dir / fname).exists():
                logger.warning(f"Missing index file: {fname}")
                return None

        instance = cls(index_dir)

        with open(index_dir / "child_chunks.pkl", "rb") as f:
            instance.child_chunks = pickle.load(f)

        with open(index_dir / "parent_chunks.pkl", "rb") as f:
            instance.parent_chunks = pickle.load(f)

        with open(index_dir / "child_to_parent.json", "r", encoding="utf-8") as f:
            instance.child_to_parent = json.load(f)

        with open(index_dir / "bm25_corpus.pkl", "rb") as f:
            instance.bm25_corpus = pickle.load(f)

        # Load FAISS index
        faiss_path = index_dir / "faiss.index"
        if faiss_path.exists():
            try:
                import faiss
                instance.faiss_index = faiss.read_index(str(faiss_path))
            except Exception as e:
                logger.warning(f"Failed to load FAISS index: {e}")

        # Load embeddings
        emb_path = index_dir / "embeddings.npy"
        if emb_path.exists():
            instance.embeddings_matrix = np.load(emb_path)

        logger.info(f"Index loaded from {index_dir}: {len(instance.child_chunks)} children")
        return instance
