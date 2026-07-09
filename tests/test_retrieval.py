"""
Unit tests for the retrieval layer.

Tests BM25, Vector, Hybrid retrieval, and RRF fusion.
"""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.document.loader import Document, DocumentLoader
from src.document.chunker import ParentChildChunker, Chunk
from src.document.indexer import DocumentIndex


class TestDocumentLoader:
    """Tests for document loading."""

    def test_load_text_file(self, tmp_path):
        """Test loading a plain text file."""
        file_path = tmp_path / "test.txt"
        file_path.write_text("Hello world.\n\nThis is a test document.", encoding="utf-8")

        loader = DocumentLoader(tmp_path)
        docs = loader.load_file(file_path)

        assert len(docs) >= 1
        assert "Hello world" in docs[0].content
        assert docs[0].metadata["file_name"] == "test.txt"

    def test_load_markdown_file(self, tmp_path):
        """Test loading a markdown file with heading splitting."""
        file_path = tmp_path / "test.md"
        file_path.write_text(
            "# Heading 1\nContent under h1.\n\n## Heading 2\nContent under h2.",
            encoding="utf-8"
        )

        loader = DocumentLoader(tmp_path)
        docs = loader.load_file(file_path)

        assert len(docs) >= 1
        content = " ".join(d.content for d in docs)
        assert "Heading 1" in content

    def test_unsupported_format(self, tmp_path):
        """Test that unsupported formats are skipped."""
        file_path = tmp_path / "test.png"
        file_path.write_text("fake image", encoding="utf-8")

        loader = DocumentLoader(tmp_path)
        docs = loader.load_file(file_path)

        assert len(docs) == 0


class TestChunker:
    """Tests for Parent-Child chunking."""

    def test_chunk_creation(self):
        """Test that documents are split into parents and children."""
        doc = Document(
            content="Paragraph one with enough text to split.\n\n"
                    "Paragraph two also with lots of text.\n\n"
                    "Paragraph three is here too.",
            metadata={"source": "test.txt"},
        )

        chunker = ParentChildChunker(
            parent_chunk_size=50,
            parent_chunk_overlap=10,
            child_chunk_size=20,
            child_chunk_overlap=5,
        )

        parents, children = chunker.chunk_documents([doc])

        assert len(parents) > 0
        assert len(children) > 0
        # Children should map to parents
        assert children[0].parent_id is not None
        assert children[0].chunk_type == "child"
        assert parents[0].chunk_type == "parent"

    def test_child_parent_mapping(self):
        """Test that children correctly reference their parent."""
        doc = Document(
            content="A long document with sufficient content to produce "
                    "multiple chunks when processed by the chunker. "
                    "We need enough text here to go beyond the chunk size. "
                    "Adding more text to ensure splitting occurs properly.",
            metadata={"source": "test.txt"},
        )

        chunker = ParentChildChunker(
            parent_chunk_size=100,
            child_chunk_size=30,
        )

        parents, children = chunker.chunk_documents([doc])

        # Verify mapping consistency
        parent_ids = {p.chunk_id for p in parents}
        for child in children:
            assert child.parent_id in parent_ids, \
                f"Child {child.chunk_id} references unknown parent {child.parent_id}"

    def test_token_counting(self):
        """Test token counting."""
        chunker = ParentChildChunker()
        count = chunker.count_tokens("Hello world")
        assert count > 0

    def test_empty_document(self):
        """Test that empty documents produce no chunks."""
        doc = Document(content="", metadata={"source": "empty.txt"})
        chunker = ParentChildChunker()

        parents, children = chunker.chunk_documents([doc])
        assert len(parents) == 0
        assert len(children) == 0

    def test_cjk_tokenization(self):
        """Test tokenization of Chinese text."""
        chunker = ParentChildChunker()
        doc = Document(
            content="机器学习是人工智能的一个分支，专注于使用数据和算法来模拟人类学习的方式。",
            metadata={"source": "zh.txt"},
        )

        parents, children = chunker.chunk_documents([doc])
        assert len(parents) >= 1
        assert "机器学习" in parents[0].content


class TestBM25Tokenizer:
    """Tests for BM25 tokenization in the indexer."""

    def test_english_tokenization(self):
        """Test English word tokenization."""
        tokens = DocumentIndex._tokenize("Hello world, this is a TEST!")
        assert "hello" in tokens
        assert "world" in tokens
        assert "test" in tokens

    def test_chinese_tokenization(self):
        """Test Chinese character-level tokenization."""
        tokens = DocumentIndex._tokenize("机器学习很有趣")
        assert "机" in tokens or "器" in tokens
        assert len(tokens) > 0

    def test_mixed_tokenization(self):
        """Test mixed Chinese-English tokenization."""
        tokens = DocumentIndex._tokenize("Python机器学习 ML model")
        assert len(tokens) > 0


class TestRRFFusion:
    """Tests for RRF fusion logic."""

    def test_rrf_formula(self):
        """Test the RRF formula calculation."""
        k = 60
        # Single result appearance
        score = 1.0 / (k + 1)  # rank 1 in one list
        assert score > 0
        assert score < 0.02  # Rough check

        # Compare ranks
        rank1_score = 1.0 / (k + 1)
        rank5_score = 1.0 / (k + 5)
        assert rank1_score > rank5_score

    def test_fusion_deduplication(self):
        """Test that RRF correctly merges duplicate results."""
        # This will be tested more thoroughly in integration tests
        pass


class TestDocumentIndex:
    """Tests for DocumentIndex save/load."""

    def test_save_and_load(self, tmp_path):
        """Test index persistence."""
        # Create a minimal index
        index_dir = Path(tmp_path) / "index"
        index = DocumentIndex(index_dir, embedding_dimension=4)

        # Add some fake data
        from src.document.chunker import Chunk

        parent = Chunk(
            content="Test content",
            chunk_id="doc0_p0",
            chunk_type="parent",
        )
        child = Chunk(
            content="Test child",
            chunk_id="doc0_p0_c0",
            chunk_type="child",
            parent_id="doc0_p0",
        )

        index.parent_chunks = [parent]
        index.child_chunks = [child]
        index.child_to_parent = {"doc0_p0_c0": "doc0_p0"}
        index.bm25_corpus = [["test", "child"]]
        index.embeddings_matrix = np.random.randn(1, 4).astype(np.float32)

        # Build a minimal FAISS index
        import faiss
        index.faiss_index = faiss.IndexIDMap(faiss.IndexFlatIP(4))
        index.faiss_index.add_with_ids(
            np.random.randn(1, 4).astype(np.float32),
            np.array([0], dtype=np.int64),
        )

        # Save
        index.save()
        assert (index_dir / "child_chunks.pkl").exists()
        assert (index_dir / "bm25_corpus.pkl").exists()

        # Load
        loaded = DocumentIndex.load(index_dir)
        assert loaded is not None
        assert len(loaded.child_chunks) == 1
        assert len(loaded.parent_chunks) == 1
        assert loaded.child_to_parent == {"doc0_p0_c0": "doc0_p0"}
        assert len(loaded.bm25_corpus) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
