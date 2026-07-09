"""
Multi-format document loader.

Supports: PDF (text + OCR fallback), Markdown, TXT.
Returns a list of Document objects with content and metadata.

PDF Loading Strategy:
1. PyMuPDF (fitz) — fastest, handles most PDFs
2. pypdf — fallback for older PDFs
3. Tesseract OCR — for scanned/image-based PDFs (requires tesseract + chi_sim)
"""

import logging
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Represents a loaded document."""

    content: str
    metadata: dict = field(default_factory=dict)


class DocumentLoader:
    """Load documents from various file formats."""

    SUPPORTED_SUFFIXES = {".pdf", ".md", ".txt", ".markdown", ".py", ".rst"}

    def __init__(self, data_dir: Path, use_ocr: bool = True):
        self.data_dir = Path(data_dir)
        self.use_ocr = use_ocr

    def load_all(self) -> List[Document]:
        """Load all supported documents from the data directory."""
        documents = []
        for file_path in self._iter_files():
            try:
                docs = self.load_file(file_path)
                documents.extend(docs)
                logger.info(f"Loaded: {file_path.name} ({len(docs)} doc(s))")
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")
        logger.info(f"Total loaded: {len(documents)} document(s) from {self.data_dir}")
        return documents

    def load_file(self, file_path: Path) -> List[Document]:
        """Load a single file based on its suffix."""
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            return self._load_pdf(file_path)
        elif suffix in {".md", ".markdown", ".rst"}:
            return self._load_markdown(file_path)
        elif suffix in {".txt", ".py"}:
            return self._load_text(file_path)
        else:
            logger.warning(f"Unsupported format: {suffix}")
            return []

    def _iter_files(self):
        """Yield all supported files recursively."""
        for file_path in self.data_dir.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_SUFFIXES:
                yield file_path

    # ================================================================
    # PDF Loading (PyMuPDF → pypdf → OCR fallback)
    # ================================================================

    def _load_pdf(self, file_path: Path) -> List[Document]:
        """Load PDF with multi-backend fallback."""
        documents = []

        # Strategy 1: PyMuPDF (fitz) — best for most PDFs
        documents = self._load_pdf_fitz(file_path)
        if documents:
            logger.info(f"  → PyMuPDF extracted {len(documents)} pages from {file_path.name}")
            return documents

        # Strategy 2: pypdf — fallback
        documents = self._load_pdf_pypdf(file_path)
        if documents:
            logger.info(f"  → pypdf extracted {len(documents)} pages from {file_path.name}")
            return documents

        # Strategy 3: OCR for scanned PDFs
        if self.use_ocr:
            documents = self._load_pdf_ocr(file_path)
            if documents:
                logger.info(f"  → OCR extracted {len(documents)} pages from {file_path.name}")
                return documents

        logger.warning(f"  → No text extracted from {file_path.name} (all methods failed)")
        return []

    def _load_pdf_fitz(self, file_path: Path) -> List[Document]:
        """Load PDF using PyMuPDF (fitz)."""
        try:
            import fitz
        except ImportError:
            return []

        try:
            doc = fitz.open(str(file_path))
            documents = []
            for i in range(len(doc)):
                page = doc[i]
                text = page.get_text().strip()
                if text:
                    documents.append(Document(
                        content=text,
                        metadata={
                            "source": str(file_path),
                            "file_name": file_path.name,
                            "page": i + 1,
                            "format": "pdf",
                            "extraction_method": "pymupdf",
                        },
                    ))
            doc.close()
            return documents
        except Exception as e:
            logger.debug(f"PyMuPDF failed for {file_path.name}: {e}")
            return []

    def _load_pdf_pypdf(self, file_path: Path) -> List[Document]:
        """Load PDF using pypdf (fallback)."""
        try:
            from pypdf import PdfReader
        except ImportError:
            return []

        try:
            reader = PdfReader(str(file_path))
            documents = []
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    documents.append(Document(
                        content=text.strip(),
                        metadata={
                            "source": str(file_path),
                            "file_name": file_path.name,
                            "page": i + 1,
                            "format": "pdf",
                            "extraction_method": "pypdf",
                        },
                    ))
            return documents
        except Exception as e:
            logger.debug(f"pypdf failed for {file_path.name}: {e}")
            return []

    def _load_pdf_ocr(self, file_path: Path) -> List[Document]:
        """Load scanned PDF using Tesseract OCR.

        Converts each PDF page to an image, then runs OCR.
        Requires: tesseract + chi_sim traineddata
        """
        try:
            import fitz
            import pytesseract
            from PIL import Image
            import io
        except ImportError as e:
            logger.warning(f"OCR dependencies missing: {e}")
            return []

        # Check Tesseract availability
        pytesseract_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if Path(pytesseract_path).exists():
            pytesseract.pytesseract.tesseract_cmd = pytesseract_path

        try:
            pytesseract.get_tesseract_version()
        except Exception:
            logger.warning("Tesseract not found — OCR disabled")
            return []

        logger.info(f"Starting OCR for {file_path.name} (this may take a while)...")

        try:
            doc = fitz.open(str(file_path))
            documents = []
            total_pages = len(doc)

            for i in range(total_pages):
                page = doc[i]

                # First try native text extraction (some pages may have text)
                native_text = page.get_text().strip()
                if native_text and len(native_text) > 50:
                    documents.append(Document(
                        content=native_text,
                        metadata={
                            "source": str(file_path),
                            "file_name": file_path.name,
                            "page": i + 1,
                            "format": "pdf",
                            "extraction_method": "pymupdf",
                        },
                    ))
                    continue

                # OCR: render page to image at 300 DPI
                pix = page.get_pixmap(dpi=300)
                img = Image.open(io.BytesIO(pix.tobytes("png")))

                # OCR with Chinese + English
                text = pytesseract.image_to_string(img, lang="chi_sim+eng")
                text = text.strip()

                if text and len(text) > 20:
                    documents.append(Document(
                        content=text,
                        metadata={
                            "source": str(file_path),
                            "file_name": file_path.name,
                            "page": i + 1,
                            "format": "pdf",
                            "extraction_method": "ocr",
                        },
                    ))

                if (i + 1) % 10 == 0:
                    logger.info(f"  OCR progress: {i+1}/{total_pages} pages")

            doc.close()
            logger.info(f"  OCR complete: {len(documents)}/{total_pages} pages with text")
            return documents

        except Exception as e:
            logger.error(f"OCR failed for {file_path.name}: {e}")
            return []

    # ================================================================
    # Markdown Loading
    # ================================================================

    def _load_markdown(self, file_path: Path) -> List[Document]:
        text = file_path.read_text(encoding="utf-8")
        if not text.strip():
            return []

        # Split by headings to create section-level documents
        sections = self._split_by_headings(text)

        documents = []
        for section in sections:
            if section.strip():
                documents.append(Document(
                    content=section.strip(),
                    metadata={
                        "source": str(file_path),
                        "file_name": file_path.name,
                        "format": "markdown",
                    },
                ))

        return documents if documents else [Document(
            content=text.strip(),
            metadata={"source": str(file_path), "file_name": file_path.name, "format": "markdown"},
        )]

    @staticmethod
    def _split_by_headings(text: str) -> List[str]:
        """Split markdown text by headings (#, ##, ###)."""
        import re
        parts = re.split(r"\n(?=#{1,6}\s)", text)
        return [p for p in parts if p.strip()]

    # ================================================================
    # Plain Text Loading
    # ================================================================

    def _load_text(self, file_path: Path) -> List[Document]:
        text = file_path.read_text(encoding="utf-8")
        if not text.strip():
            return []

        # Split text by double newlines (paragraph-level)
        paragraphs = text.split("\n\n")
        documents = []
        for i, para in enumerate(paragraphs):
            if para.strip():
                documents.append(Document(
                    content=para.strip(),
                    metadata={
                        "source": str(file_path),
                        "file_name": file_path.name,
                        "paragraph": i,
                        "format": "text",
                    },
                ))
        return documents
