"""Document loader for the HR knowledge base."""

from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    DOCUMENTS_DIR,
    INDEXABLE_DOCUMENT_EXTENSIONS,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_SIZE,
)
from utils.logging import logger


class DocumentLoader:
    """Loads and processes documents for RAG."""

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=RAG_CHUNK_SIZE,
            chunk_overlap=RAG_CHUNK_OVERLAP,
            length_function=len,
        )

    def load_document(self, file_path: Path) -> List[Document]:
        """Load a single document and split it into chunks."""
        try:
            file_path = Path(file_path)
            suffix = file_path.suffix.lower()

            if suffix == ".pdf":
                documents = PyPDFLoader(str(file_path)).load()
            elif suffix in {".txt", ".md"}:
                documents = TextLoader(str(file_path), encoding="utf-8").load()
            elif suffix in {".xlsx", ".xls"}:
                documents = self._load_excel_document(file_path)
            else:
                raise ValueError(f"Unsupported file format: {suffix}")

            chunks = self.text_splitter.split_documents(documents)
            for chunk in chunks:
                chunk.metadata["source"] = file_path.name
                chunk.metadata["file_path"] = str(file_path)

            logger.info("Loaded %s chunks from %s", len(chunks), file_path.name)
            return chunks

        except Exception as exc:
            logger.error("Error loading document %s: %s", file_path, exc)
            raise

    def load_directory(self, directory: Path = DOCUMENTS_DIR) -> List[Document]:
        """Load all supported documents from a directory tree."""
        try:
            directory = Path(directory)
            all_chunks: List[Document] = []

            for file_path in directory.rglob("*"):
                if file_path.is_file() and file_path.suffix.lower() in INDEXABLE_DOCUMENT_EXTENSIONS:
                    try:
                        all_chunks.extend(self.load_document(file_path))
                    except Exception as exc:
                        logger.warning("Skipping %s: %s", file_path.name, exc)

            logger.info("Loaded %s total chunks from %s", len(all_chunks), directory)
            return all_chunks

        except Exception as exc:
            logger.error("Error loading directory %s: %s", directory, exc)
            raise

    def load_text(self, text: str, source: str = "manual_input") -> List[Document]:
        """Create chunks from raw text."""
        try:
            document = Document(page_content=text, metadata={"source": source})
            chunks = self.text_splitter.split_documents([document])

            logger.info("Created %s chunks from text input", len(chunks))
            return chunks

        except Exception as exc:
            logger.error("Error loading text: %s", exc)
            raise

    def _load_excel_document(self, file_path: Path) -> List[Document]:
        """Convert Excel sheets into LangChain documents."""
        suffix = file_path.suffix.lower()

        if suffix == ".xlsx":
            try:
                from openpyxl import load_workbook
            except ImportError as exc:
                raise RuntimeError("openpyxl is required to read .xlsx files") from exc

            workbook = load_workbook(filename=file_path, data_only=True, read_only=True)
            sheet_payloads = {
                sheet.title: self._sheet_rows_to_text(
                    (
                        list(row)
                        for row in sheet.iter_rows(values_only=True)
                    )
                )
                for sheet in workbook.worksheets
            }
        else:
            try:
                import pandas as pd
            except ImportError as exc:
                raise RuntimeError("pandas and xlrd are required to read .xls files") from exc

            sheet_frames = pd.read_excel(file_path, sheet_name=None, header=None)
            sheet_payloads = {
                sheet_name: self._sheet_rows_to_text(frame.fillna("").values.tolist())
                for sheet_name, frame in sheet_frames.items()
            }

        documents: List[Document] = []
        for sheet_name, body in sheet_payloads.items():
            if not body.strip():
                continue

            documents.append(
                Document(
                    page_content=(
                        f"Источник: {file_path.name}\n"
                        f"Лист: {sheet_name}\n\n"
                        f"{body}"
                    ),
                    metadata={
                        "source": file_path.name,
                        "sheet_name": sheet_name,
                    },
                )
            )

        if not documents:
            raise ValueError(f"Excel file {file_path.name} does not contain readable data")

        return documents

    @staticmethod
    def _sheet_rows_to_text(rows) -> str:
        """Serialize sheet rows into plain text."""
        formatted_rows = []
        for row_index, row in enumerate(rows, start=1):
            values = [str(value).strip() for value in row if value is not None and str(value).strip()]
            if values:
                formatted_rows.append(f"Строка {row_index}: " + " | ".join(values))
        return "\n".join(formatted_rows)


document_loader = DocumentLoader()
