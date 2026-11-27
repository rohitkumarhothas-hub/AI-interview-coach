from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from docx import Document


class ResumeParser:

    @staticmethod
    def extract_from_pdf(file_bytes: bytes) -> str:
        """Extract text from a PDF resume."""

        try:
            pdf_file = BytesIO(file_bytes)
            reader = PdfReader(pdf_file)

            extracted_text = []

            for page in reader.pages:
                page_text = page.extract_text() or ""
                extracted_text.append(page_text)

            return "\n".join(extracted_text).strip()

        except Exception as error:
            raise ValueError(
                f"Unable to read PDF resume: {error}"
            ) from error

    @staticmethod
    def extract_from_docx(file_bytes: bytes) -> str:
        """Extract text from a DOCX resume."""

        try:
            docx_file = BytesIO(file_bytes)
            document = Document(docx_file)

            extracted_text = []

            for paragraph in document.paragraphs:
                if paragraph.text.strip():
                    extracted_text.append(paragraph.text.strip())

            # Extract text from tables as well
            for table in document.tables:
                for row in table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            extracted_text.append(cell.text.strip())

            return "\n".join(extracted_text).strip()

        except Exception as error:
            raise ValueError(
                f"Unable to read DOCX resume: {error}"
            ) from error

    @classmethod
    def extract_text(cls, filename: str, file_bytes: bytes) -> str:
        """Identify the file type and extract resume text."""

        if not file_bytes:
            raise ValueError("Uploaded resume is empty.")

        extension = Path(filename).suffix.lower()

        if extension == ".pdf":
            resume_text = cls.extract_from_pdf(file_bytes)

        elif extension == ".docx":
            resume_text = cls.extract_from_docx(file_bytes)

        else:
            raise ValueError(
                "Unsupported resume format. Upload PDF or DOCX."
            )

        if not resume_text.strip():
            raise ValueError(
                "No readable text found in the resume. "
                "The file may be scanned or image-based."
            )

        return resume_text


resume_parser = ResumeParser()