from io import BytesIO

from pypdf import PdfReader
from docx import Document


class ResumeParser:

    def extract_from_pdf(self, file_bytes: bytes) -> str:
        try:
            reader = PdfReader(BytesIO(file_bytes))

            text = []

            for page in reader.pages:
                page_text = page.extract_text() or ""
                if page_text.strip():
                    text.append(page_text)

            return "\n".join(text).strip()

        except Exception as error:
            raise ValueError(
                f"Unable to read PDF resume: {error}"
            ) from error

    def extract_from_docx(self, file_bytes: bytes) -> str:
        try:
            document = Document(BytesIO(file_bytes))

            text = []

            for paragraph in document.paragraphs:
                if paragraph.text.strip():
                    text.append(paragraph.text.strip())

            for table in document.tables:
                for row in table.rows:
                    row_text = [
                        cell.text.strip()
                        for cell in row.cells
                        if cell.text.strip()
                    ]

                    if row_text:
                        text.append(" | ".join(row_text))

            return "\n".join(text).strip()

        except Exception as error:
            raise ValueError(
                f"Unable to read DOCX resume: {error}"
            ) from error

    def extract_text(
        self,
        filename: str,
        file_bytes: bytes
    ) -> str:

        if not file_bytes:
            raise ValueError("Uploaded resume is empty.")

        filename = filename.lower()

        if filename.endswith(".pdf"):
            text = self.extract_from_pdf(file_bytes)

        elif filename.endswith(".docx"):
            text = self.extract_from_docx(file_bytes)

        else:
            raise ValueError(
                "Unsupported file format. Upload PDF or DOCX."
            )

        if not text or len(text.strip()) < 50:
            raise ValueError(
                "Could not extract sufficient text from resume. "
                "Please upload a readable PDF or DOCX file."
            )

        return text


resume_parser = ResumeParser()
