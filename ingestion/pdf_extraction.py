from pathlib import Path
from typing import Any

import pymupdf


def extract_pdf_text(pdf_path: str | Path) -> dict[str, Any]:
    """
    Extract text from a PDF document, preserving page numbers.

    Args:
        pdf_path: Path to the PDF document.

    Returns:
        Dictionary containing document metadata and extracted pages.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is invalid or cannot be processed.
    """

    pdf_path = Path(pdf_path)

    # 1. Validate file existence
    if not pdf_path.exists() or not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    # 2. Validate file extension
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    pages = []

    try:
        # 3. Open the PDF
        with pymupdf.open(str(pdf_path)) as document:

            if document.needs_pass:
                raise ValueError(
                    "Password-protected PDFs are not supported."
                )

            # 4. Extract text page by page
            for page_index, page in enumerate(document):

                extracted_text = page.get_text(
                    "text",
                    sort=True
                ).strip()

                pages.append({
                    "page_number": page_index + 1,
                    "text": extracted_text,
                    "has_text": bool(extracted_text)
                })

            # 5. Return structured output
            return {
                "document_name": pdf_path.name,
                "page_count": len(document),
                "pages": pages
            }

    except ValueError:
        raise

    except Exception as exc:
        raise ValueError(
            f"Unable to process PDF: {exc}"
        ) from exc
