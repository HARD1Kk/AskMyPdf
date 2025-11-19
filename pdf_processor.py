import fitz
from pathlib import Path
from config import DOCS_DIR
from ocr_engine import needs_ocr, ocr_page


def convert_pdfs_to_markdown():
    """
    Converts all PDFs in /documents into Markdown files.
    """
    outputs = {}
    pdfs = list(DOCS_DIR.glob("*.pdf"))
    if not pdfs:
        print("No PDF files found in /documents.")
        return outputs

    print(f"Found {len(pdfs)} PDF(s) in {DOCS_DIR}:")
    for pdf_path in pdfs:
        print(f"   ➜ {pdf_path.name}")
        md_path = pdf_path.with_suffix(".md")

        raw_text = []

        with fitz.open(pdf_path) as doc, open(md_path, "w", encoding="utf-8") as f:
            f.write(f"# {pdf_path.stem}\n\n")

            for i, page in enumerate(doc, start=1):
                text = (page.get_text("text") or "").strip()
                use_ocr = needs_ocr(text)
                print(f"   Page {i}: Extracted {len(text)} chars | OCR needed: {use_ocr}")

                if use_ocr:
                    text = ocr_page(page, text)

                if not text:
                    text = "_No extractable text_"

                f.write(f"## Page {i}\n\n{text}\n\n")
                raw_text.append(f"## Page {i}\n\n{text}")

        outputs[pdf_path] = {"md": md_path}

    return outputs
