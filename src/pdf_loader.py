"""Pull raw text out of PDFs, one entry per page so citations can name a page."""

from pathlib import Path
from pypdf import PdfReader


def load_pdfs(pdf_dir: Path):
    """Returns a list of (filename, page_number, text) for every non-empty page."""
    pdf_dir = Path(pdf_dir)
    files = sorted(pdf_dir.glob("*.pdf"))
    if not files:
        raise FileNotFoundError(
            f"No PDFs in {pdf_dir}. Drop your lecture slides or notes in there first."
        )

    pages = []
    for path in files:
        reader = PdfReader(str(path))
        for page_no, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((path.name, page_no, text))
            # Silently skipping empty pages is fine here -- they're usually
            # image-only slides, which this pipeline can't read anyway.
    return pages
