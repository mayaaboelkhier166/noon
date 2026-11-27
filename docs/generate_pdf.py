"""Generate the Noon Product QA API PDF documentation.

The project runtime does not need a PDF library, so this generator keeps the
documentation build dependency-free and writes a small text-first PDF directly.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from textwrap import wrap


OUT_PATH = Path("docs/Noon_Product_QA_API_Documentation.pdf")
PAGE_WIDTH = 595
PAGE_HEIGHT = 842
LEFT = 54
TOP = 790
LINE_HEIGHT = 13
MAX_CHARS = 92


def pdf_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class PdfWriter:
    def __init__(self) -> None:
        self.pages: list[list[tuple[str, int, bool]]] = [[]]
        self.y = TOP

    def page_break(self) -> None:
        self.pages.append([])
        self.y = TOP

    def add_line(self, text: str = "", size: int = 9, bold: bool = False) -> None:
        if self.y < 48:
            self.page_break()
        self.pages[-1].append((text, size, bold))
        self.y -= LINE_HEIGHT if size <= 9 else LINE_HEIGHT + 4

    def add_wrapped(self, text: str, size: int = 9, bold: bool = False) -> None:
        if not text:
            self.add_line(size=size)
            return
        for line in wrap(text, width=MAX_CHARS, replace_whitespace=False) or [""]:
            self.add_line(line, size=size, bold=bold)

    def heading(self, text: str) -> None:
        self.add_line()
        self.add_wrapped(text, size=14, bold=True)

    def subheading(self, text: str) -> None:
        self.add_line()
        self.add_wrapped(text, size=11, bold=True)

    def bullet(self, text: str) -> None:
        self.add_wrapped(f"- {text}")

    def table(self, headers: list[str], rows: list[list[str]]) -> None:
        self.add_wrapped(" | ".join(headers), bold=True)
        self.add_wrapped(" | ".join("-" * min(18, len(header)) for header in headers))
        for row in rows:
            self.add_wrapped(" | ".join(row))

    def render(self, path: Path) -> None:
        objects: list[bytes] = []

        def add_object(body: bytes) -> int:
            objects.append(body)
            return len(objects)

        font_regular = add_object(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        font_bold = add_object(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
        page_ids: list[int] = []

        for page in self.pages:
            stream_lines = ["BT", f"{LEFT} {TOP} Td"]
            current_y = TOP
            for text, size, bold in page:
                font_name = "F2" if bold else "F1"
                stream_lines.append(f"/{font_name} {size} Tf")
                stream_lines.append(f"1 0 0 1 {LEFT} {current_y} Tm")
                stream_lines.append(f"({pdf_escape(text)}) Tj")
                current_y -= LINE_HEIGHT if size <= 9 else LINE_HEIGHT + 4
            stream_lines.append("ET")
            stream = "\n".join(stream_lines).encode("latin-1", errors="replace")
            content_id = add_object(
                b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream"
            )
            page_id = add_object(
                (
                    f"<< /Type /Page /Parent 0 0 R /MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
                    f"/Resources << /Font << /F1 {font_regular} 0 R /F2 {font_bold} 0 R >> >> "
                    f"/Contents {content_id} 0 R >>"
                ).encode("ascii")
            )
            page_ids.append(page_id)

        kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
        pages_id = add_object(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii"))
        catalog_id = add_object(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii"))

        patched_objects = []
        for obj in objects:
            patched_objects.append(obj.replace(b"/Parent 0 0 R", f"/Parent {pages_id} 0 R".encode("ascii")))

        path.parent.mkdir(parents=True, exist_ok=True)
        output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for index, obj in enumerate(patched_objects, start=1):
            offsets.append(len(output))
            output.extend(f"{index} 0 obj\n".encode("ascii"))
            output.extend(obj)
            output.extend(b"\nendobj\n")

        xref_start = len(output)
        output.extend(f"xref\n0 {len(patched_objects) + 1}\n".encode("ascii"))
        output.extend(b"0000000000 65535 f \n")
        for offset in offsets[1:]:
            output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
        output.extend(
            (
                f"trailer\n<< /Size {len(patched_objects) + 1} /Root {catalog_id} 0 R >>\n"
                f"startxref\n{xref_start}\n%%EOF\n"
            ).encode("ascii")
        )
        path.write_bytes(output)


def build_story(pdf: PdfWriter) -> None:
    pdf.add_wrapped("Noon Product QA API Documentation", size=18, bold=True)
    pdf.add_wrapped("Bilingual RAG shopping assistant for Noon.com Egypt")
    pdf.add_wrapped(f"Generated: {date.today().isoformat()}")

    pdf.heading("Overview")
    pdf.add_wrapped(
        "The API combines Selenium scraping, text cleaning, BM25, FAISS, multilingual reranking, "
        "language-routed QA, HHEM faithfulness scoring, Prometheus metrics, Telegram integration, "
        "and a bilingual frontend."
    )

    pdf.heading("Local Quick Start")
    for line in [
        "py -3.11 -m venv venv",
        ".\\venv\\Scripts\\Activate.ps1",
        "python -m pip install --upgrade pip",
        "pip install -r requirements.lock",
        "Copy-Item .env.example .env",
        "python api\\main.py",
        "",
        "cd frontend",
        "python -m http.server 3000",
        "",
        "Browser: http://localhost:3000/?api=http://localhost:8000",
    ]:
        pdf.add_wrapped(line)

    pdf.heading("Authentication")
    pdf.add_wrapped(
        "Admin routes require X-API-Key with a value from API_KEYS. Read routes are open unless "
        "REQUIRE_API_KEY_FOR_READS=true, then they use the same header. Admin access fails closed "
        "when API_KEYS is unset."
    )

    pdf.heading("CORS and Rate Limits")
    pdf.add_wrapped("CORS is controlled by CORS_ORIGINS. Wildcard CORS needs ALLOW_WILDCARD_CORS=true.")
    pdf.table(
        ["Endpoint", "Limit"],
        [["/ask", "30/min/IP"], ["/search", "60/min/IP"], ["/products/search", "60/min/IP"], ["/scrape", "5/min/IP"]],
    )

    pdf.heading("Endpoints")
    pdf.table(
        ["Method", "Path", "Auth", "Description"],
        [
            ["GET", "/", "none", "API banner"],
            ["GET", "/health", "optional read-gate", "Status, backend, uptime"],
            ["GET", "/metrics", "none", "Prometheus metrics"],
            ["POST", "/ask", "optional read-gate", "RAG QA in English or Arabic"],
            ["POST", "/search", "optional read-gate", "Hybrid retrieval only"],
            ["POST", "/products/search", "optional read-gate", "Product search with filters"],
            ["GET", "/products", "optional read-gate", "Browse products"],
            ["GET", "/sections", "optional read-gate", "Unique sections"],
            ["GET", "/categories", "optional read-gate", "Category counts"],
            ["POST", "/scrape", "admin", "Run or queue scrape/reindex"],
            ["GET", "/scrape/jobs", "admin", "List jobs"],
            ["GET", "/scrape/jobs/{job_id}", "admin", "Job status"],
            ["GET", "/chunks", "admin", "Raw chunk dump"],
        ],
    )

    pdf.heading("Schemas")
    pdf.subheading("POST /ask request")
    pdf.table(
        ["Field", "Type", "Notes"],
        [
            ["question", "string", "2-500 chars"],
            ["top_k", "int", "1-20, default 5"],
            ["mode", "enum", "auto, extractive, generative, retrieval_only"],
            ["domain", "string|null", "Optional category prefilter"],
        ],
    )
    pdf.subheading("POST /ask response")
    pdf.table(
        ["Field", "Type", "Notes"],
        [
            ["question", "string", "Original question"],
            ["answer", "string", "Grounded answer or refusal"],
            ["confidence", "float", "0-1 confidence"],
            ["faithfulness_score", "float|null", "HHEM or lexical score for generated answers"],
            ["mode", "string", "extractive, extractive_ar, generative, retrieval_only, fallback"],
            ["sources", "SourceRef[]", "title, url, section"],
            ["products", "ProductSummary[]", "includes image_url when available"],
            ["response_time_ms", "float", "Server timing"],
        ],
    )
    pdf.subheading("ProductSummary")
    pdf.table(
        ["Field", "Type"],
        [
            ["id", "string"],
            ["title", "string"],
            ["brand", "string"],
            ["price", "float|null"],
            ["price_raw", "string|null"],
            ["category", "string|null"],
            ["url", "string"],
            ["text", "string|null"],
            ["image_url", "string|null"],
        ],
    )

    pdf.heading("Quality Features")
    pdf.bullet(
        "Arabic detection uses an Arabic-word check, at least two Arabic characters, and a 10% Arabic ratio."
    )
    pdf.bullet(
        "Arabic extractive queries use EXTRACTIVE_AR_MODEL when set, otherwise the generative fallback answers."
    )
    pdf.bullet("The system prompt mirrors the user's language and includes Arabic refusal copy.")
    pdf.bullet("Generated answers are scored by Vectara HHEM; low scores become grounded refusals.")
    pdf.bullet("Arabic answers use lexical fallback to avoid English-centric HHEM false negatives.")
    pdf.bullet("The multilingual cross-encoder reranker is enabled by default and can be disabled with ENV=fast.")

    pdf.heading("Errors")
    pdf.table(
        ["Status", "Meaning"],
        [
            ["401", "Missing or invalid X-API-Key"],
            ["403", "Forbidden by upstream/proxy policy"],
            ["422", "Validation error"],
            ["429", "Rate limit exceeded"],
            ["500", "Engine, model, provider, or scrape error"],
            ["503", "Admin access disabled because API_KEYS is not configured"],
        ],
    )

    pdf.heading("Examples")
    pdf.add_wrapped(
        'curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" '
        '-d "{\\"question\\":\\"Samsung phones?\\",\\"top_k\\":5}"'
    )
    pdf.add_wrapped('curl -H "X-API-Key: your-admin-key" http://localhost:8000/scrape/jobs')


def build_pdf(path: Path = OUT_PATH) -> None:
    pdf = PdfWriter()
    build_story(pdf)
    pdf.render(path)
    print(f"PDF saved: {path}")


if __name__ == "__main__":
    build_pdf()
