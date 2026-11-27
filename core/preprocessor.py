"""
Text Preprocessor & Chunker
============================
Cleans raw scraped content and splits it into optimal-length chunks
suitable for embedding and retrieval.
"""

import re
import json
import unicodedata
from typing import List, Dict
from dataclasses import dataclass, field, asdict
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# DATA MODEL
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TextChunk:
    chunk_id: str
    source_url: str
    title: str            # Product Name
    section: str          # Category
    text: str
    chunk_index: int      # 0-based index within this product's chunks
    total_chunks: int     # total chunks produced for this product
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# CLEANING UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

# Compiled regex patterns for speed
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTIPLE_SPACES_RE = re.compile(r"[ \t]{2,}")
_MULTIPLE_NEWLINES_RE = re.compile(r"\n{3,}")
_SPECIAL_CHARS_RE = re.compile(r"[^\w\s.,;:!?'\"()\-–—/&@#%°+]")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")


def normalize_arabic(text: str) -> str:
    """Normalize Arabic characters and strip diacritics (Tashkeel) for better lexical matching."""
    if not text:
        return text
    # Remove diacritics
    text = re.sub(r'[\u0617-\u061A\u064B-\u0652]', '', text)
    # Normalize Alef variants
    text = re.sub(r'[إأآا]', 'ا', text)
    # Normalize Yaa
    text = re.sub(r'[ىي]', 'ي', text)
    # Normalize Taa Marbouta
    text = re.sub(r'ة', 'ه', text)
    return text

def clean_text(raw: str) -> str:
    """
    Full cleaning pipeline:
    1. Normalise Unicode
    2. Strip HTML tags
    3. Remove URLs and e-mail addresses
    4. Collapse whitespace
    5. Normalize Arabic text
    6. Remove non-printable / special characters
    """
    text = unicodedata.normalize("NFKC", raw)
    text = _HTML_TAG_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = text.replace("\xa0", " ").replace("\u200b", "")
    
    text = normalize_arabic(text)
    
    text = _SPECIAL_CHARS_RE.sub(" ", text)
    text = _MULTIPLE_SPACES_RE.sub(" ", text)
    text = _MULTIPLE_NEWLINES_RE.sub("\n\n", text)
    return text.strip()


def is_meaningful(text: str, min_words: int = 10) -> bool:
    """Return True only if text has enough content to be useful."""
    words = text.split()
    return (
        len(words) >= min_words
        and not text.isdigit()
        and len(set(words)) > 3          # not repetitive
    )


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PREPROCESSOR
# ─────────────────────────────────────────────────────────────────────────────

class TextPreprocessor:
    """
    Converts raw ScrapedPage dicts into a flat list of TextChunk objects.

    For most products the entire payload fits in a single chunk (< chunk_max_words).
    For products with long descriptions (e.g. detailed specs) the description is
    split into overlapping windows of *chunk_max_words* words with *chunk_overlap*
    word overlap. The structured header (Product Name / Brand / Price / Category) is
    prepended to every chunk so each one is self-contained for retrieval.
    """

    def __init__(
        self,
        chunk_max_words: int = 150,
        chunk_overlap: int = 25,
        min_chunk_words: int = 15,
    ):
        self.chunk_max_words = chunk_max_words
        self.chunk_overlap = chunk_overlap
        self.min_chunk_words = min_chunk_words

    # ── public ────────────────────────────────────────────────────────────────

    def process_pages(self, pages: List[Dict]) -> List[TextChunk]:
        all_chunks: List[TextChunk] = []
        for page in pages:
            chunks = self._process_page(page)
            all_chunks.extend(chunks)
            logger.info(f"  → {page['title'][:60]}: {len(chunks)} chunk(s)")
        logger.info(f"Total chunks produced: {len(all_chunks)}")
        return all_chunks

    # ── private ───────────────────────────────────────────────────────────────

    def _process_page(self, page: Dict) -> List[TextChunk]:
        url            = page.get("url", "")
        title          = page.get("title", "")
        section        = page.get("section", "")
        brand          = page.get("brand", "")
        price          = page.get("price", "")
        desc           = page.get("description", "")
        rating         = page.get("rating", "")
        rating_count   = page.get("rating_count", "")
        overview       = page.get("overview") or []
        specs          = page.get("specifications") or {}
        seller         = page.get("seller", "")
        sold_by_noon   = page.get("sold_by_noon", False)
        review_summary = page.get("review_summary") or []
        top_reviews    = page.get("top_reviews") or []

        # ── Structured header (always included in every chunk) ────────────────
        # We label every field explicitly so the downstream LLM has strict context
        # rather than having to guess which token is the price vs the brand.
        header_parts = [f"Product Name: {title}"]
        if brand:
            header_parts.append(f"Brand: {brand}")
        if price:
            header_parts.append(f"Price: {price} EGP")
        if rating:
            count_label = _format_rating_count_label(rating_count)
            header_parts.append(
                f"Rating: {rating}/5 ({count_label})" if count_label else f"Rating: {rating}/5"
            )
        if section:
            header_parts.append(f"Category: {section}")
        if seller:
            header_parts.append(f"Seller: {seller}{' (Sold by noon)' if sold_by_noon else ''}")
        header = "\n".join(header_parts)

        # Extra structured blocks appended to the description so they participate
        # in retrieval. Kept separate from the core header so chunking can still
        # split long products without losing the header context.
        extras = []
        if overview:
            extras.append("Highlights:\n" + "\n".join(f"- {h}" for h in overview))
        if specs:
            extras.append("Specifications:\n" + "\n".join(f"- {k}: {v}" for k, v in specs.items()))
        if review_summary:
            extras.append("Customer review summary:\n" + "\n".join(f"- {s}" for s in review_summary))
        if top_reviews:
            extras.append("Top reviews:\n" + "\n".join(
                f'- {r.get("stars", 0)}/5 — "{r.get("title","").strip()}": {r.get("body","").strip()}'.strip()
                for r in top_reviews[:5]
            ))
        extras_text = "\n\n".join(extras)
        if desc and extras_text:
            desc = desc + "\n\n" + extras_text
        elif extras_text:
            desc = extras_text

        # ── Description chunking ──────────────────────────────────────────────
        cleaned_desc = clean_text(desc) if desc else ""
        desc_words   = cleaned_desc.split() if cleaned_desc else []

        # Calculate budget: how many description words still fit in a single chunk
        header_words = len(header.split())
        desc_budget  = self.chunk_max_words - header_words

        if not desc_words or len(desc_words) <= max(desc_budget, 0):
            # Short description — everything fits in one chunk
            full_text = header
            if cleaned_desc:
                full_text += f"\nDescription: {cleaned_desc}"

            if not is_meaningful(full_text, min_words=self.min_chunk_words):
                return []

            return [TextChunk(
                chunk_id    = f"{_slugify(url)}_000",
                source_url  = url,
                title       = title,
                section     = section,
                text        = full_text,
                chunk_index = 0,
                total_chunks= 1,
                metadata    = {
                    "page": title, "section": section,
                    "domain": section, "brand": brand, "price": price,
                    "rating": rating, "rating_count": rating_count,
                    "seller": seller, "sold_by_noon": sold_by_noon,
                    "specs_count": len(specs), "has_overview": bool(overview),
                },
            )]

        # Long description — sliding window over description words only;
        # the structured header is repeated in each chunk for self-containment.
        stride    = max(self.chunk_max_words - self.chunk_overlap - header_words, 1)
        windows   = _sliding_windows(desc_words, window=max(desc_budget, 30), stride=stride)
        chunks    = []

        for idx, window_words in enumerate(windows):
            window_text = " ".join(window_words)
            full_text   = f"{header}\nDescription: {window_text}"

            if not is_meaningful(full_text, min_words=self.min_chunk_words):
                continue

            chunks.append(TextChunk(
                chunk_id    = f"{_slugify(url)}_{idx:03d}",
                source_url  = url,
                title       = title,
                section     = section,
                text        = full_text,
                chunk_index = idx,
                total_chunks= len(windows),
                metadata    = {
                    "page": title, "section": section,
                    "domain": section, "brand": brand, "price": price,
                    "rating": rating, "rating_count": rating_count,
                    "seller": seller, "sold_by_noon": sold_by_noon,
                    "specs_count": len(specs), "has_overview": bool(overview),
                },
            ))

        return chunks if chunks else []


def parse_rating_count(raw):
    """
    Parse a Noon rating-count display string into (int_value, is_approx).

    Examples:
        "1904"         -> (1904, False)
        "1,904"        -> (1904, False)
        "1.5K"         -> (1500, True)
        "6.5K"         -> (6500, True)
        "1.2M"         -> (1200000, True)
        "6431 Ratings" -> (6431, False)
        ""             -> (None, False)
    """
    if raw is None:
        return None, False
    text = str(raw).strip()
    if not text:
        return None, False
    m = re.match(r"([\d.,]+)\s*([KMkm]?)", text)
    if not m:
        return None, False
    try:
        val = float(m.group(1).replace(",", ""))
    except ValueError:
        return None, False
    suffix = m.group(2).upper()
    if suffix == "K":
        return int(val * 1000), True
    if suffix == "M":
        return int(val * 1_000_000), True
    return int(val), False


def _format_rating_count_label(raw):
    """Return a human label like '~6.5K ratings' or '1904 ratings', or '' if missing."""
    if not raw:
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    _, approx = parse_rating_count(text)
    return f"~{text} ratings" if approx else f"{text} ratings"


def _sliding_windows(words: List[str], window: int, stride: int) -> List[List[str]]:
    """Split *words* into overlapping windows of *window* length, stepping by *stride*."""
    if window <= 0 or stride <= 0:
        return [words]
    windows = []
    start = 0
    while start < len(words):
        windows.append(words[start: start + window])
        start += stride
    return windows


def _slugify(text: str, max_len: int = 60) -> str:
    text = re.sub(r"[^\w]", "_", text.lower())
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:max_len]


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    
    scraped_path = "data/scraped_pages.json"
    if not os.path.exists(scraped_path):
        print(f"Error: {scraped_path} not found. Run the scraper first.")
        sys.exit(1)
        
    with open(scraped_path, "r", encoding="utf-8") as f:
        pages = json.load(f)
        
    logger.info(f"Loaded {len(pages)} pages from {scraped_path}")
    proc = TextPreprocessor()
    chunks = proc.process_pages(pages)

    os.makedirs("data", exist_ok=True)
    with open("data/chunks.json", "w", encoding="utf-8") as f:
        json.dump([c.to_dict() for c in chunks], f, indent=2, ensure_ascii=False)
    print(f"Saved {len(chunks)} chunks to data/chunks.json")
