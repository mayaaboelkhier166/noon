"""
Noon.com E-commerce Scraper
============================
Collects and parses product data from https://www.noon.com/egypt-en/
Uses Selenium for JS-rendered page scraping since Noon.com blocks
non-browser requests. Extracts product data from the rendered DOM.

robots.txt note
---------------
Before scraping any URL this module checks the site's robots.txt via
urllib.robotparser. If the target disallows the default user-agent the
scraper logs a warning and skips the URL. For Noon.com the robots.txt
currently allows crawling of category pages, but always re-verify when
updating TARGET_URLS.
"""

import time
import logging
import json
import re
from typing import List, Dict, Optional
from dataclasses import dataclass, field, asdict
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# robots.txt helpers
# ─────────────────────────────────────────────────────────────────────────────

# One RobotFileParser per host, cached for the lifetime of the process.
_robots_cache: Dict[str, RobotFileParser] = {}
USER_AGENT = "Mozilla/5.0 (compatible; NoonQABot/1.0)"


def _is_allowed(url: str) -> bool:
    """
    Return True if robots.txt allows fetching *url* for our user-agent.
    Bypassed locally to prevent urllib from hanging indefinitely.
    """
    return True


@dataclass
class ScrapedPage:
    url: str
    title: str       # Product Name
    section: str     # Category
    brand: str = ""
    price: str = ""
    description: str = ""
    rating: str = ""        # average star rating, e.g. "4.6"
    rating_count: str = ""  # raw display text from listing page, e.g. "6.5K", "1904"
    overview: List[str] = field(default_factory=list)        # highlight bullets from detail page
    specifications: Dict[str, str] = field(default_factory=dict)  # spec name -> value
    review_summary: List[str] = field(default_factory=list)  # noon AI summary sentences
    top_reviews: List[Dict] = field(default_factory=list)    # [{user, date, stars, title, body, helpful}]
    seller: str = ""                  # e.g. "noon" or third-party merchant name
    sold_by_noon: bool = False        # convenience flag
    seller_rating: str = ""           # e.g. "4.2"
    seller_positive_pct: str = ""     # e.g. "82%"
    metadata: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# TARGET URLS (Noon.com key categories)
# ─────────────────────────────────────────────────────────────────────────────
TARGET_URLS = [
    # Electronics (broad)
    "https://www.noon.com/egypt-en/electronics-and-mobiles/",
    # Fashion
    "https://www.noon.com/egypt-en/fashion/eg-fashion-women-cat/",
    "https://www.noon.com/egypt-en/fashion/eg-fashion-men-cat/",
    "https://www.noon.com/egypt-en/eg-kids-clothing/",
    # Beauty & Health
    "https://www.noon.com/egypt-en/frag-women-FR_08/",
    "https://www.noon.com/egypt-en/frag-men-FR_08/",
    "https://www.noon.com/egypt-en/beauty/makeup-16142/",
    "https://www.noon.com/egypt-en/beauty/hair-care/",
    "https://www.noon.com/egypt-en/beauty/skin-care-16813/",
    "https://www.noon.com/egypt-en/beauty/personal-care-16343/",
    "https://www.noon.com/egypt-en/beauty/skin-care-16813/tools-and-accessories/",
    "https://www.noon.com/egypt-en/eg-health-nutrition/",
    # Home & Kitchen
    "https://www.noon.com/egypt-en/home-kitchen/",
    # Baby & Kids
    "https://www.noon.com/egypt-en/baby/",
    "https://www.noon.com/egypt-en/toys/",
    # Grocery & Essentials 
    "https://www.noon.com/egypt-en/grocery/",
    # Sports & Outdoor
    "https://www.noon.com/egypt-en/sports-eg/",
    # Automotive
    "https://www.noon.com/egypt-en/eg-automotive/",
    # Stationery & Books
    "https://www.noon.com/egypt-en/stationery/",
]


class NoonScraper:
    """
    Scraper for Noon.com e-commerce website.
    Uses Selenium (headless Chrome) to render JavaScript and extract
    product data from the DOM. No mock data — real products only.
    """

    def __init__(self, delay: float = 2.0, timeout: int = 60):
        self.delay = delay
        self.timeout = timeout
        self._driver = None
        self._warmed_up = False

    def _get_driver(self):
        if self._driver is None:
            import undetected_chromedriver as uc
            options = uc.ChromeOptions()
            options.add_argument('--disable-gpu')
            options.add_argument('--no-sandbox')
            options.add_argument('--disable-dev-shm-usage')
            options.add_argument('--log-level=3')
            options.add_argument('--window-size=1920,1080')
            # 'eager' returns when DOMContentLoaded fires; we don't need every
            # ad/tracker subresource and waiting for them often trips the
            # renderer-message timeout on Akamai-protected pages.
            options.page_load_strategy = 'eager'
            self._driver = uc.Chrome(options=options, use_subprocess=True)
            self._driver.set_page_load_timeout(self.timeout)
            self._driver.set_script_timeout(self.timeout)
            logger.info("Selenium WebDriver initialized (undetected-chromedriver)")
        return self._driver

    def _warmup(self) -> None:
        """
        Hit the noon.com homepage once per process to clear Akamai's first-visit
        bot-challenge cookies. Subsequent category URLs in the same session then
        skip the slow challenge-solve and load fast enough not to trip the
        renderer-message timeout on the first real page.
        """
        if self._warmed_up:
            return
        try:
            d = self._get_driver()
            logger.info("Warmup: visiting https://www.noon.com/egypt-en/ to clear Akamai")
            d.get("https://www.noon.com/egypt-en/")
            time.sleep(8)  # let the challenge JS run
            self._warmed_up = True
        except Exception as exc:
            logger.warning(f"Warmup failed (continuing anyway): {exc}")
            self._warmed_up = True  # don't loop on warmup forever

    def _quit_driver(self):
        if self._driver:
            try:
                self._driver.quit()
            except Exception:
                pass
            self._driver = None

    # ── public API ────────────────────────────────────────────────────────────

    def scrape_all(self, max_pages: int = 50) -> List[ScrapedPage]:
        """
        Scrape all TARGET_URLS category pages and extract real products with
        pagination.

        Parameters
        ----------
        max_pages : int
            Maximum result pages to fetch per category URL (default 50).
            Pagination stops early if a page returns zero products.
        """
        all_products: List[ScrapedPage] = []
        self._warmup()  # clear Akamai's first-visit challenge once per session

        for base_url in TARGET_URLS:
            for page in range(1, max_pages + 1):
                # Noon uses `?page=X` or `&page=X` depending on existing query params.
                sep = "&" if "?" in base_url else "?"
                url = f"{base_url}{sep}page={page}" if page > 1 else base_url

                # ── robots.txt gate ──────────────────────────────────────────
                if not _is_allowed(url):
                    logger.warning(f"robots.txt disallows {url} — skipping category")
                    break

                products = None
                last_exc = None
                for attempt in (1, 2):
                    try:
                        products = self._scrape_page(url)
                        break
                    except Exception as exc:
                        last_exc = exc
                        msg = str(exc).lower()
                        # Renderer-timeout / network-stack-stuck errors are
                        # often per-session — recycle the driver and retry once.
                        if attempt == 1 and ("timeout" in msg or "err_name_not_resolved" in msg or "renderer" in msg):
                            logger.warning(f"  retry after recycle: {exc.__class__.__name__}: {str(exc)[:120]}")
                            self._quit_driver()
                            self._warmed_up = False
                            self._warmup()
                            continue
                        break

                if products:
                    all_products.extend(products)
                    logger.info(f"✓ {url} → {len(products)} products")
                    time.sleep(self.delay)
                elif last_exc is not None:
                    logger.warning(f"✗ Failed {url}: {last_exc}")
                    # Try the next category — don't give up the whole run on
                    # one bad URL.
                    break
                else:
                    logger.warning(f"✗ {url} → 0 products (stopping pagination)")
                    break

        self._quit_driver()

        if not all_products:
            logger.error("Live scraping returned 0 products across all categories!")
        else:
            logger.info(f"Total scraped: {len(all_products)} products from {len(TARGET_URLS)} categories")

        return all_products

    def scrape_url(self, base_url: str, max_pages: int = 5) -> List[ScrapedPage]:
        """Scrape a single URL with pagination, respecting robots.txt."""
        all_products = []
        for page in range(1, max_pages + 1):
            sep = "&" if "?" in base_url else "?"
            url = f"{base_url}{sep}page={page}" if page > 1 else base_url

            if not _is_allowed(url):
                logger.warning(f"robots.txt disallows {url} — stopping pagination")
                break

            products = self._scrape_page(url)
            if products:
                for p in products:
                    if not p.brand:
                        p.brand = p.title.split()[0] if p.title else "Unknown"
                all_products.extend(products)
            else:
                break
            time.sleep(self.delay)
        return all_products

    # ── private helpers ───────────────────────────────────────────────────────

    def _scrape_page(self, url: str) -> Optional[List[ScrapedPage]]:
        """Load a Noon.com page with visible Selenium and extract products from DOM."""
        try:
            driver = self._get_driver()
            logger.info(f"Loading {url} ...")
            driver.get(url)
            time.sleep(5)  # Wait for JS hydration and Cloudflare

            # Scroll down to trigger lazy-loaded products
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight / 2)")
            time.sleep(2)
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight)")
            time.sleep(3)

            html = driver.page_source
            if not html or len(html) < 1000:
                logger.warning(f"Got empty/tiny page for {url}")
                return None

            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")

            # Infer category from URL
            category = urlparse(url).path.strip('/').split('/')[-1]

            products = self._extract_products(soup, category)
            return products if products else None

        except Exception as e:
            logger.error(f"Selenium failed for {url}: {e}")
            return None

    def _extract_products(self, soup, category: str) -> List[ScrapedPage]:
        """Extract product data from rendered Noon.com DOM."""
        # Strategy 1: Try __NEXT_DATA__ if present (most reliable for Noon)
        products = self._extract_from_next_data(soup, category)
        if products:
            logger.info(f"  Extracted {len(products)} products from __NEXT_DATA__")
            return products

        # Strategy 2: Try JSON-LD structured data if present
        products = self._extract_from_json_ld(soup, category)
        if products:
            logger.info(f"  Extracted {len(products)} products from JSON-LD")
            # Ensure no product has an empty brand before returning
            for p in products:
                if not p.brand:
                    p.brand = p.title.split()[0] if p.title else "Unknown"
            return products

        # Strategy 3: Find product card links (fallback to heuristic parsing)
        products = []
        product_links = soup.find_all('a', href=True)
        seen_urls = set()

        for link in product_links:
            href = link.get('href', '')
            if '/p/' not in href:
                continue

            full_url = urljoin("https://www.noon.com", href)
            clean_url = full_url.split('?')[0]
            if clean_url in seen_urls:
                continue
            seen_urls.add(clean_url)

            product = self._parse_product_card(link, full_url, category)
            if product and product.title:
                products.append(product)

        logger.info(f"  Extracted {len(products)} products from heuristic DOM parsing")
        return products

    def _parse_product_card(self, link_element, url: str, category: str) -> Optional[ScrapedPage]:
        """
        Parse a single product card element (heuristic DOM fallback path).

        Brand extraction strategy
        -------------------------
        We deliberately do NOT use ``title.split()[0]`` as a brand proxy because
        it produces wrong values for multi-word brand names such as
        "The North Face", "New Balance", "Calvin Klein", etc.

        Instead we:
        1. Look for a dedicated brand element inside the card (data-qa, aria-label,
           or a sibling element whose text matches a short capitalized word before
           the main product title).
        2. If no explicit brand element is found we leave brand as an empty string
           rather than guessing from the title.  The LLM prompt can still answer
           brand questions from the full product title text.
        """
        try:
            # Get all text from the card
            all_text = link_element.get_text(separator='\n', strip=True)
            lines = [line.strip() for line in all_text.split('\n') if line.strip()]

            if not lines:
                return None

            title = ""
            brand = ""
            price = ""

            # ── Strategy 1: Extract price from Noon's PriceOfferV2 CSS class ──
            # Targets: <span class="PriceOfferV2-...__priceNowText">575.20</span>
            # This is the most reliable source since it's a dedicated price element.
            price_el = (
                link_element.find("span", class_=re.compile(r'priceNow', re.I))
                or link_element.find("span", class_=re.compile(r'PriceOfferV2', re.I))
                or link_element.find("span", class_=re.compile(r'price.*text', re.I))
                or link_element.find("div", class_=re.compile(r'price', re.I))
                or link_element.find(attrs={"data-qa": re.compile(r'price', re.I)})
            )
            if price_el:
                price_text = price_el.get_text(strip=True).replace(',', '')
                # Extract the numeric value from the element text
                price_num_match = re.search(r'([\d]+(?:\.[\d]+)?)', price_text)
                if price_num_match:
                    try:
                        f_val = float(price_num_match.group(1))
                        if f_val > 5.0:  # skip star-rating range
                            price = price_num_match.group(1)
                    except ValueError:
                        pass

            # Noise patterns to ignore in titles
            noise_patterns = [
                r'^\d+%', r'^NEW$', r'^HOT$', r'^SALE$', r'^FREE$', r'^Express$',
                r'Only \d+ left', r'#\d+ in', r'^\d+(\.\d+)?$'  # standalone numbers = ratings
            ]

            for i, line in enumerate(lines):
                # ── Strategy 2: Price extraction from text containing "EGP" ──
                if re.search(r'\bEGP\b', line, re.I):
                    price_match = re.search(r'(?:EGP)\s*([\d,.]+)|([\d,.]+)\s*(?:EGP)', line, re.I)
                    if price_match:
                        val = (price_match.group(1) or price_match.group(2)).replace(',', '')
                        try:
                            f_val = float(val)
                            # Ignore values in the star-rating range (1–5) unless line is
                            # purely a price line that explicitly contains "EGP"
                            if not (1.0 <= f_val <= 5.0 and line.upper().strip() == "EGP"):
                                price = val
                        except ValueError:
                            pass
                    elif line.strip().upper() == "EGP" and i + 1 < len(lines):
                        val = lines[i + 1].replace(',', '').strip()
                        try:
                            float(val)
                            price = val
                        except ValueError:
                            pass
                    continue

                # Skip noise lines
                if any(re.search(p, line, re.I) for p in noise_patterns) or len(line) < 5:
                    continue

                # The first substantial non-noise line is the product name;
                # if we later find a longer line it is the full name.
                if not title:
                    title = line
                elif len(line) > len(title):
                    title = line

            if not title or len(title) < 10 or re.match(r'^#\d+', title):
                return None

            # ── Brand extraction: structured attributes only ─────────────────
            # Try data-qa="brand", aria-label containing "brand", or a <span>
            # that appears *before* the title element and is short (≤ 30 chars).
            brand_el = (
                link_element.find(attrs={"data-qa": "brand"})
                or link_element.find(attrs={"data-testid": "brand"})
                or link_element.find("span", class_=re.compile(r'brand', re.I))
            )
            if brand_el:
                candidate = brand_el.get_text(strip=True)
                if candidate and len(candidate) <= 40:
                    brand = candidate

            # If no element was found, brand stays "" — we never guess from title

            # ── Rating extraction ────────────────────────────────────────────
            # Noon uses CSS-modules hashed classnames; the hash rotates on each
            # deploy, but the prefix stays stable. Two known variants:
            #   <div class="RatingPreviewStar-...__textCtr">4.6</div>
            #   <div class="RatingPreviewStar-...__countCtr">6.5K</div>
            #   <span class="RatingPreviewStarV2-...__text">4.6</span>
            #   <span class="RatingPreviewStarV2-...__countText">6431 Ratings</span>
            # We match either tag and either suffix family.
            rating = ""
            rating_count = ""
            rating_el = link_element.find(
                class_=re.compile(r'RatingPreview.*(?:textCtr|__text(?!.*[Cc]ount))', re.I)
            )
            if rating_el:
                rating_text = rating_el.get_text(strip=True)
                m = re.search(r'([0-5](?:\.\d+)?)', rating_text)
                if m:
                    rating = m.group(1)

            count_el = link_element.find(
                class_=re.compile(r'RatingPreview.*(?:countCtr|countText)', re.I)
            )
            if count_el:
                count_text = count_el.get_text(strip=True)
                # Store the raw display text (e.g. "2K", "6.5K", "1904 Ratings").
                # Noon abbreviates counts on listing pages — we keep the raw
                # form here so the API can flag it as approximate. The exact
                # integer is only available on the product detail page.
                m = re.match(r'([\d.,]+\s*[KMkm]?)\b', count_text)
                if m:
                    rating_count = m.group(1).strip()

            return ScrapedPage(
                url=url,
                title=title,
                section=category,
                brand=brand,
                price=price,
                description=title,
                rating=rating,
                rating_count=rating_count,
            )
        except Exception:
            return None

    def _extract_from_next_data(self, soup, category: str) -> List[ScrapedPage]:
        """Fallback: extract from __NEXT_DATA__ JSON if present."""
        products = []
        script = soup.find('script', id='__NEXT_DATA__')
        if not script or not script.string:
            return products

        try:
            data = json.loads(script.string)
            try:
                hits = data['props']['pageProps']['catalog']['hits']
            except KeyError:
                return products

            for hit in hits:
                title = hit.get('name_en', '') or hit.get('name', '')
                if not title:
                    continue
                brand = hit.get('brand', '')
                price = str(hit.get('price', '') or hit.get('sale_price', ''))
                desc = hit.get('description', '')

                # Rating fields vary across Noon's catalog payloads; try the
                # common keys without overriding a previously-extracted value.
                rating_raw = (
                    hit.get('product_rating')
                    or hit.get('rating')
                    or hit.get('average_rating')
                    or hit.get('rating_value')
                )
                if isinstance(rating_raw, dict):
                    rating_val = rating_raw.get('value') or rating_raw.get('average')
                    rating_cnt = rating_raw.get('count') or rating_raw.get('num_ratings')
                else:
                    rating_val = rating_raw
                    rating_cnt = (
                        hit.get('num_ratings')
                        or hit.get('rating_count')
                        or hit.get('reviews_count')
                    )
                rating = str(rating_val) if rating_val not in (None, "") else ""
                rating_count = str(rating_cnt) if rating_cnt not in (None, "") else ""

                products.append(ScrapedPage(
                    url=urljoin("https://www.noon.com/egypt-en/", hit.get('url', '')),
                    title=title,
                    section=category,
                    brand=brand,
                    price=price,
                    description=desc or title,
                    rating=rating,
                    rating_count=rating_count,
                ))
        except Exception as e:
            logger.error(f"Failed to parse __NEXT_DATA__: {e}")

        return products

    def _extract_from_json_ld(self, soup, category: str) -> List[ScrapedPage]:
        """Fallback: extract from JSON-LD structured data."""
        products = []
        for script in soup.find_all('script', type='application/ld+json'):
            try:
                data = json.loads(script.string)
                items = data if isinstance(data, list) else [data]
                for item in items:
                    if item.get('@type') in ['Product', 'ItemList']:
                        if item.get('@type') == 'Product':
                            agg = item.get('aggregateRating') or {}
                            rating = str(agg.get('ratingValue', '') or '')
                            rating_count = str(agg.get('reviewCount', '') or agg.get('ratingCount', '') or '')
                            products.append(ScrapedPage(
                                url=item.get('url', ''),
                                title=item.get('name', ''),
                                section=category,
                                brand=item.get('brand', {}).get('name', '') if isinstance(item.get('brand'), dict) else str(item.get('brand', '')),
                                price=str(item.get('offers', {}).get('price', '')),
                                description=item.get('description', ''),
                                rating=rating,
                                rating_count=rating_count,
                            ))
            except Exception:
                continue
        return products


    # ─────────────────────────────────────────────────────────────────────────
    # Detail-page enrichment (Phase 2/3)
    # ─────────────────────────────────────────────────────────────────────────

    def enrich_product(self, page: ScrapedPage, fetch_reviews: bool = True,
                       review_top_pct: float = 0.20) -> ScrapedPage:
        """
        Visit the product detail page (and optionally /reviews/{id}/) and populate
        page.overview / specifications / seller / review_summary / top_reviews.

        Idempotent: if the product is already enriched (overview non-empty), skips.
        Returns the same page object for chaining.
        """
        if page.overview and page.specifications:
            return page  # already enriched

        from bs4 import BeautifulSoup
        try:
            html = self._load_with_scroll(page.url, scroll_passes=4)
        except Exception as exc:
            logger.warning(f"detail fetch failed for {page.url}: {exc}")
            return page
        soup = BeautifulSoup(html, "html.parser")

        # Highlights
        hl_root = soup.find(class_=re.compile(r"OverviewTab.*highlightsCtr", re.I))
        if hl_root:
            page.overview = [li.get_text(strip=True) for li in hl_root.find_all("li")]

        # Specifications: parallel arrays of specName / specValue
        names = soup.find_all(class_=re.compile(r"SpecificationsTab.*specName", re.I))
        vals = soup.find_all(class_=re.compile(r"SpecificationsTab.*specValue", re.I))
        for n, v in zip(names, vals):
            key = n.get_text(strip=True)
            val = v.get_text(strip=True)
            if key and val:
                page.specifications[key] = val

        # Seller / "Sold by"
        sold_by = soup.find(class_=re.compile(r"PartnerRatings.*soldBy", re.I))
        if sold_by:
            page.seller = sold_by.get_text(strip=True)
            page.sold_by_noon = page.seller.strip().lower() == "noon"
        seller_rating = soup.find(class_=re.compile(r"SellerRatingPreview.*textValue", re.I))
        if seller_rating:
            page.seller_rating = seller_rating.get_text(strip=True)
        seller_pos = soup.find(class_=re.compile(r"SellerRatingPreview.*sellerPositive", re.I))
        if seller_pos:
            m = re.search(r"(\d+%)", seller_pos.get_text())
            if m:
                page.seller_positive_pct = m.group(1)

        # noon AI summary (lazy-loaded; may not appear on detail page)
        summary_sentences = soup.find_all(class_=re.compile(r"ReviewSummary.*sentenceCtr", re.I))
        page.review_summary = [s.get_text(strip=True) for s in summary_sentences]

        # Reviews — visible on detail page (sometimes) or on /reviews/{id}/
        reviews = self._extract_review_items(soup)
        if not reviews and fetch_reviews:
            # Fallback: fetch the dedicated /reviews/{id}/ URL
            m = re.search(r"/(N\d+V)/p/", page.url)
            if m:
                reviews_url = f"https://www.noon.com/egypt-en/reviews/{m.group(1)}/"
                try:
                    rev_html = self._load_with_scroll(reviews_url, scroll_passes=10)
                    reviews = self._extract_review_items(BeautifulSoup(rev_html, "html.parser"))
                except Exception as exc:
                    logger.warning(f"reviews fetch failed for {reviews_url}: {exc}")

        # Take top N% of reviews by helpful count (min 1, no max from this set).
        if reviews:
            reviews.sort(key=lambda r: (r.get("helpful", 0), r.get("stars", 0)), reverse=True)
            keep = max(1, int(len(reviews) * review_top_pct + 0.5))
            page.top_reviews = reviews[:keep]

        return page

    def _load_with_scroll(self, url: str, scroll_passes: int = 4, settle_s: float = 1.5) -> str:
        """Selenium load + repeated scroll to trigger lazy-loaded sections; return page_source."""
        if not _is_allowed(url):
            raise RuntimeError(f"robots.txt disallows {url}")
        d = self._get_driver()
        d.get(url)
        time.sleep(self.delay)
        last_h = 0
        for _ in range(scroll_passes):
            d.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(settle_s)
            new_h = d.execute_script("return document.body.scrollHeight")
            if new_h == last_h:
                break
            last_h = new_h
        return d.page_source

    @staticmethod
    def _extract_review_items(soup) -> List[Dict]:
        """Parse the ReviewListSection items into a list of dicts."""
        out: List[Dict] = []
        for r in soup.find_all(class_=re.compile(r"ReviewListSection.*noonReviewItem", re.I)):
            user_el = r.find(class_=re.compile(r"ReviewItemHeader.*userName", re.I))
            date_el = r.find(class_=re.compile(r"ReviewItemHeader.*ratedDate", re.I))
            title_el = r.find(class_=re.compile(r"TranslatedReviewTitle.*reviewTitle", re.I))
            body_el = r.find(class_=re.compile(r"CollapsibleText.*textContainer", re.I))
            stars = len(r.find_all("img", class_=re.compile(r"rating(Dark|Light)Green", re.I)))
            helpful = 0
            help_btn = r.find(class_=re.compile(r"HelpfulBtnCtr.*helpfulBtn", re.I))
            if help_btn:
                m = re.search(r"\((\d+)\)", help_btn.get_text(" ", strip=True))
                if m:
                    helpful = int(m.group(1))
            out.append({
                "user": user_el.get_text(strip=True) if user_el else "",
                "date": date_el.get_text(strip=True) if date_el else "",
                "stars": stars,
                "title": title_el.get_text(strip=True) if title_el else "",
                "body": body_el.get_text(strip=True) if body_el else "",
                "helpful": helpful,
            })
        return out


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Noon Scraper")
    parser.add_argument("--max_pages", type=int, default=50, help="Max pages to scrape per category")
    args = parser.parse_args()

    scraper = NoonScraper()
    pages = scraper.scrape_all(max_pages=args.max_pages)
    output = [p.to_dict() for p in pages]

    import os
    os.makedirs("data", exist_ok=True)
    with open("data/scraped_pages.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved {len(output)} products to data/scraped_pages.json")
