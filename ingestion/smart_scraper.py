"""
Smart web scraper: tries static scraping first, falls back to Playwright
for JS-rendered pages when content is insufficient.
"""
import os
import logging
import google.generativeai as genai
from ingestion.web_scraper import scrape_webpage

logger = logging.getLogger(__name__)

# Domain cache to remember which domains need JS rendering
_domain_cache_collection = None


def _get_domain_cache():
    global _domain_cache_collection
    if _domain_cache_collection is None:
        try:
            from shared.mongo_client import get_db
            _mongo_db = get_db()
            if _mongo_db is None:
                raise RuntimeError("MongoDB not available")
            _domain_cache_collection = _mongo_db["domain_cache"]
            # TTL: 7 days
            _domain_cache_collection.create_index("cached_at", expireAfterSeconds=604800, background=True)
            _domain_cache_collection.create_index("domain", unique=True, background=True)
        except Exception:
            pass
    return _domain_cache_collection


def _extract_domain(url: str) -> str:
    from urllib.parse import urlparse
    return urlparse(url).netloc


def _needs_js_rendering(domain: str) -> bool | None:
    """Check domain cache. Returns True/False if cached, None if unknown."""
    cache = _get_domain_cache()
    if cache is None:
        return None
    record = cache.find_one({"domain": domain})
    if record:
        return record.get("needs_js", False)
    return None


def _cache_domain(domain: str, needs_js: bool):
    import datetime
    cache = _get_domain_cache()
    if cache is None:
        return
    try:
        cache.update_one(
            {"domain": domain},
            {"$set": {"needs_js": needs_js, "cached_at": datetime.datetime.now(datetime.timezone.utc)}},
            upsert=True,
        )
    except Exception:
        pass


def _ask_gemini_if_js_needed(content: str, url: str) -> bool:
    """Ask Gemini Flash if the page likely needs JS rendering."""
    try:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return False
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-2.0-flash",
                                      generation_config=genai.GenerationConfig(temperature=0.0))
        response = model.generate_content(
            f"""I scraped this URL: {url}
The extracted text content is only {len(content)} characters long:
---
{content[:500]}
---
Does this look like a page whose main content is rendered by JavaScript (SPA, React, Angular, etc.)?
Reply with ONLY "yes" or "no"."""
        )
        return "yes" in response.text.strip().lower()
    except Exception as e:
        logger.warning(f"[SmartScraper] Gemini check failed: {e}")
        return False


def _playwright_scrape(url: str) -> str:
    """Scrape page using Playwright headless Chromium."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        logger.error("[SmartScraper] Playwright not installed. Run: pip install playwright && playwright install chromium")
        raise

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="networkidle", timeout=30000)
        # Wait a bit for dynamic content
        page.wait_for_timeout(2000)
        content = page.content()
        browser.close()

    from bs4 import BeautifulSoup
    soup = BeautifulSoup(content, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside",
                     "iframe", "noscript", "form", "button", "meta", "link"]):
        tag.decompose()

    main_content = soup.find("main") or soup.find("article") or soup.find(role="main")
    if main_content:
        text = main_content.get_text(separator="\n")
    else:
        text = soup.get_text(separator="\n")

    logger.info(f"[SmartScraper] Playwright extracted {len(text)} chars from {url}")
    return text


MIN_CONTENT_THRESHOLD = 500


def smart_scrape(url: str) -> str:
    """
    Smart scraping: tries static first, falls back to Playwright if content is thin.
    Uses domain cache to skip static attempt for known JS-heavy sites.
    """
    domain = _extract_domain(url)

    # Check domain cache first
    cached = _needs_js_rendering(domain)
    if cached is True:
        logger.info(f"[SmartScraper] Domain '{domain}' cached as JS-heavy, using Playwright directly")
        return _playwright_scrape(url)

    # Try static scraping first
    try:
        text = scrape_webpage(url)
    except Exception as e:
        logger.warning(f"[SmartScraper] Static scrape failed for {url}: {e}, trying Playwright")
        text = ""

    # If sufficient content, return it
    if len(text.strip()) >= MIN_CONTENT_THRESHOLD:
        _cache_domain(domain, False)
        return text

    # Content is thin — ask Gemini if JS rendering is needed
    logger.info(f"[SmartScraper] Only {len(text.strip())} chars from static scrape, checking if JS needed")

    if _ask_gemini_if_js_needed(text, url):
        logger.info(f"[SmartScraper] Gemini says JS rendering needed, using Playwright")
        _cache_domain(domain, True)
        try:
            return _playwright_scrape(url)
        except Exception as e:
            logger.error(f"[SmartScraper] Playwright scrape failed: {e}")
            # Return whatever we got from static
            return text
    else:
        _cache_domain(domain, False)
        return text
