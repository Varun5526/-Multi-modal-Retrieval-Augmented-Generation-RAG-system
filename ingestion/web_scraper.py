import requests
import logging
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)


def scrape_webpage(url: str) -> str:
    """
    Fetches a webpage and extracts clean text content.
    Handles encoding, removes boilerplate, and extracts from main content areas.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0"
    }

    try:
        response = requests.get(url, headers=headers, timeout=15, verify=True)
    except requests.exceptions.SSLError:
        logger.warning(f"[Scraper] SSL verification failed for {url}, retrying without verification")
        response = requests.get(url, headers=headers, timeout=15, verify=False)

    response.raise_for_status()
    response.encoding = response.apparent_encoding

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove non-content elements
    for tag in soup(["script", "style", "nav", "footer", "header", "aside",
                     "iframe", "noscript", "form", "button", "meta", "link"]):
        tag.decompose()

    # Try to find main content area first (more relevant text)
    main_content = soup.find("main") or soup.find("article") or soup.find(role="main")
    if main_content:
        text = main_content.get_text(separator="\n")
    else:
        text = soup.get_text(separator="\n")

    logger.info(f"[Scraper] Extracted {len(text)} chars from {url}")
    return text
