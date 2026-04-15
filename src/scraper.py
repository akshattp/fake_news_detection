"""
scraper.py — Real-time headline scraper for multiple Indian news sources.

Sources:
  - Economic Times  (direct HTML)
  - Hindustan Times (Google News RSS fallback — bypasses 403)
  - Times of India  (direct HTML)
  - Google News RSS (India, English — always available)

Features:
  - Scrapes with retry/backoff
  - Normalises & cleans text
  - Removes duplicate headlines (cross-source)
  - Returns list of dicts compatible with producer.py
"""

import re
import time
import logging
import hashlib
import xml.etree.ElementTree as ET
from typing import List, Dict, Optional

import requests
from bs4 import BeautifulSoup

# ─── Logger ───────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

REQUEST_TIMEOUT = 15  # seconds
MAX_RETRIES     = 3
RETRY_DELAY     = 2   # seconds (exponential backoff base)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _fingerprint(text: str) -> str:
    """Create a stable deduplication key from normalised text."""
    cleaned = re.sub(r"\s+", " ", text.lower().strip())
    return hashlib.md5(cleaned.encode()).hexdigest()


def _clean_text(raw: str) -> str:
    """
    Normalise a raw headline:
      - Strip leading/trailing whitespace
      - Collapse internal whitespace runs
      - Remove non-printable characters
      - Remove zero-width spaces / BOM
    """
    text = raw or ""
    text = text.encode("utf-8", errors="ignore").decode("utf-8")
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)  # zero-width / BOM
    text = re.sub(r"[^\x20-\x7E\u0900-\u097F\u0980-\u09FF]", " ", text)  # keep ASCII + Devanagari
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _fetch_with_retry(url: str, retries: int = MAX_RETRIES) -> Optional[str]:
    """GET url with exponential backoff; returns HTML text or None on failure."""
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            logger.debug(f"[scraper] Fetched {url} (attempt {attempt})")
            return resp.text
        except requests.RequestException as exc:
            wait = RETRY_DELAY ** attempt
            logger.warning(
                f"[scraper] {url} attempt {attempt}/{retries} failed: {exc}. "
                f"Retrying in {wait}s…"
            )
            time.sleep(wait)
    logger.error(f"[scraper] All {retries} attempts failed for {url}")
    return None


# ─── Source-specific scrapers ─────────────────────────────────────────────────

def scrape_economic_times() -> List[Dict]:
    """
    Scrape top headlines from Economic Times.
    Returns list of {title, source, url}.
    """
    urls_to_try = [
        "https://economictimes.indiatimes.com/news/latest-news",
        "https://economictimes.indiatimes.com/",
    ]

    results = []
    for url in urls_to_try:
        html = _fetch_with_retry(url)
        if not html:
            continue

        soup = BeautifulSoup(html, "html.parser")

        # ET headline selectors (multiple patterns for resilience)
        candidates = []
        for tag, cls in [
            ("h2", None),
            ("h3", None),
            ("a", "eachStory"),
            ("span", "title_txt"),
        ]:
            if cls:
                candidates += soup.find_all(tag, class_=cls)
            else:
                candidates += soup.find_all(tag)

        for elem in candidates:
            text = _clean_text(elem.get_text(separator=" "))
            if len(text) > 20:  # minimum headline length
                href = elem.get("href") or (
                    elem.find("a").get("href") if elem.find("a") else ""
                )
                if href and not href.startswith("http"):
                    href = "https://economictimes.indiatimes.com" + href
                results.append({
                    "title":  text,
                    "source": "Economic Times",
                    "url":    href or url,
                })

        if results:
            logger.info(f"[scraper] Economic Times: {len(results)} raw items from {url}")
            break

    return results


def scrape_hindustan_times() -> List[Dict]:
    """
    Scrape Hindustan Times via Google News RSS (bypasses direct 403).
    Falls back to direct HTML scraping as secondary attempt.
    Returns list of {title, source, url}.
    """
    # Primary: Google News RSS filtered to HT
    rss_url = (
        "https://news.google.com/rss/search"
        "?q=site:hindustantimes.com&hl=en-IN&gl=IN&ceid=IN:en"
    )
    results = _scrape_rss(rss_url, source_label="Hindustan Times")
    if results:
        logger.info(f"[scraper] Hindustan Times (RSS): {len(results)} items")
        return results

    # Fallback: direct HTML
    for url in [
        "https://www.hindustantimes.com/latest-news",
        "https://www.hindustantimes.com/",
    ]:
        html = _fetch_with_retry(url)
        if not html:
            continue
        soup = BeautifulSoup(html, "html.parser")
        candidates = []
        for tag, cls in [("h3", None), ("h2", None), ("a", "storyCard__link")]:
            candidates += soup.find_all(tag, class_=cls) if cls else soup.find_all(tag)
        for elem in candidates:
            text = _clean_text(elem.get_text(separator=" "))
            if len(text) > 20:
                href = elem.get("href") or ""
                if href and not href.startswith("http"):
                    href = "https://www.hindustantimes.com" + href
                results.append({"title": text, "source": "Hindustan Times", "url": href or url})
        if results:
            logger.info(f"[scraper] Hindustan Times (HTML): {len(results)} items from {url}")
            break
    return results


def scrape_times_of_india() -> List[Dict]:
    """
    Scrape Times of India via Google News RSS.
    Returns list of {title, source, url}.
    """
    rss_url = (
        "https://news.google.com/rss/search"
        "?q=site:timesofindia.com&hl=en-IN&gl=IN&ceid=IN:en"
    )
    results = _scrape_rss(rss_url, source_label="Times of India")
    logger.info(f"[scraper] Times of India (RSS): {len(results)} items")
    return results


def scrape_google_news_india() -> List[Dict]:
    """
    Scrape Google News India top headlines RSS.
    Most reliable source — never blocks.
    """
    rss_url = "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en"
    results = _scrape_rss(rss_url, source_label="Google News")
    logger.info(f"[scraper] Google News India RSS: {len(results)} items")
    return results


def _scrape_rss(rss_url: str, source_label: str) -> List[Dict]:
    """Parse an RSS/Atom feed and return list of {title, source, url}."""
    html = _fetch_with_retry(rss_url)
    if not html:
        return []
    results = []
    try:
        root = ET.fromstring(html)
        ns   = {"atom": "http://www.w3.org/2005/Atom"}
        # RSS 2.0
        for item in root.iter("item"):
            title = item.findtext("title") or ""
            link  = item.findtext("link")  or ""
            title = _clean_text(re.sub(r"\s*-\s*[^-]+$", "", title))  # strip ' - Source'
            if len(title) > 15:
                results.append({"title": title, "source": source_label, "url": link})
    except ET.ParseError:
        # Fallback: BeautifulSoup XML parse
        soup = BeautifulSoup(html, "xml")
        for item in soup.find_all("item"):
            title = _clean_text(item.find("title").get_text() if item.find("title") else "")
            link  = item.find("link").get_text() if item.find("link") else ""
            if len(title) > 15:
                results.append({"title": title, "source": source_label, "url": link})
    return results


# ─── Aggregator ───────────────────────────────────────────────────────────────

def scrape_all(dedupe_set: Optional[set] = None) -> List[Dict]:
    """
    Scrape all sources, deduplicate, and return cleaned records.

    Sources (in order): Economic Times, Hindustan Times (RSS),
    Times of India (RSS), Google News India (RSS fallback).

    Args:
        dedupe_set: Optional external set of fingerprints to skip
                    (for cross-call deduplication).

    Returns:
        List of unique {title, source, url} dicts.
    """
    if dedupe_set is None:
        dedupe_set = set()

    raw = (
        scrape_economic_times()
        + scrape_hindustan_times()
        + scrape_times_of_india()
    )
    # Guarantee at least some results via Google News RSS if others failed
    if len(raw) < 5:
        logger.info("[scraper] Low article count — adding Google News RSS fallback")
        raw += scrape_google_news_india()

    logger.info(f"[scraper] Total raw scraped items: {len(raw)}")

    unique = []
    local_seen = set()
    for item in raw:
        fp = _fingerprint(item["title"])
        if fp not in dedupe_set and fp not in local_seen:
            local_seen.add(fp)
            dedupe_set.add(fp)
            unique.append(item)

    logger.info(f"[scraper] After deduplication: {len(unique)} unique items")
    return unique


# ─── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    articles = scrape_all()
    print(f"\nScraped {len(articles)} unique headlines:\n")
    # Group by source for cleaner output
    by_source: Dict[str, List] = {}
    for a in articles:
        by_source.setdefault(a["source"], []).append(a)
    for src, arts in by_source.items():
        print(f"  [{src}] — {len(arts)} articles")
        for a in arts[:3]:
            print(f"    • {a['title'][:75]}")
    print(f"\nTotal unique: {len(articles)}")
