"""
producer.py — Kafka producer for the real-time fake news detection pipeline.

Responsibilities:
  1. Fetch headlines from NewsAPI (newsdata.io)
  2. Scrape headlines from Economic Times + Hindustan Times
  3. Deduplicate across sources (in-memory fingerprint set)
  4. Push cleaned records to Kafka topic "news-stream"
  5. Repeat every POLL_INTERVAL seconds

Environment variables:
  NEWSDATA_API_KEY   => newsdata.io API key
  KAFKA_SERVERS      => comma-separated bootstrap servers (default: localhost:9092)
  POLL_INTERVAL      => seconds between cycles (default: 60)
  NEWS_TOPIC         => Kafka topic name (default: news-stream)
  LOG_LEVEL          => DEBUG | INFO | WARNING (default: INFO)
"""

import os
import re
import sys
import json
import time
import hashlib
import logging
import datetime
from typing import List, Dict, Optional

import requests

# ─── Logging setup ────────────────────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("producer")

# ─── Configuration ────────────────────────────────────────────────────────────
NEWSDATA_API_KEY = os.getenv(
    "NEWSDATA_API_KEY", "pub_8f97dfaae6934cc0b758f46d2ebfb5dd"
)
KAFKA_SERVERS = os.getenv("KAFKA_SERVERS", "localhost:9092").split(",")
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "60"))
NEWS_TOPIC    = os.getenv("NEWS_TOPIC", "news-stream")

NEWSDATA_URL  = (
    f"https://newsdata.io/api/1/latest"
    f"?apikey={NEWSDATA_API_KEY}&country=in&language=en"
)

MAX_RETRIES   = 3
RETRY_DELAY   = 5   # seconds (base for exponential backoff)


# ─── In-memory deduplication store ───────────────────────────────────────────
_SEEN_FINGERPRINTS: set = set()
_MAX_SEEN        = 5_000  # LRU-like cap


def _fingerprint(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text.lower().strip())
    return hashlib.md5(cleaned.encode()).hexdigest()


def _is_duplicate(title: str) -> bool:
    global _SEEN_FINGERPRINTS
    fp = _fingerprint(title)
    if fp in _SEEN_FINGERPRINTS:
        return True
    # Rolling eviction: trim oldest half when too large
    if len(_SEEN_FINGERPRINTS) >= _MAX_SEEN:
        keep = set(list(_SEEN_FINGERPRINTS)[-(_MAX_SEEN // 2):])
        _SEEN_FINGERPRINTS = keep
    _SEEN_FINGERPRINTS.add(fp)
    return False


def _clean_text(raw: str) -> str:
    """Normalise headline text."""
    text = (raw or "").strip()
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


# ─── NewsAPI fetch ────────────────────────────────────────────────────────────

def fetch_newsdata(retries: int = MAX_RETRIES) -> List[Dict]:
    """
    Fetch latest India headlines from newsdata.io.
    Returns list of {title, source, url} dicts.
    """
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(NEWSDATA_URL, timeout=15)
            resp.raise_for_status()
            data = resp.json()

            if data.get("status") != "success":
                logger.warning(f"[producer] NewsAPI returned status: {data.get('status')}")
                return []

            articles = data.get("results", [])
            results  = []
            for art in articles:
                title = _clean_text(art.get("title") or "")
                if not title or len(title) < 15:
                    continue
                src   = art.get("source_id") or art.get("source", {}).get("name", "NewsAPI")
                url   = art.get("link") or art.get("url", "")
                results.append({"title": title, "source": src, "url": url})

            logger.info(f"[producer] NewsAPI: fetched {len(results)} articles")
            return results

        except requests.HTTPError as exc:
            logger.error(f"[producer] NewsAPI HTTP error: {exc}")
            return []
        except Exception as exc:
            wait = RETRY_DELAY * (2 ** (attempt - 1))
            logger.warning(
                f"[producer] NewsAPI attempt {attempt}/{retries} failed: {exc}. "
                f"Retrying in {wait}s…"
            )
            time.sleep(wait)

    logger.error(f"[producer] NewsAPI: all {retries} attempts exhausted")
    return []


# ─── Scraper import ───────────────────────────────────────────────────────────

def _scrape_headlines() -> List[Dict]:
    """Pull headlines via scraper.py, return empty list on any error."""
    try:
        # Handle both module-level and direct execution paths
        parent_dir = os.path.dirname(os.path.abspath(__file__))
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)
        from scraper import scrape_all
        return scrape_all(dedupe_set=_SEEN_FINGERPRINTS)
    except Exception as exc:
        logger.warning(f"[producer] Scraper failed: {exc}")
        return []


# ─── Kafka producer setup ─────────────────────────────────────────────────────

def _create_kafka_producer():
    """
    Create and return a KafkaProducer.
    Returns None if kafka-python is unavailable (dry-run mode).
    """
    try:
        from kafka import KafkaProducer
        from kafka.errors import KafkaError

        producer = KafkaProducer(
            bootstrap_servers=KAFKA_SERVERS,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            acks="all",                # wait for all replicas
            retries=5,
            retry_backoff_ms=500,
            request_timeout_ms=30_000,
            linger_ms=100,             # slight batching
        )
        logger.info(f"[producer] Kafka connected → {KAFKA_SERVERS}")
        return producer

    except ImportError:
        logger.error(
            "[producer] kafka-python not installed. "
            "Install with: pip install kafka-python"
        )
        return None
    except Exception as exc:
        logger.error(
            f"[producer] Cannot connect to Kafka ({KAFKA_SERVERS}): {exc}. "
            "Running in DRY-RUN mode — printing to stdout instead."
        )
        return None


# ─── Pipeline cycle ───────────────────────────────────────────────────────────

def collect_news() -> List[Dict]:
    """Gather, deduplicate, and return news from all sources."""
    api_articles     = fetch_newsdata()
    scraped_articles = _scrape_headlines()

    all_articles = api_articles + scraped_articles
    logger.info(f"[producer] Total raw articles: {len(all_articles)}")

    unique = []
    for art in all_articles:
        if not art.get("title"):
            continue
        if _is_duplicate(art["title"]):
            continue
        art["ingested_at"] = datetime.datetime.utcnow().isoformat() + "Z"
        unique.append(art)

    logger.info(f"[producer] Unique articles this cycle: {len(unique)}")
    return unique


def send_to_kafka(producer, articles: List[Dict]) -> int:
    """
    Send articles to Kafka topic NEWS_TOPIC.
    Returns count of successfully sent records.
    """
    sent = 0
    if producer is None:
        # Dry-run: print to stdout
        for art in articles:
            print(json.dumps(art, ensure_ascii=False))
        return len(articles)

    from kafka.errors import KafkaError
    futures = []
    for art in articles:
        try:
            future = producer.send(NEWS_TOPIC, art)
            futures.append(future)
            sent += 1
        except KafkaError as exc:
            logger.error(f"[producer] Failed to send article: {exc}")

    # Wait for all messages to be acknowledged
    try:
        producer.flush(timeout=30)
        logger.info(f"[producer] Sent and flushed {sent} records → topic '{NEWS_TOPIC}'")
    except Exception as exc:
        logger.error(f"[producer] Flush error: {exc}")

    # Check for send errors
    error_count = 0
    for future in futures:
        try:
            record_metadata = future.get(timeout=10)
        except Exception as exc:
            logger.warning(f"[producer] Article delivery failed: {exc}")
            error_count += 1
    if error_count:
        logger.warning(f"[producer] {error_count}/{sent} records had delivery errors")

    return sent - error_count


# ─── Main loop ────────────────────────────────────────────────────────────────

def run():
    """Main producer loop: collect → send → sleep → repeat."""
    logger.info("=" * 60)
    logger.info("  Fake News Detection — Kafka Producer Starting")
    logger.info(f"  Kafka brokers  : {KAFKA_SERVERS}")
    logger.info(f"  Target topic   : {NEWS_TOPIC}")
    logger.info(f"  Poll interval  : {POLL_INTERVAL}s")
    logger.info("=" * 60)

    producer = _create_kafka_producer()
    cycle    = 0

    try:
        while True:
            cycle += 1
            logger.info(f"\n── Cycle #{cycle} ──────────────────────────────────────────")
            t0 = time.time()

            try:
                articles = collect_news()
                if articles:
                    count = send_to_kafka(producer, articles)
                    logger.info(f"[producer] Cycle #{cycle} complete: {count} records sent")
                else:
                    logger.info("[producer] Cycle produced no new articles.")
            except Exception as exc:
                logger.error(f"[producer] Cycle #{cycle} error: {exc}", exc_info=True)

            elapsed = time.time() - t0
            sleep_t = max(0, POLL_INTERVAL - elapsed)
            logger.info(f"[producer] Sleeping {sleep_t:.1f}s until next cycle…")
            time.sleep(sleep_t)

    except KeyboardInterrupt:
        logger.info("\n[producer] Interrupted — shutting down gracefully…")
    finally:
        if producer:
            try:
                producer.close(timeout=10)
            except Exception:
                pass
        logger.info("[producer] Producer stopped.")


if __name__ == "__main__":
    run()
