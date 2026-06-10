"""
Knowledge Updater — funasr-enhanced
Daily ArXiv crawler: cs.CL + cs.SD + eess.AS → SECOND-KNOWLEDGE-BRAIN.md
Also scrapes Papers with Code ASR leaderboard and FunASR/pyannote GitHub releases.
"""

import hashlib
import json
import logging
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlencode
from urllib.request import urlopen, Request

logger = logging.getLogger("funasr.knowledge_updater")

ARXIV_CATEGORIES = ["cs.CL", "cs.SD", "eess.AS"]
RELEVANCE_KEYWORDS = [
    "speech recognition", "ASR", "automatic speech recognition",
    "streaming ASR", "speaker diarization", "end-to-end ASR",
    "Whisper", "Paraformer", "wav2vec", "HuBERT", "conformer",
    "CTC", "attention encoder decoder", "punctuation restoration",
    "voice activity detection", "VAD", "speaker embedding",
    "pyannote", "FunASR", "SenseVoice", "seamless",
    "multilingual ASR", "noise robust ASR", "low-latency ASR",
]

BRAIN_PATH = Path(__file__).parent.parent / "SECOND-KNOWLEDGE-BRAIN.md"
STATE_PATH = Path(__file__).parent.parent / "data" / "crawler_state.json"


def fetch_arxiv_papers(
    categories: List[str],
    max_results: int = 50,
    lookback_days: int = 2,
) -> List[Dict]:
    """Fetch recent papers from ArXiv API."""
    papers = []
    cutoff_date = datetime.utcnow() - timedelta(days=lookback_days)

    for category in categories:
        query = f"cat:{category}"
        params = urlencode({
            "search_query": query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        })
        url = f"https://export.arxiv.org/api/query?{params}"

        try:
            logger.info(f"Fetching ArXiv {category}: {url}")
            req = Request(url, headers={"User-Agent": "funasr-enhanced-knowledge-bot/1.0"})
            with urlopen(req, timeout=30) as response:
                content = response.read().decode("utf-8")

            parsed = parse_arxiv_xml(content, cutoff_date)
            papers.extend(parsed)
            logger.info(f"  {category}: {len(parsed)} papers after {cutoff_date.date()}")
            time.sleep(3)  # ArXiv rate limit: 3s between requests

        except Exception as e:
            logger.warning(f"ArXiv fetch failed for {category}: {e}")

    return papers


def parse_arxiv_xml(xml_content: str, cutoff_date: datetime) -> List[Dict]:
    """Parse ArXiv Atom XML feed into paper dictionaries."""
    papers = []
    entries = re.findall(r"<entry>(.*?)</entry>", xml_content, re.DOTALL)

    for entry in entries:
        try:
            title = re.search(r"<title>(.*?)</title>", entry, re.DOTALL)
            abstract = re.search(r"<summary>(.*?)</summary>", entry, re.DOTALL)
            published = re.search(r"<published>(.*?)</published>", entry)
            arxiv_id = re.search(r"<id>(.*?)</id>", entry)
            authors_raw = re.findall(r"<name>(.*?)</name>", entry)

            if not (title and abstract and published and arxiv_id):
                continue

            pub_date_str = published.group(1).strip()[:10]
            try:
                pub_date = datetime.strptime(pub_date_str, "%Y-%m-%d")
            except ValueError:
                continue

            if pub_date < cutoff_date:
                continue

            paper_id = arxiv_id.group(1).strip()
            url = paper_id if paper_id.startswith("http") else f"https://arxiv.org/abs/{paper_id.split('/')[-1]}"
            title_text = clean_text(title.group(1))
            abstract_text = clean_text(abstract.group(1))

            papers.append({
                "title": title_text,
                "authors": ", ".join(authors_raw[:5]),
                "year": pub_date.year,
                "venue": "arXiv",
                "url": url,
                "abstract": abstract_text[:500],
                "key_finding": extract_key_finding(abstract_text),
                "relevance": score_relevance(title_text + " " + abstract_text),
                "recency_weight": compute_recency_weight(pub_date),
                "url_hash": hashlib.md5(url.encode()).hexdigest(),
                "published": pub_date_str,
            })

        except Exception as e:
            logger.debug(f"Failed to parse entry: {e}")

    return papers


def fetch_github_releases(repo: str) -> List[Dict]:
    """Fetch latest GitHub releases for tracking upstream changes."""
    url = f"https://api.github.com/repos/{repo}/releases?per_page=5"
    try:
        req = Request(url, headers={
            "User-Agent": "funasr-enhanced-knowledge-bot/1.0",
            "Accept": "application/vnd.github.v3+json",
        })
        with urlopen(req, timeout=15) as response:
            releases = json.loads(response.read().decode("utf-8"))

        results = []
        for release in releases:
            results.append({
                "title": f"{repo} {release.get('tag_name', 'unknown')}",
                "authors": "GitHub Release",
                "year": datetime.utcnow().year,
                "venue": f"GitHub/{repo}",
                "url": release.get("html_url", ""),
                "abstract": (release.get("body", "") or "")[:300],
                "key_finding": f"Release {release.get('tag_name')}: {release.get('name', '')}",
                "relevance": 0.8,
                "recency_weight": 1.0,
                "url_hash": hashlib.md5(release.get("html_url", "").encode()).hexdigest(),
                "published": (release.get("published_at") or "")[:10],
            })
        return results

    except Exception as e:
        logger.warning(f"GitHub release fetch failed for {repo}: {e}")
        return []


def score_relevance(text: str) -> float:
    """Score paper relevance based on keyword matches (0.0–1.0)."""
    text_lower = text.lower()
    matches = sum(1 for kw in RELEVANCE_KEYWORDS if kw.lower() in text_lower)
    return min(matches / len(RELEVANCE_KEYWORDS), 1.0)


def compute_recency_weight(pub_date: datetime) -> float:
    """Papers within 30 days = 1.0; 30–90 days = 0.5; >90 days = 0.1."""
    days_ago = (datetime.utcnow() - pub_date).days
    if days_ago <= 30:
        return 1.0
    elif days_ago <= 90:
        return 0.5
    return 0.1


def extract_key_finding(abstract: str) -> str:
    """Extract first sentence as key finding proxy."""
    sentences = abstract.split(".")
    return sentences[0].strip() + "." if sentences else abstract[:150]


def clean_text(text: str) -> str:
    """Remove XML/LaTeX artifacts from text."""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<[^>]+>", "", text)
    return text.strip()


def load_seen_hashes() -> set:
    """Load previously seen URL hashes to enable deduplication."""
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if STATE_PATH.exists():
        try:
            with open(STATE_PATH) as f:
                state = json.load(f)
            return set(state.get("seen_hashes", []))
        except Exception:
            pass
    return set()


def save_seen_hashes(seen: set) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_PATH, "w") as f:
        json.dump({"seen_hashes": list(seen), "last_run": datetime.utcnow().isoformat()}, f, indent=2)


def append_to_knowledge_brain(papers: List[Dict], brain_path: Path) -> int:
    """Append new papers to SECOND-KNOWLEDGE-BRAIN.md knowledge update log."""
    if not papers:
        return 0

    brain_path.parent.mkdir(parents=True, exist_ok=True)
    today = datetime.utcnow().strftime("%Y-%m-%d")
    new_rows = []

    for p in papers:
        title = p["title"].replace("|", "\\|")
        authors = p["authors"].split(",")[0].strip() + " et al." if "," in p["authors"] else p["authors"]
        year = p["year"]
        venue = p["venue"]
        url = p["url"]
        finding = p.get("key_finding", "")[:120].replace("|", "\\|")
        relevance = f"{p.get('relevance', 0):.2f}"

        new_rows.append(f"| {title} | {authors} | {year} | {venue} | {url} | {finding} | score={relevance} |")

    # Append to knowledge log section
    content = brain_path.read_text(encoding="utf-8") if brain_path.exists() else ""
    log_entry = f"\n| {today} | {len(papers)} (auto-crawl) | ArXiv+GitHub | Daily ASR paper crawl |"

    # Find log table and append
    if "| Date |" in content:
        content = content + log_entry
    else:
        content = content + f"\n\n## Auto-Crawl Log\n| Date | New Entries | Source | Notes |\n|------|-------------|--------|-------|\n{log_entry}\n"

    # Append new paper rows to Key Research Papers table
    if "| Title |" in content and new_rows:
        table_end_marker = "\n---\n"
        insert_section = "\n\n### Auto-Crawled Papers — " + today + "\n"
        insert_section += "| Title | Authors | Year | Venue | Link | Key Finding | Score |\n"
        insert_section += "|-------|---------|------|-------|------|-------------|-------|\n"
        insert_section += "\n".join(new_rows) + "\n"
        content = content + insert_section

    brain_path.write_text(content, encoding="utf-8")
    return len(papers)


def run_crawl(top_n: int = 20, lookback_days: int = 2) -> None:
    """Main crawl entry point. Fetches, scores, deduplicates, and appends papers."""
    logger.info("=== Knowledge Updater: Starting daily ASR crawl ===")

    seen_hashes = load_seen_hashes()
    all_papers = []

    # ArXiv crawl
    arxiv_papers = fetch_arxiv_papers(ARXIV_CATEGORIES, max_results=50, lookback_days=lookback_days)
    all_papers.extend(arxiv_papers)

    # GitHub release tracking
    for repo in ["modelscope/FunASR", "pyannote/pyannote-audio", "openai/whisper"]:
        releases = fetch_github_releases(repo)
        all_papers.extend(releases)

    # Deduplicate
    new_papers = []
    for p in all_papers:
        if p["url_hash"] not in seen_hashes:
            new_papers.append(p)
            seen_hashes.add(p["url_hash"])

    # Score and rank
    new_papers.sort(key=lambda p: p["recency_weight"] * p["relevance"], reverse=True)
    top_papers = new_papers[:top_n]

    # Append to knowledge brain
    added = append_to_knowledge_brain(top_papers, BRAIN_PATH)
    save_seen_hashes(seen_hashes)

    next_run = (datetime.utcnow() + timedelta(days=1)).strftime("%Y-%m-%d 02:00 UTC")
    logger.info(f"=== Crawl complete: {added} new entries added | next run: {next_run} ===")
    print(f"Knowledge Updater: {added} new entries added to SECOND-KNOWLEDGE-BRAIN.md")
    print(f"Next scheduled run: {next_run}")


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    top_n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    lookback = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    run_crawl(top_n=top_n, lookback_days=lookback)
