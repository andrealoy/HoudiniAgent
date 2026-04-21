# /// script
# dependencies = [
#   "crawl4ai",
#   "beautifulsoup4",
# ]
# ///

import asyncio
import random
import re
from pathlib import Path
from bs4 import BeautifulSoup
from crawl4ai import AsyncWebCrawler, CrawlerRunConfig

BASE_URL = "https://www.sidefx.com/docs/houdini/hom/hou"
INDEX_URL = f"{BASE_URL}/index.html"
OUTPUT_DIR = Path("docs") / "HOU"


def sanitize_filename(name: str) -> str:
    """Convert a page title or URL slug to a safe filename."""
    name = name.strip().replace("/", "--")
    name = re.sub(r'[<>:"|?*\\]', "", name)
    return name or "index"


def extract_hou_links(html: str, page_url: str) -> list[tuple[str, str]]:
    """Extract (name, absolute_url) pairs for hou pages from the index."""
    soup = BeautifulSoup(html, "html.parser")
    base = page_url.rsplit("/", 1)[0] + "/"
    # Match simple page hrefs like "AnimBar.html" or sub-module indexes like "ik/index.html"
    page_href_re = re.compile(r'^[a-zA-Z0-9_\-]+(?:/index)?\.html$')
    links = []
    seen_urls: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not page_href_re.match(href):
            continue
        abs_url = base + href
        if abs_url in seen_urls:
            continue
        seen_urls.add(abs_url)
        name = a.get_text(strip=True) or href.replace(".html", "")
        links.append((name, abs_url))
    return links


def clean_text(raw: str) -> str:
    """Normalize whitespace and remove repeated blank lines from extracted text."""
    lines = []
    blank_count = 0
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            blank_count += 1
            if blank_count <= 1:
                lines.append("")
        else:
            blank_count = 0
            if len(line) > 1 or line.isalpha():
                lines.append(line)
    return "\n".join(lines).strip()


def extract_text_and_links(html: str, page_url: str) -> str:
    """Extract clean plain text and relevant links from a page for RAG ingestion."""
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "header", "footer", "nav",
                     "aside", "form", "button", "iframe", "svg"]):
        tag.decompose()

    for tag in soup.find_all(True, {"class": re.compile(
            r"breadcrumb|sidebar|toc|cookie|banner|navbar|menu|search|ad-", re.I)}):
        tag.decompose()
    for tag in soup.find_all(True, {"id": re.compile(
            r"breadcrumb|sidebar|toc|cookie|banner|navbar|menu|search", re.I)}):
        tag.decompose()

    base = page_url.rsplit("/", 1)[0] + "/"
    collected_links = []
    seen_links: set[str] = set()
    for a in soup.find_all("a", href=True):
        text = a.get_text(strip=True)
        href = a["href"]
        if not href or href.startswith("#") or href.startswith("mailto:"):
            continue
        if not href.startswith("http"):
            href = base + href.lstrip("./")
        if "sidefx.com/docs" in href and text and href not in seen_links:
            seen_links.add(href)
            collected_links.append(f"  - {text}: {href}")

    body_text = clean_text(soup.get_text(separator="\n", strip=True))
    links_section = "\n".join(collected_links)
    return f"{body_text}\n\n--- LINKS ---\n{links_section}"


async def fetch_and_save(crawler: AsyncWebCrawler, url: str, dest: Path) -> bool:
    """Fetch a page, extract text+links, and save as .txt. Returns True on success."""
    if dest.exists():
        print(f"  [skip] {dest}")
        return True
    try:
        result = await crawler.arun(url=url, config=CrawlerRunConfig(cache_mode="bypass"))
        if result.success and result.html:
            content = extract_text_and_links(result.html, url)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(content, encoding="utf-8")
            print(f"  [ok]   {dest}")
            return True
        else:
            print(f"  [fail] {url} — {result.error_message}")
            return False
    except Exception as e:
        print(f"  [err]  {url} — {e}")
        return False


async def scrape_submodule_index(crawler: AsyncWebCrawler, label: str, index_url: str):
    """Scrape a sub-module index page (e.g. hou.ik, hou.fs) and all its child pages."""
    print(f"\n  --- sub-module: {label} ---")
    subdir = OUTPUT_DIR / label

    result = await crawler.arun(url=index_url, config=CrawlerRunConfig(cache_mode="bypass"))
    if not result.success or not result.html:
        print(f"  [fail] Could not fetch sub-module index: {index_url}")
        return

    subdir.mkdir(parents=True, exist_ok=True)
    index_dest = subdir / "index.txt"
    index_dest.write_text(extract_text_and_links(result.html, index_url), encoding="utf-8")
    print(f"  [ok]   {index_dest}")

    child_links = extract_hou_links(result.html, index_url)
    print(f"  Found {len(child_links)} pages in sub-module {label}")
    for name, url in child_links:
        filename = sanitize_filename(name) + ".txt"
        dest = subdir / filename
        await fetch_and_save(crawler, url, dest)
        await asyncio.sleep(random.uniform(0.3, 1.2))


async def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    async with AsyncWebCrawler() as crawler:
        print(f"\n=== HOU ===")

        # Fetch the main index
        result = await crawler.arun(url=INDEX_URL, config=CrawlerRunConfig(cache_mode="bypass"))
        if not result.success or not result.html:
            print(f"[fail] Could not fetch index: {INDEX_URL}")
            return

        index_dest = OUTPUT_DIR / "index.txt"
        index_dest.write_text(extract_text_and_links(result.html, INDEX_URL), encoding="utf-8")
        print(f"  [ok]   {index_dest}")

        # Extract all links from the index
        all_links = extract_hou_links(result.html, INDEX_URL)
        print(f"  Found {len(all_links)} entries in hou index")

        for name, url in all_links:
            # Sub-module index pages (e.g. hou/ik/index.html) get their own folder
            if "/index.html" in url and url != INDEX_URL:
                submodule_name = url.rstrip("/").rsplit("/", 2)[-2]
                await scrape_submodule_index(crawler, submodule_name, url)
            else:
                filename = sanitize_filename(name) + ".txt"
                dest = OUTPUT_DIR / filename
                await fetch_and_save(crawler, url, dest)
            await asyncio.sleep(random.uniform(0.3, 1.2))

    print("\nDone.")


if __name__ == "__main__":
    asyncio.run(main())
