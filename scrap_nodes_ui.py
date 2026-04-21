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

BASE_URL = "https://www.sidefx.com/docs/houdini/nodes"
OUTPUT_DIR = Path("docs")

NODE_CATEGORIES = {
    "OBJ": f"{BASE_URL}/obj/index.html",
    "SOP": f"{BASE_URL}/sop/index.html",
    "DOP": f"{BASE_URL}/dop/index.html",
    "VOP": f"{BASE_URL}/vop/index.html",
    "LOP": f"{BASE_URL}/lop/index.html",
    "ROP": f"{BASE_URL}/out/index.html",
    "CHOP": f"{BASE_URL}/chop/index.html",
    "COP": f"{BASE_URL}/cop/index.html",
    "TOP": f"{BASE_URL}/top/index.html",
    "APEX": f"{BASE_URL}/apex/index.html",
}

def sanitize_filename(name: str) -> str:
    """Convert a page title or URL slug to a safe filename."""
    name = name.strip().replace("/", "-")
    name = re.sub(r'[<>:"|?*\\]', "", name)
    return name or "index"

def extract_node_links(html: str, category_url: str) -> list[tuple[str, str]]:
    """Extract (name, absolute_url) pairs for node pages from a category index."""
    soup = BeautifulSoup(html, "html.parser")
    base = category_url.rsplit("/", 1)[0] + "/"
    # A node page href is a simple filename like "agent.html" — no path separators at all
    node_href_re = re.compile(r'^[a-zA-Z0-9_\-]+\.html$')
    links = []
    seen_urls: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not node_href_re.match(href):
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
        # Drop lines that are pure noise (single chars, separators, cookie banners, etc.)
        if not line:
            blank_count += 1
            if blank_count <= 1:
                lines.append("")
        else:
            blank_count = 0
            # Skip very short fragment lines that are likely nav/menu artifacts
            if len(line) > 1 or line.isalpha():
                lines.append(line)
    return "\n".join(lines).strip()

def extract_text_and_links(html: str, page_url: str) -> str:
    """Extract clean plain text and relevant links from a page for RAG ingestion."""
    soup = BeautifulSoup(html, "html.parser")

    # Remove noise tags entirely
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav",
                     "aside", "form", "button", "iframe", "svg"]):
        tag.decompose()

    # Also remove SideFX-specific UI chrome by class/id patterns
    for tag in soup.find_all(True, {"class": re.compile(
            r"breadcrumb|sidebar|toc|cookie|banner|navbar|menu|search|ad-", re.I)}):
        tag.decompose()
    for tag in soup.find_all(True, {"id": re.compile(
            r"breadcrumb|sidebar|toc|cookie|banner|navbar|menu|search", re.I)}):
        tag.decompose()

    # Collect only internal doc links (skip anchors, icons, external non-doc URLs)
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

async def scrape_category(crawler: AsyncWebCrawler, label: str, index_url: str):
    """Scrape the index page of a category, then all individual node pages."""
    print(f"\n=== {label} ===")
    category_dir = OUTPUT_DIR / label

    # Fetch index page
    index_dest = category_dir / "index.txt"
    result = await crawler.arun(url=index_url, config=CrawlerRunConfig(cache_mode="bypass"))
    if not result.success or not result.html:
        print(f"  [fail] Could not fetch index: {index_url}")
        return

    category_dir.mkdir(parents=True, exist_ok=True)
    index_dest.write_text(extract_text_and_links(result.html, index_url), encoding="utf-8")
    print(f"  [ok]   {index_dest}")

    # Extract node links from index
    node_links = extract_node_links(result.html, index_url)
    print(f"  Found {len(node_links)} node pages")

    # Fetch each node page (sequentially to be polite to the server)
    for name, url in node_links:
        filename = sanitize_filename(name) + ".txt"
        dest = category_dir / filename
        await fetch_and_save(crawler, url, dest)
        await asyncio.sleep(random.uniform(0.3, 1.2))

async def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    async with AsyncWebCrawler() as crawler:
        for label, index_url in NODE_CATEGORIES.items():
            await scrape_category(crawler, label, index_url)
    print("\nDone.")

if __name__ == "__main__":
    asyncio.run(main())