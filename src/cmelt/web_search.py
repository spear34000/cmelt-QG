"""Web search integration for C-MELT-QG TUI.
Uses DuckDuckGo search + optional content fetch for RAG-style context injection.
"""

import re
import requests
from bs4 import BeautifulSoup

_WEB_SEARCH_CACHE: dict[str, str] = {}
_MAX_CACHE = 50
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)


def _ddg_html_search(query: str, max_results: int = 5) -> list[dict]:
    """Search DuckDuckGo via HTML (no API key needed)."""
    url = "https://html.duckduckgo.com/html/"
    params = {"q": query}
    headers = {"User-Agent": _USER_AGENT}
    try:
        r = requests.get(url, params=params, headers=headers, timeout=15)
        r.raise_for_status()
    except Exception as e:
        return [{"error": str(e)}]
    soup = BeautifulSoup(r.text, "html.parser")
    results = []
    for result in soup.select(".result"):
        title_el = result.select_one(".result__title a")
        snippet_el = result.select_one(".result__snippet")
        if title_el:
            href = title_el.get("href", "")
            m = re.search(r"uddg=(https?://[^&]+)", href)
            url_final = m.group(1) if m else href
            results.append({
                "title": title_el.get_text(strip=True),
                "url": url_final,
                "snippet": snippet_el.get_text(strip=True) if snippet_el else "",
            })
        if len(results) >= max_results:
            break
    return results


def _fetch_page_content(url: str, max_chars: int = 3000) -> str:
    if url in _WEB_SEARCH_CACHE:
        return _WEB_SEARCH_CACHE[url]
    headers = {"User-Agent": _USER_AGENT}
    try:
        r = requests.get(url, headers=headers, timeout=10)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text[:max_chars]
        if len(_WEB_SEARCH_CACHE) >= _MAX_CACHE:
            _WEB_SEARCH_CACHE.clear()
        _WEB_SEARCH_CACHE[url] = text
        return text
    except Exception as e:
        return f"[fetch error: {e}]"


def web_search(query: str, max_results: int = 3, fetch_content: bool = True) -> str:
    """Search the web and return formatted results with content."""
    results = _ddg_html_search(query, max_results=max_results)
    if not results:
        return "[no results]"
    if "error" in results[0]:
        return f"[search error: {results[0]['error']}]"

    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r['title']}")
        lines.append(f"    URL: {r['url']}")
        lines.append(f"    {r['snippet']}")
        if fetch_content and r.get("url") and not r["url"].startswith("http"):
            content = _fetch_page_content(r["url"])
            if not content.startswith("[fetch error"):
                lines.append(f"    Content: {content[:1000]}")
        lines.append("")
    return "\n".join(lines)


def web_search_compact(query: str, max_results: int = 3) -> str:
    """Return compact search results (titles + snippets only)."""
    results = _ddg_html_search(query, max_results=max_results)
    if not results:
        return "[no results]"
    if "error" in results[0]:
        return f"[search error: {results[0]['error']}]"
    return "\n".join(
        f"• {r['title']}: {r['snippet']}"
        for r in results
    )


def format_web_context(search_results: str, query: str) -> str:
    """Format web search results as context for the model."""
    return (
        f"\n[Web search results for: {query}]\n"
        f"{search_results}\n"
        f"[End web search results]"
    )
