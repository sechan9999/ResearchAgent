"""Decide whether a fetched page has content worth caching and citing.

A page can return HTTP 200 and still have nothing to read: a JS-only app shell,
a login wall, an empty body. If read_url cached that empty text, the URL would
land in visited_urls and the report's source list as if it had been read.

No third-party imports, so the CI gate can test this without the agent's deps.
"""

from __future__ import annotations

# Placeholder value. Tune on the eval set: too high drops real short pages,
# too low lets empty shells through.
MIN_READABLE_CHARS = 200


def is_readable(text: str | None, min_chars: int = MIN_READABLE_CHARS) -> bool:
    """True if the extracted text is long enough to count as page content."""
    if not text:
        return False
    return len(text.strip()) >= min_chars


def unreadable_error(url: str) -> str:
    """Same prefix as fetch failures, so the agent treats both alike."""
    return f"Error fetching {url}: page returned no readable content"
