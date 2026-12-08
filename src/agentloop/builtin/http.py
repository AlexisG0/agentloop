"""HTTP fetch tool restricted to an allowlist of domains."""

from __future__ import annotations

from collections.abc import Iterable
from urllib.parse import urljoin, urlparse

import httpx

from agentloop.tools import Tool, tool

_MAX_REDIRECTS = 5


def is_allowed(url: str, domains: Iterable[str]) -> bool:
    """True if the URL is http(s) and its host is an allowed domain or one of its subdomains."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or not host:
        return False
    return any(host == d or host.endswith("." + d) for d in domains)


def http_fetch(
    allowed_domains: Iterable[str],
    *,
    client: httpx.AsyncClient | None = None,
    timeout: float = 10.0,
    max_chars: int = 20_000,
) -> Tool:
    """Build a GET tool that only talks to ``allowed_domains`` (and their subdomains).

    Redirects are followed by hand so every hop is checked against the allowlist.
    Pass ``client`` to inject a transport, e.g. ``httpx.MockTransport`` in tests.
    """
    domains = [d.lower().lstrip(".") for d in allowed_domains]

    @tool(name="http_fetch")
    async def fetch(url: str) -> str:
        """Fetch a web page or API endpoint with HTTP GET and return the response body.

        Args:
            url: Absolute http(s) URL on an allowed domain.
        """
        own_client = client is None
        http = client or httpx.AsyncClient(timeout=timeout)
        try:
            current = url
            for _ in range(_MAX_REDIRECTS + 1):
                if not is_allowed(current, domains):
                    raise PermissionError(
                        f"domain not allowed: {current}. Allowed: {', '.join(domains)}"
                    )
                response = await http.get(current, follow_redirects=False)
                if response.is_redirect and "location" in response.headers:
                    current = urljoin(current, response.headers["location"])
                    continue
                if response.status_code >= 400:
                    raise RuntimeError(f"HTTP {response.status_code} for {current}")
                text = response.text
                if len(text) > max_chars:
                    return (
                        text[:max_chars] + f"\n[truncated: {len(text) - max_chars} more characters]"
                    )
                return text
            raise RuntimeError(f"too many redirects (more than {_MAX_REDIRECTS})")
        finally:
            if own_client:
                await http.aclose()

    return fetch
