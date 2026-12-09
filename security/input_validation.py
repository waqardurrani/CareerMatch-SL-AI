"""Input sanitisation, URL validation, SSRF protection and safe page retrieval."""
from __future__ import annotations

import hmac
import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import requests

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BLOCKED_HOST_SUFFIXES = (".local", ".internal", ".localhost", ".lan", ".home", ".corp")
_LINKEDIN_HOSTS = ("linkedin.com", "lnkd.in")


class ValidationError(Exception):
    """User-facing validation problem. The message is safe to display."""


class UnsafeUrlError(ValidationError):
    pass


class LinkedInUrlError(ValidationError):
    pass


def sanitize_text(text: str | None) -> str:
    """Strip control characters, normalise newlines and trim. Never executes anything."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = _CONTROL_CHARS.sub("", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def validate_length(text: str, max_chars: int, label: str, min_chars: int = 1) -> str:
    if len(text) < min_chars:
        raise ValidationError(f"{label} is too short. Please provide more detail.")
    if len(text) > max_chars:
        raise ValidationError(
            f"{label} is too long ({len(text):,} characters). The limit is {max_chars:,} characters."
        )
    return text


def check_access_code(supplied: str | None, expected: str) -> bool:
    if not expected:
        return True
    return hmac.compare_digest((supplied or "").encode(), expected.encode())


def is_linkedin_url(url: str) -> bool:
    host = (urlparse(url if "//" in url else "//" + url).hostname or "").lower()
    return any(host == h or host.endswith("." + h) for h in _LINKEDIN_HOSTS)


def looks_like_only_url(text: str) -> bool:
    t = text.strip()
    return bool(re.fullmatch(r"(https?://)?\S+\.\S+/?\S*", t)) and "\n" not in t and " " not in t


def _ip_is_public(ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return addr.is_global and not addr.is_multicast


def validate_public_url(url: str) -> str:
    """Validate a URL and return a normalised HTTPS URL, or raise.

    - HTTP is upgraded to HTTPS (HTTPS preferred).
    - Only port 443 is allowed.
    - Credentials in the URL are rejected.
    - Every DNS answer must be a public, globally routable address.
    """
    url = (url or "").strip()
    if not url:
        raise ValidationError("Please enter a job advertisement URL.")
    if len(url) > 2048:
        raise ValidationError("The URL is too long.")
    if "://" not in url:
        url = "https://" + url
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValidationError("Only http(s) URLs are supported.")
    if parsed.username or parsed.password:
        raise UnsafeUrlError("URLs containing credentials are not allowed.")
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or "." not in host and not _is_ip_literal(host):
        raise ValidationError("That does not look like a valid URL.")
    if host == "localhost" or host.endswith(_BLOCKED_HOST_SUFFIXES):
        raise UnsafeUrlError("That address cannot be accessed.")
    try:
        port = parsed.port
    except ValueError:
        raise ValidationError("That does not look like a valid URL.")
    if port not in (None, 443, 80):
        raise UnsafeUrlError("Only standard web ports are allowed.")
    if _is_ip_literal(host):
        if not _ip_is_public(host):
            raise UnsafeUrlError("That address cannot be accessed.")
    else:
        try:
            infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
        except socket.gaierror:
            raise ValidationError("The website address could not be found.")
        if not infos or not all(_ip_is_public(i[4][0]) for i in infos):
            raise UnsafeUrlError("That address cannot be accessed.")
    netloc = f"[{host}]" if ":" in host else host
    return parsed._replace(scheme="https", netloc=netloc).geturl()


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        return False


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "head", "template", "iframe", "nav", "footer"}
    _BLOCK = {"p", "div", "br", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section", "article"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0
        self.title = ""
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")
            if tag == "li":
                self.parts.append("- ")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if not self._skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return sanitize_text(text)


def fetch_job_page(url: str, timeout: int = 10, max_bytes: int = 1_000_000, max_redirects: int = 3) -> str:
    """Safely fetch a public job advertisement and return plain text.

    LinkedIn is never fetched. Each redirect target is re-validated.
    """
    if is_linkedin_url(url):
        raise LinkedInUrlError(
            "LinkedIn job pages cannot be retrieved automatically. "
            "Please open the advertisement and paste its text using the 'Paste Job Description' option."
        )
    current = validate_public_url(url)
    headers = {"User-Agent": "CareerMatchAI/1.0 (+job-advert-reader)", "Accept": "text/html,text/plain;q=0.9"}
    try:
        for _ in range(max_redirects + 1):
            resp = requests.get(current, headers=headers, timeout=timeout, stream=True, allow_redirects=False)
            try:
                if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
                    location = resp.headers.get("Location", "")
                    if not location:
                        raise ValidationError("The job page redirected without a destination.")
                    nxt = urljoin(current, location)
                    if is_linkedin_url(nxt):
                        raise LinkedInUrlError(
                            "The page redirects to LinkedIn, which cannot be retrieved automatically. "
                            "Please paste the advertisement text instead."
                        )
                    current = validate_public_url(nxt)
                    continue
                if resp.status_code in (401, 403, 429):
                    raise ValidationError(
                        "The website does not allow automatic access. Please paste the advertisement text instead."
                    )
                if resp.status_code >= 400:
                    raise ValidationError("The job page could not be retrieved. Please paste the advertisement text instead.")
                ctype = resp.headers.get("Content-Type", "").lower()
                if ctype and not any(t in ctype for t in ("text/html", "text/plain", "application/xhtml")):
                    raise ValidationError("That URL does not point to a web page with readable text.")
                chunks, size = [], 0
                for chunk in resp.iter_content(chunk_size=16384):
                    size += len(chunk)
                    if size > max_bytes:
                        raise ValidationError("The job page is too large to process.")
                    chunks.append(chunk)
                raw = b"".join(chunks)
                encoding = resp.encoding or "utf-8"
                body = raw.decode(encoding, errors="replace")
                text = html_to_text(body) if "html" in ctype or "<html" in body[:2000].lower() else sanitize_text(body)
                if len(text) < 80:
                    raise ValidationError(
                        "Not enough readable text was found on that page (it may require JavaScript or a login). "
                        "Please paste the advertisement text instead."
                    )
                return text
            finally:
                resp.close()
    except requests.exceptions.Timeout:
        raise ValidationError("The job page took too long to respond. Please paste the advertisement text instead.")
    except requests.exceptions.RequestException:
        raise ValidationError("The job page could not be retrieved. Please paste the advertisement text instead.")
    raise ValidationError("The job page redirected too many times.")
