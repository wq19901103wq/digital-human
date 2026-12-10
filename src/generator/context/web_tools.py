"""Small public web lookups used only by the optional online reply policy."""
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from types import SimpleNamespace
import ipaddress
import socket
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from src.tools import web

TIMEOUT = 8
MAX_BYTES = 512 * 1024


def valid_arguments(name, arguments):
    if not isinstance(name, str):
        return False
    field = {'web_search': 'query', 'browse_url': 'url'}.get(name)
    if not field or not isinstance(arguments, dict) or set(arguments) != {field}:
        return False
    value = arguments[field]
    return (isinstance(value, str) and bool(value.strip())
            and len(value) <= (160 if field == 'query' else 2048))


def _public_url(url):
    parts = urlsplit(url)
    if (parts.scheme not in {'http', 'https'} or not parts.hostname
            or parts.username or parts.password or parts.port not in {None, 80, 443}):
        raise ValueError('public HTTP URL required')
    addresses = socket.getaddrinfo(parts.hostname, parts.port or (443 if parts.scheme == 'https' else 80),
                                   type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(row[4][0]).is_global for row in addresses):
        raise ValueError('public HTTP URL required')


class _PublicRedirect(HTTPRedirectHandler):
    max_redirections = 2
    max_repeats = 1

    def redirect_request(self, request, fp, code, msg, headers, newurl):
        _public_url(newurl)
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def _fetch(url):
    _public_url(url)
    request = Request(url, headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'text/html,text/plain'})
    opener = build_opener(ProxyHandler({}), _PublicRedirect())
    with opener.open(request, timeout=TIMEOUT) as response:
        content = response.read(MAX_BYTES)
        encoding = response.headers.get_content_charset() or 'utf-8'
        return response.geturl(), content.decode(encoding, errors='replace')


def _get(url, *, params=None, **kwargs):
    if params:
        url += '?' + urlencode(params)
    final_url, text = _fetch(url)
    return SimpleNamespace(url=final_url, text=text, apparent_encoding='utf-8', encoding='utf-8')


def search(query):
    result = web.web_search(query, structured=True, fetch=_get)
    if 'results' in result:
        result['results'] = [dict(title=row['title'][:200], url=row['url'][:2048],
            snippet=row['snippet'][:300]) for row in result['results']
            if row['url'].startswith(('https://', 'http://'))][:5]
        if not result['results']:
            result['error'] = 'no_search_results'
    return result


def browse(url):
    result = web.browse_url(url, structured=True, fetch=_get)
    if 'text' in result:
        result['text'] = result['text'][:6000]
        if not result['text']:
            result['error'] = 'no_page_text'
    return result


class WebTools:
    def __init__(self):
        self.schemas = [schema for schema in web.WEB_SCHEMAS
                        if schema['function']['name'] in {'web_search', 'browse_url'}]
        self.binding = dict(provider='dh-360-web-v1',
            implementation=hashlib.sha256(Path(__file__).read_bytes()
                + Path(web.__file__).read_bytes()).hexdigest())

    def search(self, query):
        return search(query)

    def browse(self, url):
        return browse(url)


def execute(name, arguments, allowed_urls, *, allow_direct=False, backend=None):
    retrieved_at = datetime.now(timezone.utc).isoformat()
    if name == 'browse_url' and not allow_direct and arguments['url'] not in allowed_urls:
        return dict(error='browse_requires_current_search_result', retrieved_at=retrieved_at)
    try:
        search_tool, browse_tool = (search, browse) if backend is None else (backend.search, backend.browse)
        result = search_tool(arguments['query']) if name == 'web_search' else browse_tool(arguments['url'])
    except (OSError, ValueError, LookupError) as exc:
        result = dict(error=type(exc).__name__)
    return dict(result, retrieved_at=retrieved_at)
