"""Optional OpenAI-compatible chat transport. No server/model bundled."""
import json
from urllib.parse import urlsplit
from urllib.request import (Request, build_opener, ProxyHandler, HTTPRedirectHandler)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def complete(endpoint, model, messages, timeout=15):
    url = urlsplit(endpoint)
    if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"}
            or url.username or url.password or url.query or url.fragment
            or url.path != "/v1/chat/completions"):
        raise ValueError("Use an HTTP numeric loopback /v1/chat/completions endpoint")
    if not model.strip():
        raise ValueError("A local model name is required")
    body = json.dumps({"model": model, "messages": messages,
                       "temperature": 0, "max_tokens": 256}).encode()
    req = Request(endpoint, data=body, headers={"Content-Type": "application/json"})
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with opener.open(req, timeout=timeout) as response:
        raw = response.read(131073)
    if len(raw) > 131072:
        raise ValueError("Model response too large")
    content = json.loads(raw)["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Empty or invalid model response")
    return content.strip()[:2000]
