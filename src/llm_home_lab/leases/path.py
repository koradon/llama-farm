"""Carry a lease token in the request path so an unmodified client can pin a node."""

import re

_LEASE_PREFIX = re.compile(r"^/lease/(?P<token>[^/]+)(?P<rest>/.*)?$")
_LEASE_HEADER = b"x-llm-node-lease"
_E4_PATHS = {("GET", "/v1/e4/runtime"), ("POST", "/v1/e4/input-tokens")}


def rewrite_lease_path(scope: dict[str, object]) -> None:
    """Strip ``/lease/{token}`` and pin that token when the request has no lease header.

    Only the completion, capacity and E4 control routes accept the prefix.
    """
    path = scope.get("path")
    if not isinstance(path, str):
        return
    match = _LEASE_PREFIX.match(path)
    if match is None:
        return
    token = match.group("token")
    rest = match.group("rest") or "/"
    route = (scope.get("method"), rest)
    if route not in _E4_PATHS and route not in {
        ("POST", "/v1/chat/completions"),
        ("GET", "/v1/capacity"),
        ("GET", "/capacity"),
    }:
        return
    if rest == "/capacity":
        rest = "/v1/capacity"
    raw_headers = scope.get("headers")
    if not isinstance(raw_headers, list):
        return
    encoded_token = token.encode("utf-8")
    has_lease_header = False
    for item in raw_headers:
        if (
            isinstance(item, tuple)
            and len(item) >= 2
            and isinstance(item[0], bytes)
            and item[0].lower() == _LEASE_HEADER
        ):
            has_lease_header = True
            if route in _E4_PATHS:
                if item[1] != encoded_token:
                    return
            else:
                break
    if not has_lease_header:
        raw_headers.append((_LEASE_HEADER, encoded_token))
    scope["path"] = rest
    scope["raw_path"] = rest.encode("utf-8")
