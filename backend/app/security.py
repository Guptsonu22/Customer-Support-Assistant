"""Security controls: constant-time admin auth, trusted proxy IP resolution, and rate limiting."""

from __future__ import annotations

import hmac
import ipaddress
import math
import threading
import time
from collections import deque
from typing import Deque, Dict, Iterable, List, Optional, Tuple

from fastapi import Header, HTTPException, Request, status

from app.dependencies import get_container

_DEFAULT_PRIVATE_CIDRS: Tuple[ipaddress._BaseNetwork, ...] = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),  # RFC 6598 CGNAT / PaaS internal proxy hops
)


def _parse_networks(entries: Iterable[str]) -> List[ipaddress._BaseNetwork]:
    networks: List[ipaddress._BaseNetwork] = []
    for raw in entries:
        token = raw.strip()
        if not token:
            continue
        try:
            if "/" in token:
                networks.append(ipaddress.ip_network(token, strict=False))
            else:
                addr = ipaddress.ip_address(token)
                prefix = 32 if addr.version == 4 else 128
                networks.append(ipaddress.ip_network(f"{addr}/{prefix}", strict=False))
        except ValueError:
            continue
    return networks


def _ip_in_networks(ip_str: str, networks: List[ipaddress._BaseNetwork]) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return any(addr in net for net in networks)


def resolve_client_ip(
    request: Request,
    trust_proxy_headers: bool = False,
    trusted_proxy_cidrs: Optional[Iterable[str]] = None,
) -> str:
    """Resolve client IP without blindly trusting spoofable forwarding headers.

    When behind a reverse proxy (`trust_proxy_headers=True`) and the immediate socket peer
    belongs to `trusted_proxy_cidrs`, inspects `X-Forwarded-For` from right to left and returns
    the first non-trusted IP (preventing left-most client spoofing).
    """
    peer_host = request.client.host if request.client and request.client.host else "unknown"
    if not trust_proxy_headers:
        return peer_host

    trusted_nets = (
        _parse_networks(trusted_proxy_cidrs)
        if trusted_proxy_cidrs is not None
        else list(_DEFAULT_PRIVATE_CIDRS)
    )
    if not trusted_nets or not _ip_in_networks(peer_host, trusted_nets):
        return peer_host

    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        hops = [part.strip() for part in xff.split(",") if part.strip()]
        for hop in reversed(hops):
            if not _ip_in_networks(hop, trusted_nets):
                try:
                    ipaddress.ip_address(hop)
                    return hop
                except ValueError:
                    continue

    x_real = request.headers.get("x-real-ip", "").strip()
    if x_real:
        try:
            ipaddress.ip_address(x_real)
            return x_real
        except ValueError:
            pass

    return peer_host


class SlidingWindowRateLimiter:
    """Thread-safe in-memory per-client sliding-window rate limiter with bounded memory cleanup."""

    def __init__(self, max_requests: int = 20, window_seconds: int = 60, enabled: bool = True) -> None:
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(1, window_seconds)
        self.enabled = enabled
        self._lock = threading.Lock()
        self._buckets: Dict[str, Deque[float]] = {}
        self._last_gc = time.monotonic()

    def check_and_record(self, client_key: str) -> Tuple[bool, int]:
        """Record request if within quota; returns `(allowed, retry_after_seconds)`."""
        if not self.enabled:
            return True, 0

        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            if now - self._last_gc > self.window_seconds * 2:
                stale_keys = [
                    key for key, q in self._buckets.items() if not q or q[-1] <= cutoff
                ]
                for key in stale_keys:
                    self._buckets.pop(key, None)
                self._last_gc = now

            bucket = self._buckets.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(1, math.ceil((bucket[0] + self.window_seconds) - now))
                return False, retry_after

            bucket.append(now)
            return True, 0


def require_admin_token(
    x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token"),
) -> None:
    """Enforce consistent constant-time X-Admin-Token auth across administrative endpoints."""
    cfg = get_container().settings
    expected_token = (cfg.admin_ingest_token or "").strip()

    if not expected_token:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrative endpoint is disabled because ADMIN_INGEST_TOKEN is not configured.",
        )

    provided = (x_admin_token or "").strip()
    if not provided or not hmac.compare_digest(provided, expected_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-Admin-Token header.",
        )


def enforce_chat_rate_limit(request: Request) -> None:
    """FastAPI dependency enforcing per-client rate limiting on POST /api/chat."""
    container = get_container()
    cfg = container.settings
    if not cfg.chat_rate_limit_enabled:
        return

    client_ip = resolve_client_ip(
        request=request,
        trust_proxy_headers=cfg.trust_proxy_headers,
        trusted_proxy_cidrs=cfg.trusted_proxy_cidr_list,
    )
    allowed, retry_after = container.chat_rate_limiter.check_and_record(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Too many chat requests. Please wait {retry_after} seconds before retrying.",
            headers={"Retry-After": str(retry_after)},
        )
