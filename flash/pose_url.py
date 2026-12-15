"""Where the orchestrator's /rank route sends pose jobs.

The deployed `echo-orchestrate` worker can't reach `flash dev` on 127.0.0.1, so
the pose URL comes from the worker env:

  RUNPOD_POSE_ENDPOINT_URL  absolute pose URL. A bare RunPod serverless URL
                            (https://api.runpod.ai/v2/<id>) gets `/runsync`;
                            a bare Flash host (*.api.runpod.ai) gets the pose route.
  FLASH_BASE                base URL of a Flash server; the pose route is appended.

With neither set, local runs keep the `flash dev` default (127.0.0.1:8888). On a
RunPod worker there is no usable default, so `resolve_pose_url` returns None and
the route reports the missing config instead of calling localhost.

Stdlib only: the route imports this file on the worker, like scoring.py.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from urllib.parse import urlparse

POSE_ROUTE = "/flash/pose_endpoint/runsync"
DEFAULT_DEV_BASE = "http://127.0.0.1:8888"

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def running_on_runpod(environ: Mapping[str, str]) -> bool:
    return bool(environ.get("RUNPOD_ENDPOINT_ID") or environ.get("RUNPOD_POD_ID"))


def _normalize(url: str) -> str:
    trimmed = url.rstrip("/")
    if re.search(r"api\.runpod\.ai/v2/[^/]+$", trimmed, re.IGNORECASE):
        return f"{trimmed}/runsync"
    if ".api.runpod.ai" in trimmed and "/flash/" not in trimmed:
        return f"{trimmed}{POSE_ROUTE}"
    return trimmed


def resolve_pose_url(environ: Mapping[str, str]) -> str | None:
    """The pose runsync URL from env, the dev default, or None when unconfigured on RunPod."""
    direct = (environ.get("RUNPOD_POSE_ENDPOINT_URL") or "").strip()
    if direct:
        return _normalize(direct)
    base = (environ.get("FLASH_BASE") or "").strip()
    if base:
        return f"{base.rstrip('/')}{POSE_ROUTE}"
    if running_on_runpod(environ):
        return None
    return f"{DEFAULT_DEV_BASE}{POSE_ROUTE}"


def is_loopback(url: str) -> bool:
    return (urlparse(url).hostname or "") in _LOOPBACK_HOSTS


def pose_headers(url: str, environ: Mapping[str, str]) -> dict[str, str]:
    """JSON headers, plus the RunPod API key for non-local pose endpoints."""
    headers = {"Content-Type": "application/json"}
    api_key = (environ.get("RUNPOD_API_KEY") or "").strip()
    if api_key and not is_loopback(url):
        headers["Authorization"] = f"Bearer {api_key}"
    return headers
