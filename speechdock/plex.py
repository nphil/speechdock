"""Ask Plex to rescan one folder after its subtitle files changed (a partial scan, not the library).

Uses the Plex settings alignment already has: ``SPDOCK_ALIGNMENT_PLEX_URL``, the token file
``SPDOCK_ALIGNMENT_PLEX_TOKEN_FILE`` and ``SPDOCK_ALIGNMENT_ROOTS`` ([{"plex", "local"}] path pairs).
Without them nothing is asked; Plex then finds the files on its own next scan. Never raises.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from xml.etree import ElementTree

import httpx

log = logging.getLogger("speechdock.plex")


def _config() -> tuple[str, str, list[tuple[str, str]]] | None:
    try:
        url = os.environ["SPDOCK_ALIGNMENT_PLEX_URL"].rstrip("/")
        token = Path(os.environ["SPDOCK_ALIGNMENT_PLEX_TOKEN_FILE"]).read_text().strip()
        roots = [(entry["plex"].rstrip("/"), entry["local"].rstrip("/")) for entry in json.loads(os.environ["SPDOCK_ALIGNMENT_ROOTS"])]
    except (KeyError, OSError, ValueError, TypeError):
        return None
    return (url, token, roots) if url and token else None


def plex_path(local: str, roots: list[tuple[str, str]]) -> str | None:
    for plex, mount in roots:
        if local == mount or local.startswith(mount + "/"):
            return plex + local[len(mount):]
    return None


async def refresh_folder(folder: str) -> bool:
    config = _config()
    if config is None:
        return False
    url, token, roots = config
    target = plex_path(folder, roots)
    if target is None:
        return False
    try:
        async with httpx.AsyncClient(timeout=20, trust_env=False) as client:
            sections = await client.get(f"{url}/library/sections", headers={"X-Plex-Token": token})
            sections.raise_for_status()
            for directory in ElementTree.fromstring(sections.text).iter("Directory"):
                for location in directory.iter("Location"):
                    root = (location.get("path") or "").rstrip("/")
                    if root and (target == root or target.startswith(root + "/")):
                        response = await client.get(f"{url}/library/sections/{directory.get('key')}/refresh",
                                                    params={"path": target}, headers={"X-Plex-Token": token})
                        response.raise_for_status()
                        return True
    except (httpx.HTTPError, ElementTree.ParseError) as exc:
        log.warning("Plex folder refresh failed (%s)", type(exc).__name__)
    return False


def local_path(plex: str, roots: list[tuple[str, str]]) -> str | None:
    for root, mount in roots:
        if plex == root or plex.startswith(root + "/"):
            return mount + plex[len(root):]
    return None


async def most_watched(days: int = 365, *, transport: httpx.AsyncBaseTransport | None = None) -> list[dict] | None:
    """Titles ranked by how often they were played in the last ``days`` days, most played first: a show's
    episodes count together, a film on its own. Each entry is ``{"title", "plays", "path"}`` where ``path`` is the
    folder of a show or the file of a film as SpeechDock has it mounted. None when Plex cannot be asked (not
    configured, unreachable): the caller then has no ranking. Never raises."""
    config = _config()
    if config is None:
        return None
    url, token, roots = config
    headers = {"X-Plex-Token": token, "Accept": "application/json"}
    since = int(time.time()) - days * 86400
    plays: dict[str, dict] = {}
    try:
        async with httpx.AsyncClient(timeout=60, trust_env=False, transport=transport) as client:
            start = 0
            while True:
                response = await client.get(f"{url}/status/sessions/history/all?viewedAt>={since}&sort=viewedAt:desc",
                                            headers={**headers, "X-Plex-Container-Start": str(start), "X-Plex-Container-Size": "1000"})
                response.raise_for_status()
                container = response.json()["MediaContainer"]
                items = container.get("Metadata") or []
                for item in items:
                    # Plex history gives a show only as grandparentKey "/library/metadata/<id>" (no grandparentRatingKey).
                    show_key = str(item.get("grandparentKey") or "").rsplit("/", 1)[-1]
                    if item.get("type") == "episode" and show_key:
                        key, title = show_key, item.get("grandparentTitle") or ""
                    elif item.get("type") == "movie" and item.get("ratingKey"):
                        key, title = str(item["ratingKey"]), item.get("title") or ""
                    else:
                        continue
                    entry = plays.setdefault(key, {"title": title, "plays": 0, "show": item.get("type") == "episode"})
                    entry["plays"] += 1
                start += len(items)
                if len(items) < 1000 or start >= int(container.get("totalSize") or 0):
                    break
            ranked = []
            for key, entry in sorted(plays.items(), key=lambda pair: -pair[1]["plays"]):
                path = await _title_path(client, url, headers, key, entry["show"], roots)
                if path:
                    ranked.append({"title": entry["title"], "plays": entry["plays"], "path": path})
            return ranked
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        log.warning("Plex watch history could not be read (%s)", type(exc).__name__)
        return None


async def _title_path(client: httpx.AsyncClient, url: str, headers: dict, key: str, show: bool, roots: list[tuple[str, str]]) -> str | None:
    """Where a Plex show or film lives on disk here (its folder, or the film's file); None if Plex no longer has
    it or it is outside the mounts."""
    try:
        response = await client.get(f"{url}/library/metadata/{key}", headers=headers)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        metadata = (response.json()["MediaContainer"].get("Metadata") or [{}])[0]
        if show:
            location = next((item["path"] for item in metadata.get("Location") or [] if item.get("path")), None)
        else:
            location = next((part["file"] for media in metadata.get("Media") or [] for part in media.get("Part") or [] if part.get("file")), None)
    except (httpx.HTTPError, ValueError, KeyError, IndexError):
        return None
    return local_path(location.rstrip("/"), roots) if location else None
