# Adapted from Subarr (https://github.com/Jetring1992/Subarr, GPL-3.0, commit 466e555).
"""Bazarr client (the API Bazarr's own web pages use) for finding a better subtitle than a bad one.

- candidates: ``GET /api/providers/episodes?episodeid=`` (or ``/providers/movies?radarrid=``), Bazarr's manual search
- download:   ``POST /api/providers/episodes`` (one candidate, from the search result)
- history:    ``GET /api/episodes/history?episodeid=`` (who downloaded which file: provider + subs_id)
- blacklist:  ``POST /api/episodes/blacklist`` (Bazarr deletes the file and never picks it again)

Providers that only transcribe the video's own audio say nothing about whether a subtitle is right, so
``embeddedsubtitles`` and ``whisperai`` are never offered as alternatives. Never raises anything but ``BazarrError``.
"""
from __future__ import annotations

import os
from pathlib import Path

import httpx

SKIPPED_PROVIDERS = frozenset({"embeddedsubtitles", "whisperai"})


class BazarrError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def candidate_key(candidate: dict) -> str:
    return f"{candidate.get('provider')}:{candidate.get('url') or candidate.get('release_info')}"


class Bazarr:
    def __init__(self, url: str, api_key: str, transport: httpx.AsyncBaseTransport | None = None):
        self.url, self.api_key, self.transport = url.rstrip("/"), api_key, transport

    @staticmethod
    def _kind(app: str) -> tuple[str, str]:
        return ("episodes", "episodeid") if app == "sonarr" else ("movies", "radarrid")

    async def _req(self, method: str, path: str, timeout: float = 60, **kw):
        try:
            async with httpx.AsyncClient(timeout=timeout, trust_env=False, transport=self.transport) as client:
                response = await client.request(method, f"{self.url}/api/{path}", headers={"X-API-KEY": self.api_key}, **kw)
        except httpx.HTTPError as exc:
            raise BazarrError(f"Bazarr unreachable: {type(exc).__name__}") from None
        if response.status_code == 401:
            raise BazarrError("Bazarr rejected the API key", 401)
        if response.status_code >= 400:
            text = response.text.strip().strip('"')[:200]
            raise BazarrError(f"Bazarr {path} returned HTTP {response.status_code}" + (f": {text}" if text else ""), response.status_code)
        if not response.content:
            return None
        try:
            return response.json()
        except ValueError:
            return None

    async def candidates(self, app: str, media_id: int, language: str = "en") -> list[dict]:
        """Manual search: the subtitles Bazarr's providers offer in ``language``, best score first, without the
        providers that only transcribe audio and without forced subtitles. Can take a while."""
        kind, key = self._kind(app)
        try:
            data = await self._req("GET", f"providers/{kind}", params={key: media_id}, timeout=300) or {}
        except BazarrError as exc:
            if (exc.status or 0) >= 500:
                raise BazarrError("Bazarr hit an error searching for subtitles (often a provider failing, or Bazarr "
                                  "not finding the video file: check its path mappings)", exc.status) from None
            raise
        found = data.get("data", []) if isinstance(data, dict) else []
        found = [c for c in found if str(c.get("provider") or "").lower() not in SKIPPED_PROVIDERS
                 and (c.get("language") or "").split(":")[0] == language and str(c.get("forced")) != "True"]
        return sorted(found, key=lambda c: -(float(c.get("score") or 0)))

    async def download(self, app: str, series_id: int | None, media_id: int, candidate: dict) -> None:
        kind, _ = self._kind(app)
        form = {"hi": candidate.get("hearing_impaired") or "False", "forced": candidate.get("forced") or "False",
                "original_format": "False", "provider": candidate.get("provider") or "", "subtitle": candidate.get("subtitle") or ""}
        if app == "sonarr":
            form.update(seriesid=series_id, episodeid=media_id)
        else:
            form.update(radarrid=media_id)
        await self._req("POST", f"providers/{kind}", data=form, timeout=300)

    async def history(self, app: str, media_id: int) -> list[dict]:
        kind, key = self._kind(app)
        data = await self._req("GET", f"{kind}/history", params={key: media_id, "length": 50}) or {}
        return data.get("data", []) if isinstance(data, dict) else []

    async def downloaded_by_bazarr(self, app: str, media_id: int, subtitle: Path | str) -> dict | None:
        """The history entry for the file at ``subtitle``, if Bazarr downloaded it (and has not blacklisted it)."""
        name = os.path.basename(str(subtitle))
        for entry in await self.history(app, media_id):
            if entry.get("provider") and entry.get("subs_id") and not entry.get("blacklisted") \
                    and os.path.basename(entry.get("subtitles_path") or "") == name:
                return entry
        return None

    async def blacklist(self, app: str, series_id: int | None, media_id: int, entry: dict) -> None:
        """Blacklist a subtitle Bazarr downloaded: Bazarr deletes the file, never picks it again and searches for another."""
        kind, _ = self._kind(app)
        language = entry.get("language") or {}
        form = {"provider": entry["provider"], "subs_id": entry["subs_id"],
                "language": language.get("code2") if isinstance(language, dict) else str(language).split(":")[0],
                "subtitles_path": entry["subtitles_path"]}
        if app == "sonarr":
            form.update(seriesid=series_id, episodeid=media_id)
        else:
            form.update(radarrid=media_id)
        await self._req("POST", f"{kind}/blacklist", data=form, timeout=300)
