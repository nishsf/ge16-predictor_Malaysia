#!/usr/bin/env python3
"""
GE16 Predictor: automated data collector (stage 1).

Downloads open election, boundary and statistics files listed in config.yaml,
keeps every raw file unchanged, records where and when each file came from,
and validates each file before it is accepted.

Usage (from the project folder):
    python data_collector.py --list                  # show configured sources
    python data_collector.py --probe                 # test which source sites your network can reach
    python data_collector.py                         # download all P1 sources
    python data_collector.py --priority P1 P2        # P1 and P2 sources
    python data_collector.py --only meco_ballots_github dosm_hh_income_dun
    python data_collector.py --all                   # everything in config.yaml
    python data_collector.py --dry-run               # resolve links, download nothing
    python data_collector.py --crosscheck            # compare saluran totals with seat results
    python data_collector.py --register-db           # also record runs/files in PostgreSQL (needs GE16_DSN)
    python data_collector.py --split-results --as-of 2026-12-08
                                                     # split MECo results into completed / nomination-stage / pending
    python data_collector.py --check-sources-csv     # validate data/manual_inbox/SOURCES.csv only

Raw files are written once to data/raw/<source_id>/<UTC timestamp>/<file>
and made read-only. A file identical to the last accepted download is not kept twice.

Version 0.2.0 (patch of stage 1, see CHANGELOG.md):
  * manual files need a valid line in data/manual_inbox/SOURCES.csv (URL, download date, notes)
  * every redirect hop and the final URL are checked against the privacy block list
  * resolve_page always enforces match_tokens, also when the page has only one link
  * MECo records are classified as completed / nomination_stage / pending against an as-of date,
    and training extracts only contain completed contests polled before the cutoff
  * candidate age missing share counts NaN (and MECo's -1 code) correctly
  * small-cell suppression helper for aggregated electorate counts (voters = NULL when suppressed)
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import logging
import os
import platform
import re
import shutil
import socket
import stat
import sys
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

__version__ = "0.2.0"
TOOL = "data_collector.py"
ROOT = Path(__file__).resolve().parent
log = logging.getLogger("ge16")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def stamp(t: dt.datetime) -> str:
    return t.strftime("%Y%m%dT%H%M%SZ")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_read_only(path: Path) -> None:
    try:
        path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    except OSError:
        pass  # some filesystems (e.g. network shares) ignore chmod


def parse_iso_date(value: Any) -> dt.date:
    """Strict YYYY-MM-DD parser (raises ValueError)."""
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    text = str(value).strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError(f"{text!r} is not a YYYY-MM-DD date")
    return dt.date.fromisoformat(text)


class BlockedURLError(Exception):
    """Raised when a URL, a redirect hop or the final URL matches a privacy block pattern."""

    def __init__(self, url: str, chain: list[str]):
        self.url, self.chain = url, list(chain)
        hops = " -> ".join(self.chain + [url])
        super().__init__(f"blocked by privacy rule (individual voter data): {hops}")


@dataclass
class Result:
    source_id: str
    status: str                      # downloaded | unchanged | registered | failed | skipped | dry_run
    url: str | None = None
    raw_path: str | None = None
    sha256: str | None = None
    bytes: int | None = None
    rows: int | None = None
    validation: str = "not_validated"
    message: str = ""
    report: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

AUDIT_STATUSES = {
    "V1": "file downloaded and inspected",
    "V2": "dataset page read; download URL copied from the page; file not yet downloaded by the project",
    "V3": "source and catalogue/page confirmed; file-level URL not read (resolved at run time or manual)",
    "U": "not verified; never downloaded automatically",
}
CATEGORIES = ("elections", "boundaries", "demographic", "socioeconomic", "economic", "employment",
              "education", "infrastructure", "urbanisation", "political", "opinion", "other")


def load_config(path: Path) -> dict:
    """Load config.yaml and refuse configurations that would break the audit rules."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ids = [s["id"] for s in cfg["sources"]]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise SystemExit(f"config.yaml has duplicate source ids: {sorted(dupes)}")
    for s in cfg["sources"]:
        m, a = s.get("method"), s.get("audit_status")
        if m not in ("http", "resolve_page", "manual"):
            raise SystemExit(f"{s['id']}: unknown method {m!r}")
        if a not in AUDIT_STATUSES:
            raise SystemExit(f"{s['id']}: audit_status must be one of {sorted(AUDIT_STATUSES)}, got {a!r}")
        if s.get("category") not in CATEGORIES:
            raise SystemExit(f"{s['id']}: unknown category {s.get('category')!r}")
        if m == "http" and not s.get("urls"):
            raise SystemExit(f"{s['id']}: method http needs urls")
        if m == "http" and a not in ("V1", "V2"):
            raise SystemExit(f"{s['id']}: method http is only allowed for V1/V2 sources (URL read from the page)")
        if m == "resolve_page" and not (s.get("page_url") and s.get("resolve", {}).get("link_pattern")):
            raise SystemExit(f"{s['id']}: method resolve_page needs page_url and resolve.link_pattern")
        if m == "resolve_page" and not s.get("resolve", {}).get("match_tokens"):
            raise SystemExit(f"{s['id']}: method resolve_page needs at least one match_token")
        if a == "U" and m != "manual":
            raise SystemExit(f"{s['id']}: unverified (U) sources must use method manual")
    return cfg


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

class Http:
    def __init__(self, settings: dict):
        self.timeout = settings.get("timeout_seconds", 120)
        self.min_gap = settings.get("min_seconds_between_requests_per_host", 2.0)
        self.max_bytes = int(settings.get("max_file_mb", 2000)) * 1024 * 1024
        self.max_redirects = int(settings.get("max_redirects", 10))
        self.last_hit: dict[str, float] = {}
        self.conn_failures: dict[str, int] = {}
        self.s = requests.Session()
        self.s.headers["User-Agent"] = settings.get("user_agent", f"GE16-collector/{__version__}")
        retry = Retry(total=settings.get("retries", 3), backoff_factor=settings.get("backoff_seconds", 2.0),
                      status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET", "HEAD"),
                      respect_retry_after_header=True)
        self.s.mount("https://", HTTPAdapter(max_retries=retry))
        self.s.mount("http://", HTTPAdapter(max_retries=retry))

    def host_down(self, url: str) -> bool:
        return self.conn_failures.get(urlparse(url).netloc, 0) >= 3

    def note_failure(self, url: str, exc: Exception) -> None:
        if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
            host = urlparse(url).netloc
            self.conn_failures[host] = self.conn_failures.get(host, 0) + 1

    def _pace(self, url: str) -> None:
        host = urlparse(url).netloc
        wait = self.min_gap - (time.monotonic() - self.last_hit.get(host, 0))
        if wait > 0:
            time.sleep(wait)
        self.last_hit[host] = time.monotonic()

    def _get(self, url: str, blocked=None, stream: bool = False, timeout: float | None = None):
        """GET that follows redirects itself, so every hop can be checked BEFORE it is requested.

        blocked: callable(url) -> bool. If the start URL, any redirect target or the final URL is
        blocked, BlockedURLError is raised and no response body is read.
        Returns (response, redirect_chain) where redirect_chain lists the URLs that redirected.
        """
        chain: list[str] = []
        current = url
        for _ in range(self.max_redirects + 1):
            if blocked is not None and blocked(current):
                raise BlockedURLError(current, chain)
            self._pace(current)
            r = self.s.get(current, timeout=timeout or self.timeout, stream=stream, allow_redirects=False)
            location = r.headers.get("Location")
            if r.status_code in (301, 302, 303, 307, 308) and location:
                r.close()
                chain.append(current)
                current = urljoin(current, location)
                continue
            final = r.url or current
            if blocked is not None and blocked(final):   # defensive: never trust only the requested URL
                r.close()
                raise BlockedURLError(final, chain)
            return r, chain
        raise requests.TooManyRedirects(f"more than {self.max_redirects} redirects starting at {url}")

    def get_text(self, url: str, blocked=None) -> str:
        r, _ = self._get(url, blocked=blocked)
        r.raise_for_status()
        return r.text

    def probe(self, url: str, blocked=None) -> tuple[str, str]:
        try:
            r, chain = self._get(url, blocked=blocked, stream=True, timeout=min(self.timeout, 30))
            r.close()
            info = r.headers.get("Content-Type", "")
            if chain:
                info += f" (redirected to {r.url})"
            return str(r.status_code), info
        except BlockedURLError as e:
            return "BLOCKED", str(e)[:300]
        except requests.RequestException as e:
            return "ERROR", type(e).__name__ + ": " + str(e)[:160]

    def download(self, url: str, dest: Path, blocked=None) -> dict:
        """Stream url into dest (must not exist). Returns response metadata.

        Redirects are followed one hop at a time and each hop is checked with `blocked`
        before it is requested; nothing is written when any hop is blocked."""
        r, chain = self._get(url, blocked=blocked, stream=True)
        with r:
            r.raise_for_status()
            total = 0
            with open(dest, "xb") as f:  # 'x' = fail if the file already exists: never overwrite
                for chunk in r.iter_content(chunk_size=1 << 20):
                    total += len(chunk)
                    if total > self.max_bytes:
                        raise IOError(f"file exceeds max_file_mb ({self.max_bytes // 1048576} MB)")
                    f.write(chunk)
            return {"http_status": r.status_code, "content_type": r.headers.get("Content-Type"),
                    "etag": r.headers.get("ETag"), "last_modified": r.headers.get("Last-Modified"),
                    "final_url": r.url or url, "redirect_chain": chain, "bytes": total}


# ---------------------------------------------------------------------------
# Link resolution (reads the real link from the dataset page; never guesses)
# ---------------------------------------------------------------------------

def extract_links(html: str, pattern: str) -> list[str]:
    text = html.replace("\\u002F", "/").replace("\\/", "/").replace("&amp;", "&")
    found = re.findall(pattern, text)
    seen, out = set(), []
    for u in found:
        u = u.rstrip("\\\"'),;")
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def link_filename(url: str) -> str:
    return Path(urlparse(url).path).name.lower()


def token_in_name(token: str, name: str) -> bool:
    """True when token occurs in the file name as a whole token.

    Tokens are bounded by the start/end of the name or by a non-alphanumeric character, so
    'ge1' does not match 'ge15_ballots' and 'stats' does not match 'statsx'. Matching uses the
    file name only, never the folder, so a token cannot be satisfied by '/results_headline/'."""
    t = re.escape(str(token).lower())
    return re.search(rf"(?<![a-z0-9]){t}(?![a-z0-9])", name) is not None


def choose_link(links: list[str], tokens: list[str]) -> tuple[str | None, str]:
    """Pick exactly one link whose FILE NAME contains every match token. Never guesses.

    match_tokens are enforced even when the page has a single link: a lone link that does not
    carry the expected tokens is a page change or a wrong page, and must fail loudly."""
    if not links:
        return None, "no download link matching link_pattern was found on the page"
    toks = [str(t).lower() for t in (tokens or [])]
    if not toks:
        if len(links) == 1:
            return links[0], "single link on page (no match_tokens configured)"
        return None, f"ambiguous: {len(links)} links and no match_tokens configured: {links[:8]}"
    hits = [u for u in links if all(token_in_name(t, link_filename(u)) for t in toks)]
    if len(hits) == 1:
        return hits[0], f"matched tokens {tokens}" + (" (only link on page)" if len(links) == 1 else "")
    if len(hits) > 1:
        return None, f"ambiguous: {len(hits)} links match {tokens}: {sorted(hits, key=len)[:5]}"
    if len(links) == 1:
        return None, f"the only link on the page does not contain all of {tokens}: {links[0]}"
    return None, f"{len(links)} links on page but none contain all of {tokens}: {links[:8]}"


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def sniff_format(path: Path) -> str:
    head = path.open("rb").read(512)
    if head.startswith(b"PAR1"):
        return "parquet"
    if head.startswith(b"%PDF"):
        return "pdf"
    if head.startswith(b"PK"):
        try:
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
        except zipfile.BadZipFile:
            return "corrupt_zip"
        if any(n.lower().endswith(".kml") for n in names):
            return "kmz"
        if any(n.startswith("xl/") for n in names):
            return "xlsx"
        return "zip"
    low = head.lstrip().lower()
    if low.startswith(b"<!doctype html") or low.startswith(b"<html"):
        return "html"
    if low.startswith(b"<?xml") and b"kml" in head.lower():
        return "kml"
    if low.startswith(b"{"):
        return "json"
    return path.suffix.lower().lstrip(".") or "unknown"


def validate_file(path: Path, spec: dict, as_of: Any = None) -> tuple[str, dict]:
    """Returns (status, report). status in passed|warning|failed.

    as_of: the date the file describes the world as of (download date for downloads, the
    recorded download date for manual files). Used by checks that separate completed results
    from pending or future records."""
    rep: dict[str, Any] = {"errors": [], "warnings": [], "checks": []}
    if as_of is not None:
        rep["as_of"] = parse_iso_date(as_of).isoformat()
    expected = (spec or {}).get("format", "auto")
    actual = sniff_format(path)
    rep["detected_format"] = actual
    if path.stat().st_size == 0:
        rep["errors"].append("file is empty")
        return "failed", rep
    if actual == "html":
        rep["errors"].append("server returned an HTML page instead of a data file (error or login page?)")
        return "failed", rep
    if actual == "corrupt_zip":
        rep["errors"].append("file starts like a ZIP/XLSX/KMZ archive but cannot be opened (truncated download?)")
        return "failed", rep
    if expected in ("parquet", "geoparquet") and actual != "parquet":
        rep["errors"].append(f"expected {expected}, got {actual}")
        return "failed", rep

    df = None
    try:
        if actual == "parquet":
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(path)
            rep["rows"] = pf.metadata.num_rows
            rep["columns"] = pf.schema_arrow.names
            meta = pf.schema_arrow.metadata or {}
            rep["is_geoparquet"] = b"geo" in meta
            if expected == "geoparquet" and not rep["is_geoparquet"]:
                rep["errors"].append("expected GeoParquet but file has no 'geo' metadata")
            if spec.get("checks") or rep["rows"] <= 5_000_000:
                cols = [c for c in rep["columns"] if c != "geometry"]
                df = pf.read(columns=cols).to_pandas()
        elif actual in ("csv",):
            import pandas as pd
            df = pd.read_csv(path, low_memory=False)
            rep["rows"], rep["columns"] = len(df), list(df.columns)
        elif actual == "xlsx":
            import openpyxl
            wb = openpyxl.load_workbook(path, read_only=True)
            rep["sheets"] = {ws.title: ws.max_row for ws in wb.worksheets}
            rep["rows"] = sum(v or 0 for v in rep["sheets"].values())
        elif actual == "kmz":
            with zipfile.ZipFile(path) as z:
                kml = [n for n in z.namelist() if n.lower().endswith(".kml")]
                body = z.read(kml[0])
            rep["placemarks"] = body.count(b"<Placemark")
            rep["rows"] = rep["placemarks"]
        elif actual == "kml":
            rep["rows"] = rep["placemarks"] = path.read_bytes().count(b"<Placemark")
        elif actual == "json":
            data = json.loads(path.read_text(encoding="utf-8"))
            rep["rows"] = len(data.get("features", [])) if isinstance(data, dict) else len(data)
        elif actual == "pdf":
            rep["checks"].append("pdf header ok")
    except Exception as e:  # corrupt or mislabelled file: fail validation, never crash the run
        rep["errors"].append(f"could not read file as {actual}: {type(e).__name__}: {str(e)[:200]}")
        return "failed", rep

    # generic expectations
    req = (spec or {}).get("required_columns") or []
    if req and "columns" in rep:
        missing = [c for c in req if c not in rep["columns"]]
        if missing:
            rep["errors"].append(f"missing required columns: {missing}")
        else:
            rep["checks"].append(f"all {len(req)} required columns present")
    mn = (spec or {}).get("min_rows")
    if mn and rep.get("rows") is not None:
        if rep["rows"] < mn:
            rep["errors"].append(f"only {rep['rows']} rows, expected at least {mn}")
        else:
            rep["checks"].append(f"{rep['rows']} rows >= {mn}")
    if df is not None:
        nulls = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
        if nulls:
            rep["null_counts"] = nulls
        all_null = [c for c in req if c in df.columns and df[c].isna().all()]
        if all_null:
            rep["errors"].append(f"required columns entirely empty: {all_null}")
        for name in (spec or {}).get("checks", []):
            fn = CUSTOM_CHECKS.get(name)
            if fn is None:
                rep["warnings"].append(f"unknown check {name}")
            elif not rep["errors"]:
                fn(df, rep)

    status = "failed" if rep["errors"] else ("warning" if rep["warnings"] else "passed")
    return status, rep


def candidate_age_missing(df) -> dict:
    """Missing-value shares for candidate age.

    NaN/None is the missing value (df["age"].isna()). The MECo file also codes unknown age as -1,
    so negative ages are counted as missing too and reported separately, so that neither form of
    missingness can hide the other."""
    import pandas as pd
    if "age" not in df:
        return {"candidate_age_missing_share": None, "candidate_age_nan_share": None,
                "candidate_age_negative_code_share": None}
    raw = df["age"]
    nan = raw.isna()
    num = pd.to_numeric(raw, errors="coerce")
    negative = num.lt(0).fillna(False).astype(bool)
    unparseable = num.isna() & ~nan
    missing = nan | negative | unparseable
    n = len(df) or 1
    return {"candidate_age_missing_share": round(float(missing.sum()) / n, 4),
            "candidate_age_nan_share": round(float(nan.sum()) / n, 4),
            "candidate_age_negative_code_share": round(float(negative.sum()) / n, 4)}


# Record status of a MECo row relative to an as-of date (what was known on that date).
RECORD_STATUSES = ("completed", "nomination_stage", "pending", "invalid_future_result")
FINAL_RESULTS = ("won", "lost", "lost_deposit")


def classify_meco_records(df, as_of) -> "Any":
    """Return a Series with one record status per row, judged as of `as_of` (a date).

    completed              polling held on or before as_of and a final result is recorded
                           (includes seats won uncontested at earlier elections)
    nomination_stage       won_uncontested at nomination, but polling day is after as_of:
                           a nomination-stage fact, NOT a completed polling result
    pending                result == 'pending' (contest not yet declared; votes are placeholders)
    invalid_future_result  a won/lost result dated after as_of: impossible, treated as an error
    """
    import pandas as pd
    as_of = parse_iso_date(as_of)
    d = pd.to_datetime(df["date"]).dt.date
    res = df["result"].astype(str)
    status = pd.Series("completed", index=df.index, dtype=object)
    future = d > as_of
    status[res.eq("won_uncontested") & future] = "nomination_stage"
    status[res.isin(FINAL_RESULTS) & future] = "invalid_future_result"
    status[res.eq("pending")] = "pending"
    return status


def split_meco_results(df, as_of) -> dict:
    """Split MECo rows into completed / nomination_stage / pending frames.

    Each frame gets record_status and as_of_date columns. Raises ValueError when a final
    result is dated after as_of (that would be leakage or a data error)."""
    as_of = parse_iso_date(as_of)
    st = classify_meco_records(df, as_of)
    bad = int((st == "invalid_future_result").sum())
    if bad:
        raise ValueError(f"{bad} rows carry a final result but are dated after {as_of}")
    out = {}
    for name in ("completed", "nomination_stage", "pending"):
        part = df[st == name].copy()
        part["record_status"] = name
        part["as_of_date"] = as_of
        out[name] = part
    return out


def training_records(df, cutoff, as_of=None):
    """Completed contest results that were public BEFORE the prediction cutoff.

    Only rows with polling date < cutoff and status 'completed' are kept. Pending rows (whose
    votes are placeholder zeros) and nomination-stage rows are always excluded. as_of defaults
    to the cutoff, so a contest polled after the cutoff can never be counted as completed."""
    import pandas as pd
    cutoff = parse_iso_date(cutoff)
    as_of = parse_iso_date(as_of) if as_of is not None else cutoff
    st = classify_meco_records(df, min(as_of, cutoff))
    d = pd.to_datetime(df["date"]).dt.date
    keep = (st == "completed") & (d < cutoff)
    out = df[keep].copy()
    assert_no_leakage(out, cutoff)
    return out


def nomination_records(df, cutoff, nomination_dates: dict):
    """Uncontested-at-nomination facts known before the cutoff.

    nomination_dates maps (election, state) -> nomination date. Rows without a known nomination
    date are excluded, because the file does not say when the information became public."""
    import pandas as pd
    cutoff = parse_iso_date(cutoff)
    rows = df[df["result"].astype(str).eq("won_uncontested")]
    nd = [nomination_dates.get((e, s)) for e, s in zip(rows["election"], rows["state"])]
    nd = pd.Series([parse_iso_date(x) if x is not None else None for x in nd], index=rows.index, dtype=object)
    keep = nd.notna() & nd.map(lambda x: x is not None and x < cutoff)
    out = rows[keep].copy()
    out["nomination_date"] = nd[keep]
    out["record_status"] = "nomination_stage"
    return out


def assert_no_leakage(df, cutoff, date_col: str = "date") -> None:
    """Raise ValueError if any row is dated on/after the cutoff or is not a completed result."""
    import pandas as pd
    cutoff = parse_iso_date(cutoff)
    if len(df) == 0:
        return
    d = pd.to_datetime(df[date_col]).dt.date
    late = int((d >= cutoff).sum())
    if late:
        raise ValueError(f"temporal leakage: {late} rows dated on or after cutoff {cutoff}")
    if "result" in df and df["result"].astype(str).eq("pending").any():
        raise ValueError("pending (undeclared) contests found in a training extract")
    if "record_status" in df and (df["record_status"] != "completed").any():
        raise ValueError("non-completed records found in a training extract")


def check_meco_ballots(df, rep) -> None:
    if (df["votes"] < 0).any():
        rep["errors"].append("negative vote counts present")
    key = ["election", "state", "seat", "date"]
    as_of = parse_iso_date(rep.get("as_of") or utcnow().date())
    rep["as_of"] = as_of.isoformat()
    status = classify_meco_records(df, as_of)
    counts = status.value_counts()
    rep["record_status_rows"] = {k: int(counts.get(k, 0)) for k in RECORD_STATUSES}
    rep["record_status_contests"] = {k: int(df[status == k].groupby(key).ngroups) for k in RECORD_STATUSES}
    bad_future = df[status == "invalid_future_result"]
    if len(bad_future):
        rep["errors"].append(f"{bad_future.groupby(key).ngroups} contests have won/lost results dated after "
                             f"as-of date {as_of}, e.g. {list(bad_future.groupby(key).size().index[:3])}")

    final = df[df["result"] != "pending"]
    winners = final[final["result"].isin(["won", "won_uncontested"])].groupby(key).size()
    contests = final.groupby(key).size()
    no_winner = contests.index.difference(winners.index)
    multi = winners[winners > 1]
    if len(no_winner):
        rep["errors"].append(f"{len(no_winner)} final contests with no winner, e.g. {list(no_winner[:3])}")
    if len(multi):
        rep["errors"].append(f"{len(multi)} contests with more than one winner, e.g. {list(multi.index[:3])}")
    contested = final[final["result"] != "won_uncontested"]
    pct = contested.groupby(key)["votes_perc"].sum()
    off = pct[(pct - 100).abs() > 0.5]
    if len(off):
        rep["warnings"].append(f"{len(off)} contests where vote shares do not sum to 100% (+/-0.5)")
    top = contested.sort_values("votes", ascending=False).groupby(key).head(1)
    bad = top[~top["result"].isin(["won"])]
    if len(bad):
        rep["warnings"].append(f"{len(bad)} contests where the top vote-getter is not marked won")
    pend = df[status == "pending"]
    pending = pend.groupby(key).size()
    if len(pending):
        rep["warnings"].append(f"{len(pending)} contests still pending (results not yet declared); "
                               "they are excluded from completed results")
        if (pend["votes"] != 0).any():
            rep["warnings"].append("pending rows carry non-zero votes; treat them as provisional, never as results")
        d = pd_dates(pend["date"])
        overdue = pend[d < as_of].groupby(key).ngroups
        if overdue:
            rep["warnings"].append(f"{overdue} pending contests have a polling date before {as_of}: "
                                   "the file may be stale, download it again")
    nom = rep["record_status_contests"]["nomination_stage"]
    if nom:
        rep["warnings"].append(f"{nom} seats won uncontested at nomination with polling after {as_of}: "
                               "kept as nomination-stage records, not completed results")
    rep.update(candidate_age_missing(df))
    rep["elections"] = int(df["election"].nunique())
    rep["contests"] = int(contests.size + len(pending))
    rep["date_range"] = [str(df["date"].min()), str(df["date"].max())]
    rep["checks"].append("meco_ballots: winners, vote shares, negative votes, record status as of date")


def pd_dates(series):
    import pandas as pd
    return pd.to_datetime(series).dt.date


def check_saluran_ballots(df, rep) -> None:
    if (df["votes"] < 0).any():
        rep["errors"].append("negative votes")
    rep["seats"] = int(df["seat"].nunique())
    rep["polling_districts"] = int(df["dm"].nunique())
    special = df["dm"].astype(str).str.contains("Undi Pos|Undi Awal", case=False, regex=True)
    rep["postal_or_early_rows"] = int(special.sum())
    rep["checks"].append("saluran_ballots: non-negative votes, coverage counted")


def check_saluran_stats(df, rep) -> None:
    num = ["ballots_issued", "votes_rejected", "votes_valid", "voters_total"]
    for c in num:
        if c in df and (df[c] < 0).any():
            rep["errors"].append(f"negative values in {c}")
    if {"ballots_issued", "voters_total"} <= set(df.columns):
        over = df[df["ballots_issued"] > df["voters_total"]]
        if len(over):
            rep["warnings"].append(f"{len(over)} rows with ballots_issued > voters_total")
    rep["seats"] = int(df["seat"].nunique())
    rep["checks"].append("saluran_stats: non-negative counts, issued <= registered")


CUSTOM_CHECKS = {"meco_ballots": check_meco_ballots, "saluran_ballots": check_saluran_ballots,
                 "saluran_stats": check_saluran_stats}


# ---------------------------------------------------------------------------
# Aggregated electorate counts: small-cell suppression (privacy)
# ---------------------------------------------------------------------------

ELECTORATE_DIMS = ("age_band", "sex", "ethnicity")


def is_total_row(row_or_df) -> Any:
    return ((row_or_df["age_band"] == "all") & (row_or_df["sex"] == "all") & (row_or_df["ethnicity"] == "all"))


def suppress_small_cells(df, threshold: int = 10, unit_cols=("election_id", "geo_level", "geo_key")):
    """Return a copy of an aggregated electorate table with small cells suppressed.

    Rules (mirrors the CHECK on elec.electorate_aggregate):
      * a cell with fewer than `threshold` voters gets suppressed=True and voters=<NA>;
        the true small count is not kept anywhere in the output
      * the unit total row (age_band, sex, ethnicity all 'all') is always published
      * secondary suppression: inside one unit and one breakdown (same set of 'all' dimensions),
        if exactly one cell is suppressed, the next smallest cell is suppressed as well, so the
        hidden value cannot be recovered by subtracting the other cells from the total
    """
    import pandas as pd
    out = df.copy()
    unit_cols = [c for c in unit_cols if c in out.columns]
    voters = pd.to_numeric(out["voters"], errors="raise")
    if (voters.dropna() < 0).any():
        raise ValueError("negative voter counts")
    total = is_total_row(out)
    small = voters.lt(threshold).fillna(False) & ~total
    out["suppressed"] = small
    pattern = out[list(ELECTORATE_DIMS)].eq("all").astype(int).astype(str).agg("".join, axis=1)
    groups = out[~total].groupby(unit_cols + [pattern[~total]] if unit_cols else [pattern[~total]], dropna=False)
    for _, g in groups:
        if int(out.loc[g.index, "suppressed"].sum()) == 1 and len(g) > 1:
            rest = g.index[~out.loc[g.index, "suppressed"].to_numpy()]
            nxt = voters.loc[rest].idxmin()
            out.loc[nxt, "suppressed"] = True
    out["voters"] = voters.astype("Int64").mask(out["suppressed"])
    if "ethnicity_modelled_share" in out:
        out["ethnicity_modelled_share"] = out["ethnicity_modelled_share"].mask(out["suppressed"])
    return out


def electorate_violations(df, threshold: int = 10) -> list[str]:
    """Rows that the database would reject (same rule as the CHECK constraint)."""
    import pandas as pd
    errs = []
    v = pd.to_numeric(df["voters"], errors="coerce")
    sup = df["suppressed"].astype(bool)
    total = is_total_row(df)
    if (sup & v.notna()).any():
        errs.append(f"{int((sup & v.notna()).sum())} suppressed cells still carry a voter count")
    if (~sup & v.isna()).any():
        errs.append(f"{int((~sup & v.isna()).sum())} non-suppressed cells have no voter count")
    low = ~sup & v.notna() & (v < threshold) & ~total
    if low.any():
        errs.append(f"{int(low.sum())} non-suppressed cells have fewer than {threshold} voters")
    return errs


# ---------------------------------------------------------------------------
# Manual source provenance: data/manual_inbox/SOURCES.csv
# ---------------------------------------------------------------------------

SOURCES_CSV_COLUMNS = ["source_id", "filename", "page_or_file_url", "downloaded_on_YYYY-MM-DD", "notes"]


@dataclass
class ProvenanceRow:
    source_id: str
    filename: str
    url: str
    downloaded_on: dt.date | None
    notes: str
    line: int
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"original_source_url": self.url, "source_downloaded_on":
                self.downloaded_on.isoformat() if self.downloaded_on else None,
                "provenance_notes": self.notes or None, "sources_csv_line": self.line}


def read_sources_csv(path: Path, known_ids: set | None = None, blocked=None,
                     today: dt.date | None = None) -> tuple[dict, list[str]]:
    """Read and validate SOURCES.csv.

    Returns (rows, file_errors). rows maps (source_id, filename) -> ProvenanceRow; each row
    carries its own errors (a row with errors must not be used). file_errors are problems with
    the file as a whole (missing columns, unreadable file)."""
    today = today or (utcnow() + dt.timedelta(hours=14)).date()   # allow for local time zones ahead of UTC
    rows: dict = {}
    if not path.exists():
        return rows, [f"{path.name} not found"]
    try:
        text = path.read_text(encoding="utf-8-sig")       # tolerate the BOM Excel adds
    except UnicodeDecodeError as e:
        return rows, [f"{path.name} is not UTF-8 text: {e}"]
    reader = csv.DictReader(text.splitlines())
    header = [h.strip() for h in (reader.fieldnames or [])]
    missing = [c for c in SOURCES_CSV_COLUMNS if c not in header]
    if missing:
        return rows, [f"{path.name} is missing columns {missing}; expected header: {','.join(SOURCES_CSV_COLUMNS)}"]
    for i, raw in enumerate(reader, start=2):
        r = {(k or "").strip(): (v or "").strip() for k, v in raw.items() if k is not None}
        if not any(r.values()):
            continue
        pr = ProvenanceRow(r["source_id"], r["filename"], r["page_or_file_url"], None, r.get("notes", ""), i)
        if not pr.source_id:
            pr.errors.append("source_id is empty")
        elif known_ids is not None and pr.source_id not in known_ids:
            pr.warnings.append(f"source_id {pr.source_id!r} is not in config.yaml")
        if not pr.filename:
            pr.errors.append("filename is empty")
        elif "/" in pr.filename or "\\" in pr.filename:
            pr.errors.append("filename must be a bare file name, not a path")
        u = urlparse(pr.url)
        if not pr.url:
            pr.errors.append("page_or_file_url is empty")
        elif u.scheme not in ("http", "https") or not u.netloc:
            pr.errors.append(f"page_or_file_url {pr.url!r} is not an http(s) URL")
        elif blocked is not None and blocked(pr.url):
            pr.errors.append("page_or_file_url matches a privacy block pattern (individual voter data)")
        try:
            pr.downloaded_on = parse_iso_date(r["downloaded_on_YYYY-MM-DD"])
            if pr.downloaded_on > today:
                pr.errors.append(f"download date {pr.downloaded_on} is in the future")
            elif pr.downloaded_on < dt.date(1990, 1, 1):
                pr.errors.append(f"download date {pr.downloaded_on} is implausible")
        except ValueError as e:
            pr.errors.append(f"downloaded_on_YYYY-MM-DD: {e}")
        key = (pr.source_id, pr.filename)
        if key in rows:
            prev = rows[key]
            same = (prev.url, prev.downloaded_on, prev.notes) == (pr.url, pr.downloaded_on, pr.notes)
            if not same:
                msg = f"conflicting duplicate lines {prev.line} and {pr.line} for {pr.source_id}/{pr.filename}"
                prev.errors.append(msg)
                pr.errors.append(msg)
                rows[key] = pr
            continue
        rows[key] = pr
    return rows, []


# ---------------------------------------------------------------------------
# Manifest (append-only record of everything acquired)
# ---------------------------------------------------------------------------

class Manifest:
    def __init__(self, data_dir: Path):
        self.path = data_dir / "raw" / "_manifest.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def entries(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]

    def latest_accepted(self, source_id: str) -> dict | None:
        acc = [e for e in self.entries() if e["source_id"] == source_id
               and e.get("event") in ("downloaded", "registered")
               and e.get("validation_status") in ("passed", "warning")]
        return acc[-1] if acc else None

    def append(self, entry: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


# ---------------------------------------------------------------------------
# Collector
# ---------------------------------------------------------------------------

class Collector:
    def __init__(self, cfg: dict, data_dir: Path, run_id: str, dry_run: bool = False):
        self.cfg, self.data_dir, self.run_id, self.dry = cfg, data_dir, run_id, dry_run
        self.settings = cfg.get("settings", {})
        self.http = Http(self.settings)
        self.manifest = Manifest(data_dir)
        self.blocked = [p.lower() for p in self.settings.get("blocked_url_patterns", [])]
        for d in ("raw", "manual_inbox", "interim", "processed"):
            (data_dir / d).mkdir(parents=True, exist_ok=True)
        self.known_ids = {s["id"] for s in cfg.get("sources", [])}
        self.require_provenance = bool(self.settings.get("require_manual_provenance", True))
        self.sources_csv = data_dir / "manual_inbox" / "SOURCES.csv"
        if not self.sources_csv.exists():
            self.sources_csv.write_text(",".join(SOURCES_CSV_COLUMNS) + "\n", encoding="utf-8")
        self._provenance: tuple[dict, list[str], str] | None = None

    def provenance(self) -> tuple[dict, list[str], str]:
        """(rows, file_errors, sha256 of SOURCES.csv), read once per run."""
        if self._provenance is None:
            rows, errs = read_sources_csv(self.sources_csv, self.known_ids or None, self.is_blocked)
            digest = sha256_of(self.sources_csv) if self.sources_csv.exists() else None
            for r in rows.values():
                for w in r.warnings:
                    log.warning("SOURCES.csv line %d: %s", r.line, w)
                for e in r.errors:
                    log.error("SOURCES.csv line %d: %s", r.line, e)
            for e in errs:
                log.error("SOURCES.csv: %s", e)
            self._provenance = (rows, errs, digest)
        return self._provenance

    # -- privacy guard -------------------------------------------------------
    def is_blocked(self, url: str) -> bool:
        return any(p in url.lower() for p in self.blocked)

    # -- one source ----------------------------------------------------------
    def run_source(self, src: dict) -> list[Result]:
        sid, method = src["id"], src["method"]
        log.info("== %s (%s, %s)", sid, method, src.get("priority"))
        try:
            if method == "manual":
                return self.register_manual(src)
            urls, resolved_from, note = self.target_urls(src)
            if not urls:
                return [Result(sid, "failed", message=note)]
            out = []
            for u in urls:
                if self.is_blocked(u):
                    out.append(Result(sid, "skipped", url=u, message="blocked by privacy rule (individual voter data)"))
                    log.warning("%s: blocked URL %s", sid, u)
                    continue
                if self.dry:
                    out.append(Result(sid, "dry_run", url=u, message=note))
                    log.info("%s: would download %s (%s)", sid, u, note)
                    continue
                out.append(self.fetch(src, u, resolved_from))
            return out
        except Exception as e:  # keep going with other sources
            log.exception("%s: unexpected error", sid)
            return [Result(sid, "failed", message=f"{type(e).__name__}: {e}")]

    def target_urls(self, src: dict) -> tuple[list[str], str | None, str]:
        if src["method"] == "http":
            return list(src["urls"]), None, "URL from config (read from source page during audit)"
        page = src["page_url"]
        if self.http.host_down(page):
            return [], page, f"skipped: {urlparse(page).netloc} could not be reached 3 times in this run"
        try:
            html = self.http.get_text(page, blocked=self.is_blocked)
        except BlockedURLError as e:
            return [], page, str(e)
        except requests.RequestException as e:
            self.http.note_failure(page, e)
            return [], page, f"could not open dataset page {page}: {type(e).__name__}: {str(e)[:200]}"
        links = extract_links(html, src["resolve"]["link_pattern"])
        chosen, why = choose_link(links, src["resolve"].get("match_tokens", []))
        if chosen:
            log.info("%s: resolved %s from %s (%s)", src["id"], chosen, page, why)
            return [chosen], page, f"resolved from page: {why}"
        log.error("%s: %s", src["id"], why)
        return [], page, why

    def fetch(self, src: dict, url: str, resolved_from: str | None) -> Result:
        sid = src["id"]
        t = utcnow()
        if self.http.host_down(url):
            return Result(sid, "failed", url=url,
                          message=f"skipped: {urlparse(url).netloc} could not be reached 3 times in this run")
        fname = Path(urlparse(url).path).name or "download.bin"
        dest_dir = self.data_dir / "raw" / sid / stamp(t)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / fname
        part = dest.with_name(dest.name + ".part")
        try:
            meta = self.http.download(url, part, blocked=self.is_blocked)
        except BlockedURLError as e:
            if part.exists():
                part.unlink()
            _cleanup_empty(dest_dir)
            log.warning("%s: %s", sid, e)
            self.manifest.append({"event": "blocked", "source_id": sid, "url": url, "attempted_at": t.isoformat(),
                                  "run_id": self.run_id, "blocked_url": e.url, "redirect_chain": e.chain})
            return Result(sid, "skipped", url=url, message=str(e)[:300])
        except Exception as e:
            self.http.note_failure(url, e)
            if part.exists():
                part.unlink()
            _cleanup_empty(dest_dir)
            msg = f"download failed: {type(e).__name__}: {str(e)[:300]}"
            log.error("%s: %s", sid, msg)
            self.manifest.append({"event": "failed", "source_id": sid, "url": url, "attempted_at": t.isoformat(),
                                  "run_id": self.run_id, "error": msg})
            return Result(sid, "failed", url=url, message=msg)

        digest = sha256_of(part)
        prev = self.manifest.latest_accepted(sid)
        if prev and prev.get("sha256") == digest:
            part.unlink()
            _cleanup_empty(dest_dir)
            log.info("%s: unchanged since %s (sha256 %s...)", sid, prev["downloaded_at"], digest[:12])
            self.manifest.append({"event": "unchanged", "source_id": sid, "url": url, "checked_at": t.isoformat(),
                                  "run_id": self.run_id, "sha256": digest, "same_as": prev["raw_path"]})
            return Result(sid, "unchanged", url=url, raw_path=prev["raw_path"], sha256=digest,
                          bytes=meta["bytes"], validation=prev.get("validation_status"), rows=prev.get("row_count"))

        os.replace(part, dest)  # dest is inside a brand-new timestamped folder, so nothing is overwritten
        status, report = validate_file(dest, src.get("validate", {}), as_of=t.date())
        make_read_only(dest)
        rel = dest.relative_to(self.data_dir).as_posix()
        entry = {
            "event": "downloaded", "acquisition": "download", "source_id": sid, "source_name": src.get("name"), "publisher": src.get("publisher"),
            "licence": src.get("licence"), "page_url": src.get("page_url"), "url": url, "final_url": meta["final_url"],
            "redirect_chain": meta.get("redirect_chain") or [], "resolved_from": resolved_from, "downloaded_at": t.isoformat(), "run_id": self.run_id,
            "http_status": meta["http_status"], "content_type": meta["content_type"], "etag": meta["etag"],
            "last_modified": meta["last_modified"], "bytes": meta["bytes"], "sha256": digest, "raw_path": rel,
            "file_format": report.get("detected_format"), "row_count": report.get("rows"),
            "column_names": report.get("columns"), "validation_status": status, "validation_report": report,
            "collector_version": __version__,
        }
        with open(dest.with_name(dest.name + ".meta.json"), "x", encoding="utf-8") as f:
            json.dump(entry, f, indent=2, ensure_ascii=False, default=str)
        make_read_only(dest.with_name(dest.name + ".meta.json"))
        self.manifest.append(entry)
        lvl = logging.INFO if status != "failed" else logging.ERROR
        log.log(lvl, "%s: %s, %s bytes, %s rows, validation=%s %s", sid, rel, meta["bytes"], report.get("rows"),
                status, ("; ".join(report["errors"] + report["warnings"]))[:400])
        return Result(sid, "downloaded", url=url, raw_path=rel, sha256=digest, bytes=meta["bytes"],
                      rows=report.get("rows"), validation=status,
                      message="; ".join(report["errors"] + report["warnings"])[:300], report=report)

    def register_manual(self, src: dict) -> list[Result]:
        """Register files dropped in data/manual_inbox/<source_id>/.

        Each file needs a valid line in data/manual_inbox/SOURCES.csv giving the original page or
        file URL and the date it was downloaded. Files without valid provenance are NOT registered
        (unless settings.require_manual_provenance is false, which is not recommended)."""
        sid = src["id"]
        inbox = self.data_dir / "manual_inbox" / sid
        inbox.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in inbox.iterdir() if p.is_file() and not p.name.startswith(".")
                       and not p.name.endswith(".part"))
        if not files:
            where = src.get("page_url") or "the source named in config.yaml"
            msg = f"no files in {inbox.relative_to(self.data_dir.parent).as_posix()}; download from {where} and drop them there"
            log.info("%s: %s", sid, msg)
            return [Result(sid, "skipped", message=msg)]
        prov_rows, prov_file_errors, prov_sha = self.provenance()
        entries = [e for e in self.manifest.entries() if e.get("source_id") == sid]
        registered = {e["sha256"]: e for e in entries if e.get("event") == "registered" and "sha256" in e}
        prov_added = {e["sha256"] for e in entries if e.get("event") == "provenance_added"}
        out = []
        for p in files:
            digest = sha256_of(p)
            pr = prov_rows.get((sid, p.name))
            prov_ok = pr is not None and not pr.errors
            if pr is None:
                why = (f"no line for {sid},{p.name} in {self.sources_csv.name}"
                       + (f" ({'; '.join(prov_file_errors)})" if prov_file_errors else "")
                       + f". Add: {sid},{p.name},<page or file URL>,<YYYY-MM-DD>,<notes>")
            else:
                why = f"{self.sources_csv.name} line {pr.line}: " + "; ".join(pr.errors)

            if digest in registered:
                prev = registered[digest]
                if prov_ok and not prev.get("original_source_url") and digest not in prov_added and not self.dry:
                    self._add_provenance(sid, prev, pr, prov_sha)
                    prov_added.add(digest)
                    out.append(Result(sid, "unchanged", raw_path=prev["raw_path"], sha256=digest,
                                      message="already registered; provenance added from SOURCES.csv"))
                else:
                    out.append(Result(sid, "unchanged", raw_path=prev.get("raw_path", p.name), sha256=digest,
                                      message="already registered"))
                continue
            if not prov_ok and self.require_provenance:
                log.error("%s: %s not registered: %s", sid, p.name, why)
                out.append(Result(sid, "failed", raw_path=p.name, sha256=digest,
                                  message=f"not registered, provenance missing or invalid: {why}"[:400]))
                continue
            if self.dry:
                out.append(Result(sid, "dry_run", raw_path=str(p), message="would register"))
                continue
            t = utcnow()
            dest_dir = self.data_dir / "raw" / sid / stamp(t)
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / p.name
            shutil.copy2(p, dest)              # the inbox copy is left where you put it
            as_of = pr.downloaded_on if prov_ok else t.date()
            status, report = validate_file(dest, src.get("validate", {}), as_of=as_of)
            make_read_only(dest)
            rel = dest.relative_to(self.data_dir).as_posix()
            prov = pr.as_dict() if prov_ok else {"original_source_url": None, "source_downloaded_on": None,
                                                 "provenance_notes": None, "sources_csv_line": None}
            entry = {"event": "registered", "acquisition": "manual", "source_id": sid,
                     "source_name": src.get("name"), "publisher": src.get("publisher"),
                     "licence": src.get("licence"), "page_url": src.get("page_url"),
                     "url": prov["original_source_url"], **prov,
                     "sources_csv_sha256": prov_sha, "provenance_status": "valid" if prov_ok else f"missing: {why}",
                     "original_filename": p.name, "downloaded_at": t.isoformat(), "registered_at": t.isoformat(),
                     "run_id": self.run_id, "bytes": dest.stat().st_size, "sha256": digest, "raw_path": rel,
                     "file_format": report.get("detected_format"), "row_count": report.get("rows"),
                     "column_names": report.get("columns"), "validation_status": status,
                     "validation_report": report, "collector_version": __version__,
                     "note": "Manual download. downloaded_at/registered_at = when the file was copied into raw/; "
                             "source_downloaded_on = the date given in SOURCES.csv."}
            with open(dest.with_name(dest.name + ".meta.json"), "x", encoding="utf-8") as f:
                json.dump(entry, f, indent=2, ensure_ascii=False, default=str)
            make_read_only(dest.with_name(dest.name + ".meta.json"))
            self.manifest.append(entry)
            registered[digest] = entry
            log.info("%s: registered %s (%s) from %s, downloaded %s", sid, rel, status,
                     prov["original_source_url"], prov["source_downloaded_on"])
            out.append(Result(sid, "registered", url=prov["original_source_url"], raw_path=rel, sha256=digest,
                              bytes=entry["bytes"], rows=report.get("rows"), validation=status, report=report))
        return out

    def _add_provenance(self, sid: str, prev: dict, pr: ProvenanceRow, prov_sha: str | None) -> None:
        """Attach provenance to a file registered before SOURCES.csv was read (collector 0.1.0).

        The original .meta.json is read-only and is never edited: a sidecar <file>.provenance.json
        is written next to it and a 'provenance_added' event is appended to the manifest."""
        t = utcnow()
        entry = {"event": "provenance_added", "source_id": sid, "sha256": prev["sha256"],
                 "raw_path": prev["raw_path"], "added_at": t.isoformat(), "run_id": self.run_id,
                 **pr.as_dict(), "sources_csv_sha256": prov_sha, "collector_version": __version__}
        side = self.data_dir / (prev["raw_path"] + ".provenance.json")
        if not side.exists():
            with open(side, "x", encoding="utf-8") as f:
                json.dump(entry, f, indent=2, ensure_ascii=False, default=str)
            make_read_only(side)
        self.manifest.append(entry)
        log.info("%s: provenance added for %s (%s, %s)", sid, prev["raw_path"], pr.url, pr.downloaded_on)


def _cleanup_empty(d: Path) -> None:
    try:
        d.rmdir()
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Cross-source check: saluran totals vs seat-level results
# ---------------------------------------------------------------------------

def crosscheck(data_dir: Path, manifest: Manifest, headline_source: str = "meco_ballots_github") -> list[dict]:
    import pandas as pd
    head = manifest.latest_accepted(headline_source) or manifest.latest_accepted("meco_headline_ballots")
    if not head:
        log.error("crosscheck: no accepted MECo ballots file yet; run the collector first")
        return []
    hdf = pd.read_parquet(data_dir / head["raw_path"])
    out = []
    sources = sorted({e["source_id"] for e in manifest.entries() if e["source_id"].startswith("saluran_ballots_")})
    for sid in sources:
        latest = manifest.latest_accepted(sid)
        if not latest:
            continue
        sdf = pd.read_parquet(data_dir / latest["raw_path"])
        res = compare_saluran_to_headline(sdf, hdf)
        res.update(source_id=sid, raw_path=latest["raw_path"])
        log.info("crosscheck %s: %s", sid, {k: v for k, v in res.items() if k != "examples"})
        out.append(res)
    return out


def compare_saluran_to_headline(sdf, hdf) -> dict:
    key = ["election", "state", "seat", "candidate_uid"]
    sal = sdf.groupby(key, as_index=False)["votes"].sum().rename(columns={"votes": "votes_saluran"})
    h = hdf[hdf["election"].isin(sal["election"].unique())]
    h = h[h["seat"].isin(sal["seat"].unique())][key + ["votes"]].rename(columns={"votes": "votes_seat"})
    m = sal.merge(h, on=key, how="outer", indicator=True)
    both = m[m["_merge"] == "both"]
    diff = both[both["votes_saluran"] != both["votes_seat"]]
    return {"candidates_compared": int(len(both)), "exact_matches": int(len(both) - len(diff)),
            "mismatches": int(len(diff)), "only_in_saluran": int((m["_merge"] == "left_only").sum()),
            "only_in_seat_results": int((m["_merge"] == "right_only").sum()),
            "max_abs_difference": int((diff["votes_saluran"] - diff["votes_seat"]).abs().max()) if len(diff) else 0,
            "examples": diff.head(5).to_dict("records")}


# ---------------------------------------------------------------------------
# Completed vs nomination-stage vs pending results (no leakage of future contests)
# ---------------------------------------------------------------------------

def write_status_split(data_dir: Path, manifest: Manifest, as_of, source_id: str = "meco_ballots_github") -> dict:
    """Split the latest accepted MECo file into completed / nomination_stage / pending parquet files.

    Output: data/interim/meco_status/<as_of>/{completed,nomination_stage,pending}.parquet + summary.json.
    The raw file is not touched."""
    import pandas as pd
    as_of = parse_iso_date(as_of)
    head = manifest.latest_accepted(source_id) or manifest.latest_accepted("meco_headline_ballots")
    if not head:
        raise SystemExit("split-results: no accepted MECo ballots file yet; run the collector first")
    df = pd.read_parquet(data_dir / head["raw_path"])
    snap = parse_iso_date(str(head["downloaded_at"])[:10])
    if as_of > snap:
        log.warning("as-of %s is after the file was downloaded (%s): contests polled in between are "
                    "still 'pending' in this file; download it again for newer results", as_of, snap)
    parts = split_meco_results(df, as_of)
    out_dir = data_dir / "interim" / "meco_status" / as_of.isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"as_of": as_of.isoformat(), "source_id": head["source_id"], "raw_path": head["raw_path"],
               "sha256": head["sha256"], "file_downloaded_at": head["downloaded_at"],
               "created_at": utcnow().isoformat(), "collector_version": __version__, "parts": {}}
    key = ["election", "state", "seat", "date"]
    for name, part in parts.items():
        path = out_dir / f"{name}.parquet"
        part.to_parquet(path, index=False)
        summary["parts"][name] = {"rows": int(len(part)), "contests": int(part.groupby(key).ngroups),
                                  "path": path.relative_to(data_dir).as_posix()}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log.info("split-results as of %s: %s", as_of, {k: v["contests"] for k, v in summary["parts"].items()})
    return summary


# ---------------------------------------------------------------------------
# Optional: record run and files in PostgreSQL (schema.sql meta tables)
# ---------------------------------------------------------------------------

def register_in_db(dsn: str, cfg: dict, run: dict, manifest: Manifest) -> None:
    import psycopg
    from psycopg.types.json import Jsonb
    with psycopg.connect(dsn) as con, con.cursor() as cur:
        for s in cfg["sources"]:
            cur.execute("""
                INSERT INTO meta.data_source (source_id,name,publisher,category,page_url,licence,access_method,
                                              priority,audit_status,audit_checked_on,audit_evidence,notes)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (source_id) DO UPDATE SET name=EXCLUDED.name, publisher=EXCLUDED.publisher,
                  category=EXCLUDED.category, page_url=EXCLUDED.page_url, licence=EXCLUDED.licence,
                  access_method=EXCLUDED.access_method, priority=EXCLUDED.priority,
                  audit_status=EXCLUDED.audit_status, audit_checked_on=EXCLUDED.audit_checked_on,
                  audit_evidence=EXCLUDED.audit_evidence, notes=EXCLUDED.notes, updated_at=now()""",
                (s["id"], s["name"], s["publisher"], s["category"], s.get("page_url"), s.get("licence"),
                 s["method"], s.get("priority"), s.get("audit_status"), s.get("audit_checked_on"),
                 s.get("audit_evidence"), s.get("notes")))
        cur.execute("""INSERT INTO meta.ingest_run (run_id,tool,tool_version,started_at,finished_at,host,status,args,log_path)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (run_id) DO UPDATE SET
                       finished_at=EXCLUDED.finished_at, status=EXCLUDED.status""",
                    (run["run_id"], TOOL, __version__, run["started_at"], run["finished_at"], run["host"],
                     run["status"], Jsonb(run["args"]), run["log_path"]))
        n = upd = skipped = 0
        entries = manifest.entries()
        for e in entries:
            if e.get("event") not in ("downloaded", "registered"):
                continue
            manual = e["event"] == "registered"
            if manual and not (e.get("original_source_url") and e.get("source_downloaded_on")):
                # The database refuses manual files without provenance (CHECK source_file_manual_provenance).
                if not any(x.get("event") == "provenance_added" and x.get("sha256") == e["sha256"]
                           and x.get("source_id") == e["source_id"] for x in entries):
                    log.warning("database: %s %s skipped, no provenance in SOURCES.csv yet",
                                e["source_id"], e["raw_path"])
                    skipped += 1
                    continue
                later = [x for x in entries if x.get("event") == "provenance_added"
                         and x.get("sha256") == e["sha256"] and x.get("source_id") == e["source_id"]][-1]
                e = {**e, **{k: later.get(k) for k in ("original_source_url", "source_downloaded_on",
                                                       "provenance_notes", "sources_csv_sha256")}}
                e["url"] = e.get("url") or e["original_source_url"]
            cur.execute("""
                INSERT INTO meta.source_file (source_id,run_id,url,final_url,resolved_from,acquisition,downloaded_at,
                    http_status,content_type,etag,last_modified_hdr,bytes,sha256,raw_path,file_format,row_count,
                    column_names,validation_status,validation_report,original_source_url,source_downloaded_on,
                    provenance_notes,sources_csv_sha256)
                VALUES (%s,(SELECT run_id FROM meta.ingest_run WHERE run_id = %s),%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,
                        %s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (source_id, sha256) DO UPDATE SET
                    original_source_url  = COALESCE(meta.source_file.original_source_url, EXCLUDED.original_source_url),
                    source_downloaded_on = COALESCE(meta.source_file.source_downloaded_on, EXCLUDED.source_downloaded_on),
                    provenance_notes     = COALESCE(meta.source_file.provenance_notes, EXCLUDED.provenance_notes),
                    sources_csv_sha256   = COALESCE(meta.source_file.sources_csv_sha256, EXCLUDED.sources_csv_sha256),
                    url                  = COALESCE(meta.source_file.url, EXCLUDED.url),
                    final_url            = COALESCE(meta.source_file.final_url, EXCLUDED.final_url)
                RETURNING (xmax = 0) AS inserted""",
                (e["source_id"], e["run_id"], e.get("url"), e.get("final_url"), e.get("resolved_from"),
                 "manual" if manual else "download", e["downloaded_at"], e.get("http_status"),
                 e.get("content_type"), e.get("etag"), e.get("last_modified"), e["bytes"], e["sha256"], e["raw_path"],
                 e.get("file_format"), e.get("row_count"), e.get("column_names"), e["validation_status"],
                 Jsonb(e.get("validation_report")), e.get("original_source_url"), e.get("source_downloaded_on"),
                 e.get("provenance_notes"), e.get("sources_csv_sha256")))
            row = cur.fetchone()
            if row and row[0]:
                n += 1
            else:
                upd += 1
        con.commit()
    log.info("database: registered run %s, %d new file record(s), %d existing checked/updated, %d skipped "
             "(no provenance)", run["run_id"], n, upd, skipped)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def setup_logging(log_dir: Path, run_ts: str, verbose: bool) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"collector_{run_ts}.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.DEBUG)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    ch.setLevel(logging.DEBUG if verbose else logging.INFO)
    log.setLevel(logging.DEBUG)
    log.handlers[:] = [fh, ch]
    return path


def select_sources(cfg: dict, args) -> list[dict]:
    src = cfg["sources"]
    if args.only:
        ids = set(args.only)
        unknown = ids - {s["id"] for s in src}
        if unknown:
            raise SystemExit(f"unknown source id(s): {sorted(unknown)} (see --list)")
        return [s for s in src if s["id"] in ids]
    if args.all:
        return src
    pr = set(args.priority or cfg.get("settings", {}).get("default_priorities", ["P1"]))
    out = [s for s in src if s.get("priority") in pr]
    if args.category:
        out = [s for s in out if s.get("category") in set(args.category)]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GE16 Predictor data collector")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--only", nargs="+", metavar="SOURCE_ID")
    ap.add_argument("--priority", nargs="+", choices=["P1", "P2", "P3"])
    ap.add_argument("--category", nargs="+")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true", help="list sources and exit")
    ap.add_argument("--probe", action="store_true", help="check which source pages/URLs are reachable, download nothing")
    ap.add_argument("--dry-run", action="store_true", help="resolve links but download nothing")
    ap.add_argument("--crosscheck", action="store_true", help="compare saluran totals with seat results")
    ap.add_argument("--register-db", action="store_true", help="record run and files in PostgreSQL (GE16_DSN)")
    ap.add_argument("--split-results", action="store_true",
                    help="split MECo results into completed / nomination_stage / pending (data/interim)")
    ap.add_argument("--as-of", metavar="YYYY-MM-DD", help="as-of date for --split-results (default: today, UTC)")
    ap.add_argument("--check-sources-csv", action="store_true",
                    help="validate data/manual_inbox/SOURCES.csv and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(Path(args.config))
    settings = cfg.get("settings", {})
    data_dir = (ROOT / settings.get("data_dir", "data")).resolve()
    t0 = utcnow()
    run_id = str(uuid.uuid4())
    log_path = setup_logging(ROOT / settings.get("log_dir", "logs"), stamp(t0), args.verbose)

    if args.list:
        for s in cfg["sources"]:
            print(f"{s['id']:<42} {s.get('priority','')}  {s['method']:<12} {s.get('audit_status',''):<3} {s['name']}")
        print(f"\n{len(cfg['sources'])} sources")
        return 0

    log.info("GE16 collector %s, run %s, python %s on %s", __version__, run_id, platform.python_version(), platform.system())
    log.info("data directory: %s", data_dir)

    if args.check_sources_csv:
        blocked = [p.lower() for p in settings.get("blocked_url_patterns", [])]
        path = data_dir / "manual_inbox" / "SOURCES.csv"
        rows, errs = read_sources_csv(path, {s["id"] for s in cfg["sources"]},
                                      lambda u: any(p in u.lower() for p in blocked))
        bad = [r for r in rows.values() if r.errors]
        for e in errs:
            log.error("SOURCES.csv: %s", e)
        for r in rows.values():
            for w in r.warnings:
                log.warning("SOURCES.csv line %d: %s", r.line, w)
            for e in r.errors:
                log.error("SOURCES.csv line %d: %s", r.line, e)
        log.info("SOURCES.csv: %d line(s), %d valid, %d with errors", len(rows), len(rows) - len(bad), len(bad))
        return 1 if (errs or bad) else 0

    if args.split_results:
        write_status_split(data_dir, Manifest(data_dir), args.as_of or utcnow().date())
        return 0

    if args.crosscheck:
        res = crosscheck(data_dir, Manifest(data_dir))
        out = ROOT / settings.get("log_dir", "logs") / f"crosscheck_{stamp(t0)}.json"
        out.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
        log.info("crosscheck written to %s", out)
        return 0

    sources = select_sources(cfg, args)
    log.info("%d source(s) selected", len(sources))

    if args.probe:
        http = Http(settings)
        blocked = [p.lower() for p in settings.get("blocked_url_patterns", [])]
        is_blocked = lambda u: any(p in u.lower() for p in blocked)  # noqa: E731
        rows = []
        targets = []
        for s in sources:
            for u in ([s.get("page_url")] if s.get("page_url") else []) + (s.get("urls") or []):
                targets.append((s["id"], u))
        seen = set()
        for sid, u in targets:
            if u in seen:
                continue
            seen.add(u)
            code, info = http.probe(u, blocked=is_blocked)
            rows.append((sid, u, code, info))
            log.info("probe %-6s %s", code, u)
        out = ROOT / settings.get("log_dir", "logs") / f"probe_{stamp(t0)}.csv"
        with open(out, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([("source_id", "url", "status", "info"), *rows])
        ok = sum(1 for r in rows if r[2].startswith("2"))
        log.info("probe: %d of %d URLs answered 2xx. Report: %s", ok, len(rows), out)
        return 0

    col = Collector(cfg, data_dir, run_id, dry_run=args.dry_run)
    results: list[Result] = []
    for s in sources:
        results.extend(col.run_source(s))

    # summary
    t1 = utcnow()
    summary = ROOT / settings.get("log_dir", "logs") / f"run_{stamp(t0)}_summary.csv"
    with open(summary, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source_id", "status", "validation", "rows", "bytes", "sha256", "raw_path", "url", "message"])
        for r in results:
            w.writerow([r.source_id, r.status, r.validation, r.rows, r.bytes, r.sha256, r.raw_path, r.url, r.message])
    counts: dict[str, int] = {}
    for r in results:
        k = r.status if r.status != "downloaded" else f"downloaded ({r.validation})"
        counts[k] = counts.get(k, 0) + 1
    failed = [r for r in results if r.status == "failed" or r.validation == "failed"]
    log.info("summary: %s", ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    for r in failed:
        log.warning("  FAILED %s: %s", r.source_id, r.message)
    if any("ProxyError" in r.message or "ConnectionError" in r.message or "could not be reached" in r.message
           for r in failed):
        log.warning("Some hosts could not be reached. Check your internet connection, VPN or firewall, "
                    "then run: python data_collector.py --probe")
    log.info("summary file: %s", summary)
    log.info("log file: %s", log_path)

    status = "success" if not failed else ("failed" if len(failed) == len(results) else "partial")
    if args.register_db and not args.dry_run:
        dsn = os.environ.get(cfg.get("database", {}).get("dsn_env", "GE16_DSN"))
        if not dsn:
            log.error("--register-db: environment variable %s is not set", cfg["database"]["dsn_env"])
        else:
            run = {"run_id": run_id, "started_at": t0, "finished_at": t1, "host": socket.gethostname(),
                   "status": status, "args": vars(args), "log_path": str(log_path)}
            try:
                register_in_db(dsn, cfg, run, col.manifest)
            except Exception as e:
                log.error("database registration failed: %s: %s", type(e).__name__, e)
                return 2
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
