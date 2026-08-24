"""Fetching RefSeq protein records from NCBI and parsing their domain features.

Domain boundaries come from the ``Region`` features of a GenPept record. Two
choices here are worth stating because they change what the burden test means.

**Only CDD-backed regions are kept.** A GenPept record mixes evidence classes
in the same feature type: some ``Region`` features carry a ``/db_xref="CDD:…"``
pointing at a conserved-domain model, while others are annotations propagated
from UniProtKB with no domain model behind them. Mixing the two would put
"conserved domain" and "someone annotated a region here" in the same
denominator.

**The protein accession is derived from the transcript, not chosen
independently.** ClinVar's protein positions are relative to the transcript
named in the same ``Name`` string. Fetching domains for a *different* isoform
of the same gene would produce coordinates that look plausible and are wrong by
however much the isoforms differ. ``protein_for_transcript`` resolves the
transcript to its own protein via elink, and the caller is expected to verify
the reference residue afterwards.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

# NCBI asks for no more than three requests per second without an API key.
# The delay is deliberately a little above the limit: a 429 costs far more
# than the tenth of a second it saves.
_MIN_INTERVAL_S = 0.4
_last_request = [0.0]


@dataclass(frozen=True)
class Domain:
    """One conserved-domain interval in protein coordinates (1-based, inclusive)."""

    accession: str
    start: int
    end: int
    cdd_id: str
    name: str

    def contains(self, position: int) -> bool:
        """Whether a residue position falls inside this domain.

        Both endpoints are inclusive: GenPept intervals are 1-based and
        inclusive, and a variant at the first or last residue of a domain is
        in the domain. Getting this wrong shifts a handful of variants per
        domain, which is exactly the size of effect a burden test is trying to
        detect.
        """
        return self.start <= position <= self.end

    @property
    def length(self) -> int:
        return self.end - self.start + 1


def _throttle() -> None:
    elapsed = time.monotonic() - _last_request[0]
    if elapsed < _MIN_INTERVAL_S:
        time.sleep(_MIN_INTERVAL_S - elapsed)
    _last_request[0] = time.monotonic()


def _get(url: str, *, timeout: int = 60, retries: int = 3) -> str:
    """GET with throttling and retry on transient failures.

    Retries only on 429/500-class responses and socket errors. A 400 means the
    request was malformed and retrying it would just be slower.
    """
    last: Exception | None = None
    for attempt in range(retries):
        _throttle()
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504):
                raise
            last = exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"NCBI request failed after {retries} attempts: {url}") from last


def protein_for_transcript(transcript: str) -> str | None:
    """Resolve a RefSeq transcript accession to its protein accession.

    Uses elink from nuccore to protein, which follows the annotated
    coding-sequence relationship rather than guessing at a naming convention.
    Returns ``None`` when the transcript has no linked protein — non-coding
    transcripts legitimately do not.
    """
    base = transcript.split(".")[0]
    url = (
        f"{EUTILS}/elink.fcgi?dbfrom=nuccore&db=protein&retmode=json"
        f"&id={urllib.parse.quote(base)}"
    )
    data = json.loads(_get(url))
    for linkset in data.get("linksets", []):
        for db in linkset.get("linksetdbs", []):
            if db.get("dbto") == "protein" and db.get("links"):
                uid = db["links"][0]
                summary = json.loads(
                    _get(f"{EUTILS}/esummary.fcgi?db=protein&retmode=json&id={uid}")
                )
                rec = summary.get("result", {}).get(str(uid), {})
                acc = rec.get("caption") or rec.get("accessionversion")
                if acc:
                    return acc.split(".")[0]
    return None


def fetch_genpept(accession: str, cache_dir: Path) -> str:
    """Fetch a GenPept record, caching it so reruns need no network.

    The cache is what makes the analysis reproducible offline and keeps a rerun
    from re-hammering NCBI. Cached files are the raw record, so a parser change
    can be re-applied without refetching.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{accession}.gp"
    if path.exists() and path.stat().st_size > 0:
        return path.read_text()
    url = (
        f"{EUTILS}/efetch.fcgi?db=protein&rettype=gp&retmode=text"
        f"&id={urllib.parse.quote(accession)}"
    )
    text = _get(url)
    path.write_text(text)
    return text


# A GenPept Region feature spans several lines:
#      Region          7..99
#                      /region_name="RING"
#                      /note="RING finger…"
#                      /db_xref="CDD:438161"
_REGION_RE = re.compile(
    r"^\s{5}Region\s+(?P<span>[<>\d.]+)\n(?P<body>(?:\s{21}.*\n)+)", re.M
)
_SPAN_RE = re.compile(r"^<?(\d+)\.\.>?(\d+)$")
_CDD_RE = re.compile(r'/db_xref="CDD:(\d+)"')
_NAME_RE = re.compile(r'/region_name="([^"]+)"')
_NOTE_RE = re.compile(r'/note="([^"]+)"')


def parse_sequence(record: str) -> str:
    """Extract the amino-acid sequence from the ORIGIN block of a GenPept record."""
    _, _, tail = record.partition("\nORIGIN")
    if not tail:
        return ""
    letters = re.sub(r"[^A-Za-z]", "", tail.split("//")[0])
    return letters.upper()


def parse_domains(record: str, accession: str) -> list[Domain]:
    """Extract CDD-backed Region features as domain intervals.

    Regions without a CDD cross-reference are skipped (see module docstring),
    as are regions with a fuzzy endpoint (``<1..99``) — a domain whose boundary
    is uncertain cannot support a claim about whether a residue is inside it.
    """
    out: list[Domain] = []
    for m in _REGION_RE.finditer(record):
        body = m.group("body")
        cdd = _CDD_RE.search(body)
        if cdd is None:
            continue
        span = m.group("span")
        if "<" in span or ">" in span:
            continue
        sm = _SPAN_RE.match(span)
        if sm is None:
            continue
        start, end = int(sm.group(1)), int(sm.group(2))
        if end < start:
            continue
        name_m = _NAME_RE.search(body) or _NOTE_RE.search(body)
        name = name_m.group(1) if name_m else f"CDD:{cdd.group(1)}"
        out.append(
            Domain(
                accession=accession,
                start=start,
                end=end,
                cdd_id=cdd.group(1),
                name=" ".join(name.split())[:80],
            )
        )
    return out
