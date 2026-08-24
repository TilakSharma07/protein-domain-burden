"""Parsing of ClinVar ``Name`` strings into transcript and protein coordinates.

ClinVar's ``Name`` column packs several identifiers into one string, e.g.::

    NM_014630.3(ZNF592):c.3136G>A (p.Gly1046Arg)

The protein-level part is what this module exists to extract, because domain
coordinates are protein coordinates. Two properties of the field make naive
parsing wrong in ways that do not announce themselves:

1.  The ``p.`` term is expressed relative to *the transcript named in the same
    string*, not to some canonical protein. A gene with several RefSeq
    transcripts will carry several coordinate systems in the same file, and
    averaging them together shifts positions silently. Callers therefore get
    the transcript back alongside the position and are expected to keep them
    together.
2.  Not every ``p.`` term is a missense substitution. Synonymous changes
    (``p.Gly1046=``), stop-gain (``p.Gly1046Ter``), frameshift
    (``p.Gly1046fs``), extensions and deletions all share the surface form.
    Treating them as missense would put truncating variants — which have a
    quite different relationship to domain structure — into a missense burden
    test.

The parser is deliberately strict: anything it is not sure about returns
``None`` rather than a guess.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Three-letter to one-letter amino acid codes, for checking a parsed reference
# residue against a fetched protein sequence. 'Ter' is deliberately absent:
# it is a stop, not a residue, and is filtered before this map is consulted.
AA3_TO_AA1 = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C",
    "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
    "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P",
    "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
    # Selenocysteine and pyrrolysine appear rarely but legitimately.
    "Sec": "U", "Pyl": "O",
}

# NM_014630.3(ZNF592):c.3136G>A (p.Gly1046Arg)
# ^transcript   ^gene        ^cdna       ^protein
#
# The accession must be an RNA accession (NM_/NR_ curated, XM_/XR_ predicted).
# ClinVar also uses genomic accessions in the same slot — NC_ for chromosomes
# (including the mitochondrial genome) and NG_ for gene regions — and a handful
# of those carry a p. term. They are excluded deliberately: a chromosome
# accession does not identify a transcript, so there is no single protein to
# resolve it to and no coordinate system the p. position can be trusted in.
# In the 2026-08 release this excludes 10 rows out of 3,567,883 with a protein
# term.
_NAME_RE = re.compile(
    r"^(?P<transcript>[NX][MR]_\d+\.\d+)"
    r"(?:\((?P<gene>[^)]+)\))?"
    r":(?P<cdna>[^ ]+)"
    r"(?:\s+\((?P<protein>p\..+)\))?$"
)

# p.Gly1046Arg — a substitution of one named residue for another.
_MISSENSE_RE = re.compile(
    r"^p\.(?P<ref>[A-Z][a-z]{2})(?P<pos>\d+)(?P<alt>[A-Z][a-z]{2})$"
)


@dataclass(frozen=True)
class ProteinChange:
    """A single-residue substitution in one transcript's coordinate system."""

    transcript: str
    gene: str | None
    ref_aa3: str
    position: int
    alt_aa3: str

    @property
    def ref_aa1(self) -> str | None:
        return AA3_TO_AA1.get(self.ref_aa3)

    @property
    def alt_aa1(self) -> str | None:
        return AA3_TO_AA1.get(self.alt_aa3)


def split_name(name: str) -> dict[str, str | None] | None:
    """Split a ClinVar ``Name`` into its component identifiers.

    Returns ``None`` when the string does not have the expected
    ``transcript(gene):cdna (protein)`` shape — genomic-coordinate names
    (``NC_000017.11:g.43094464G>A``) and cytogenetic descriptions do not, and
    are not errors.
    """
    m = _NAME_RE.match(name.strip())
    if m is None:
        return None
    return {
        "transcript": m.group("transcript"),
        "gene": m.group("gene"),
        "cdna": m.group("cdna"),
        "protein": m.group("protein"),
    }


def parse_missense(name: str) -> ProteinChange | None:
    """Extract a missense substitution, or ``None`` if it is not one.

    Everything that is not an unambiguous single-residue substitution between
    two standard amino acids returns ``None``: synonymous changes, stop-gain,
    frameshift, in-frame indels, and start-loss. A truncating variant is not a
    missense variant, and letting one through would contaminate a burden test
    whose whole premise is that the residue is substituted rather than lost.
    """
    parts = split_name(name)
    if parts is None or not parts["protein"]:
        return None

    m = _MISSENSE_RE.match(parts["protein"])
    if m is None:
        return None

    ref, alt = m.group("ref"), m.group("alt")
    # 'Ter' matches the [A-Z][a-z]{2} shape but is a stop codon, not a residue.
    if ref == "Ter" or alt == "Ter":
        return None
    # A substitution to the same residue is synonymous at the protein level;
    # ClinVar usually writes 'p.Gly1046=' but the redundant form occurs.
    if ref == alt:
        return None
    # Unrecognised three-letter codes: refuse rather than map to None silently
    # downstream, since a bad code means the string was not what we think.
    if ref not in AA3_TO_AA1 or alt not in AA3_TO_AA1:
        return None

    return ProteinChange(
        transcript=parts["transcript"],
        gene=parts["gene"],
        ref_aa3=ref,
        position=int(m.group("pos")),
        alt_aa3=alt,
    )


# ClinVar aggregates submitter assertions into a free-text field with a
# controlled but not entirely tidy vocabulary. Conflicting and 'no
# interpretation' records carry no directional evidence and are dropped rather
# than forced into one side.
_PATHOGENIC_RE = re.compile(r"^(pathogenic|likely pathogenic)", re.I)
_BENIGN_RE = re.compile(r"^(benign|likely benign)", re.I)


def classify_significance(value: str) -> str | None:
    """Reduce ClinVar's significance text to ``'pathogenic'``/``'benign'``.

    Returns ``None`` for VUS, conflicting, drug-response, risk-factor and
    other non-directional assertions. A burden test contrasts pathogenic
    against benign; a variant that is neither is not evidence for either side
    and must not be counted as one.
    """
    text = value.strip()
    if not text:
        return None
    # A leading 'Conflicting' must be checked first: the string
    # 'Conflicting classifications of pathogenicity' contains 'pathogenic'.
    if text.lower().startswith("conflicting"):
        return None
    if _PATHOGENIC_RE.match(text):
        return "pathogenic"
    if _BENIGN_RE.match(text):
        return "benign"
    return None
