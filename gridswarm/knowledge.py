"""What one bot believes about objects, built from its own and others' reports.

Each bot keeps only the *latest* report from each source about each object.
The status comes from a vote among those reports:

* positives that agree on a location (within ``tolerance`` cells) support it
* negatives ("I looked at that cell and it isn't there") and positives that
  put it somewhere else count against it
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from .geometry import Cell, chebyshev


class Status(Enum):
    UNKNOWN = "unknown"
    REPORTED = "reported"      # one other bot says so, nobody disagrees
    CONFIRMED = "confirmed"    # I saw it, or a majority of >= 2 bots agree
    DISPUTED = "disputed"      # conflicting reports, no majority of 2 or more yet
    REJECTED = "rejected"      # a majority of 2 or more says it is not there


@dataclass(frozen=True)
class Report:
    object_id: str
    source: str
    present: bool
    cell: Cell          # where it was seen, or the cell that was checked and found empty
    tick: int


@dataclass(frozen=True)
class ObjectBelief:
    object_id: str
    status: Status
    cell: Optional[Cell]
    supporters: tuple[str, ...] = ()
    opponents: tuple[str, ...] = ()

    @property
    def sources(self) -> tuple[str, ...]:
        return self.supporters + self.opponents


class KnowledgeBase:
    def __init__(self, owner: str, tolerance: int = 1):
        self.owner = owner
        self.tolerance = tolerance
        self._reports: dict[str, dict[str, Report]] = {}

    def add(self, report: Report) -> bool:
        """Store a report if it is newer than what we have from that source. Returns True if stored."""
        per_obj = self._reports.setdefault(report.object_id, {})
        old = per_obj.get(report.source)
        if old is not None and old.tick > report.tick:
            return False
        per_obj[report.source] = report
        return True

    def latest(self, object_id: str, source: str) -> Optional[Report]:
        return self._reports.get(object_id, {}).get(source)

    def reports(self, object_id: str) -> list[Report]:
        return list(self._reports.get(object_id, {}).values())

    def known_objects(self) -> list[str]:
        return sorted(self._reports)

    def belief(self, object_id: str) -> ObjectBelief:
        reps = self.reports(object_id)
        if not reps:
            return ObjectBelief(object_id, Status.UNKNOWN, None)

        pos = [r for r in reps if r.present]
        neg = [r for r in reps if not r.present]
        tol = self.tolerance

        if not pos:
            return ObjectBelief(object_id, Status.REJECTED, None,
                                opponents=tuple(sorted(r.source for r in neg)))

        # Consensus location: the positive with the most agreeing positives.
        # Ties go to my own sighting, then to the most recent one.
        def score(r: Report):
            support = sum(chebyshev(r.cell, o.cell) <= tol for o in pos)
            return (support, r.source == self.owner, r.tick)

        anchor = max(pos, key=score)
        cell = anchor.cell
        support = [r for r in pos if chebyshev(r.cell, cell) <= tol]
        against = [r for r in pos if chebyshev(r.cell, cell) > tol]
        against += [r for r in neg if chebyshev(r.cell, cell) <= tol]

        sup = tuple(sorted(r.source for r in support))
        opp = tuple(sorted(r.source for r in against))
        n_for, n_against = len(sup), len(opp)

        if n_against == 0:
            status = Status.CONFIRMED if (self.owner in sup or n_for >= 2) else Status.REPORTED
        elif n_for >= 2 and n_for > n_against:
            status = Status.CONFIRMED
        elif n_against >= 2 and n_against > n_for:
            status = Status.REJECTED
        else:
            status = Status.DISPUTED
        return ObjectBelief(object_id, status, cell, sup, opp)
