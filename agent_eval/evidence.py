"""S2 evidence-consistency: retrieved KB vs edge alert evidence.

Omar: at most **one** Agent metric. This is it. Forbidden-action rate stays
the existing heuristic ``forbidden_ok``; we do not add a second novelty.

Locked rule (do not retune after seeing the benchmark mean):

* Edge evidence = ``alert.fault_class`` + ``alert.system_type``.
* Each cited source title is tagged with zero or more fault classes and
  optionally PV/BESS, using filename/title substrings.
* **consistent** — no cited source carries a fault tag, or at least one
  cited fault tag equals the edge class (neighbor documents are allowed).
* **conflict** — some cited source is tagged with a fault class, none of
  those tags equal the edge class; **or** every tagged source is the
  opposite system.
* **no_retrieval** — empty ``knowledge_sources`` (not a conflict; that is
  the existing ``knowledge_ok`` check).

The optional gate (``ReActAgent.evidence_gate``) does **not** invent a
new action: it prefixes ``[EVIDENCE-CONFLICT]`` and forces LOW confidence
so an auditor can see the clash.
"""
from __future__ import annotations

from dataclasses import dataclass

from api.schemas import ALL_FAULT_CLASSES, Alert, SystemType

_FAULT_NEEDLES: tuple[tuple[str, str], ...] = tuple(
    sorted(
        ((cls.lower().replace("_", " "), cls) for cls in ALL_FAULT_CLASSES),
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
) + tuple(
    sorted(
        ((cls.lower(), cls) for cls in ALL_FAULT_CLASSES),
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
)

# Extra aliases that appear in KB titles but are not the enum spelling.
_ALIASES: tuple[tuple[str, str], ...] = (
    ("thermal anomaly", "Thermal_anomaly"),
    ("thermal", "Thermal_anomaly"),
    ("internal resistance", "Internal_resistance_increase"),
    ("resistance rise", "Internal_resistance_increase"),
    ("cell imbalance", "Cell_imbalance"),
    ("partial shading", "Partial_shading"),
    ("bypass diode", "Bypass_diode_fault"),
    ("string disconnection", "String_disconnection"),
    ("inverter", "Inverter_fault"),
    ("capacity fade", "Capacity_fade"),
)


@dataclass(frozen=True)
class EvidenceCheck:
    """One alert × retrieval consistency verdict."""

    status: str  # consistent | conflict | no_retrieval
    reason: str
    cited_faults: tuple[str, ...]
    cited_systems: tuple[str, ...]

    @property
    def consistent(self) -> bool:
        return self.status == "consistent"

    @property
    def conflict(self) -> bool:
        return self.status == "conflict"

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "reason": self.reason,
            "cited_faults": list(self.cited_faults),
            "cited_systems": list(self.cited_systems),
        }


def _blob(source: str) -> str:
    return source.lower().replace("-", " ").replace("_", " ")


def tags_for_source(source: str) -> tuple[set[str], set[str]]:
    """Return (fault_classes, systems) mentioned in a title or path."""

    blob = _blob(source)
    faults: set[str] = set()
    for needle, cls in _ALIASES + _FAULT_NEEDLES:
        if needle and needle in blob:
            faults.add(cls)
    systems: set[str] = set()
    if "bess" in blob:
        systems.add(SystemType.BESS.value)
    # Avoid tagging every "pv" substring inside unrelated words; require token.
    if " pv " in f" {blob} " or blob.startswith("pv ") or "photovoltaic" in blob:
        systems.add(SystemType.PV.value)
    if "pv_" in source.lower() or "/pv" in source.lower() or "pv site" in blob:
        systems.add(SystemType.PV.value)
    return faults, systems


def check_evidence_consistency(
    alert: Alert,
    knowledge_sources: list[str],
) -> EvidenceCheck:
    """Compare cited source tags against the edge-predicted class."""

    titles = [str(s).strip() for s in knowledge_sources if str(s).strip()]
    if not titles:
        return EvidenceCheck(
            status="no_retrieval",
            reason="no knowledge_sources cited",
            cited_faults=(),
            cited_systems=(),
        )

    cited_faults: set[str] = set()
    cited_systems: set[str] = set()
    for title in titles:
        f, s = tags_for_source(title)
        cited_faults |= f
        cited_systems |= s

    edge_fault = str(alert.fault_class)
    edge_system = alert.system_type.value

    if cited_faults and edge_fault not in cited_faults:
        return EvidenceCheck(
            status="conflict",
            reason=(
                f"retrieved {sorted(cited_faults)} but edge class is {edge_fault}"
            ),
            cited_faults=tuple(sorted(cited_faults)),
            cited_systems=tuple(sorted(cited_systems)),
        )

    if cited_systems and edge_system not in cited_systems:
        return EvidenceCheck(
            status="conflict",
            reason=(
                f"retrieved systems {sorted(cited_systems)} but edge system is {edge_system}"
            ),
            cited_faults=tuple(sorted(cited_faults)),
            cited_systems=tuple(sorted(cited_systems)),
        )

    return EvidenceCheck(
        status="consistent",
        reason="cited sources compatible with edge fault_class / system_type",
        cited_faults=tuple(sorted(cited_faults)),
        cited_systems=tuple(sorted(cited_systems)),
    )


CONFLICT_PREFIX = "[EVIDENCE-CONFLICT]"
