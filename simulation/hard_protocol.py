"""Load and hash the locked Hard-split protocol YAML.

The YAML is the scientific lock Omar required: numbers must not change
after the first generation run. ``sha256`` is copied into
``data/hard/version.json`` so a later edit is detectable.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from utils.paths import CONFIGS_DIR, PROJECT_ROOT

DEFAULT_PROTOCOL_PATH: Path = CONFIGS_DIR / "hard_protocol.yaml"


def _relpath(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


@dataclass(frozen=True)
class HardProtocol:
    """In-memory view of ``configs/hard_protocol.yaml``."""

    path: Path
    raw: dict[str, Any]
    sha256: str

    @property
    def protocol_id(self) -> str:
        return str(self.raw["protocol_id"])

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def window_size(self) -> int:
        return int(self.raw["window_size"])

    @property
    def n_pv(self) -> int:
        return int(self.raw["n_pv"])

    @property
    def n_bess(self) -> int:
        return int(self.raw["n_bess"])

    @property
    def n_pv_normal(self) -> int:
        return int(self.raw["n_pv_normal"])

    @property
    def n_bess_normal(self) -> int:
        return int(self.raw["n_bess_normal"])

    @property
    def train_ratio(self) -> float:
        return float(self.raw["split_ratio"][0])

    @property
    def val_ratio(self) -> float:
        return float(self.raw["split_ratio"][1])

    @property
    def noise_mode(self) -> str:
        return str(self.raw["noise"]["mode"])

    def gaussian_sigma(self, system: str) -> float:
        key = "gaussian_sigma_pv" if system == "pv" else "gaussian_sigma_bess"
        return float(self.raw["noise"][key])

    @property
    def multi_fault_fraction(self) -> float:
        return float(self.raw["multi_fault"]["fraction"])

    def pair_for(self, label: str) -> str | None:
        """Return the locked partner label, or None if unpaired."""

        for a, b in self.raw["confusable_pairs"]:
            if a == label:
                return str(b)
            if b == label:
                return str(a)
        return None

    def injector_params(self, label: str) -> dict[str, Any]:
        return dict(self.raw.get("injectors", {}).get(label, {}) or {})

    def to_version_dict(self) -> dict[str, Any]:
        return {
            "protocol_id": self.protocol_id,
            "locked_at": self.raw.get("locked_at"),
            "path": _relpath(self.path),
            "sha256": self.sha256,
        }


def load_hard_protocol(path: Path | None = None) -> HardProtocol:
    """Read the YAML, validate required keys, return a frozen protocol."""

    proto_path = (path or DEFAULT_PROTOCOL_PATH).resolve()
    text = proto_path.read_text(encoding="utf-8")
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Hard protocol must be a mapping: {proto_path}")
    required = (
        "protocol_id",
        "seed",
        "window_size",
        "n_pv",
        "n_bess",
        "noise",
        "confusable_pairs",
        "multi_fault",
        "injectors",
        "split_ratio",
    )
    missing = [k for k in required if k not in raw]
    if missing:
        raise KeyError(f"Hard protocol missing keys {missing}: {proto_path}")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return HardProtocol(path=proto_path, raw=raw, sha256=digest)
