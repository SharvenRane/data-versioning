"""Lineage manifest for datasets and model artifacts.

A manifest is a small JSON document that records, for one named version of a
dataset, the hash of the whole dataset plus the hash of every individual
sample. Keeping per sample hashes lets us answer "which exact samples changed"
later, not just "did anything change".

The manifest also carries a lineage section so a model version can point back
at the dataset version it was trained on, which is the part that makes a chain
of artifacts reproducible.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union

from .hashing import hash_dataset, hash_sample

MANIFEST_VERSION = 1


@dataclass
class Manifest:
    """A versioned record of a dataset and its lineage.

    Attributes:
        name: a human readable name for this artifact, for example "train_v1".
        dataset_hash: the single content hash of the whole dataset.
        sample_hashes: ordered list of per sample content hashes.
        num_samples: number of samples, kept for quick inspection.
        created_at: unix timestamp of when the manifest was built.
        parents: lineage links, for example the dataset version a model came
            from. Each entry maps a role name to a hash.
        metadata: free form extra fields a caller wants to record.
    """

    name: str
    dataset_hash: str
    sample_hashes: List[str] = field(default_factory=list)
    num_samples: int = 0
    created_at: float = field(default_factory=lambda: time.time())
    parents: Dict[str, str] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    manifest_version: int = MANIFEST_VERSION

    def to_dict(self) -> Dict[str, Any]:
        """Return a plain dict ready for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Manifest":
        """Rebuild a Manifest from a dict produced by to_dict."""
        known = {
            "name",
            "dataset_hash",
            "sample_hashes",
            "num_samples",
            "created_at",
            "parents",
            "metadata",
            "manifest_version",
        }
        filtered = {k: v for k, v in payload.items() if k in known}
        return cls(**filtered)

    def to_json(self, indent: int = 2) -> str:
        """Serialize to a JSON string with sorted keys for stable diffs."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


def build_manifest(
    samples: Iterable[Any],
    name: str,
    parents: Optional[Mapping[str, str]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Manifest:
    """Build a manifest for a dataset given an iterable of samples.

    Every sample is hashed once. The per sample hashes are kept and also folded
    into a single dataset hash, so the same samples in the same order always
    produce the same manifest hashes.
    """
    sample_hashes = [hash_sample(s) for s in samples]
    dataset_hash = hash_dataset_from_sample_hashes(sample_hashes)
    return Manifest(
        name=name,
        dataset_hash=dataset_hash,
        sample_hashes=sample_hashes,
        num_samples=len(sample_hashes),
        parents=dict(parents) if parents else {},
        metadata=dict(metadata) if metadata else {},
    )


def hash_dataset_from_sample_hashes(sample_hashes: List[str]) -> str:
    """Fold an ordered list of per sample hashes into the dataset hash.

    This reuses the same folding rule as hash_dataset so a manifest built here
    and a one shot hash_dataset call agree exactly.
    """
    # Import locally to keep the public surface in hashing.py while avoiding a
    # second pass over the raw samples.
    from .hashing import _combine_digests

    return _combine_digests(sample_hashes)


def save_manifest(manifest: Manifest, path: Union[str, Path]) -> Path:
    """Write a manifest to disk as JSON and return the path written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.to_json(), encoding="utf-8")
    return path


def load_manifest(path: Union[str, Path]) -> Manifest:
    """Read a manifest back from a JSON file on disk."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    return Manifest.from_dict(payload)
