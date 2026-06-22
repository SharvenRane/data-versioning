"""Change detection between two dataset manifests.

Given an old manifest and a new one, we want to answer two questions:

1. Did the dataset change at all? That is a single comparison of the two
   dataset hashes.
2. If it changed, which sample positions were added, removed, or modified?
   That is a position by position comparison of the per sample hashes.

Position based comparison matches how training splits are indexed. A sample at
index i in the new manifest is "modified" when index i exists in both manifests
but its content hash differs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .manifest import Manifest


@dataclass
class ManifestDiff:
    """The result of comparing two manifests.

    Attributes:
        changed: True when the two dataset hashes differ.
        modified_indices: indices present in both manifests whose sample hash
            differs between old and new.
        added_indices: indices present only in the new manifest because it has
            more samples.
        removed_indices: indices present only in the old manifest because it has
            fewer samples now.
        old_hash: dataset hash of the old manifest.
        new_hash: dataset hash of the new manifest.
    """

    changed: bool
    modified_indices: List[int] = field(default_factory=list)
    added_indices: List[int] = field(default_factory=list)
    removed_indices: List[int] = field(default_factory=list)
    old_hash: str = ""
    new_hash: str = ""

    @property
    def num_changed_samples(self) -> int:
        """Total count of samples that were modified, added, or removed."""
        return (
            len(self.modified_indices)
            + len(self.added_indices)
            + len(self.removed_indices)
        )

    def summary(self) -> str:
        """Return a short human readable description of the diff."""
        if not self.changed:
            return "no change: dataset hashes match"
        parts = []
        if self.modified_indices:
            parts.append(f"{len(self.modified_indices)} modified")
        if self.added_indices:
            parts.append(f"{len(self.added_indices)} added")
        if self.removed_indices:
            parts.append(f"{len(self.removed_indices)} removed")
        detail = ", ".join(parts) if parts else "dataset hash differs"
        return f"changed: {detail}"


def diff_manifests(old: Manifest, new: Manifest) -> ManifestDiff:
    """Compute a position based diff between two manifests."""
    old_hashes = old.sample_hashes
    new_hashes = new.sample_hashes

    changed = old.dataset_hash != new.dataset_hash

    common = min(len(old_hashes), len(new_hashes))
    modified = [i for i in range(common) if old_hashes[i] != new_hashes[i]]

    added = list(range(len(old_hashes), len(new_hashes)))
    removed = list(range(len(new_hashes), len(old_hashes)))

    return ManifestDiff(
        changed=changed,
        modified_indices=modified,
        added_indices=added,
        removed_indices=removed,
        old_hash=old.dataset_hash,
        new_hash=new.dataset_hash,
    )


def detect_changes(old: Manifest, new: Manifest) -> bool:
    """Return True when the new dataset differs from the old one.

    This is the fast path that only compares the two dataset hashes and does
    not need the per sample lists.
    """
    return old.dataset_hash != new.dataset_hash
