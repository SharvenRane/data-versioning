"""Reproducible dataset and model versioning toolkit."""

from .hashing import (
    hash_bytes,
    hash_array,
    hash_sample,
    hash_dataset,
)
from .manifest import (
    Manifest,
    build_manifest,
    save_manifest,
    load_manifest,
)
from .diff import (
    ManifestDiff,
    diff_manifests,
    detect_changes,
)

__all__ = [
    "hash_bytes",
    "hash_array",
    "hash_sample",
    "hash_dataset",
    "Manifest",
    "build_manifest",
    "save_manifest",
    "load_manifest",
    "ManifestDiff",
    "diff_manifests",
    "detect_changes",
]
