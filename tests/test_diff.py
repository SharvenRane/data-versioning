"""Behavior tests for change detection between manifests."""

import numpy as np

from src.diff import detect_changes, diff_manifests
from src.manifest import build_manifest


def _dataset(seed: int = 0, n: int = 6):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((3, 3)).astype("float32") for _ in range(n)]


def test_no_change_when_data_is_identical():
    old = build_manifest(_dataset(seed=5), name="v1")
    new = build_manifest(_dataset(seed=5), name="v2")
    diff = diff_manifests(old, new)
    assert diff.changed is False
    assert diff.num_changed_samples == 0
    assert detect_changes(old, new) is False
    assert "no change" in diff.summary()


def test_single_sample_change_is_detected_and_located():
    base = _dataset(seed=8)
    old = build_manifest(base, name="v1")

    mutated = list(base)
    arr = mutated[2].copy()
    arr[0, 0] += 1.0
    mutated[2] = arr
    new = build_manifest(mutated, name="v2")

    assert detect_changes(old, new) is True
    diff = diff_manifests(old, new)
    assert diff.changed is True
    assert diff.modified_indices == [2]
    assert diff.added_indices == []
    assert diff.removed_indices == []
    assert diff.num_changed_samples == 1


def test_added_samples_are_detected():
    base = _dataset(seed=9, n=4)
    old = build_manifest(base, name="v1")
    extended = base + _dataset(seed=99, n=2)
    new = build_manifest(extended, name="v2")

    diff = diff_manifests(old, new)
    assert diff.changed is True
    assert diff.added_indices == [4, 5]
    assert diff.modified_indices == []
    assert diff.removed_indices == []


def test_removed_samples_are_detected():
    base = _dataset(seed=10, n=5)
    old = build_manifest(base, name="v1")
    new = build_manifest(base[:3], name="v2")

    diff = diff_manifests(old, new)
    assert diff.changed is True
    assert diff.removed_indices == [3, 4]
    assert diff.modified_indices == []
    assert diff.added_indices == []


def test_summary_mentions_each_change_kind():
    base = _dataset(seed=12, n=4)
    old = build_manifest(base, name="v1")

    mutated = list(base)
    arr = mutated[0].copy()
    arr[0, 0] += 5.0
    mutated[0] = arr
    mutated = mutated + _dataset(seed=77, n=1)  # one added
    new = build_manifest(mutated, name="v2")

    diff = diff_manifests(old, new)
    text = diff.summary()
    assert "modified" in text
    assert "added" in text
