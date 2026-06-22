"""Behavior tests for manifest build, save, load, and lineage."""

import numpy as np

from src.hashing import hash_dataset
from src.manifest import Manifest, build_manifest, load_manifest, save_manifest


def _dataset(seed: int = 0, n: int = 6):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((3, 3)).astype("float32") for _ in range(n)]


def test_manifest_records_dataset_and_sample_hashes():
    data = _dataset(seed=1)
    m = build_manifest(data, name="train_v1")
    assert m.name == "train_v1"
    assert m.num_samples == len(data)
    assert len(m.sample_hashes) == len(data)
    # the manifest dataset hash agrees with the one shot hasher
    assert m.dataset_hash == hash_dataset(data)


def test_identical_data_gives_identical_manifest_hash():
    a = build_manifest(_dataset(seed=2), name="a")
    b = build_manifest(_dataset(seed=2), name="b")
    # names differ but the content hash must match
    assert a.dataset_hash == b.dataset_hash
    assert a.sample_hashes == b.sample_hashes


def test_manifest_roundtrips_through_disk(tmp_path):
    m = build_manifest(
        _dataset(seed=3),
        name="train_v1",
        parents={"raw": "deadbeef"},
        metadata={"source": "synthetic", "split": "train"},
    )
    path = save_manifest(m, tmp_path / "manifests" / "train_v1.json")
    assert path.exists()

    loaded = load_manifest(path)
    assert loaded.name == m.name
    assert loaded.dataset_hash == m.dataset_hash
    assert loaded.sample_hashes == m.sample_hashes
    assert loaded.parents == {"raw": "deadbeef"}
    assert loaded.metadata["split"] == "train"


def test_lineage_parent_links_are_preserved():
    data_manifest = build_manifest(_dataset(seed=4), name="train_v1")
    # a model manifest points back at the dataset version it trained on
    model_manifest = Manifest(
        name="model_v1",
        dataset_hash="modelweights123",
        parents={"trained_on": data_manifest.dataset_hash},
    )
    assert model_manifest.parents["trained_on"] == data_manifest.dataset_hash


def test_from_dict_ignores_unknown_fields():
    payload = {
        "name": "x",
        "dataset_hash": "abc",
        "sample_hashes": ["a", "b"],
        "num_samples": 2,
        "surprise_field": "ignored",
    }
    m = Manifest.from_dict(payload)
    assert m.name == "x"
    assert m.num_samples == 2
