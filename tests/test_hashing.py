"""Behavior tests for the content hashing layer."""

import numpy as np
import torch

from src.hashing import hash_array, hash_bytes, hash_dataset, hash_sample


def _synthetic_dataset(seed: int = 0, n: int = 8):
    """A small synthetic dataset of (image tensor, integer label) pairs."""
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(n):
        img = torch.from_numpy(rng.standard_normal((1, 8, 8)).astype("float32"))
        label = int(i % 3)
        samples.append((img, label))
    return samples


def test_hash_bytes_is_deterministic():
    assert hash_bytes(b"abc") == hash_bytes(b"abc")
    assert hash_bytes(b"abc") != hash_bytes(b"abd")
    # known SHA-256 of "abc"
    assert hash_bytes(b"abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_hash_bytes_rejects_non_bytes():
    import pytest

    with pytest.raises(TypeError):
        hash_bytes("abc")  # type: ignore[arg-type]


def test_identical_arrays_hash_identically():
    a = np.arange(12, dtype="float32").reshape(3, 4)
    b = np.arange(12, dtype="float32").reshape(3, 4)
    assert hash_array(a) == hash_array(b)


def test_array_hash_is_layout_invariant():
    base = np.arange(12, dtype="float32").reshape(3, 4)
    # a non contiguous transposed view with the same logical content
    view = base.T.T
    fortran = np.asfortranarray(base)
    assert hash_array(base) == hash_array(view)
    assert hash_array(base) == hash_array(fortran)


def test_array_hash_depends_on_shape():
    flat = np.zeros(6, dtype="float32")
    square = np.zeros((2, 3), dtype="float32")
    assert hash_array(flat) != hash_array(square)


def test_array_hash_depends_on_dtype():
    a = np.zeros(4, dtype="float32")
    b = np.zeros(4, dtype="float64")
    assert hash_array(a) != hash_array(b)


def test_torch_and_numpy_agree():
    arr = np.arange(6, dtype="float32").reshape(2, 3)
    tensor = torch.from_numpy(arr.copy())
    assert hash_array(arr) == hash_array(tensor)


def test_hash_sample_handles_nested_structures():
    img = torch.zeros((1, 4, 4))
    s1 = (img, 2)
    s2 = (img.clone(), 2)
    assert hash_sample(s1) == hash_sample(s2)
    # change the label only
    assert hash_sample((img, 2)) != hash_sample((img, 3))


def test_hash_sample_separates_types():
    # the string "1" must not collide with the integer 1
    assert hash_sample("1") != hash_sample(1)
    # True must not collide with 1 either
    assert hash_sample(True) != hash_sample(1)


def test_identical_dataset_gives_identical_hash():
    a = _synthetic_dataset(seed=42)
    b = _synthetic_dataset(seed=42)
    assert hash_dataset(a) == hash_dataset(b)


def test_changing_one_sample_changes_dataset_hash():
    base = _synthetic_dataset(seed=7)
    h_before = hash_dataset(base)

    mutated = list(base)
    img, label = mutated[3]
    img = img.clone()
    img[0, 0, 0] += 1.0  # flip a single pixel in one sample
    mutated[3] = (img, label)

    assert hash_dataset(mutated) != h_before


def test_dataset_hash_is_order_sensitive():
    base = _synthetic_dataset(seed=11, n=5)
    reordered = list(reversed(base))
    assert hash_dataset(base) != hash_dataset(reordered)
