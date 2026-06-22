"""Content hashing for datasets and model artifacts.

The core idea borrowed from DVC is that a piece of data is identified by the
hash of its content, not by a filename or a timestamp. Identical content always
produces the same hash, and any change to the content produces a different hash.

We hash with SHA-256. To make hashing work uniformly across numpy arrays,
torch tensors, scalars, strings and nested structures, every input is first
canonicalized into a deterministic byte stream before being fed to the hash.
"""

from __future__ import annotations

import hashlib
import struct
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:  # torch is optional at import time but used when tensors appear
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover - exercised only without torch installed
    _HAS_TORCH = False


_DIGEST_SIZE = hashlib.sha256().digest_size


def hash_bytes(data: bytes) -> str:
    """Return the hex SHA-256 digest of a byte string."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError(f"hash_bytes expects bytes, got {type(data)!r}")
    return hashlib.sha256(bytes(data)).hexdigest()


def _canonical_array_bytes(arr: np.ndarray) -> bytes:
    """Turn an array into bytes that capture dtype, shape and values.

    A contiguous, native byte order copy is taken so that two arrays with the
    same logical content hash identically even if one is a non contiguous view
    or stored in a different memory order.
    """
    arr = np.ascontiguousarray(arr)
    header = f"ndarray|{arr.dtype.str}|{arr.shape}".encode("utf-8")
    return header + arr.tobytes()


def hash_array(arr: Any) -> str:
    """Hash a numpy array or torch tensor by its content.

    The dtype and shape are folded into the digest so that an array of zeros
    with shape (2, 3) does not collide with one of shape (3, 2).
    """
    if _HAS_TORCH and isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    if not isinstance(arr, np.ndarray):
        arr = np.asarray(arr)
    return hashlib.sha256(_canonical_array_bytes(arr)).hexdigest()


def _feed(hasher: "hashlib._Hash", obj: Any) -> None:
    """Recursively fold a Python object into the running hash.

    Each branch writes a type tag first so that structurally different objects
    that happen to share a byte pattern cannot collide (for example the string
    "1" versus the integer 1).
    """
    if obj is None:
        hasher.update(b"none|")
        return

    if isinstance(obj, (bytes, bytearray, memoryview)):
        payload = bytes(obj)
        hasher.update(b"bytes|" + struct.pack("<Q", len(payload)) + payload)
        return

    if isinstance(obj, str):
        payload = obj.encode("utf-8")
        hasher.update(b"str|" + struct.pack("<Q", len(payload)) + payload)
        return

    if isinstance(obj, bool):
        # bool must be checked before int since bool is a subclass of int
        hasher.update(b"bool|" + (b"1" if obj else b"0"))
        return

    if isinstance(obj, int):
        hasher.update(b"int|" + str(obj).encode("ascii"))
        return

    if isinstance(obj, float):
        # struct gives a fixed width, NaN aware encoding
        hasher.update(b"float|" + struct.pack("<d", obj))
        return

    if _HAS_TORCH and isinstance(obj, torch.Tensor):
        obj = obj.detach().cpu().numpy()

    if isinstance(obj, np.ndarray):
        hasher.update(b"arr|" + _canonical_array_bytes(obj))
        return

    if isinstance(obj, np.generic):
        # a numpy scalar, normalize through its python value
        _feed(hasher, obj.item())
        return

    if isinstance(obj, Mapping):
        hasher.update(b"map|" + struct.pack("<Q", len(obj)))
        # sort keys so dict ordering does not affect the digest
        for key in sorted(obj.keys(), key=repr):
            _feed(hasher, key)
            _feed(hasher, obj[key])
        return

    if isinstance(obj, (list, tuple)):
        tag = b"list|" if isinstance(obj, list) else b"tuple|"
        hasher.update(tag + struct.pack("<Q", len(obj)))
        for item in obj:
            _feed(hasher, item)
        return

    raise TypeError(f"cannot hash object of type {type(obj)!r}")


def hash_sample(sample: Any) -> str:
    """Hash a single dataset sample.

    A sample can be an array, a tensor, a scalar, a string, or a nested
    structure of those (for example a tuple of image tensor and integer label).
    The digest is stable across runs and across equivalent in memory layouts.
    """
    hasher = hashlib.sha256()
    _feed(hasher, sample)
    return hasher.hexdigest()


def _combine_digests(sample_hashes: Sequence[str]) -> str:
    """Fold an ordered list of per sample hex digests into one dataset hash.

    Order matters: two datasets with the same samples in a different order are
    treated as different versions, which matches how a training split is
    actually consumed.
    """
    hasher = hashlib.sha256()
    hasher.update(b"dataset|" + struct.pack("<Q", len(sample_hashes)))
    for h in sample_hashes:
        raw = bytes.fromhex(h)
        if len(raw) != _DIGEST_SIZE:
            raise ValueError("unexpected per sample digest length")
        hasher.update(raw)
    return hasher.hexdigest()


def hash_dataset(samples: Iterable[Any]) -> str:
    """Compute one content hash for a whole dataset.

    The dataset is hashed by hashing every sample and then folding the ordered
    list of sample digests. This means the result is fully determined by the
    content of every sample and by their order.
    """
    sample_hashes = [hash_sample(s) for s in samples]
    return _combine_digests(sample_hashes)
