# data-versioning

A small, server free toolkit for versioning datasets and model artifacts by
content. It borrows the central idea from DVC: a piece of data is identified by
the hash of what it contains, not by a filename or a modified time. If two
datasets contain the same samples in the same order, they get the same hash. If
even a single pixel in a single sample changes, the hash changes and the change
is detected.

There is no daemon, no remote, and no cache server. Everything is a pure
function over your data plus a JSON manifest you can commit alongside your code.

## Why this exists

When you train a model you want to be able to answer, months later, exactly
which version of the data produced it. A timestamp does not survive a file copy
and a filename lies the moment someone edits a CSV in place. A content hash does
not lie. This repo gives you three things:

1. A deterministic content hash for arrays, tensors, scalars, strings, and
   nested structures of those.
2. A lineage manifest that records the dataset hash, every per sample hash, and
   parent links so a model version can point back at the dataset it trained on.
3. Change detection that tells you not only whether the data changed but which
   sample positions were modified, added, or removed.

## How the hashing works

Everything is reduced to a deterministic byte stream and fed into SHA-256.
Arrays are copied into a contiguous native byte order layout first, so a
transposed view and a Fortran ordered copy of the same logical array hash the
same. The dtype and shape are folded into the digest, so an array of zeros with
shape (2, 3) does not collide with one of shape (3, 2). Each branch writes a
type tag, so the string "1" and the integer 1 never collide.

A dataset hash is built by hashing every sample and then folding the ordered
list of sample digests into one final digest. Order is part of the identity: the
same samples in a different order are a different version, which matches how a
training split is actually consumed.

## Quick start

```python
import numpy as np
from src import build_manifest, diff_manifests, save_manifest, load_manifest

# build a manifest for the first version of a dataset
train_v1 = [np.random.default_rng(0).standard_normal((3, 3)) for _ in range(100)]
m1 = build_manifest(train_v1, name="train_v1", metadata={"split": "train"})
save_manifest(m1, "manifests/train_v1.json")

print(m1.dataset_hash)   # one hash for the whole dataset
print(m1.num_samples)    # 100

# later, after editing the data, build a new manifest and compare
m2 = build_manifest(updated_data, name="train_v2")
diff = diff_manifests(m1, m2)
print(diff.summary())            # for example "changed: 1 modified"
print(diff.modified_indices)     # exact positions that changed
```

## Lineage

A manifest carries a `parents` mapping. A model manifest can store the dataset
hash it trained on, which lets you walk a chain of artifacts back to the raw
data they came from.

```python
from src import Manifest

data = build_manifest(train_v1, name="train_v1")
model = Manifest(
    name="model_v1",
    dataset_hash="sha256-of-the-weights",
    parents={"trained_on": data.dataset_hash},
)
```

## Layout

```
src/
  hashing.py    content hashing for arrays, tensors, scalars, and nests
  manifest.py   the Manifest dataclass plus build, save, and load
  diff.py       position based change detection between two manifests
tests/
  test_hashing.py
  test_manifest.py
  test_diff.py
```

## Running the tests

```
python -m pytest tests/ -q
```

The suite uses tiny synthetic tensors and numpy arrays, so it runs on CPU in a
second or two with no downloads. The tests check real properties: identical data
gives an identical hash, changing one sample changes the hash and is located by
index, array hashing is invariant to memory layout but sensitive to shape and
dtype, and a manifest survives a round trip through disk with its lineage
intact.

## Notes

The hashes here identify content for versioning and change detection. SHA-256 is
used because collisions are not a practical concern for this purpose, not as a
security boundary against an adversary crafting inputs.
