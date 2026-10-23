"""Portable PCD/GT I/O and a pickle-free, point-order-preserving cache."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_pcd(path):
    """Read ASCII and uncompressed binary PCD, preserving original point order."""
    header = {}
    with open(path, "rb") as f:
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"Missing PCD DATA header: {path}")
            words = line.decode("ascii").strip().split()
            if not words or words[0].startswith("#"):
                continue
            header[words[0]] = words[1:]
            if words[0] == "DATA":
                break
        fields = header["FIELDS"]
        count = list(map(int, header.get("COUNT", ["1"] * len(fields))))
        mode = header["DATA"][0]
        if mode == "ascii":
            values = np.loadtxt(f, ndmin=2)
            offsets = np.cumsum([0] + count[:-1])
            xyz = values[:, [offsets[fields.index(a)] for a in "xyz"]]
        elif mode == "binary":
            types = {"F": "f", "I": "i", "U": "u"}
            dtype = np.dtype([(name, "<" + types[t] + s, (c,))
                              for name, t, s, c in zip(fields, header["TYPE"], header["SIZE"], count)])
            values = np.frombuffer(f.read(), dtype=dtype)
            xyz = np.column_stack([values[a][:, 0] for a in "xyz"])
        else:
            raise ValueError("binary_compressed PCD requires conversion with Open3D")
    expected = int(header.get("POINTS", [len(xyz)])[0])
    if len(xyz) != expected:
        raise ValueError(f"PCD point count mismatch: {path}")
    if xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError(f"Invalid PCD coordinates: {path}")
    return np.asarray(xyz, dtype=np.float64)


def is_normal(name, dataset):
    return ("positive" if dataset == "asn" else "good") in name.lower()


def read_gt(root, category, name, dataset):
    subdir = "GT" if dataset == "asn" else "gt"
    path = Path(root) / category / subdir / f"{name}.txt"
    values = np.loadtxt(path, delimiter="," if dataset == "asn" else None, ndmin=2)
    if values.shape[1] != 4 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite x,y,z,label rows in {path}")
    labels = values[:, -1]
    if not np.isin(labels, [0, 1]).all():
        raise ValueError(f"Nonbinary ground truth: {path}")
    return values[:, :3], labels.astype(np.int8)


@dataclass
class ScoreCache:
    xyz: np.ndarray
    ends: np.ndarray
    names: np.ndarray
    labels: np.ndarray
    casl: np.ndarray | None = None
    gt: np.ndarray | None = None

    def validate(self):
        n = len(self.names)
        if self.xyz.ndim != 2 or self.xyz.shape[1] != 3 or not np.isfinite(self.xyz).all():
            raise ValueError("Invalid cache coordinates")
        if n == 0 or self.ends.shape != (n,) or self.labels.shape != (n,):
            raise ValueError("Cache sample arrays disagree")
        if len(set(map(str, self.names))) != n:
            raise ValueError("Duplicate sample names in cache")
        if not np.issubdtype(self.ends.dtype, np.integer):
            raise ValueError("Cache split indices must be integers")
        if np.any(np.diff(np.r_[0, self.ends]) < 3) or self.ends[-1] != len(self.xyz):
            raise ValueError("Invalid point splits")
        if not np.isin(self.labels, [0, 1]).all():
            raise ValueError("Object labels must be binary")
        for name, value in [("CASL", self.casl), ("GT", self.gt)]:
            if value is not None and (value.shape != (len(self.xyz),) or not np.isfinite(value).all()):
                raise ValueError(f"{name} point count or values invalid; refusing truncation")
        if self.gt is not None and not np.isin(self.gt, [0, 1]).all():
            raise ValueError("Point labels must be binary")
        return self

    def slices(self):
        start = 0
        for end in self.ends:
            yield slice(start, int(end))
            start = int(end)

    def save(self, path):
        self.validate()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = dict(xyz=self.xyz, ends=self.ends, names=self.names.astype(str), labels=self.labels)
        if self.casl is not None:
            fields["casl"] = self.casl
        if self.gt is not None:
            fields["gt"] = self.gt
        np.savez_compressed(path, **fields)


def load_cache(path):
    with np.load(path, allow_pickle=False) as d:
        return ScoreCache(d["xyz"], d["ends"], d["names"], d["labels"],
                          d["casl"] if "casl" in d else None,
                          d["gt"] if "gt" in d else None).validate()


def attach_gt(cache, root, category, dataset):
    from .symmetry import normalize
    masks = []
    for name, label, section in zip(cache.names, cache.labels, cache.slices()):
        if bool(label) == is_normal(str(name), dataset):
            raise ValueError(f"Object label/name disagree: {name}")
        if label == 0:
            masks.append(np.zeros(section.stop - section.start, dtype=np.int8))
        else:
            xyz, gt = read_gt(root, category, str(name), dataset)
            if len(gt) != section.stop - section.start:
                raise ValueError(f"GT length mismatch: {name}; refusing truncation")
            # CASL ASN uses GT row coordinates; Real3D GT is in test PCD order.
            if not np.allclose(normalize(xyz), cache.xyz[section], atol=2e-5, rtol=2e-5):
                raise ValueError(f"GT coordinate order mismatch: {name}")
            masks.append(gt)
    cache.gt = np.concatenate(masks)
    return cache.validate()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
