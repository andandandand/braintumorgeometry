"""Package selected 2D views and scores for private offline inspection."""
from pathlib import Path
import base64
import json

import numpy as np
from cv.plate import exemplars


def encode(raw):
    a = np.frombuffer(base64.b64decode(raw), dtype=np.uint8)
    start = np.flatnonzero(np.r_[True, a[1:] != a[:-1]])
    sizes = np.diff(np.r_[start, len(a)])
    if max(sizes) >= 65536:
        raise ValueError("Section exceeds the two-byte run size")
    triplets = np.stack([a[start], sizes % 256, sizes // 256], axis=-1).astype("u1")
    if not np.array_equal(a, np.repeat(triplets[:, 0], triplets[:, 1]+256*triplets[:, 2].astype(int))):
        raise ValueError("Section did not round-trip")
    return base64.b64encode(triplets).decode("ascii")


def build(folder):
    aggregate = json.loads((folder/"aggregate.json").read_text())
    rows = json.loads((folder/"analysis.json").read_text())
    for row in rows:
        images = row["images"]
        images["planes"] = {k:encode(v) for k,v in images["planes"].items()}
        images["projection"] = encode(images["projection"])
        images["heat"] = {k: [encode(h) for h in values] for k,values in images["heat"].items()}
    payload = json.dumps(dict(rows=rows, stats=aggregate, first=exemplars(rows)[0][0]),
                         separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("cases.template.html").read_text()
    if template.count("__CASE_PAYLOAD__") != 1 or "<" in payload:
        raise ValueError("Invalid template or payload")
    (folder/"geometry-atlas.html").write_text(template.replace("__CASE_PAYLOAD__", payload))


if __name__ == "__main__":
    build(Path("/out/cases"))
