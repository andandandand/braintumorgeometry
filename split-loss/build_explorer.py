"""Embed the experimental fields and per-box contributions in the slice viewer."""
import base64
import json
from pathlib import Path

import numpy as np


def pack(field):
    """Run-length encode binary x intervals, [start, stop), per z-y row."""
    changes = np.diff((field >= .5).astype(np.int8),axis=-1,prepend=0,append=0)
    z,y,lo = np.nonzero(changes>0)
    z2,y2,hi = np.nonzero(changes<0)
    assert np.array_equal(z,z2) and np.array_equal(y,y2)
    raw = np.stack((z,y,lo,hi),axis=1).astype("uint8")
    return base64.b64encode(raw.tobytes()).decode("ascii")


def build():
    out = Path("results")
    report = json.loads((out/"report.json").read_text())
    fields = np.load(out/"fields.npz")
    payload = {}
    for case, ref, pred in [("mirror","mirror_g","mirror_p"),("caps","caps_g","caps_p"),
                            ("ridges","ridges_g","ridges_p"),("smooth","smooth_g","smooth_p"),
                            ("eroded","eroded_g","eroded_p"),("same","same_g","same_p")]:
        stats = report["cases"][case]
        d = {key:stats[key] for key in ("dice","count","moments","split")}
        d["g"],d["p"] = pack(fields[ref]),pack(fields[pred])
        d["maps"] = []
        for i, total in enumerate(stats["split_by_parent"]):
            energies = fields[f"{case}_{i}"].ravel()
            # Suppress roundoff below the displayed numerical floor.
            assert np.isclose(energies.sum(),total,atol=1e-14)
            d["maps"].append([float(f"{e:.7g}") if e>1e-14 else 0 for e in energies])
        payload[case] = d
    template = Path("explorer.template.html").read_text()
    assert template.count("EXPERIMENT_DATA")==1
    html = template.replace("EXPERIMENT_DATA",json.dumps(payload,separators=(",",":")))
    assert len(html.encode()) < 1_000_000
    (out/"tumor-splits.html").write_text(html)


if __name__=="__main__":
    build()
