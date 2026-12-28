"""Stage only pooled TC/WT masks in the protected output directory."""
import json
from pathlib import Path
import numpy as np
from brats_masks import iter_masks


def check_disjoint(root):
    seen = []
    for split in ("train", "validation"):
        manifest = root / (split + ".json")
        if manifest.is_symlink():
            raise ValueError("Invalid input manifest")
        rows = json.loads(manifest.read_text())["cases"]
        keys = [{row[k] for row in rows} for k in ("subject_id", "site")]
        keys.append({f["sha256"] for row in rows for f in row["files"] if f["modality"] == "seg"})
        seen.append(keys)
    if any(a & b for a, b in zip(*seen)):
        raise ValueError("Training and validation overlap")


def collect(cases):
    qc = dict(total=0, truncated=0, empty=0, usable=0)
    rows = []
    for case in cases:
        qc["total"] += 1
        if case.truncated:
            qc["truncated"] += 1
        elif case.tc.max() < .5:
            qc["empty"] += 1
        else:
            rows.append(np.rint(27*np.stack([case.tc, case.wt])).astype(np.uint8))
            qc["usable"] += 1
        if qc["total"] % 100 == 0:
            print("Checked", qc["total"], flush=True)
    return np.stack(rows), qc


if __name__ == "__main__":
    check_disjoint(Path("/input"))
    audit = {}
    for split in ("train", "validation"):
        array, audit[split] = collect(iter_masks("/input", split))
        print(split, audit[split], flush=True)
        np.save(f"/out/{split}.npy", array)
        del array
    Path("/out/qc.json").write_text(json.dumps(audit, indent=2)+"\n")
