"""Make a development view containing only compressed MRIs and their metadata."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


def prepare(source, destination, size=20):
    source = source.resolve()
    cases = json.loads((source / "manifest.json").read_bytes())["cases"]
    if len(cases) != size or destination.exists():
        raise ValueError("Expected new destination and complete development cohort")
    output = []
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp)
        for case in cases:
            records = []
            for f in case["files"]:
                if f["modality"] == "seg":
                    continue
                rel = Path(f["path"])
                path = source / rel
                if (rel.is_absolute() or ".." in rel.parts or not path.name.endswith(".nii.gz")
                        or path.is_symlink() or not path.resolve().is_relative_to(source)
                        or hashlib.sha256(path.read_bytes()).hexdigest() != f["sha256"]):
                    raise ValueError("Invalid source or checksum")
                (root / rel).parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                os.link(path, root / rel)
                records.append({k: f[k] for k in ("modality", "path", "sha256")})
            if len(records) != 4 or {r["modality"] for r in records} != {"t1n", "t1c", "t2w", "t2f"}:
                raise ValueError("Incomplete MRI channels")
            output.append(dict(case_id=case["case_id"], files=records))
        (root / "manifest.json").write_text(json.dumps(dict(cases=output)))
        root.rename(destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    args = cli.parse_args()
    os.umask(0o077)
    prepare(args.source, args.destination)
