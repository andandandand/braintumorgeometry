"""Rehash the private GLI images and independently check a locked split.

Run on the storage host. Only aggregate counts go to stdout. This checks the
voxel fingerprints from QC against the locked manifest, and rehashes the
compressed files themselves without decoding or modifying any image.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile


PARTS = ("train", "validation", "test")
MRI = ("t1c", "t1n", "t2f", "t2w")


class AuditError(ValueError):
    """Only fixed messages, never private paths or identifiers."""


def require(condition, message):
    if not condition:
        raise AuditError(message)


def private(path, directory=False, mode=None):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    require(kind(info.st_mode) and info.st_uid == os.getuid()
            and not (info.st_mode & 0o077), "nonprivate file, directory or link")
    if mode is not None:
        require(stat.S_IMODE(info.st_mode) == mode, "lock permissions differ")


def read_json(path, expected=None, mode=None):
    private(path, mode=mode)
    data = path.read_bytes()
    if expected is not None:
        require(hashlib.sha256(data).hexdigest() == expected, "metadata checksum mismatch")
    return json.loads(data)


def read_lock(root, pilot):
    private(root, directory=True)
    folder = root / "splits"
    private(folder, directory=True, mode=0o500)
    seal = read_json(folder / "lock.json", mode=0o400)
    files = {f"{p}.json" for p in (*PARTS, "exclusions", "summary")}
    require(seal["seed"] == 2027 and seal["version"] == 1
            and set(seal["sha256"]) == files
            and {p.name for p in folder.iterdir()} == files | {"lock.json"},
            "unexpected lock contents")
    parts = {k[:-5]: read_json(folder / k, v, 0o400) for k, v in seal["sha256"].items()}
    cases = read_json(root / "manifest.json", seal["manifest_sha256"])["cases"]
    dev = read_json(pilot, seal["development_sha256"])["cases"]
    return parts, cases, dev


def inventory(root, cases):
    """Walk every image subdirectory before opening any entry from the manifest."""
    pending = [root / "images"]
    found = set()
    while pending:
        folder = pending.pop()
        private(folder, directory=True)
        for path in folder.iterdir():
            if stat.S_ISDIR(path.lstat().st_mode):
                pending.append(path)
            else:
                private(path)
                require(path.name.endswith(".nii.gz"), "unexpected uncompressed or extra file")
                found.add(str(path.relative_to(root)))
    count = len(found)
    for row in cases:
        for f in row["files"]:
            require(f["path"] in found, "missing or repeated image path")
            found.remove(f["path"])
            digest = hashlib.sha256()
            with (root / f["path"]).open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            require(digest.hexdigest() == f["sha256"], "stored image checksum mismatch")
    require(not found, "unlisted stored image")
    return count


def file_map(row):
    files = {f["modality"]: f for f in row["files"]}
    require(len(row["files"]) == 5 and set(files) == {*MRI, "seg"}, "modality coverage")
    return files


def verify(root, development, *, expected_cases=1251, expected_development=20):
    parts, rows, pilot = read_lock(root, development)
    index = {r["case_id"]: r for r in rows}
    require(len(rows) == len(index) == expected_cases, "case coverage")
    subjects, sites, fingerprints = {}, {}, defaultdict(set)
    channels = defaultdict(set)
    for key, row in index.items():
        match = re.fullmatch(r"(BraTS-GLI-[0-9]+)-[0-9]{3}", key)
        require(match and row["subject_id"] == match[1], "subject identifier")
        subjects[key] = sid = match[1]
        site = str(row["site"]).strip() if row["site"] is not None else ""
        require(site and sites.setdefault(sid, site) == site, "missing or inconsistent site")
        files = file_map(row)
        digests = tuple(files[m]["voxel_sha256"] for m in MRI)
        require(all(re.fullmatch("[0-9a-f]{64}", v) for v in digests), "voxel fingerprint")
        fingerprints[digests].add(sid)
        for digest in digests:
            channels[digest].add(sid)

    dev = set()
    for example in pilot:
        key = example["case_id"]
        dev.add(subjects[key])
        a, b = file_map(index[key]), file_map(example)
        require(all(a[m]["sha256"] == b[m]["sha256"] for m in a), "pilot checksum")
    require(len(pilot) == len(dev) == expected_development, "development membership")
    excluded = parts["exclusions"]["excluded"]
    reasons = {e["case_id"]: e["reason"] for e in excluded}
    require(len(reasons) == len(excluded), "repeated exclusion")
    copies = {sid for group in fingerprints.values() if len(group) > 1 for sid in group}
    selected, expected = {}, {}
    for key in sorted(index):
        sid = subjects[key]
        if sid in dev:
            expected[key] = "development"
        elif sid in copies:
            expected[key] = "duplicate_subject"
        elif index[key]["errors"]:
            expected[key] = "failed_qc"
        elif sid in selected:
            expected[key] = "later_visit"
        else:
            selected[sid] = key
    require(reasons == expected, "exclusions or visit selection")

    assignment = {sid: "development" for sid in dev}
    site_owner, counts = {}, {}
    for name in PARTS:
        split = parts[name]
        require(split["split"] == name and split["seed"] == 2027 and split["cases"],
                "partition header or size")
        counts[name] = len(split["cases"])
        for row in split["cases"]:
            key = row["case_id"]
            sid = subjects[key]
            require(row == index[key] and selected.get(sid) == key and sid not in assignment,
                    "overlap or differing partition record")
            assignment[sid] = name
            require(site_owner.setdefault(sites[sid], name) == name, "site overlap")
    require(set(assignment) == set(selected) | dev, "unassigned subject")
    require(all(site_owner.get(sites[s]) != "test" for s in dev),
            "test site appeared in pilot")
    for group in channels.values():
        require(len({assignment[s] for s in group if s in assignment}) <= 1,
                "MRI channel shared across cohorts")
    summary = parts["summary"]
    require(summary["seed"] == 2027 and summary["archive_cases"] == len(index)
            and summary["development_subjects"] == len(dev)
            and summary["site_counts"] == Counter(site_owner.values())
            and summary["counts"] == counts and summary["grouping"] == "site"
            and summary["exclusions"] == Counter(expected.values())
            and summary["eligible_subjects"] == len(selected), "summary mismatch")
    return dict(counts=counts, sites=dict(Counter(site_owner.values())),
                development_visits=sum(s in dev for s in subjects.values()),
                cases=len(rows), files_verified=inventory(root, rows))


def training_view(root, development):
    """After verification, expose only selected train/validation inputs for a read-only mount."""
    parts, _, _ = read_lock(root, development)
    view = root / "training-input"
    sources = {}
    for name in ("train", "validation"):
        filename = name + ".json"
        sources[Path(filename)] = root / "splits" / filename
        for case in parts[name]["cases"]:
            for f in case["files"]:
                rel = Path(f["path"])
                require(len(rel.parts) == 3 and rel.parts[0] == "images"
                        and ".." not in rel.parts and rel not in sources, "bad mount path")
                sources[rel] = root / rel
    dirs = {d for p in sources for d in p.parents}
    if not os.path.lexists(view):
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            stage = Path(tmp)
            for d in sorted(dirs):
                (stage / d).mkdir(mode=0o700, exist_ok=True)
            for rel, src in sources.items():
                private(src, mode=0o400)
                os.link(src, stage / rel, follow_symlinks=False)
            for d in dirs:
                (stage / d).chmod(0o500)
            stage.rename(view)
    for d in sorted(dirs):
        private(view / d, directory=True, mode=0o500)
    for rel, src in sources.items():
        private(view / rel, mode=0o400)
        require(src.samefile(view / rel), "unexpected training input inode")
    require({p.relative_to(view) for p in view.rglob("*")}
            == (dirs - {Path(".")}) | set(sources), "unexpected training input contents")
    return len(sources) - 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--training-view", action="store_true",
                        help="Build or verify the train/validation-only hard-link tree")
    args = parser.parse_args()
    try:
        report = verify(args.root, args.development)
        if args.training_view:
            report["training_view_images"] = training_view(args.root, args.development)
        print(json.dumps(report, sort_keys=True))
    except AuditError as exc:
        raise SystemExit(f"Cohort verification failed: {exc}.") from None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SystemExit(f"Cohort verification failed ({type(exc).__name__}).") from None
