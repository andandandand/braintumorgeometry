"""Privately stage the labeled BraTS 2023 GLI v1 archive, retaining gzip compression."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from gzip import decompress
import hashlib
import itertools
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
from xml.etree import ElementTree as ET
import zipfile

import nibabel as nib
import numpy as np


SHAPE = (240, 240, 155)
MODALITIES = ("t1n", "t1c", "t2w", "t2f", "seg")
CASE = r"BraTS-GLI-[0-9]{5}-[0-9]{3}"
MEMBER = re.compile(rf"({CASE})-(t1n|t1c|t2w|t2f|seg)\.nii\.gz")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def write_once(path, data):
    """Retries may only reuse identical complete files."""
    if os.path.lexists(path):
        require(not path.is_symlink() and path.is_file() and path.read_bytes() == data,
                "existing file differs")
    else:
        with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
            tmp.write(data)
            tmp.flush()
            os.fchmod(tmp.fileno(), 0o400)
            os.link(tmp.name, path)
    require(path.stat().st_mode & 0o777 == 0o400, "private file mode")


def write_json(path, record):
    write_once(path, (json.dumps(record, sort_keys=True, allow_nan=False,
                                 separators=(",", ":")) + "\n").encode())


def site_lookup(book):
    """Read only the 2023 identifier and originating site from Synapse syn51615438."""
    with zipfile.ZipFile(book) as z:
        strings = ["".join(node.itertext())
                   for node in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    sites, subjects = {}, {}
    for i, row in enumerate(sheet.findall(".//{*}row")):
        values = {}
        for cell in row.findall("{*}c"):
            key = cell.attrib["r"].rstrip("0123456789")
            value = cell.findtext("{*}v")
            if key in ("A", "H") and value is not None:
                values[key] = (strings[int(value)] if cell.get("t") == "s" else value).strip()
        case, site = values.get("A", ""), values.get("H", "")
        if i == 0:
            require(case == "BraTS2023" and site.startswith("Site No"), "mapping headers")
        elif case:
            require(re.fullmatch(CASE, case) and case not in sites and
                    site.isdigit() and int(site) > 0, "mapping record")
            subject = case.rsplit("-", 1)[0]
            require(subjects.setdefault(subject, site) == site, "site varies by visit")
            sites[case] = site
    require(sites, "empty site map")
    return sites


def inventory(archive):
    cases = defaultdict(dict)
    for info in archive.infolist():
        if info.is_dir():
            continue
        path = PurePosixPath(info.filename)
        m = MEMBER.fullmatch(path.name)
        require(m and not path.is_absolute() and ".." not in path.parts and
                not info.flag_bits & 1 and 0 < info.file_size < 128 * 1024**2, "ZIP member")
        case, mod = m.groups()
        require(mod not in cases[case], "duplicate modality")
        cases[case][mod] = info
    require(cases and all(set(group) == set(MODALITIES) for group in cases.values()),
            "incomplete modality set")
    return cases


def corner_error(a, b, shape):
    corners = np.array([(*v, 1) for v in itertools.product(*[(0, n-1) for n in shape])])
    return float(np.max(np.linalg.norm((corners @ (a-b).T)[:, :3], axis=1)))


def inspect_image(blob, modality, reference=None, shape=SHAPE):
    # Decode the entire gzip stream, including its checksum, exclusively in RAM.
    im = nib.Nifti1Image.from_bytes(decompress(blob))
    require(im.shape == shape, "unexpected volume size")
    errors = []
    if not np.allclose(im.header.get_zooms(), 1, atol=1e-5, rtol=0):
        errors.append("spacing")
    if not np.isfinite(im.affine).all() or abs(np.linalg.det(im.affine[:3, :3])) < 1e-8:
        errors.append("invalid_affine")
    q, s = im.get_qform(coded=True)[0], im.get_sform(coded=True)[0]
    if q is not None and s is not None and corner_error(q, s, shape) > 0.01:
        errors.append("conflicting_forms")
    if reference is not None and corner_error(im.affine, reference, shape) > 0.01:
        errors.append("misaligned_grid")
    vox = np.asarray(im.dataobj, dtype="<f4", order="F")
    info = {"voxel_sha256": hashlib.sha256(vox.ravel(order="F")).hexdigest()}
    if not np.isfinite(vox).all():
        errors.append("nonfinite")
    elif modality == "seg":
        if not np.isin(vox, (0, 1, 2, 3)).all():
            errors.append("label_set")
        info["tumor_voxels"] = int(np.count_nonzero(vox))
        if not info["tumor_voxels"]:
            errors.append("empty_reference")
    else:
        foreground = vox[vox != 0]
        if not foreground.size or foreground.min() == foreground.max():
            errors.append("degenerate_channel")
    return info, im.affine, errors


def stage_case(root, archive, group, case, site):
    folder = root / "images" / case
    require(not folder.is_symlink(), "linked case directory")
    folder.mkdir(mode=0o700, exist_ok=True)
    require(not folder.stat().st_mode & 0o077, "unsafe case directory")
    files, errors, ref, tumor = [], [], None, 0
    for mod in MODALITIES:
        # zipfile verifies the archive member CRC. Never use a supplied extraction path.
        blob = archive.read(group[mod])
        path = folder / f"{case}-{mod}.nii.gz"
        write_once(path, blob)
        info, affine, issues = inspect_image(blob, mod, ref)
        if ref is None:
            ref = affine
        if mod == "seg":
            tumor = info.pop("tumor_voxels", 0)
        errors.extend(mod + "." + reason for reason in issues)
        files.append(dict(modality=mod, path=str(path.relative_to(root)), nbytes=len(blob),
                          sha256=hashlib.sha256(blob).hexdigest(), **info))
    if len({f["voxel_sha256"] for f in files if f["modality"] != "seg"}) != 4:
        errors.append("repeated_modality")
    folder.chmod(0o500)
    return dict(case_id=case, subject_id=case.rsplit("-", 1)[0], site=site, files=files,
                tumor_voxels=tumor, errors=errors)


def stage(root, workers):
    require(root.is_dir() and not root.is_symlink() and not root.stat().st_mode & 0o077,
            "private input directory required")
    source = json.loads((root / "source.json").read_bytes())
    path, book = root / "training.zip", root / "site-mapping.xlsx"
    require(source["entity"] == "syn51514132" and source["version"] == 1 and
            source["size"] == path.stat().st_size == 13172616844 and
            digest(path, "md5") == source["md5"], "archive provenance")
    sites = site_lookup(book)
    images = root / "images"
    require(not images.is_symlink(), "linked images")
    images.mkdir(mode=0o700, exist_ok=True)
    require(not images.stat().st_mode & 0o077, "unsafe images directory")
    with zipfile.ZipFile(path) as archive:
        groups = inventory(archive)
        require(len(groups) == 1251 and groups.keys() == sites.keys(), "site coverage")
        print("Source verified. Scans", len(groups), "sites", len(set(sites.values())), flush=True)

        def one(case):
            return stage_case(root, archive, groups[case], case, sites[case])

        rows = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, row in enumerate(pool.map(one, sorted(groups)), 1):
                rows.append(row)
                if i % 100 == 0 or i == len(groups):
                    print("Checked", i, "of", len(groups), flush=True)
    images.chmod(0o500)
    errors = Counter(e for row in rows for e in row["errors"])
    summary = dict(scans=len(rows), files=sum(len(r["files"]) for r in rows),
                   subjects=len({r["subject_id"] for r in rows}), sites=len(set(sites.values())),
                   failed_cases=sum(bool(r["errors"]) for r in rows), error_counts=dict(errors))
    write_json(root / "manifest.json", dict(cases=rows, source=source,
               site_map={"entity": "syn51615438", "sha256": digest(book)}))
    write_json(root / "qc.json", summary)
    print(json.dumps(summary, sort_keys=True), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4, choices=range(1, 13))
    args = cli.parse_args()
    os.umask(0o077)
    try:
        stage(args.root, args.workers)
    except Exception as exc:
        # Keep case-specific failures in the private job directory.
        import traceback
        if args.root.is_dir() and not args.root.stat().st_mode & 0o077:
            with tempfile.NamedTemporaryFile(dir=args.root, delete=False,
                                              mode="w", prefix="qc-error-") as log:
                traceback.print_exc(file=log)
        raise SystemExit(f"Staging stopped ({type(exc).__name__}). Check private QC log.") from None
