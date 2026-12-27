"""Create a deterministic, private BraTS 2023 GLI lock, or verify it on rerun.

Supply verified center labels as 'site' on every eligible record if available.
File paths within each split manifest remain relative to the original data root.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import tempfile


SEED = 2027
MRI = ("t1n", "t1c", "t2w", "t2f")
PARTS = ("train", "validation", "test")
WEIGHTS = (7, 1, 2)


def _subject(case):
    match = re.fullmatch(r"(BraTS-GLI-[0-9]+)-[0-9]{3}", case["case_id"])
    if not match or case.get("subject_id", match[1]) != match[1]:
        raise ValueError("invalid or inconsistent subject identifier")
    return match[1]


def _duplicates(cases):
    """Audit all visits, including development subjects and rejected scans."""
    mri, channels = defaultdict(list), defaultdict(list)
    for row in cases:
        files = row.get("files", [])
        by_mod = {f["modality"]: f for f in files}
        if not row["errors"]:
            if len(files) != 5 or set(by_mod) != {*MRI, "seg"}:
                raise ValueError("eligible case missing a unique modality")
            for f in files:
                path = Path(f["path"])
                if (path.is_absolute() or ".." in path.parts or not f["path"].endswith(".nii.gz")
                        or not re.fullmatch("[0-9a-f]{64}", f["sha256"])):
                    raise ValueError("invalid compressed file record")
        fp = []
        for modality in MRI:
            digest = by_mod.get(modality, {}).get("voxel_sha256", "")
            if not digest or not re.fullmatch("[0-9a-f]{64}", digest):
                if not row["errors"]:
                    raise ValueError("missing MRI voxel fingerprint")
                continue
            channels[modality, digest].append(row["case_id"])
            fp.append(digest)
        if len(fp) == len(MRI):
            mri[tuple(fp)].append(row["case_id"])

    def subjects(ids):
        return {k.rsplit("-", 1)[0] for k in ids}

    quarantined = set()
    full_matches, partial_matches = [], []
    for ids in mri.values():
        if len(ids) > 1:
            group = subjects(ids)
            full_matches.append(dict(cases=ids, cross_subject=len(group) > 1))
            if len(group) > 1:
                quarantined.update(group)
    for (m, _), ids in channels.items():
        if len(subjects(ids)) > 1:
            partial_matches.append(dict(modality=m, cases=ids))
    return quarantined, full_matches, partial_matches


def _allocate_sites(sizes, rng, seen_in_pilot):
    """Exact minimum squared patient-count error with whole centers.

    The order of equally sized sites and equally prioritized partitions is
    seeded. Keep the first optimum. Use no tumor or model measurements here.
    """
    heldout_min = min(3, (len(sizes)-1)//2)
    needed = (1, heldout_min, heldout_min)
    if sum(not seen for seen in seen_in_pilot) < heldout_min:
        raise ValueError("too few sites unseen in pilot for an independent test")
    # Work in tenths of a patient to avoid rounding tied optima.
    start = tuple(-w*sum(sizes) for w in WEIGHTS)
    seen = set()
    best_loss, best_assignment = float("inf"), None
    order = list(range(3))
    rng.shuffle(order)

    def search(i, delta, need, assignment):
        nonlocal best_loss, best_assignment
        if sum(need) > len(sizes)-i:
            return
        # An existing excess e can only grow. The two remaining final
        # deviations must sum to at most -e, giving total loss >= 1.5 e².
        if 3*max(0, *delta)**2 >= 2*best_loss:
            return
        if i == len(sizes):
            loss = sum(d*d for d in delta)
            if loss < best_loss:
                best_loss, best_assignment = loss, assignment
            return
        state = (i, delta, need)
        if state in seen:
            return
        seen.add(state)
        for j in sorted(order, key=delta.__getitem__):
            if j == 2 and seen_in_pilot[i]:
                continue
            updated, remaining = list(delta), list(need)
            updated[j] += 10*sizes[i]
            remaining[j] = max(0, remaining[j]-1)
            search(i+1, tuple(updated), tuple(remaining), assignment+(j,))

    search(0, start, needed, ())
    return best_assignment


def _assign(chosen, pilot_sites):
    """Match 7/1/2 by local volume rank, or keep complete sites together."""
    rng = random.Random(SEED)
    n = len(chosen)
    if n < 3:
        raise ValueError("insufficient patients for three partitions")
    sites = defaultdict(list)
    for case in chosen:
        sites[case.get("site")].append(case)
    grouped = len(sites) >= 3 and all(s is not None and str(s).strip() for s in sites)
    parts = {s: [] for s in PARTS}
    if grouped:
        groups = [sites[key] for key in sorted(sites, key=str)]
        rng.shuffle(groups)
        groups.sort(key=len, reverse=True)
        assignment = _allocate_sites([len(rows) for rows in groups], rng,
                                     [rows[0]["site"] in pilot_sites for rows in groups])
        for rows, dest in zip(groups, assignment):
            parts[PARTS[dest]].extend(rows)
    else:
        rng.shuffle(chosen)  # deterministic tie breaking before stable volume sort
        chosen.sort(key=lambda c: c["tumor_voxels"])
        # Each contiguous rank block includes a distinct random 7/1/2 sample.
        # Apportion the remainder by largest fractional quota.
        for i in range(0, n, 10):
            block = chosen[i:i+10]
            counts = [len(block)*w//10 for w in WEIGHTS]
            order = sorted(range(3), key=lambda j: len(block)*WEIGHTS[j] % 10, reverse=True)
            for j in order[:len(block)-sum(counts)]:
                counts[j] += 1
            if n < 10:
                counts[1:] = [max(1, count) for count in counts[1:]]
                counts[0] = n-sum(counts[1:])
            rng.shuffle(block)
            start = 0
            for name, count in zip(PARTS, counts):
                parts[name].extend(block[start:start+count])
                start += count
    for rows in parts.values():
        rows.sort(key=lambda c: c["case_id"])
    return parts, grouped


def build(cases, development):
    ordered = sorted(cases, key=lambda c: c["case_id"])
    archive = {c["case_id"] for c in ordered}
    dev = {_subject(c) for c in development}
    if (len(archive) != len(ordered) or not dev or len(dev) != len(development)
            or not {c["case_id"] for c in development} <= archive):
        raise ValueError("duplicate IDs or development set does not match archive")
    quarantine, copies, shared = _duplicates(ordered)
    chosen, excluded = {}, []
    for c in ordered:
        subject = _subject(c)
        if subject in dev:
            reason = "development"
        elif subject in quarantine:
            reason = "duplicate_subject"
        elif c["errors"]:
            reason = "failed_qc"
        elif subject in chosen:
            reason = "later_visit"
        else:
            if not isinstance(c["tumor_voxels"], int) or c["tumor_voxels"] < 0:
                raise ValueError("invalid tumor volume")
            chosen[subject] = c
            continue
        excluded.append(dict(case_id=c["case_id"], reason=reason))

    pilot_sites = {c.get("site") for c in ordered if _subject(c) in dev}
    parts, grouped = _assign(list(chosen.values()), pilot_sites)
    subjects = [_subject(c) for rows in parts.values() for c in rows]
    if (set(subjects) != set(chosen) or len(subjects) != len(chosen)
            or set(subjects) & (dev | quarantine) or len(subjects)+len(excluded) != len(archive)):
        raise ValueError("patient overlap or lost record")
    if grouped:
        if pilot_sites & {row["site"] for row in parts["test"]}:
            raise ValueError("development center in test")
        sites = [s for rows in parts.values() for s in {c["site"] for c in rows}]
        if len(sites) != len(set(sites)):
            raise ValueError("site overlap")

    volumes = {}
    for name, rows in parts.items():
        v = sorted(c["tumor_voxels"] for c in rows)
        volumes[name] = [v[(len(v)-1)*k//4] for k in (1, 2, 3)]
    summary = dict(seed=SEED, grouping="site" if grouped else "patient",
                   archive_cases=len(archive), development_subjects=len(dev),
                   eligible_subjects=len(chosen), counts={s:len(rows) for s,rows in parts.items()},
                   tumor_voxel_quartiles=volumes, exclusions=dict(Counter(x["reason"] for x in excluded)),
                   failed_qc_cases=sum(bool(c["errors"]) for c in ordered),
                   cross_subject_mri_groups=sum(x["cross_subject"] for x in copies),
                   within_subject_mri_groups=sum(not x["cross_subject"] for x in copies),
                   shared_channel_groups=dict(Counter(x["modality"] for x in shared)))
    if grouped:
        sizes = {s: sorted(Counter(c["site"] for c in rows).values(), reverse=True)
                 for s, rows in parts.items()}
        summary["site_counts"] = {s: len(values) for s, values in sizes.items()}
        summary["site_sizes"] = sizes
    output = {name+".json": dict(split=name, seed=SEED, cases=rows) for name, rows in parts.items()}
    output["exclusions.json"] = dict(excluded=excluded, duplicate_sets=copies, shared_channels=shared)
    output["summary.json"] = summary
    return output


def _encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()


def lock(manifest, development, out, *, expected_cases=None):
    source, pilot = manifest.read_bytes(), development.read_bytes()
    cases, dev = json.loads(source)["cases"], json.loads(pilot)["cases"]
    if expected_cases is not None and (len(cases) != expected_cases or len(dev) != 20):
        raise ValueError("incomplete training or development manifest")
    output = build(cases, dev)
    if expected_cases is not None and (output["summary.json"]["grouping"] != "site"
                                       or any(not row.get("site") for row in cases)):
        raise ValueError("site linkage is required for this release")
    content = {name: _encode(v) for name, v in output.items()}
    content["lock.json"] = _encode(dict(
        version=1, seed=SEED, manifest_sha256=sha256(source).hexdigest(),
        development_sha256=sha256(pilot).hexdigest(),
        sha256={k:sha256(v).hexdigest() for k,v in content.items()}))
    if not os.path.lexists(out):
        out.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            scratch = Path(tmp)
            for name, data in content.items():
                path = scratch/name
                path.write_bytes(data)
                path.chmod(0o400)
            scratch.chmod(0o500)
            scratch.rename(out)
    # Recompute from the original inputs and compare exact bytes on every run.
    if (out.is_symlink() or not out.is_dir() or out.stat().st_mode & 0o777 != 0o500
            or {p.name for p in out.iterdir()} != set(content)):
        raise ValueError("invalid lock directory or permissions")
    for name, data in content.items():
        path = out/name
        if (path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o777 != 0o400
                or path.read_bytes() != data):
            raise ValueError("existing lock differs or permissions changed")
    return output["summary.json"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for argument in ("manifest", "development", "out"):
        cli.add_argument("--"+argument, type=Path, required=True)
    args = cli.parse_args()
    try:
        print(json.dumps(lock(args.manifest, args.development, args.out,
                              expected_cases=1251), sort_keys=True))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        # No private paths or identifiers in command logs.
        raise SystemExit(f"Split lock failed ({type(exc).__name__}). Check private inputs and lock.") from None
