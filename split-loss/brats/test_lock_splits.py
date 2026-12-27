"""Synthetic-only tests for development exclusions, balancing and lock integrity."""
import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path

from brats.lock_splits import build, lock


def scan(i, visit=0, *, image=None, site=None):
    subject = f"BraTS-GLI-{i:05d}"
    case = f"{subject}-{visit:03d}"
    files = []
    for m in ("t1c", "t1n", "t2w", "t2f", "seg"):
        key = case if image is None or m == "seg" else str(image)
        digest = hashlib.sha256((key + m).encode()).hexdigest()
        files.append(dict(modality=m, path=f"{case}/{case}-{m}.nii.gz",
                          sha256=digest, voxel_sha256=digest))
    return dict(case_id=case, subject_id=subject, site=site, files=files,
                errors=[], tumor_voxels=100 + i)


def cohorts(groups):
    return {s: groups[s + ".json"]["cases"] for s in ("train", "validation", "test")}


class TestLock(unittest.TestCase):
    def test_strata_and_reproducibility(self):
        scans = [scan(i) for i in range(1114)]
        groups = build(scans, [scans[0]])
        self.assertEqual(groups, build(scans[::-1], [scans[0]]))
        splits = cohorts(groups)
        self.assertEqual([len(x) for x in splits.values()], [779, 111, 223])
        self.assertEqual(len({c["subject_id"] for group in splits.values() for c in group}), 1113)
        for start in range(101, 121, 10):
            counts = [sum(start <= c["tumor_voxels"] < start+10 for c in group)
                      for group in splits.values()]
            self.assertEqual(counts, [7, 1, 2])

    def test_development_qc_visit_and_duplicate_exclusions(self):
        scans = [scan(0, image="same"), scan(0, 1), scan(1, image="same"), scan(1, 1),
                 scan(2), scan(2, 1), scan(3), scan(3, 1), scan(4, image="copy"),
                 scan(5, image="copy")] + [scan(i) for i in range(6, 25)]
        scans[4]["errors"] = ["bad_label"]
        scans[10]["files"][0]["voxel_sha256"] = scans[11]["files"][0]["voxel_sha256"]
        groups = build(scans, [scans[0]])
        keep = {c["case_id"] for x in cohorts(groups).values() for c in x}
        self.assertEqual(keep, {c["case_id"] for c in [scans[5], scans[6], *scans[10:]]})
        summary = groups["summary.json"]
        self.assertEqual(summary["exclusions"],
                         {"development": 2, "duplicate_subject": 4, "failed_qc": 1, "later_visit": 1})
        self.assertEqual(summary["cross_subject_mri_groups"], 2)
        self.assertEqual(summary["shared_channel_groups"]["t1c"], 3)
        self.assertNotIn("BraTS-GLI-", json.dumps(summary))

    def test_centers_do_not_cross_splits(self):
        scans = [scan(i, site=f"site{i % 30}") for i in range(301)]
        groups = build(scans, [scans[0]])
        self.assertEqual(groups["summary.json"]["grouping"], "site")
        sites = [{c["site"] for c in group} for group in cohorts(groups).values()]
        self.assertEqual(len(set.union(*sites)), 30)
        self.assertEqual([len(s) for s in sites], [21, 3, 6])
        self.assertEqual(groups["summary.json"]["site_counts"],
                         {"train":21, "validation":3, "test":6})
        scans[2]["site"] = None
        self.assertEqual(build(scans, [scans[0]])["summary.json"]["grouping"], "patient")

    def test_test_set_has_no_development_sites(self):
        scans = [scan(i, site=str(i % 12)) for i in range(120)]
        for i in range(12):
            output = build(scans, [scans[i]])
            test_sites = {c["site"] for c in output["test.json"]["cases"]}
            self.assertNotIn(scans[i]["site"], test_sites)
        with self.assertRaises(ValueError):
            build(scans, scans[:12])

    def test_exact_site_search_and_no_outcome_use(self):
        sizes = [51, 38, 12, 8, 6, 5, 3, 2, 1]
        scans = [scan(0)]
        for i, size in enumerate(sizes):
            scans.extend([scan(len(scans)+j, site=f"center{i}") for j in range(size)])
        groups = build(scans, scans[:1])
        splits = cohorts(groups)
        summary = groups["summary.json"]
        self.assertGreaterEqual(summary["site_counts"]["validation"], 3)
        self.assertGreaterEqual(summary["site_counts"]["test"], 3)
        self.assertNotIn("center", json.dumps(summary))
        self.assertEqual(sorted(sum(summary["site_sizes"].values(), [])), sorted(sizes))

        def loss(counts):
            return sum((10*x-w*sum(sizes))**2 for x,w in zip(counts, (7,1,2)))

        feasible = (a for a in itertools.product(range(3), repeat=len(sizes))
                    if 0 in a and a.count(1) >= 3 and a.count(2) >= 3)
        optimum = min(loss([sum(n for n, p in zip(sizes, a) if p == j)
                            for j in range(3)]) for a in feasible)
        self.assertEqual(loss([len(g) for g in splits.values()]), optimum)
        ids = [[c["case_id"] for c in g] for g in splits.values()]
        for s in scans:
            s["tumor_voxels"] = 10000 - s["tumor_voxels"]
        changed = cohorts(build(scans[::-1], scans[:1]))
        self.assertEqual(ids, [[c["case_id"] for c in g] for g in changed.values()])

    def test_fails_closed(self):
        scans = [scan(i) for i in range(21)]
        for cohort, dev in ((scans, [scan(99)]), (scans, []), (scans + [scan(1)], [scans[0]])):
            with self.assertRaises(ValueError):
                build(cohort, dev)
        scans[1]["subject_id"] = scans[0]["subject_id"]
        with self.assertRaises(ValueError):
            build(scans, [scans[0]])
        scans[1] = scan(1)
        scans[1]["files"].pop()
        with self.assertRaises(ValueError):
            build(scans, [scans[0]])

    def test_locked_bytes_dates_and_permissions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source, pilot, out = root/"qc.json", root/"dev.json", root/"splits"
            scans = [scan(i) for i in range(50)]
            source.write_text(json.dumps({"cases": scans}))
            pilot.write_text(json.dumps({"cases": scans[:20]}))
            summary = lock(source, pilot, out)
            self.assertEqual(summary, lock(source, pilot, out))
            self.assertEqual(out.stat().st_mode & 0o777, 0o500)
            for f in out.iterdir():
                self.assertEqual(f.stat().st_mode & 0o777, 0o400)
            record = json.loads((out/"lock.json").read_text())
            for name, digest in record["sha256"].items():
                self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(), digest)
            orig = (out/"test.json").read_bytes()
            source.write_text(json.dumps({"cases": scans[:-1]}))
            with self.assertRaises(ValueError):
                lock(source, pilot, out)
            self.assertEqual((out/"test.json").read_bytes(), orig)
            source.write_text(json.dumps({"cases": scans}))
            (out/"test.json").chmod(0o600)
            (out/"test.json").write_bytes(b"{}")
            (out/"test.json").chmod(0o400)
            with self.assertRaises(ValueError):
                lock(source, pilot, out)
            out.chmod(0o700)
