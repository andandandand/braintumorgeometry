"""Use tiny synthetic files to exercise a second, read-only cohort audit."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from brats.lock_splits import lock
from brats.verify_cohort import verify, training_view


class TestAudit(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pilot = self.root / "development.json"
        self.manifest = self.root / "manifest.json"
        self.out = self.root / "splits"
        self.rows = []
        for i, visit in [(n, 0) for n in range(13)] + [(0, 1), (2, 1)]:
            subject = f"BraTS-GLI-{i:05d}"
            case = f"{subject}-{visit:03d}"
            files = []
            for m in ("t1c", "t1n", "t2f", "t2w", "seg"):
                name = f"images/{case}/{case}-{m}.nii.gz"
                path = self.root / name
                (self.root / "images").mkdir(mode=0o700, exist_ok=True)
                path.parent.mkdir(mode=0o700, exist_ok=True)
                path.write_bytes(name.encode())
                path.chmod(0o400)
                digest = hashlib.sha256(name.encode()).hexdigest()
                files.append(dict(modality=m, path=name, sha256=digest, voxel_sha256=digest))
            self.rows.append(dict(case_id=case, subject_id=subject, site=str(i % 6 + 1),
                                  files=files, errors=[], tumor_voxels=200+i))
        self.addCleanup(lambda: self.out.chmod(0o700) if self.out.exists() else None)

    def freeze(self):
        self.manifest.write_text(json.dumps({"cases": self.rows}))
        self.pilot.write_text(json.dumps({"cases": self.rows[:1]}))
        for f in (self.manifest, self.pilot):
            f.chmod(0o600)
        lock(self.manifest, self.pilot, self.out)

    def check(self):
        return verify(self.root, self.pilot, expected_cases=15, expected_development=1)

    def test_complete_and_corrupt(self):
        self.rows[2]["errors"] = ["bad_label"]
        self.freeze()
        report = self.check()
        self.assertEqual(report["files_verified"], 75)
        self.assertEqual(report["development_visits"], 2)
        self.assertEqual(sum(report["counts"].values()), 12)
        self.assertNotIn("BraTS-GLI-", json.dumps(report))
        path = self.root / self.rows[0]["files"][0]["path"]
        path.chmod(0o600)
        path.write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            self.check()

    def test_refuse_symlink_and_public_permissions(self):
        self.freeze()
        path = self.root / self.rows[0]["files"][0]["path"]
        path.chmod(0o644)
        with self.assertRaises(ValueError):
            self.check()
        path.chmod(0o400)
        dest = self.root / "original"
        path.rename(dest)
        path.symlink_to(dest)
        with self.assertRaises(ValueError):
            self.check()

    def test_detect_single_channel_overlap_with_pilot(self):
        self.rows[1]["files"][0]["voxel_sha256"] = self.rows[0]["files"][0]["voxel_sha256"]
        self.freeze()
        with self.assertRaises(ValueError):
            self.check()

    def test_detect_replaced_partition(self):
        self.freeze()
        path = self.out / "test.json"
        path.chmod(0o600)
        path.write_bytes(b"{}")
        path.chmod(0o400)
        with self.assertRaises(ValueError):
            self.check()

    def test_training_input_excludes_holdout_and_rejects_extras(self):
        self.freeze()
        self.check()
        view = self.root / "training-input"
        def unlock():
            if view.exists():
                for d in [view] + list(view.rglob("*")):
                    if d.is_dir():
                        d.chmod(0o700)
        self.addCleanup(unlock)
        count = training_view(self.root, self.pilot)
        self.assertEqual(count, training_view(self.root, self.pilot))
        allowed = {f["path"] for part in ("train", "validation")
                   for c in json.loads((view / (part + ".json")).read_bytes())["cases"]
                   for f in c["files"]}
        self.assertEqual(len(allowed), count)
        self.assertEqual({str(p.relative_to(view)) for p in view.rglob("*.nii.gz")}, allowed)
        self.assertLess(count, 12 * 5)
        view.chmod(0o700)
        (view / "unwanted.json").write_text("extra")
        view.chmod(0o500)
        with self.assertRaises(ValueError):
            training_view(self.root, self.pilot)
