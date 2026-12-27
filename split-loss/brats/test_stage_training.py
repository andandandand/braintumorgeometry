"""Data-free checks for GLI extraction, spatial QC and site mapping."""
import gzip
import io
from pathlib import Path
import tempfile
import unittest
import zipfile

try:
    import nibabel as nib
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("The staging tests require NiBabel and NumPy") from exc

from brats import stage_training as qc


def synthetic_case(visit=0):
    return f"BraTS-GLI-{99999:05d}-{visit:03d}"


class TrainingChecks(unittest.TestCase):
    def setUp(self):
        self.shape = (5, 6, 7)
        self.image = np.arange(np.prod(self.shape), dtype="f4").reshape(self.shape)

    def blob(self, array, affine=None):
        im = nib.Nifti1Image(array, np.eye(4) if affine is None else affine)
        return gzip.compress(im.to_bytes())

    def check(self, array, mod="t1n", affine=None):
        return qc.inspect_image(self.blob(array, affine), mod, np.eye(4), self.shape)

    def test_numeric_and_geometry_errors(self):
        self.assertEqual(self.check(self.image)[2], [])
        self.assertIn("degenerate_channel", self.check(np.ones_like(self.image))[2])
        bad = self.image.copy()
        bad[1] = np.nan
        self.assertIn("nonfinite", self.check(bad)[2])
        aff = np.eye(4)
        aff[0, 3] = 0.02
        self.assertIn("misaligned_grid", self.check(self.image, affine=aff)[2])
        aff[1, 1] = 2
        self.assertIn("spacing", self.check(self.image, affine=aff)[2])
        with self.assertRaises((EOFError, gzip.BadGzipFile)):
            qc.inspect_image(self.blob(self.image)[:-3], "t2w", shape=self.shape)
        with self.assertRaises(ValueError):
            qc.inspect_image(self.blob(self.image), "t2w")

    def test_label_rules(self):
        a = self.image % 4
        info, _, errors = self.check(a, "seg")
        self.assertFalse(errors)
        self.assertEqual(info["tumor_voxels"], np.count_nonzero(a))
        self.assertIn("empty_reference", self.check(a*0, "seg")[2])
        a[0] = 1.5
        self.assertIn("label_set", self.check(a, "seg")[2])

    def test_zip_inventory(self):
        def read(keys):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as archive:
                for folder, mod in keys:
                    archive.writestr(f"{folder}/{synthetic_case()}-{mod}.nii.gz", b"x")
            with zipfile.ZipFile(buf) as archive:
                return qc.inventory(archive)
        keys = [("a", m) for m in qc.MODALITIES]
        self.assertEqual(len(read(keys)), 1)
        for group in [keys[1:], keys+[("b", "seg")], keys+[("..", "t1c")]]:
            with self.assertRaises(ValueError):
                read(group)

    def test_private_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"blob"
            qc.write_once(p, b"a")
            qc.write_once(p, b"a")
            self.assertEqual(p.stat().st_mode & 0o777, 0o400)
            with self.assertRaises(ValueError):
                qc.write_once(p, b"b")
            link = p.with_suffix(".link")
            link.symlink_to(p)
            with self.assertRaises(ValueError):
                qc.write_once(link, b"a")

    def test_center_mapping(self):
        def mapping(site):
            data = io.BytesIO()
            with zipfile.ZipFile(data, "w") as z:
                z.writestr("xl/sharedStrings.xml",
                           "<sst><si><t>BraTS2023</t></si><si><t>Site No</t></si></sst>")
                z.writestr("xl/worksheets/sheet1.xml",
                           '<sheet><row><c r="A1" t="s"><v>0</v></c><c r="H1" t="s"><v>1</v></c></row>'
                           f'<row><c r="A2"><v>{synthetic_case()}</v></c><c r="H2"><v>4</v></c></row>'
                           f'<row><c r="A3"><v>{synthetic_case(1)}</v></c>'
                           f'<c r="H3"><v>{site}</v></c></row></sheet>')
            return qc.site_lookup(data)
        self.assertEqual(len(mapping(4)), 2)
        with self.assertRaises(ValueError):
            mapping(7)
