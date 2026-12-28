import numpy as np
from brats_masks import Masks
from cohort import collect
import pytest
import json


def test_collect_excludes_truncation_and_empty_pooled_cores():
    z = np.zeros((64,)*3, np.float32)
    tc = z.copy()
    tc[32, 32, 32] = 14/27
    out, qc = collect([Masks(tc, tc, True), Masks(z, tc, False), Masks(tc, tc, False)])
    assert out.shape == (1, 2, 64, 64, 64)
    assert np.all(out[0, :, 32, 32, 32] == 14)
    assert qc == dict(total=3, truncated=1, empty=1, usable=1)


@pytest.mark.parametrize("collision", ["site", "subject_id", "seg", None])
def test_split_audit(tmp_path, collision):
    from cohort import check_disjoint
    for i, name in enumerate(("train", "validation")):
        row = dict(site=i, subject_id=str(i), files=[dict(modality="seg", sha256=str(i))])
        if collision == "seg":
            row["files"][0]["sha256"] = "0"
        elif collision:
            row[collision] = "shared"
        (tmp_path / (name+".json")).write_text(json.dumps(dict(cases=[row])))
    if collision:
        with pytest.raises(ValueError):
            check_disjoint(tmp_path)
    else:
        check_disjoint(tmp_path)
