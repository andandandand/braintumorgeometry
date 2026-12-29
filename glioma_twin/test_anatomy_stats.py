"""Synthetic, fully crossed designs with known effects and exact voxel-level ties."""
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


def _write(root, gaps, with_metadata=False):
    """Create only the endpoint records needed from the independent case checker."""
    for i, j in np.ndindex(10, 10):
        folder = root / f"B{i+1:02d}" / f"C{j+1:02d}"
        folder.mkdir(parents=True)
        local = np.tile([20000, 13000, 8000, 4000], (8, 1))
        arms = dict(fk=local+500, hybrid=local, randomized=local-500, regional=local-gaps[i, j])
        rows = []
        for k, cut in enumerate([.1, .2, .3, .5]):
            draws = {name: (x[:, k]/1000).tolist() for name, x in arms.items()}
            rows.append(dict(cutoff=cut, draw_volumes_ml=draws,
                             volume_ml={name: v[0] for name, v in draws.items()}))
        doc = dict(verified=True, cutoff=.2, draws=8, last_day_cutoffs=rows,
                   frames=[dict(day=d) for d in (0, 7, 14, 28, 56)])
        (folder / "checks.json").write_text(json.dumps(doc))
        if with_metadata:
            (folder / "comparison.json").write_text(json.dumps(dict(
                seed=51, shuffle_seed=351, regional=True, spacing_mm=1, ensemble=8)))


def _mixed():
    gap = np.tile([-400, -50, 20, 10], (10, 10, 8, 1))
    gap[0, 0, :4, 1:3] = [-1, 1]
    gap[0, 0, 4:, 1:3] = [1, -1]
    gap[0, 1, 0, 1:3] = [-8, 8]
    gap[0, 1, 1:, 1:3] = [1, -1]
    gap[0, 2, :, 1:3] = [-1, -2]
    gap[0, 3, :, 1:3] = [1, -1]
    gap[0, 4, :, 1:3] = [0, 2]
    return gap


def test_classification_is_paired_and_omissions_are_robust(tmp_path):
    from glioma_twin.anatomy_stats import summarize
    _write(tmp_path, _mixed())
    report, _ = summarize(tmp_path)
    assert (report["n_brains"], report["n_lesions"], report["n_draws"]) == (10, 10, 8)
    assert report["cell_counts"] == dict(expected=96, opposite=1, same=1, tie=2)
    assert report["draw_counts"] == dict(expected=765, opposite=19, same=8, tie=8)
    assert report["robust_expected"] == 95
    assert report["brain_counts"]["expected"] == report["lesion_counts"]["expected"] == 10
    assert report["brains"][0]["cell_counts"]["expected"] == 6
    assert report["lesions"][0]["cell_counts"]["expected"] == 9
    assert report["brains"][0]["robust_expected"] == 5
    assert report["expected_fraction"]["mean"] == pytest.approx(.96)
    assert report["volume_ml"]["global"][1]["mean"] == 12.5
    assert report["volume_ml"]["fk"][2]["mean"] == 8.5
    tied, fragile = report["cells"][:2]
    assert tied["reversal"] == "tie" and tied["margin_ml"] == 0
    assert tied["omit_one_seed"] == dict(expected=4, opposite=4, tie=0, same=0)
    assert fragile["reversal"] == "expected" and not fragile["robust_expected"]
    assert fragile["omit_one_seed"]["expected"] == 7
    assert fragile["delta_ml"] == pytest.approx([-.4, -.000125, .000125, .01])
    assert fragile["margin_ml"] == pytest.approx(.000125)
    assert fragile["band_delta_ml"] == pytest.approx(-.00025)
    assert fragile["worst_omit_margin_ml"] == pytest.approx(-.001)
    assert report["omit_by_draw"][0]["cell_counts"]["expected"] == 95
    assert report["omit_by_draw"][4]["cell_counts"]["expected"] == 97
    subset = report["new_brains"]
    assert subset["n_brains"] == 9
    assert subset["cell_counts"]["expected"] == subset["robust_expected"] == 90
    assert subset["draw_counts"]["expected"] == 720
    assert subset["expected_fraction"]["ci95"] == [1, 1]
    assert subset["delta_ml"][1]["ci95"] == [-.05, -.05]
    assert subset["delta_ml"][1]["sd"] == 0
    assert subset["band_delta_ml"]["mean"] == pytest.approx(-.07)


def test_crossed_resampling_and_balanced_decomposition(tmp_path):
    from glioma_twin.anatomy_stats import summarize
    b = np.where(np.arange(10)[:, None] < 5, 1, -1)
    l = b.T
    gaps = np.empty((10, 10, 8, 4), dtype=int)
    for k, col in enumerate([200*l, 100*b, 300*b*l, 100*b+200*l+300*b*l]):
        gaps[..., k] = col[..., None]
    _write(tmp_path, gaps)
    report, _ = summarize(tmp_path)
    # With one pure axis, each bootstrap sample represents 10 independent
    # binary levels. Resampling 100 cells or 800 draws would shrink these.
    assert report["delta_ml"][0]["ci95"] == pytest.approx([-.12, .12])
    assert report["delta_ml"][1]["ci95"] == pytest.approx([-.06, .06])
    lesion, brain, interaction, combined = report["effects"]
    assert lesion["share"]["lesion"] == pytest.approx(1)
    assert brain["share"]["brain"] == pytest.approx(1)
    assert interaction["share"]["interaction_residual"] == pytest.approx(1)
    assert lesion["p"] == interaction["p"] == 1
    assert brain["p"] == pytest.approx(1/20000)
    assert brain["p_holm"] == pytest.approx(4/20000)
    assert combined["ss_ml2"] == pytest.approx(
        dict(brain=1., lesion=4., interaction_residual=9., total=14.))
    assert combined["within_lesion_rms_ml"] == pytest.approx(np.sqrt(.10))
    assert combined["within_cell_seed_sd_ml"] == 0
    assert report["lesions"][0]["across_brain_range_ml"] == pytest.approx([0, .2, .6, .8])
    assert report["lesions"][-1]["across_brain_range_ml"] == pytest.approx([0, .2, .6, .4])
    assert report["lesions"][0]["across_brain_sd_ml"][1] == pytest.approx(.1*np.sqrt(10/9))
    assert report["lesions"][0]["across_brain_min_ml"][1] == pytest.approx(-.1)
    assert report["lesions"][0]["across_brain_max_ml"][1] == pytest.approx(.1)
    assert report["new_brains"]["delta_ml"][1]["mean"] == pytest.approx(-.1/9)


def test_permutation_ties_and_no_variation(tmp_path):
    from glioma_twin.anatomy_stats import summarize
    gaps = np.zeros((10, 10, 8, 4), dtype=int)
    # A single varying lesion has the same brain SS under every shuffle.
    gaps[:, 0, :, 1] = np.arange(10)[:, None]
    # Noise with exact cancellation inside every cell is excluded from SS.
    gaps[:, :, :4, 2], gaps[:, :, 4:, 2] = 100, -100
    _write(tmp_path, gaps)
    report, _ = summarize(tmp_path)
    assert all(v["p"] == v["p_holm"] == 1 for v in report["effects"])
    assert report["effects"][2]["ss_ml2"]["total"] == 0
    assert not report["effects"][2]["share_defined"]
    assert report["effects"][2]["within_cell_seed_sd_ml"] == pytest.approx(.1*np.sqrt(8/7))
    assert report["cell_counts"]["tie"] == 100
    assert report["expected_fraction"]["ci95"] == [0, 0]


def test_private_reproducible_outputs_and_long_form_pairing(tmp_path):
    _write(tmp_path, _mixed(), with_metadata=True)
    cmd = [sys.executable, str(Path(__file__).with_name("anatomy_stats.py")), str(tmp_path)]
    subprocess.run(cmd, check=True)
    doc, table = (tmp_path / f"anatomy.{ext}" for ext in ("json", "csv"))
    assert all(path.stat().st_mode & 0o777 == 0o600 for path in (doc, table))
    with table.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12800
    assert len({(r["brain"], r["case"], r["draw"], r["cutoff"], r["model"])
                for r in rows}) == 12800
    assert {int(r["seed"]) for r in rows} == set(range(51, 59))
    assert {int(r["draw"]) for r in rows} == set(range(1, 9))
    assert {r["model"] for r in rows} == {"fk", "local", "global", "regional"}
    assert any(r["brain"] == "B01" and r["case"] == "C02" and r["seed"] == "51"
               and float(r["cutoff"]) == .2 and r["model"] == "regional"
               and float(r["volume_ml"]) == 13.008 for r in rows)
    original = doc.read_bytes()
    subprocess.run(cmd, check=True)
    assert original == doc.read_bytes()


@pytest.mark.parametrize("defect", ["missing", "unverified", "day", "cutoff", "draws", "nan",
                                     "nonmonotone", "fk", "seed", "fractional", "wrong_draw"])
def test_reject_incomplete_or_corrupt_crossings(tmp_path, defect):
    from glioma_twin.anatomy_stats import main
    _write(tmp_path, _mixed(), with_metadata=True)
    target = tmp_path / "B10" / "C10" / "checks.json"
    doc = json.loads(target.read_text())
    row = doc["last_day_cutoffs"][2]
    samples = row["draw_volumes_ml"]
    if defect == "missing":
        target.rename(target.with_suffix(".missing"))
    elif defect == "seed":
        sidecar = target.with_name("comparison.json")
        sidecar.write_text(json.dumps({**json.loads(sidecar.read_text()), "seed": 876}))
    else:
        if defect == "unverified":
            doc["verified"] = False
        elif defect == "day":
            doc["frames"][-1]["day"] = 55
        elif defect == "cutoff":
            row["cutoff"] = .29
        elif defect == "draws":
            samples["hybrid"].pop()
        elif defect == "nan":
            samples["regional"][3] = np.nan
        elif defect == "nonmonotone":
            samples["hybrid"][2] = 15
        elif defect == "fk":
            samples["fk"][1] += .001
        elif defect == "fractional":
            samples["regional"][2] += .0001
        elif defect == "wrong_draw":
            row["volume_ml"]["regional"] += .001
        target.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        main([str(tmp_path)])
    assert not (tmp_path / "anatomy.json").exists()
    assert not (tmp_path / "anatomy.csv").exists()


def test_binary_host_alignment_and_repeatability_are_separate(tmp_path):
    from glioma_twin.anatomy_stats import summarize
    gaps = np.tile([5,-40,40,5], (10,10,8,1))
    # Half of the hosts reverse for every lesion, the other half retain order.
    gaps[5:,:,:,2] = -40
    _write(tmp_path, gaps)
    a, _ = summarize(tmp_path)
    assert a['host_reversal']['aligned_count_p'] < .001
    assert a['host_reversal']['paired_switch_lesions'] == 10
    assert a['host_reversal']['deletion_stable_switch_lesions'] == 10
    assert a['host_reversal']['repeatability_p'] < .001
    assert a['host_reversal']['excess_agreement'] > 0
    assert a['host_reversal']['switch_pairs'] == 250
    # In a checkerboard all hosts have identical counts despite reproducible
    # host dependence for every lesion.
    for i,j in np.ndindex(10,10):
        gaps[i,j,:,2] = 40 if (i+j)%2 else -40
    _write(tmp_path/'mixed',gaps)
    b, _ = summarize(tmp_path/'mixed')
    assert b['host_reversal']['aligned_count_p'] == 1
    assert b['host_reversal']['repeatability_p'] < .001
    assert b['host_reversal']['deletion_stable_switch_lesions'] == 10
    assert b['host_reversal']['switch_pairs'] == 250


def test_no_host_variation_is_null(tmp_path):
    from glioma_twin.anatomy_stats import summarize
    _write(tmp_path,np.tile([0,-20,20,0],(10,10,8,1)))
    a,_=summarize(tmp_path)
    h=a['host_reversal']
    assert h['aligned_count_p']==h['repeatability_p']==1
    assert h['excess_agreement']==0 and h['switch_pairs']==0
    assert h['deletion_stable_switch_lesions']==0
