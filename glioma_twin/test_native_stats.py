"""Hand-checkable matched lesions, unequal host effects and voxel-level ties."""
import csv
import json

import pytest


@pytest.fixture
def study(tmp_path):
    root = tmp_path / "native"
    synthetic = tmp_path / "anatomy.csv"
    arms = ("fk", "hybrid", "randomized", "regional")
    models = ("fk", "local", "global", "regional")
    cuts = (.1, .2, .3, .5)
    with synthetic.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["brain", "case", "draw", "seed", "cutoff", "model",
                         "volume_ml", "draw_reversal"])
        for i in range(10):
            case = f"C{i+1:02d}"
            folder = root / case
            folder.mkdir(parents=True)
            rows = []
            for k, base in enumerate((18, 13, 9, 5)):
                # Large lesion effects cancel within pairs. In five native cases
                # the volume falls 1 mL short of the host mean, in five it exceeds it.
                base += i
                offset = -.1 if i < 5 else 1.9
                values = {arm: [] for arm in arms}
                for d in range(8):
                    local = base + offset + .1*d
                    gap = (-.2, -.3, .35, .1)[k]
                    if k == 1 and i < 2:
                        gap = ((-.001 if d < 4 else .001) if i == 0 else
                               (-.008 if d == 0 else .001))
                    native = (base + offset, local, base + (0 if i < 5 else 1.8), local - gap)
                    for arm, v in zip(arms, native):
                        values[arm].append(round(v, 3))
                    for b in range(10):
                        fk = base + .2*b
                        local = fk + .1*d
                        gap = (-.2, -.2, .25 if b < 6 else -.25, .1)[k]
                        for name, v in zip(models, (fk, local, fk, local - gap)):
                            writer.writerow([f"B{b+1:02d}", case, d+1, 42+d, f"{cuts[k]:.2f}",
                                             name, f"{v:.3f}", "expected" if b < 6 else "same"])
                rows.append(dict(cutoff=cuts[k], draw_volumes_ml=values,
                                 volume_ml={a: vals[0] for a, vals in values.items()}))
            audit = dict(verified=True, draws=8, cutoff=.2, last_day_cutoffs=rows,
                         frames=[dict(day=day) for day in (0, 7, 14, 28, 56)])
            (folder/"checks.json").write_text(json.dumps(audit))
            baseline = dict(day=0, **{a+"_volume_ml": 5+i for a in arms})
            final = dict(day=56, **{a+"_volume_ml": rows[1]["volume_ml"][a] for a in arms})
            settings = dict(seed=42, shuffle_seed=1042, spacing_mm=1, ensemble=8, regional=True,
                            frames=[baseline, final], cutoff=.2,
                            time_refinement=1, patch_mm=4, rho=.025, contrast=.5)
            (folder/"comparison.json").write_text(json.dumps(settings))
            (folder/"case.qc.json").write_text(json.dumps(dict(
                case=case, native_day0_ml=5+i, reference_day0_ml=5+i+.01,
                split="train", position="native", coverage=1, method="native")))
    return root, synthetic


def test_paired_lesion_bootstrap_and_host_range(study, tmp_path):
    from glioma_twin.native_stats import main
    root, synthetic = study
    out = tmp_path / "report"
    main(["--native", str(root), "--synthetic", str(synthetic), "--out", str(out)])
    result = json.loads((out / "summary.json").read_text())
    assert result["method"] == "native"
    assert (result["day"], result["n_lesions"], result["n_hosts"], result["n_draws"]) == (56, 10, 10, 8)
    endpoints = {(e["model"], e["cutoff"]): e for e in result["endpoints"]}
    assert len(endpoints) == 20
    local = endpoints["local", .2]
    assert local["native_ml"] == pytest.approx(18.75)
    assert local["synthetic_ml"] == pytest.approx(18.75)
    assert local["change_ml"] == pytest.approx(0)
    # Ten independent +/-1 effects give a binomial(10, .5) interval, k=2..8.
    assert local["change_ci95_ml"] == pytest.approx([-.6, .6])
    assert (local["below_hosts"], local["above_hosts"], local["outside_hosts"]) == (5, 5, 10)
    assert endpoints["global", .2]["outside_hosts"] == 0  # equal to a range edge
    with (out / "paired.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 200
    row, = [r for r in rows if (r["case"], r["model"], r["cutoff"]) == ("C01", "local", "0.20")]
    assert [float(row[k]) for k in ("native_ml", "synthetic_ml", "change_ml",
                                   "host_min_ml", "host_max_ml")] == pytest.approx(
                                       [13.25, 14.25, -1, 13.35, 15.15])
    assert (row["host_range_position"], row["native_reversal"], row["expected_hosts"]) == ("below", "tie", "6")
    for path in (out / "paired.csv", out / "summary.json"):
        assert path.stat().st_mode & 0o077 == 0


def test_reversal_classifies_paired_draw_means_at_each_placement(study):
    from glioma_twin.native_stats import summarize
    report, _ = summarize(*study)
    reversal = report["reversal"]
    assert reversal["native_counts"] == dict(expected=9, opposite=0, same=0, tie=1)
    assert reversal["placement_counts"] == dict(expected=60, opposite=0, same=40, tie=0)
    assert reversal["synthetic_mean_counts"]["expected"] == 10
    assert reversal["cases"][0]["native"] == "tie"
    assert reversal["cases"][1]["native"] == "expected"  # one voxel over eight draws
    assert reversal["cases"][1]["host_counts"]["expected"] == 6
    endpoints = {(e["model"], e["cutoff"]): e for e in report["endpoints"]}
    low, high = (endpoints["local_minus_regional", c] for c in (.2, .3))
    assert low["native_ml"] == pytest.approx(-.2400125)
    assert low["synthetic_ml"] == pytest.approx(-.2)
    assert low["change_ml"] == pytest.approx(-.0400125)
    assert high["change_ml"] == pytest.approx(.30)
    assert high["change_ci95_ml"] == pytest.approx([.30, .30])
    assert high["above_hosts"] == 10


def test_native_band_uses_paired_voxel_totals_before_rounding(study):
    from glioma_twin.native_stats import summarize
    report, rows = summarize(*study)
    tied, fragile, stable = report["reversal"]["cases"][:3]
    assert tied["native_band_ml"] == pytest.approx(
        dict(local=4, regional=4.35, local_minus_regional=-.35))
    # The low-cutoff gap is just one negative voxel summed over eight draws.
    assert fragile["native_band_ml"] == pytest.approx(
        dict(local=4, regional=4.350125, local_minus_regional=-.350125))
    assert stable["native_band_ml"] == pytest.approx(
        dict(local=4, regional=4.65, local_minus_regional=-.65))
    assert not {"native_band_ml", "native_draw_counts", "native_omit_one_counts"} & rows[0].keys()


def test_individual_draws_and_seven_draw_means_have_distinct_tallies(study):
    from glioma_twin.native_stats import summarize
    report, _ = summarize(*study)
    tied, fragile, stable = report["reversal"]["cases"][:3]
    assert tied["native_omit_one_counts"] == dict(expected=4, opposite=0, same=4, tie=0)
    assert fragile["native_draw_counts"] == dict(expected=1, opposite=0, same=7, tie=0)
    assert fragile["native_omit_one_counts"] == dict(expected=7, opposite=0, same=1, tie=0)
    assert stable["native_omit_one_counts"] == dict(expected=8, opposite=0, same=0, tie=0)


@pytest.mark.parametrize("index,wrong", [
    (0, "B11"), (1, "C00"), (2, "9"), (3, "43"), (4, "0.4"), (5, "hybrid"),
    (6, "18.0015"), (6, "nan"), (6, "17.999"), (7, "tie"),
    ("header", "volume_mm3"), ("duplicate", None), ("missing", None),
])
def test_rejects_mixed_incomplete_or_inconsistent_synthetic_rows(study, index, wrong):
    from glioma_twin.native_stats import summarize
    root, path = study
    lines = path.read_text().splitlines()
    if index == "duplicate":
        lines[-1] = lines[1]
    elif index == "missing":
        lines.pop()
    elif index == "header":
        lines[0] = lines[0].replace("volume_ml", wrong)
    else:
        fields = lines[1].split(",")
        fields[index] = wrong
        lines[1] = ",".join(fields)
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError):
        summarize(root, path)


@pytest.mark.parametrize("file,field,wrong", [
    ("checks", "verified", False), ("checks", "draws", 7), ("checks", "frames", [{"day": 55}]),
    ("comparison", "seed", 7), ("comparison", "shuffle_seed", 0), ("comparison", "spacing_mm", 2),
    ("comparison", "time_refinement", 2), ("comparison", "rho", .01),
    ("case.qc", "case", "C03"), ("case.qc", "native_day0_ml", 5),
    ("case.qc", "method", "observed"), ("case.qc", "split", "validation"),
    ("case.qc", "position", "synthetic"), ("case.qc", "coverage", .95),
])
def test_rejects_unverified_native_or_mixed_runs(study, file, field, wrong):
    from glioma_twin.native_stats import summarize
    path = study[0] / "C05" / f"{file}.json"
    doc = json.loads(path.read_text())
    doc[field] = wrong
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        summarize(*study)


def test_rejects_duplicate_case_files(study):
    from glioma_twin.native_stats import summarize
    path = study[0] / "C03/checks.json"
    path.unlink()
    path.symlink_to(study[0] / "C02/checks.json")
    with pytest.raises(ValueError):
        summarize(*study)


def test_rejects_misfiled_audits_despite_unique_files(study):
    from glioma_twin.native_stats import summarize
    (study[0] / "C04/checks.json").write_bytes((study[0] / "C05/checks.json").read_bytes())
    with pytest.raises(ValueError):
        summarize(*study)


def test_cross_reference_must_match_audit_and_receipt(study, tmp_path, monkeypatch):
    from glioma_twin import native_stats
    import hashlib
    _, source = study
    receipt = tmp_path/'reference.sha256'
    receipt.write_text(hashlib.sha256(source.read_bytes()).hexdigest()+'  anatomy.csv\n')
    expected = native_stats._synthetic(source)
    monkeypatch.setattr(native_stats, '_load', lambda folder: (expected, (42,1042,.025,.5,4.,1)))
    native_stats.verify_reference(source, receipt)
    expected[0,0,0,0,0] += 1
    with pytest.raises(ValueError, match="audit"):
        native_stats.verify_reference(source, receipt)
    receipt.write_text('f'*64 + '  anatomy.csv\n')
    with pytest.raises(ValueError, match="digest"):
        native_stats.verify_reference(source, receipt)


def test_time_course_is_paired_by_lesion_and_rejects_bad_days(tmp_path):
    from glioma_twin.native_stats import trajectory
    from glioma_twin.anatomy_stats import ARMS, LESIONS, BRAINS
    for i, case in enumerate(LESIONS):
        for j, host in enumerate(('native',*BRAINS)):
            p = tmp_path/host/case
            p.mkdir(parents=True)
            frames = [dict(day=d,ensemble_volume_ml={a: dict(mean=i+2+j+d/100) for a in ARMS})
                      for d in (0,7,14,28,56)]
            (p/'checks.json').write_text(json.dumps(dict(verified=True, frames=frames, cutoff=.2)))
    rows = trajectory(tmp_path/'native', tmp_path)
    assert len(rows) == 20
    first = rows[0]
    assert first['day'] == 0 and first['model'] == 'fk'
    assert first['native_ml'] == 6.5 and first['synthetic_ml'] == 12.
    assert first['change_ml'] == -5.5
    frames[2]['day'] = 15
    (p/'checks.json').write_text(json.dumps(dict(verified=True, frames=frames, cutoff=.2)))
    with pytest.raises(ValueError):
        trajectory(tmp_path/'native', tmp_path)
