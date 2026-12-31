"""Offline report tests use only fabricated paired summaries."""
import csv
import json

import pytest


def _study(folder, observed):
    folder.mkdir()
    cases = [f"C{i:02d}" for i in range(1, 11)]
    counts = dict(expected=6, same=4, tie=0, opposite=0)
    all_expected = dict(expected=10, same=0, tie=0, opposite=0)
    native = "same" if observed else "expected"
    reversal = dict(
        native_counts=dict(expected=0, same=10, tie=0, opposite=0) if observed else all_expected,
        placement_counts=dict(expected=60, same=40, tie=0, opposite=0),
        synthetic_mean_counts=all_expected,
        cases=[dict(case=c, native=native, synthetic_mean="expected", host_counts=counts)
               for c in cases],
    )
    endpoints, rows = [], []
    for model in ("local", "fk", "regional", "global", "local_minus_regional"):
        for cutoff, base in zip((.1, .2, .3, .5), (22, 18, 12, 9)):
            synthetic, change, low, high = base, .125 if observed else -.75, -.5, .5
            if model == "local_minus_regional":
                synthetic = -.2 if cutoff <= .2 else .2
                change = -.4 if observed else 0
                # Coincident values in the primary report at 0.20.
                low, high = (0, 0) if cutoff <= .2 else (-.3, .2)
            elif model == "regional":
                synthetic -= -.2 if cutoff <= .2 else .2
                change += .4 if observed else 0
                high = .6
            result = dict(model=model, cutoff=cutoff, native_ml=synthetic+change,
                          synthetic_ml=synthetic, change_ml=change)
            endpoints.append(dict(**result, change_ci95_ml=[change, change],
                                  below_hosts=10 if change < low else 0, above_hosts=0,
                                  outside_hosts=10 if change < low else 0))
            for case in cases:
                rows.append(dict(**result, case=case, host_min_ml=synthetic+low,
                                 host_max_ml=synthetic+high,
                                 host_range_position="below" if change < low else "within",
                                 native_reversal=native, expected_hosts=6, unused="PRIVATE_PATH"))
    summary = dict(day=56, method="observed" if observed else "native",
                   n_lesions=10, n_hosts=10, n_draws=8, endpoints=endpoints,
                   bootstrap=dict(unit="lesion", seed=2027, replicates=20000),
                   reversal=reversal, source="PRIVATE_ID</script><img src=x>")
    (folder / "summary.json").write_text(json.dumps(summary))
    with (folder / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(reversed(rows))


@pytest.fixture
def reports(tmp_path):
    _study(tmp_path / "primary", False)
    _study(tmp_path / "observed", True)
    return ["--report", str(tmp_path / "primary"), "--sensitivity", str(tmp_path / "observed"),
            "--out", str(tmp_path / "comparison.html")]


def test_offline_paired_report_keeps_denominators_and_differences_private(reports, tmp_path):
    from glioma_twin.native_report import main
    main(reports)
    out = tmp_path / "comparison.html"
    assert out.stat().st_mode & 0o777 == 0o600
    page = out.read_text()
    for value in ("17.250", "18.125", "−0.750", "+0.125", "+0.875", "60/100", "10/10", "0/10"):
        assert value in page
    assert "PRIVATE_" not in page and str(tmp_path) not in page
    assert "https://" not in page and "http://" not in page
    assert 'value="local_minus_regional"' in page and 'value="0.50"' in page
    assert "NaN" not in page and "Infinity" not in page


def test_swapped_tissue_assumptions_are_rejected(reports):
    from glioma_twin.native_report import main
    reports[1], reports[3] = reports[3], reports[1]
    with pytest.raises(ValueError):
        main(reports)


@pytest.mark.parametrize("error", ["unknown_case", "duplicate", "omission", "different_hosts",
                                    "wrong_direction", "nonfinite", "mixed_summary"])
def test_mismatched_results_never_replace_an_existing_report(reports, tmp_path, error):
    from glioma_twin.native_report import main
    out = tmp_path / "comparison.html"
    out.write_text("previous")
    path = tmp_path / "observed" / "paired.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if error == "unknown_case":
        rows[0]["case"] = "subject_name"
    elif error == "duplicate":
        rows[-1] = rows[0]
    elif error == "omission":
        rows.pop()
    elif error == "different_hosts":
        rows[0]["host_max_ml"] = "1.5"
    elif error == "wrong_direction":
        rows[-1]["change_ml"] = "-0.125"
    elif error == "nonfinite":
        rows[-1]["native_ml"] = "nan"
    elif error == "mixed_summary":
        summary = tmp_path / "observed" / "summary.json"
        summary.write_text((tmp_path / "primary" / "summary.json").read_text())
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        main(reports)
    assert out.read_text() == "previous"
