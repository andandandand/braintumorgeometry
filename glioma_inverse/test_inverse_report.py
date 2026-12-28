import json
import pytest

from inverse_report import extract


def test_export_whitelists_aggregates_and_validates_matching(tmp_path):
    seeds = [2027, 2028, 2029]
    arms = ["mse", "global", "aligned", "split"]
    rows = [dict(seed=s, arm=a, warm_hash=str(s), batches_hash=str(s), weight=.01,
                 seed_error_mm=1., outside_real=1, outside_sim=0, real_sensitivity=.2)
            for s in seeds for a in arms]
    stats = dict(mae_log=.1, median_ape_pct=8., within_1_25=.9, mae_mm2=.15,
                 shift_mae_log=.7, real_q_median_mm2=2., real_dice_core=.75, real_dice_whole=.7,
                 mae_log_by_seed={str(s):.1 for s in seeds}, private="excluded")
    effects = dict(delta_mae_log=0., ci95=[-.01, .01], subject_win_fraction=.5)
    arms_data = {a:stats | (dict(vs_mse=effects) if a!="mse" else {}) for a in arms}
    for file, data in [("training",dict(runs=rows)), ("evaluation",dict(runs=rows, volume_mae_log=.18)),
                       ("summary",dict(n_real=100,n_subjects=90,trials_per_subject=4,arms=arms_data))]:
        (tmp_path/(file+".json")).write_text(json.dumps(data))
    out = extract(tmp_path, "fixed")
    assert len(out) == 4 and "excluded" not in repr(out)
    assert out[0]["real_outside_pct"] == pytest.approx(1)
    rows[0]["warm_hash"] = "bad"
    (tmp_path/"training.json").write_text(json.dumps(dict(runs=rows)))
    with pytest.raises(ValueError):
        extract(tmp_path, "fixed")
