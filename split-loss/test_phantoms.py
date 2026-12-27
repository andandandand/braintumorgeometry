import pytest
import torch
from phantoms import lobulated, patches, compare, spatial_summary
from split_loss import surface_area, box_pyramid

D = dict(device="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float64)


@pytest.mark.parametrize("kind", ["lobes", "patch"])
def test_mirrored_tumor(kind):
    g = lobulated(0, **D) if kind=="lobes" else patches(**D)
    assert g.shape == (1,1,96,96,96)
    p = g.flip(-1)
    assert not torch.equal(g>.5,p>.5)
    metrics, maps, _ = compare(p,g)
    assert metrics["count"] < 1e-24 and metrics["moments"] < 1e-24
    assert metrics["mass_sort_max_mm2"] < 1e-9
    assert metrics["split"] > 1e-5
    assert 0 < metrics["dice"] < 1
    assert sum(m.sum().item() for m in maps)/len(maps)==pytest.approx(metrics["split"])
    if kind=="patch":
        a, b = [box_pyramid(surface_area(m),5) for m in (p,g)]
        for i in range(3):
            torch.testing.assert_close(a[i], b[i], atol=1e-9, rtol=0)
        assert abs(a[3]-b[3]).max()>1
        assert (maps[2]>1e-11).sum()==2


def test_identical_and_nontrivial_control():
    g = lobulated(0, **D)
    exact = compare(g,g)[0]
    assert exact["count"] == exact["moments"] == 0
    assert exact["split"]<1e-13 and exact["dice"]==1.
    eroded = lobulated(0, offset=-3., **D)
    out = compare(eroded,g)[0]
    assert min(out[k] for k in ["count","moments","split"])>1e-6
    assert spatial_summary(g)["connected_components"]==1


def test_sibling_swap_on_connected_surface():
    from phantoms import terminal_ridges
    g = terminal_ridges(**D)
    p = g.flip(-1)
    out = compare(p,g)[0]
    assert out["dice"] < 1 and spatial_summary(g)["connected_components"]==1
    assert out["aligned_l1_by_grid"][-1] > .001
    assert max(out["aligned_l1_by_grid"][:-1]) < 1e-12
    assert max(out[k] for k in ("split","moments","count")) < 1e-13


def test_public_loss_matches_experiment_and_guides_blend():
    from split_loss import SurfaceSplitLoss
    from experiment import blend_fit
    g = lobulated(0, **D)
    p = g.flip(-1)
    loss = SurfaceSplitLoss()
    assert loss(p,g).item() == pytest.approx(compare(p,g)[0]["split"])
    history = blend_fit(p,g,steps=25)
    assert history[0]["alpha"] == pytest.approx(.1)
    assert history[-1]["alpha"] > .9
    assert history[-1]["loss"] < history[0]["loss"]*.05
