import numpy as np
import torch
from trials import draw, table_for
from fisher import ratio, radii


def test_four_parameter_draws_per_source_fit_the_box():
    centers = torch.tensor([[15., 23., 0.], [50., -4., -12.]])
    metrics = torch.eye(3).repeat(2, 1, 1)
    table = table_for("train")
    mu, metric, r = draw(centers, metrics, table, 102)
    assert mu.shape == (8, 5)
    assert (ratio(mu) > 1).all() and (ratio(mu) < 21).all()
    assert (r[:, 2] > 0).all() and (r[:, 3] < 94-mu[:, 2:].abs().amax(1)).all()
    assert torch.allclose(radii(mu, table), r)
    torch.testing.assert_close(mu[:, 2:], centers.repeat_interleave(4, 0))
    torch.testing.assert_close(metric, metrics.repeat_interleave(4, 0))
    repeated = draw(centers, metrics, table, 102)[0]
    torch.testing.assert_close(mu, repeated)
    assert torch.unique(ratio(mu)).numel() == len(mu)
