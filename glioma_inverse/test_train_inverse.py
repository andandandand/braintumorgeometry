import torch
from train_inverse import observations
from fisher import normalized


def test_observations_do_not_leak_the_simulation_labels():
    # Fixed masks and centers must imply identical network inputs even if mu changes.
    mu = torch.tensor([[6., 3., 12., -3., 0.], [7., 4., 12., -3., 0.]])
    sim = dict(mu=mu, metric=torch.eye(3).repeat(2, 1, 1),
               r=torch.tensor([[10., 20., 8., 23.]]).repeat(2, 1))
    data = observations(sim)
    for x in data["inputs"]:
        torch.testing.assert_close(x[0], x[1])
    torch.testing.assert_close(data["labels"], normalized(mu))
    assert data["target"].shape == (2, 2, 32, 32, 32)
    assert not torch.equal(data["labels"][0], data["labels"][1])
    sim["input_r"] = torch.tensor([[9., 25.], [13., 19.]])
    variable = observations(sim, plain=True)
    assert len(variable["inputs"]) == 1
    assert not torch.equal(variable["inputs"][0][0], variable["inputs"][0][1])
    torch.testing.assert_close(variable["target"], data["target"])
