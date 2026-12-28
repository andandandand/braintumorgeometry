import torch
from evaluate import lookup_ratio, outside


def test_volume_control_and_applicability_domain():
    # Physical cube side is 3 mm, 8 and 27 voxels give these volume-equivalent radii.
    v = torch.tensor([8., 27.])
    rad = (v * 27 * 3 / (4*torch.pi)).pow(1/3)
    table = torch.zeros(3, 5, 4)
    table[1, 2, :2] = rad
    masks = torch.zeros(1, 2, 64, 64, 64)
    masks[0, 0, :2, :2, :2] = 1
    masks[0, 1, :3, :3, :3] = 1
    # Length index 1 on [1,5] gives D/rho=9.
    torch.testing.assert_close(lookup_ratio(masks, table), torch.tensor([9.]))
    assert outside(torch.tensor([[9., 3.], [9., 2.], [1., 4.], [23., 4.]])).tolist() == [False, True, True, True]
