"""Learn-Morph-Infer pilot. Only the two observation masks enter the encoder."""
import hashlib
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F

from fisher import points, radii, physical, render
if (Path(__file__).resolve().parents[1] / "split-loss").is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "split-loss"))
from cv.geometry import auxiliary

ARMS = ("mse", "global", "aligned", "split")
STEPS, WARM, BATCH = 600, 100, 12


def batches(n, seed):
    return torch.randint(n, (STEPS, BATCH), generator=torch.Generator().manual_seed(seed+500))


def features(masks, plain=False):
    """Fixed summaries and downsampled spatial input, all computed from binary observations."""
    if plain:
        return ((2*masks[:, :1]+masks[:, 1:])/3,)
    flat = masks.flatten(2)
    vol = flat.sum(-1).clamp_min(1.)
    center = (flat[:, 0] @ points(64, masks.device, masks.dtype))/vol[:, :1]
    eq = (vol*(27*3/(4*torch.pi))).pow(1/3)
    sizes = torch.stack([(eq[:, 0]-20)/10, (eq[:, 1]-30)/10,
                         (eq[:, 1]-eq[:, 0]-10)/5], 1)
    image = F.avg_pool3d((2*masks[:, :1]+masks[:, 1:])/3, 2)
    return image, sizes, center


class Inverse(nn.Module):
    """Compact 3D residual encoder, mask-derived size features and a seed residual."""
    def __init__(self, plain=False):
        super().__init__()
        from physicsnemo.models.srrn.super_res_net import ConvolutionalBlock3d, ResidualConvBlock3d
        from physicsnemo.models.mlp import FullyConnected
        self.plain = plain
        width = 16
        layers = [ConvolutionalBlock3d(1, width, 7 if plain else 5, stride=2, activation_fn=nn.ReLU())]
        for stage in range(4):
            layers.extend([ResidualConvBlock3d(n_layers=4 if plain else 2, conv_layer_size=width,
                                               activation_fn=nn.ReLU()), nn.ReLU()])
            if stage != 3:
                layers.append(nn.MaxPool3d(2))
        self.encoder = nn.Sequential(*layers, nn.AdaptiveAvgPool3d(1), nn.Flatten(1))
        self.head = (nn.Linear(width, 5) if plain else
                     FullyConnected(in_features=width+3, out_features=5, layer_size=64,
                                    num_layers=2, activation_fn="silu"))

    def forward(self, image, sizes=None, center=None):
        encoded = self.encoder(image)
        if self.plain:
            return self.head(encoded)
        z = self.head(torch.cat((encoded, sizes), 1))
        return torch.cat((z[:, :2], center/64+.1*z[:, 2:]), 1)


def dice(pred, ref):
    a, b = pred.flatten(2) >= .5, ref.flatten(2) >= .5
    return 2*(a & b).sum(-1)/(a.sum(-1)+b.sum(-1))


def compare_geometry(z, metric, table, target, arm):
    mu = physical(z)
    masks = render(mu[:, 2:], metric, radii(mu, table)[:, :2], n=32)
    return auxiliary(masks, target, arm, spacing=6., levels=4)


def state_hash(model):
    h = hashlib.sha256()
    for tensor in model.state_dict().values():
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def calibrate(model, data, schedule, table):
    """Use training-only median output gradients, leaving batch statistics fixed."""
    model.eval()
    norms = []
    for idx in schedule[:16]:
        with torch.no_grad():
            z = model(*(v[idx] for v in data["inputs"]))
        z.requires_grad_()
        terms = [(z-data["labels"][idx]).square().mean()]
        for arm in ARMS[1:]:
            terms.append(compare_geometry(z, data["metric"][idx], table, data["target"][idx], arm))
        norms.append(torch.stack([torch.autograd.grad(t, z)[0].norm() for t in terms]))
    medians = torch.stack(norms).median(0).values
    if not torch.isfinite(medians).all() or medians.min() <= 0:
        raise ValueError("Invalid training gradient calibration")
    model.train()
    return {arm: float(.1*medians[0]/v) for arm, v in zip(ARMS[1:], medians[1:])}
