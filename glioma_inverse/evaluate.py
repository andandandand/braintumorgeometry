"""Evaluate measured recovery only on simulations. Real masks test fit and sensitivity."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

from aggregate import SEEDS, ARMS, aggregate
from fisher import physical, radii, ratio, render
from inverse import Inverse, dice, features, state_hash


def lookup_ratio(masks, table):
    """Simple control. Match observed equivalent radii to the nearest solver entry."""
    volume = masks.flatten(2).sum(-1)*27
    obs = (volume*3/(4*torch.pi)).pow(1/3)
    diff = obs[:, None, None] - table[None, :, :, :2]
    i = diff.square().sum(-1).flatten(1).argmin(1) // table.shape[1]
    return (1 + 4*i/(table.shape[0]-1)).square()


def outside(mu):
    length, tau = mu[:, 0]/mu[:, 1], mu[:, 1]**2
    return (length < 1) | (length > 5) | (tau < 6) | (tau > 18)


def predict(model, inputs):
    return torch.cat([physical(model(*(x[i:i+16] for x in inputs)))
                      for i in range(0, len(inputs[0]), 16)])


def concat(rows):
    return tuple(torch.cat(x) for x in zip(*rows))


@torch.no_grad()
def evaluate(root, mode):
    plain = mode == "plain"
    source = root if mode == "fixed" else root / "variable"
    folder = root if mode == "fixed" else root / mode
    report = json.loads((folder / "training.json").read_text())
    assert mode == report.get("mode", "fixed")
    sim = torch.load(source / "validation.pt", weights_only=True, map_location="cuda")
    table = torch.load(source / "train.pt", weights_only=True, map_location="cuda")["table"]
    q = ratio(sim["mu"])
    data, shifted, control, shift_control = [], [], [], []
    for i in range(0, len(q), 16):
        s = slice(i, i+16)
        obs = sim.get("input_r", sim["r"])[s, :2]
        both = torch.cat((obs, sim["r"][s, 2:]), dim=1)
        m = render(sim["mu"][s, 2:], sim["metric"][s], both, soft=False)
        if not (m.flatten(2).sum(2) > 0).all():
            raise ValueError("Empty simulated mask")
        data.append(features(m[:, :2], plain))
        shifted.append(features(m[:, 2:], plain))
        control.append(lookup_ratio(m[:, :2], table))
        shift_control.append(lookup_ratio(m[:, 2:], table))
    data, shifted = concat(data), concat(shifted)
    qc = dict(volume_mae_log=float((torch.cat(control)/q).log().abs().mean()),
              volume_shift_mae_log=float((torch.cat(shift_control)/q).log().abs().mean()), runs=[])
    observed = torch.tensor(np.load(root / "validation.npy"), device="cuda")
    real = (observed >= 14).float()
    # Vary pooled occupancy cutoffs on the same real masks, no patient truth implied.
    real_data = concat([features(x, plain) for x in real.split(16)])
    perturb = concat([features((x >= 9).float(), plain) for x in observed.split(16)])
    model = Inverse(plain).cuda().eval()
    for seed in SEEDS:
        records = [r for r in report["runs"] if r["seed"] == seed]
        assert [r["arm"] for r in records] == list(ARMS)
        for key in ("warm_hash", "batches_hash"):
            assert len({r[key] for r in records}) == 1
        for record in records:
            name = f"{seed}-{record['arm']}"
            model.load_state_dict(torch.load(folder / (name+".pt"), weights_only=True, map_location="cuda"))
            if state_hash(model) != record["final_hash"]:
                raise RuntimeError("Checkpoint state mismatch")
            pred, stress = predict(model, data), predict(model, shifted)
            real_mu = predict(model, real_data)
            changed = predict(model, perturb)
            if not all(torch.isfinite(x).all() for x in (pred, stress, real_mu, changed)):
                raise ArithmeticError("Nonfinite parameters")
            real_dice = []
            for i in range(0, len(real), 16):
                s = slice(i, i+16)
                dec = render(real_mu[s, 2:], sim["real_metric"][s],
                             radii(real_mu[s], table)[:, :2], soft=False)
                real_dice.append(dice(dec, real[s]))
            q_hat = ratio(pred)
            np.savez(folder / (name+".npz"), q_true=q.cpu().numpy().reshape(-1, 4),
                     q_pred=q_hat.cpu().numpy().reshape(-1, 4),
                     q_shift=ratio(stress).cpu().numpy().reshape(-1, 4),
                     real_q=ratio(real_mu).cpu().numpy(),
                     real_dice=torch.cat(real_dice).cpu().numpy(),
                     mu_true=sim["mu"].cpu().numpy(), mu_pred=pred.cpu().numpy(),
                     real_mu=real_mu.cpu().numpy(), real_perturbed=ratio(changed).cpu().numpy())
            qc["runs"].append(dict(seed=seed, arm=record["arm"],
                                   outside_real=int(outside(real_mu).sum()),
                                   outside_sim=int(outside(pred).sum()),
                                   outside_shift=int(outside(stress).sum()),
                                   real_sensitivity=float((ratio(changed)/ratio(real_mu)).log().abs().mean()),
                                   seed_error_mm=float((pred[:, 2:]-sim["mu"][:, 2:]).norm(dim=1).mean())))
            print(name, "verified, mean absolute log ratio error", float((q_hat/q).log().abs().mean()))
    (folder / "evaluation.json").write_text(json.dumps(qc, indent=2, allow_nan=False)+"\n")
    aggregate(folder)


if __name__ == "__main__":
    mode, = sys.argv[1:]
    if mode not in ("fixed", "variable", "plain"):
        raise ValueError("Invalid protocol")
    evaluate(Path("/out"), mode)
