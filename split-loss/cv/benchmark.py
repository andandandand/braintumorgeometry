"""Time synthetic training updates on the target GPU before setting the budget."""
import time
import torch
from cv.geometry import auxiliary
from cv.model import UNet, region

if __name__ == "__main__":
    torch.manual_seed(17)
    net = UNet().to("cuda", memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, fused=True)
    x = torch.randn(2, 4, 64, 64, 64, device="cuda").contiguous(memory_format=torch.channels_last_3d)
    y = (x[:, :1] > 1.5).float()
    for arm in ("base", "global", "aligned", "split"):
        for i in range(13):
            if i == 3:
                torch.cuda.synchronize()
                start = time.monotonic()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = net(x).float()
            loss = region(logits, y)
            if arm != "base":
                loss = loss + .1*auxiliary(logits.sigmoid(), y, arm, levels=5)
            loss.backward()
            g = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step()
        torch.cuda.synchronize()
        print(arm, "seconds/update", round((time.monotonic()-start)/10, 4),
              "loss", loss.item(), "grad", g.item())
