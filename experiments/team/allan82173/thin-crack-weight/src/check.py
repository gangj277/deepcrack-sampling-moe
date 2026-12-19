"""Quick CPU check without data or training.

- U-Net parameter count (team common protocol: 1,942,577)
- forward pass on one 256 x 256 tile
- thin-crack mask on a synthetic label (a 1 px line is thin, a 9 px band is not)
- thin_weighted with w = 1 equals the baseline loss, and w > 1 changes only the BCE term
"""
import numpy as np
import torch

from data import thin_mask
from losses import bce_dice, soft_dice, thin_weighted
from model import UNet

torch.manual_seed(0)
net = UNet().eval()
n_params = sum(p.numel() for p in net.parameters())
assert n_params == 1_942_577, n_params

with torch.no_grad():
    logit = net(torch.rand(1, 3, 256, 256))
assert logit.shape == (1, 1, 256, 256), logit.shape

lab = np.zeros((256, 256), np.uint8)
lab[40, 20:230] = 1            # 1 px line   -> thin
lab[120:129, 20:230] = 1       # 9 px band   -> not thin
th = thin_mask(lab)
assert th[40, 100] and not th[124, 100], "thin mask"

y = torch.from_numpy(lab).float()[None, None]
thin = torch.from_numpy(th.astype(np.float32))[None, None]
base = bce_dice(logit, y)
assert torch.allclose(thin_weighted(logit, y, thin, 1.0), base), "w=1 must equal the baseline"
w5 = thin_weighted(logit, y, thin, 5.0)
assert not torch.allclose(w5, base), "w=5 must change the BCE term"

print(f"ok · parameters {n_params:,} · output {tuple(logit.shape)} · thin pixels {int(th.sum())} "
      f"· loss x1 {base.item():.4f} · x5 {w5.item():.4f}")
