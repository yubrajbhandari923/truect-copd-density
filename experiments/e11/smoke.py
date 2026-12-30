"""CPU smoke test of the E11 data path: cohort-balanced patches from the cache and the 30-class network (no training)."""
import json, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_mc as T  # noqa: E402

cfg = json.load(open(Path(__file__).parent / "configs" / sys.argv[1]))
items = {c: v for c, v in T.train_items(cfg).items() if all((T.CACHE / c / s / "meta.json").exists() for s in v)}
print({c: len(v) for c, v in items.items()})
ds = T.Patches(items, cfg, json.load(open(T.NORM_PATH)))
t0 = time.time()
for i in range(6):
    x, d, cl, m = ds[i]
    assert x.shape == (1, 128, 128, 128) and torch.isfinite(x).all() and (cl[m] < 30).all() and (d[m] > 0).all(), i
    print(i, float(x.mean()), float(d[m].mean()), int(m.sum()), np.bincount(cl[m].numpy(), minlength=30).nonzero()[0].tolist())
print("6 patches", round(time.time() - t0, 1), "s")
net = T.t3d.build(cfg)
print("params", sum(p.numel() for p in net.parameters()), "out channels", net(torch.zeros(1, 1, 64, 64, 64)).shape[1])
