"""E11 multi-cohort training of the E02 u5a_wide 3D U-Net (MONAI DynUNet, filters x1.5).

Launch: torchrun --standalone --nproc_per_node=<gpus> train_mc.py configs/<run>.json
Unchanged from E02 U5 (experiments/e02/train3d.py, imported): architecture, CT normalisation (COPD-train affine,
fixed), loss (masked L1 + CE), patch 128^3, batch 4/GPU x 4 GPUs, AdamW lr 1e-3 cosine, warmup 1000, 75k updates,
in-body patch centres, final-step checkpoint. Changed: class head has 30 outputs (common.CLASSES_EXT), training subjects
come from several cohorts (cfg "cohorts": {cohort: n or null=all}), and each sample first draws a cohort uniformly,
then a subject uniformly within it (cohort-balanced). cfg "subset_seed" picks deterministic subsets (size control).
No in-training validation (evaluation is offline, eval.py); copies of the checkpoint at cfg "keep" steps.
Outputs: results/e11/<run>/ (log.jsonl, attempts.jsonl), checkpoints/e11/<run>/{last,step_<k>}.pt.
"""
import argparse, datetime, json, os, shutil, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e02"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import train3d as t3d  # noqa: E402
from train import NORM_PATH, lr_at, normalize  # noqa: E402
from monai.data import DataLoader  # noqa: E402
from common import CLASSES_EXT, COHORTS, subjects  # noqa: E402
from prep import CACHE  # noqa: E402
from truect.data import WORK  # noqa: E402

t3d.C = len(CLASSES_EXT)  # build() reads this module global: 1 density + 30 class outputs


def train_items(cfg):
    """{cohort: [sid, ...]} from TRAIN only; n < all -> first n of a fixed permutation (subset_seed)."""
    out = {}
    for c, n in cfg["cohorts"].items():
        assert c in COHORTS, c
        tr = sorted(subjects(c, "train"))
        if n is not None:
            tr = [tr[i] for i in np.random.default_rng([cfg.get("subset_seed", 20261230), COHORTS.index(c)]).permutation(len(tr))[:n]]
        out[c] = tr
    return out


class Patches(t3d.Patches3D):
    """Cohort-balanced: cohort uniform, then subject uniform (seeded by (seed, i), so resume is exact)."""

    def __init__(self, items, cfg, norm):
        super().__init__(None, cfg, norm)
        self.items = items
        self.cohorts = sorted(items)

    def subject(self, key):
        if key not in self.t:
            c, sid = key
            self.t[key] = {k: np.load(CACHE / c / sid / f"{k}.npy", mmap_mode="r") for k in ("ct", "density", "lab", "centers")}
        return self.t[key]

    def __getitem__(self, i):
        rng = np.random.default_rng([self.cfg["seed"], i])
        c = self.cohorts[rng.integers(len(self.cohorts))]
        t = self.subject((c, self.items[c][rng.integers(len(self.items[c]))]))
        P = self.cfg["patch"]
        cen = t["centers"][rng.integers(len(t["centers"]))] + rng.integers(-P // 4, P // 4 + 1, 3)
        s = np.clip(cen - P // 2, 0, np.maximum(np.array(t["lab"].shape) - P, 0))
        lab = t3d.crop(t["lab"], s, P, 255)
        m = lab != 255
        x = normalize(t3d.crop(t["ct"], s, P, -1024), self.norm)[None]
        d = np.where(m, t3d.crop(t["density"], s, P, 0).astype(np.float32), 0)
        return torch.from_numpy(x), torch.from_numpy(d), torch.from_numpy(lab.astype(np.int64)), torch.from_numpy(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--stop-at", type=int)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    name = Path(args.config).stem
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
    rank, world, lr_ = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(lr_); dev = torch.device("cuda", lr_)
    out_dir, ck_dir = WORK / "results/e11" / name, WORK / "checkpoints/e11" / name
    out_dir.mkdir(parents=True, exist_ok=True); ck_dir.mkdir(parents=True, exist_ok=True)
    ck = ck_dir / "last.pt"
    torch.manual_seed(cfg["seed"]); torch.backends.cudnn.benchmark = True
    norm = json.load(open(NORM_PATH))
    model = t3d.build(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, cfg))
    step, n_skipped = 0, 0
    if ck.exists():
        s = torch.load(ck, map_location="cpu", weights_only=False)
        assert s["cfg"] == cfg and s["norm"] == norm and s["world"] == world, "config/normalisation/GPU count changed"
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sched.load_state_dict(s["sched"])
        step, n_skipped = s["step"], s["n_skipped"]
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[lr_])
    items = train_items(cfg)
    for c, l in items.items():
        assert all((CACHE / c / s / "meta.json").exists() for s in l), (c, "cache incomplete: run prep.py")
    attempt = dict(start_step=step, resumed=ck.exists(), job=os.environ.get("SLURM_JOB_ID"), host=os.uname()[1],
                   world=world, snapshot=os.environ.get("SLURM_SUBMIT_DIR", os.getcwd()), torch=torch.__version__,
                   monai=__import__("monai").__version__, gpu=torch.cuda.get_device_name(), cfg=cfg,
                   n_params=sum(p.numel() for p in model.parameters()), classes=CLASSES_EXT, train_items=items,
                   time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if rank == 0:
        print(json.dumps(attempt), flush=True)
        with open(out_dir / "attempts.jsonl", "a") as f:
            f.write(json.dumps(attempt) + "\n")
    B, G = cfg["batch"], world
    # matched optimiser budget: the global batch (and so the sample sequence per update) is fixed at 16, whether 4 GPUs x 4
    # or 8 GPUs x 2 (sample i depends only on (seed, i); instance norm is per sample, so the update is the same)
    assert B * G == cfg.get("global_batch", 16), (B, G)
    idx = [st * B * G + rank * B + j for st in range(step, cfg["iters"]) for j in range(B)]
    dl = DataLoader(Patches(items, cfg, norm), batch_size=B, sampler=idx, num_workers=cfg["workers"],
                    pin_memory=True, prefetch_factor=4, persistent_workers=True)
    log = open(out_dir / "log.jsonl", "a") if rank == 0 else None
    torch.cuda.reset_peak_memory_stats()
    t_last, t_wait, acc, t_fetch = time.time(), 0.0, {}, time.time()
    ddp.train()
    for x, d, cl, m in dl:
        t_wait += time.time() - t_fetch
        x, d, cl, m = (v.to(dev, non_blocking=True) for v in (x, d, cl, m))
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16):
            out = t3d.split_out(ddp(x))
        L = t3d.loss3d(out, d, cl, m, cfg)
        L["loss"].backward()
        gn = torch.nn.utils.clip_grad_norm_(ddp.parameters(), cfg.get("clip", float("inf")))
        if torch.isfinite(gn):
            opt.step()
        else:
            n_skipped += 1
        sched.step(); step += 1
        for k, v in L.items():
            acc.setdefault(k, []).append(float(v.detach()))
        acc.setdefault("gnorm", []).append(float(gn))
        if rank == 0 and (step % cfg["log_every"] == 0 or step == cfg["iters"]):
            torch.cuda.synchronize(); dt = time.time() - t_last
            rec = dict(step=step, **{k: float(np.mean(v)) for k, v in acc.items()}, lr=sched.get_last_lr()[0],
                       sec_per_it=dt / len(acc["gnorm"]), data_wait_frac=t_wait / dt, n_skipped=n_skipped,
                       peak_vram_gb=torch.cuda.max_memory_allocated() / 2**30, job=attempt["job"])
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
        if step % cfg["log_every"] == 0:
            t_last, t_wait, acc = time.time(), 0.0, {}
        if rank == 0 and (step % cfg["ckpt_every"] == 0 or step == cfg["iters"] or step == args.stop_at):
            tmp = ck.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                            n_skipped=n_skipped, cfg=cfg, norm=norm, world=world, classes=CLASSES_EXT), tmp)
            os.replace(tmp, ck)
            if step in cfg.get("keep", []):
                shutil.copy(ck, ck_dir / f"step_{step}.pt")
        if step == args.stop_at:
            dist.barrier(); print(f"--stop-at {step}", flush=True)
            break
        t_fetch = time.time()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
