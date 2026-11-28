"""
Language of Parallelism - prototype model (v0).

Writer (encoder): all N new variable values -> new shared state G, in one
parallel step. No decoder is involved in writing.
Reader (decoder): every variable queries G with its own identity, and all N
values are read back in parallel.

Variables are identified by their grid coordinates (Fourier features), not by
a lookup table, so the parameter count does not depend on N: the same model
works for 2,048 or 1,000,000 variables.

On a PC:    python lop_prototype.py   -> prints the parameter breakdown only
On Kaggle:  the same file trains on ERA5 2m temperature (64x32, INT8) and
            writes lop_v0.pt, results.json and results.png to /kaggle/working
"""
import glob
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    width: int = 32                    # hidden size inside writer and reader
    heads: int = 4                     # attention heads
    slots: int = 16                    # K: slots in G
    slot_dim: int = 8                  # D: numbers per slot, so G holds K*D values
    n_freq: int = 8                    # Fourier frequencies per coordinate
    mlp_ratio: int = 2
    periodic: tuple = (False, False)   # per axis, e.g. (False, True) for (lat, lon)

    @property
    def g_size(self):
        return self.slots * self.slot_dim


@dataclass
class TrainConfig:
    batch: int = 256
    lr: float = 2e-3
    warmup: int = 500
    steps: int = 20000
    max_minutes: float = 45.0          # the schedule ends early if the GPU is slower than expected
    eval_every: int = 2000


TRAIN_END, VAL_END = 87_660, 90_584    # map index of 2019-01-01 and 2021-01-01 (6-hourly from 1959-01-01)
TOL2, TOL3 = 5.1, 7.65                 # 2% and 3% of the 255-step INT8 range
OUT = "/kaggle/working"


def mlp(dim_in, dim_hidden, dim_out):
    return nn.Sequential(nn.Linear(dim_in, dim_hidden), nn.GELU(), nn.Linear(dim_hidden, dim_out))


class FourierFeatures(nn.Module):
    """(N, 2) coordinates in [0, 1] -> (N, 4 * n_freq) sin/cos features. No parameters."""

    def __init__(self, n_freq, periodic):
        super().__init__()
        # periodic axes use 2*pi so both edges meet; other axes use pi so they stay apart
        scale = torch.tensor([2 * math.pi if p else math.pi for p in periodic])
        self.register_buffer("w", scale[:, None] * 2.0 ** torch.arange(n_freq))

    def forward(self, coords):
        x = coords[..., None] * self.w
        return torch.cat([x.sin(), x.cos()], -1).flatten(-2)


class Writer(nn.Module):
    """Encoder: all N values -> G (B, K, D), bounded to (-1, 1) so it can be stored as INT8."""

    def __init__(self, c):
        super().__init__()
        W = c.width
        self.value_in = nn.Linear(1, W)
        self.token_norm = nn.LayerNorm(W)
        self.token_mlp = mlp(W, c.mlp_ratio * W, W)
        self.slot_queries = nn.Parameter(torch.randn(c.slots, W) * 0.02)
        self.q_norm = nn.LayerNorm(W)
        self.kv_norm = nn.LayerNorm(W)
        self.attn = nn.MultiheadAttention(W, c.heads, batch_first=True)
        self.slot_norm = nn.LayerNorm(W)
        self.slot_mlp = mlp(W, c.mlp_ratio * W, W)
        self.out_norm = nn.LayerNorm(W)
        self.to_g = nn.Linear(W, c.slot_dim)

    def forward(self, ident, values):
        # ident: (N, W) variable identities; values: (B, N) scaled to [-1, 1]
        tok = ident + self.value_in(values[..., None])
        tok = tok + self.token_mlp(self.token_norm(tok))
        kv = self.kv_norm(tok)
        s = self.slot_queries.expand(values.shape[0], -1, -1)
        s = s + self.attn(self.q_norm(s), kv, kv, need_weights=False)[0]
        s = s + self.slot_mlp(self.slot_norm(s))
        return torch.tanh(self.to_g(self.out_norm(s)))


class Reader(nn.Module):
    """Decoder: each variable attends over the K slots of G and predicts its own value."""

    def __init__(self, c):
        super().__init__()
        W = c.width
        self.from_g = nn.Linear(c.slot_dim, W)
        self.slot_pos = nn.Parameter(torch.randn(c.slots, W) * 0.02)
        self.q_norm = nn.LayerNorm(W)
        self.kv_norm = nn.LayerNorm(W)
        self.attn = nn.MultiheadAttention(W, c.heads, batch_first=True)
        self.out_norm = nn.LayerNorm(W)
        self.out_mlp = mlp(W, c.mlp_ratio * W, 1)

    def forward(self, ident, G):
        kv = self.kv_norm(self.from_g(G) + self.slot_pos)
        q = ident.expand(G.shape[0], -1, -1)
        r = q + self.attn(self.q_norm(q), kv, kv, need_weights=False)[0]
        return self.out_mlp(self.out_norm(r)).squeeze(-1)


class LoP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.fourier = FourierFeatures(c.n_freq, c.periodic)
        self.identity = mlp(4 * c.n_freq, c.width, c.width)  # shared by writer and reader
        self.writer = Writer(c)
        self.reader = Reader(c)

    def forward(self, coords, values):
        ident = self.identity(self.fourier(coords))
        G = self.writer(ident, values)
        return self.reader(ident, self.as_int8(G)), G

    def as_int8(self, G):
        """G is stored as INT8 (-127..127). Training adds rounding-sized noise instead of rounding."""
        if self.training:
            return G + (torch.rand_like(G) - 0.5) / 127
        return torch.round(G * 127) / 127


def grid_coords(rows, cols):
    r, c = torch.meshgrid(torch.linspace(0, 1, rows), torch.arange(cols) / cols, indexing="ij")
    return torch.stack([r, c], -1).reshape(-1, 2)


def n_params(module):
    return sum(p.numel() for p in module.parameters())


def report(name, c, rows, cols):
    model = LoP(c).eval()
    n_vars = rows * cols
    total = n_params(model)
    print(f"\n=== {name}: N = {rows} x {cols} = {n_vars:,} variables ===")
    for part in ("identity", "writer", "reader"):
        print(f"  {part:<10}{n_params(getattr(model, part)):>8,}")
    print(f"  {'TOTAL':<10}{total:>8,}   ({total * 2 / 1024:.1f} KB in FP16)")
    print(f"  G = {c.slots} x {c.slot_dim} = {c.g_size:,} values per state "
          f"-> {n_vars / c.g_size:,.0f}x fewer stored values than N")

    with torch.no_grad():  # one forward pass to prove the shapes work at this N
        values = torch.rand(1, n_vars) * 2 - 1
        out, G = model(grid_coords(rows, cols), values)
    print(f"  forward pass OK: values {tuple(values.shape)} -> G {tuple(G.shape)} -> {tuple(out.shape)}")


# ---------------------------------------------------------------- training (Kaggle)

def map_date(i):
    return datetime(1959, 1, 1) + timedelta(hours=6 * int(i))


@torch.no_grad()
def rebuild(model, coords, maps, batch=512):
    """INT8 maps (T, N) -> writer -> INT8 G -> reader -> rebuilt INT8 maps."""
    model.eval()
    out = [torch.clamp(torch.round(model(coords, maps[i:i + batch].float() / 128)[0] * 128), -128, 127)
           for i in range(0, len(maps), batch)]
    model.train()
    return torch.cat(out)


def error_stats(rebuilt, maps, kelvin_per_step):
    err = (rebuilt - maps.float()).abs().flatten().cpu().numpy()
    return {
        "avg_error_int8": float(err.mean()),
        "avg_error_celsius": float(err.mean() * kelvin_per_step),
        "within_2pct": float((err <= TOL2).mean() * 100),
        "within_3pct": float((err <= TOL3).mean() * 100),
        "worst_1pct_int8": float(np.percentile(err, 99)),
        "max_int8": float(err.max()),
    }


@torch.no_grad()
def pca_rebuild(train_maps, test_maps, k):
    """Classic linear method (PCA) with the same k numbers per map, also stored as INT8, for comparison."""
    x = train_maps.float()
    mean = x.mean(0)
    x -= mean
    basis = torch.linalg.eigh(x.T @ x / len(x))[1][:, -k:]
    scale = (x @ basis).abs().amax(0) / 127
    c = torch.clamp(torch.round((test_maps.float() - mean) @ basis / scale), -127, 127) * scale
    return torch.clamp(torch.round(c @ basis.T + mean), -128, 127)


def plot(path, real, rebuilt, date, meta, losses):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, cols = meta["shape"][1:]
    to_c = lambda q: (meta["kelvin_low"] + (q.reshape(rows, cols).float().cpu().numpy() + 128)
                      * meta["kelvin_per_int8_step"] - 273.15)
    real_c, rebuilt_c = to_c(real), to_c(rebuilt)
    err_c = rebuilt_c - real_c
    lim = max(np.abs(err_c).max(), TOL2 * meta["kelvin_per_int8_step"])
    extent = (0, 360, -90, 90)

    fig, ax = plt.subplots(2, 2, figsize=(13, 7))
    for a, img, title in ((ax[0, 0], real_c, "Real map (°C)"),
                          (ax[0, 1], rebuilt_c, "Rebuilt from G: 128 INT8 numbers (°C)")):
        im = a.imshow(img, origin="lower", extent=extent, cmap="coolwarm",
                      vmin=real_c.min(), vmax=real_c.max())
        a.set_title(f"{title}\n{date:%Y-%m-%d %H:%M}")
        fig.colorbar(im, ax=a, shrink=0.8)
    im = ax[1, 0].imshow(err_c, origin="lower", extent=extent, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[1, 0].set_title("Error: rebuilt - real (°C)")
    fig.colorbar(im, ax=ax[1, 0], shrink=0.8)
    ax[1, 1].semilogy(np.arange(1, len(losses) + 1) * 100, losses)
    ax[1, 1].set(title="Training loss", xlabel="step", ylabel="MSE (scaled)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def train(tc=TrainConfig()):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    path = glob.glob("/kaggle/input/**/era5_t2m_64x32_int8.npy", recursive=True)[0]
    with open(os.path.join(os.path.dirname(path), "era5_t2m_64x32_meta.json")) as f:
        meta = json.load(f)
    n_time, rows, cols = meta["shape"]
    step_k = meta["kelvin_per_int8_step"]
    maps = torch.from_numpy(np.load(path)).reshape(n_time, rows * cols).to(dev)  # int8, 192 MB
    train_x, val_x, test_x = maps[:TRAIN_END], maps[TRAIN_END:VAL_END], maps[VAL_END:]
    print(f"{gpu} | train {len(train_x):,} maps {map_date(0):%Y-%m-%d}..{map_date(TRAIN_END - 1):%Y-%m-%d} | "
          f"val {len(val_x):,} | test {len(test_x):,} maps "
          f"{map_date(VAL_END):%Y-%m-%d}..{map_date(n_time - 1):%Y-%m-%d}", flush=True)

    c = Config(periodic=(False, True))
    model = LoP(c).to(dev)
    coords = grid_coords(rows, cols).to(dev)
    print(f"model {n_params(model):,} params | G = {c.slots} x {c.slot_dim} = {c.g_size} values "
          f"| {rows * cols:,} variables per map", flush=True)

    # fail fast: run every later step once on a few maps before spending GPU time on training
    error_stats(rebuild(model, coords, val_x[:8]), val_x[:8], step_k)
    pca_rebuild(train_x[:2000], test_x[:8], c.g_size)
    plot(f"{OUT}/_smoke.png", test_x[0], test_x[0].float(), map_date(VAL_END), meta, [1.0, 0.5])
    os.remove(f"{OUT}/_smoke.png")
    print("smoke test OK", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=0.01)
    losses, history = [], []
    t0 = time.time()
    steps_done = 0
    for step in range(1, tc.steps + 1):
        progress = max(step / tc.steps, (time.time() - t0) / (60 * tc.max_minutes))
        if progress > 1:
            break
        for g in opt.param_groups:
            g["lr"] = tc.lr * min(1.0, step / tc.warmup) * 0.5 * (1 + math.cos(math.pi * progress))
        x = train_x[torch.randint(len(train_x), (tc.batch,), device=dev)].float() / 128
        loss = F.mse_loss(model(coords, x)[0], x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        steps_done = step
        if step % 100 == 0:
            losses.append(loss.item())
        if step % tc.eval_every == 0:
            val = error_stats(rebuild(model, coords, val_x), val_x, step_k)
            history.append({"step": step, "minutes": (time.time() - t0) / 60, **val})
            print(f"step {step:>6} | {history[-1]['minutes']:5.1f} min | loss {loss.item():.5f} | "
                  f"val avg error {val['avg_error_int8']:.2f} steps ({val['avg_error_celsius']:.2f} °C) | "
                  f"within ±5.1: {val['within_2pct']:.2f}%", flush=True)

    test_rebuilt = rebuild(model, coords, test_x)
    results = {
        "gpu": gpu,
        "params": n_params(model),
        "variables_per_map": rows * cols,
        "G_values_per_map": c.g_size,
        "fewer_stored_values": rows * cols / c.g_size,
        "steps": steps_done,
        "train_minutes": (time.time() - t0) / 60,
        "kelvin_per_int8_step": step_k,
        "test_model": error_stats(test_rebuilt, test_x, step_k),
        "history": history,
    }
    torch.save({"config": asdict(c), "state_dict": model.state_dict(), "data_meta": meta}, f"{OUT}/lop_v0.pt")
    with open(f"{OUT}/results.json", "w") as f:  # saved before the extras, so a late bug can't lose it
        json.dump(results, f, indent=1)

    results["test_mean_map_only"] = error_stats(
        torch.round(train_x.float().mean(0)).expand_as(test_x), test_x, step_k)
    results["test_pca_same_G_size"] = error_stats(pca_rebuild(train_x, test_x, c.g_size), test_x, step_k)
    results["pca_numbers_stored_once"] = c.g_size * rows * cols + rows * cols
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(results, f, indent=1)

    per_map = (test_rebuilt - test_x.float()).abs().mean(1)
    i = int(per_map.argsort()[len(per_map) // 2])  # a typical test map: median error
    plot(f"{OUT}/results.png", test_x[i], test_rebuilt[i], map_date(VAL_END + i), meta, losses)

    print("\n=== TEST (2021-2023, maps never seen in training) ===")
    for name in ("test_model", "test_pca_same_G_size", "test_mean_map_only"):
        r = results[name]
        print(f"{name:<22} avg error {r['avg_error_int8']:5.2f} steps ({r['avg_error_celsius']:.2f} °C) | "
              f"within ±5.1: {r['within_2pct']:6.2f}% | within ±7.65: {r['within_3pct']:6.2f}% | "
              f"worst 1%: {r['worst_1pct_int8']:.1f} | max: {r['max_int8']:.0f}")
    print(f"model rules: {results['params']:,} params | PCA rules: {results['pca_numbers_stored_once']:,} numbers")


if __name__ == "__main__":
    torch.manual_seed(0)
    if os.path.isdir("/kaggle/input"):  # Kaggle: train. Anywhere else: only print sizes, never train.
        train()
    else:
        report("Prototype (ERA5 64x32)", Config(periodic=(False, True)), 32, 64)
        report("Full scale (ERA5 1440x721)", Config(slots=64, slot_dim=16, periodic=(False, True)), 721, 1440)
