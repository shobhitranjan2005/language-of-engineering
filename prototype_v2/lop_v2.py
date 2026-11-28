"""
Language of Parallelism - prototype v2 (stronger "who am I", weighted-sum write and read).

Same idea as v1: the writer turns all N values into a small shared state G in one
parallel step, and every variable reads its own value back from G, all in parallel.
G is still 16 x 8 = 128 INT8 numbers, and the 16 slots still talk to each other in
3 attention layers (now on both sides).

New in v2:
  - "who am I": 4x wider (32 -> 128), and each variable also gets 2 fixed facts:
    its surface height and its land/sea share (ERA5). It runs once per step for
    the N places, not once per variable of every map
  - write: every variable adds (its value x its own 256 write weights) into the
    slots - a weighted sum over all N variables, one matrix multiply
  - read: every variable's value = its base value + its own 256 read weights x the
    slots - again a weighted sum, one matrix multiply
    (both are attention without the softmax average: this is how PCA writes and
    reads, but the weights are made from the place instead of stored per variable)
  - so each step is much cheaper: training is a fixed 5 minutes
  - a log line about every 10 s, a text chart every 10 lines, real charts at the end

On a PC:    python lop_v2.py             -> parameter breakdown only, no training
            python lop_v2.py --selftest  -> 4-step code check on tiny fake data
On Kaggle:  trains on ERA5 2m temperature (64x32, INT8) + 2 fixed maps and writes
            lop_v2.pt, results.json, training_curves.png and results.png to /kaggle/working
"""
import glob
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    width: int = 32                    # hidden size of each slot
    heads: int = 4                     # attention heads
    slots: int = 16                    # K: slots in G
    slot_dim: int = 8                  # D: numbers per slot, so G holds K*D values
    slot_feats: int = 16               # F: write (and read) weights per slot, so K*F per variable
    n_freq: int = 8                    # Fourier frequencies per coordinate
    n_static: int = 2                  # fixed facts per variable: surface height, land/sea share
    id_width: int = 128                # hidden size of the "who am I" network (v1: 32)
    mlp_ratio: int = 2
    slot_layers: int = 3               # writer: layers where the slots talk to each other
    read_layers: int = 3               # reader: the same, before every variable reads
    value_scale: float = 8.0           # changes from the base are about +-1/8 in scaled units; x8 -> about +-1
    periodic: tuple = (False, False)   # per axis, e.g. (False, True) for (lat, lon)

    @property
    def g_size(self):
        return self.slots * self.slot_dim

    @property
    def n_weights(self):
        return self.slots * self.slot_feats


@dataclass
class TrainConfig:
    batch: int = 1024
    lr: float = 2e-3
    warmup: int = 500                  # steps
    max_minutes: float = 5.0           # training time: the learning rate follows the clock down to 0
    max_steps: int = 1_000_000         # only a safety stop
    log_seconds: float = 10.0          # a log line (with a full val check) about every 10 s
    chart_every: int = 10              # a text chart every 10 log lines


TRAIN_END, VAL_END = 87_660, 90_584    # map index of 2019-01-01 and 2021-01-01 (6-hourly from 1959-01-01)
TOL2, TOL3 = 5.1, 7.65                 # 2% and 3% of the 255-step INT8 range
V1_PARAMS = 57_449
V1_VAL = {"avg_error_celsius": 1.378, "within_2pct": 87.94}   # v1 at its last step (Kaggle run)
V1_TEST = {"avg_error_int8": 2.650, "avg_error_celsius": 1.382, "within_2pct": 87.83,
           "within_3pct": 94.38, "worst_1pct_int8": 12.0, "max_int8": 36.0}
V0_TEST = {"avg_error_int8": 3.208, "avg_error_celsius": 1.673, "within_2pct": 82.51,
           "within_3pct": 90.57, "worst_1pct_int8": 15.0, "max_int8": 46.0}
DEG, PM = chr(176) + "C", chr(177)  # chart labels; chr() keeps this file ASCII (v0's raw degree sign got garbled)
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


class Attention(nn.Module):
    """Multi-head attention: same math and size as nn.MultiheadAttention, on fused SDPA kernels."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.out = (nn.Linear(dim, dim) for _ in range(4))

    def forward(self, x, ctx):
        B, L, W = x.shape
        split = lambda t: t.view(B, t.shape[1], self.heads, W // self.heads).transpose(1, 2)
        o = F.scaled_dot_product_attention(split(self.q(x)), split(self.k(ctx)), split(self.v(ctx)))
        return self.out(o.transpose(1, 2).reshape(B, L, W))


class Block(nn.Module):
    """Pre-norm residual block: x = x + attention(x reads ctx), then x = x + MLP(x).
    With ctx=None the inputs attend to each other (self-attention)."""

    def __init__(self, c, with_mlp=True):
        super().__init__()
        W = c.width
        self.attn_norm = nn.LayerNorm(W)
        self.attn = Attention(W, c.heads)
        self.mlp_norm = nn.LayerNorm(W) if with_mlp else None
        self.mlp = mlp(W, c.mlp_ratio * W, W) if with_mlp else None

    def forward(self, x, ctx=None):
        h = self.attn_norm(x)
        x = x + self.attn(h, h if ctx is None else ctx)
        if self.mlp is not None:
            x = x + self.mlp(self.mlp_norm(x))
        return x


class WhoAmI(nn.Module):
    """Place + fixed facts of each variable -> its write weights, read weights and base value.
    Runs once for all N places per step (not once per map), so its size costs almost no time."""

    def __init__(self, c):
        super().__init__()
        H = c.id_width
        self.fourier = FourierFeatures(c.n_freq, c.periodic)
        self.net = nn.Sequential(nn.Linear(4 * c.n_freq + c.n_static, H), nn.GELU(), nn.Linear(H, H), nn.GELU())
        self.to_weights = nn.Linear(H, 2 * c.n_weights)
        self.to_base = nn.Linear(H, 1)

    def forward(self, coords, static):
        h = self.net(torch.cat([self.fourier(coords), static], -1))
        # the GELU keeps the N x K*F weight tables from being limited to rank H (= 128, the size of G)
        w_write, w_read = F.gelu(self.to_weights(h)).chunk(2, -1)
        return w_write, w_read, self.to_base(h).squeeze(-1)


class Writer(nn.Module):
    """Encoder: every variable adds (value x its write weights) into the slots, all at once -> slots talk -> G."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.lift = nn.Linear(c.slot_feats, c.width)
        self.slot_pos = nn.Parameter(torch.randn(c.slots, c.width) * 0.02)
        self.think = nn.ModuleList(Block(c) for _ in range(c.slot_layers))
        self.out_norm = nn.LayerNorm(c.width)
        self.to_g = nn.Linear(c.width, c.slot_dim)

    def forward(self, w_write, base, values):
        # w_write: (N, K*F); base: (N,); values: (B, N) scaled to [-1, 1]
        c = self.c
        s = ((values - base) @ w_write) * (c.value_scale / values.shape[1])  # (B, K*F): a weighted mean over all N
        s = self.lift(s.view(-1, c.slots, c.slot_feats)) + self.slot_pos
        for blk in self.think:
            s = blk(s)
        return torch.tanh(self.to_g(self.out_norm(s)))


class Reader(nn.Module):
    """Decoder: the slots unpack G -> each variable's value = its base + its read weights x the slots, all at once."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.from_g = nn.Linear(c.slot_dim, c.width)
        self.slot_pos = nn.Parameter(torch.randn(c.slots, c.width) * 0.02)
        self.think = nn.ModuleList(Block(c) for _ in range(c.read_layers))
        self.out_norm = nn.LayerNorm(c.width)
        self.to_read = nn.Linear(c.width, c.slot_feats)

    def forward(self, w_read, base, G):
        # w_read: (N, K*F); base: (N,); G: (B, K, D)
        c = self.c
        r = self.from_g(G) + self.slot_pos
        for blk in self.think:
            r = blk(r)
        u = self.to_read(self.out_norm(r)).flatten(1)  # (B, K*F)
        return base + (u @ w_read.T) / (c.value_scale * math.sqrt(c.n_weights))  # (B, N)


class LoP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.who_am_i = WhoAmI(c)
        self.writer = Writer(c)
        self.reader = Reader(c)

    def forward(self, coords, static, values):
        w_write, w_read, base = self.who_am_i(coords, static)
        G = self.writer(w_write, base, values)
        return self.reader(w_read, base, self.as_int8(G)), G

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


def report(name, c, n_vars):
    model = LoP(c).eval()
    total = n_params(model)
    print(f"\n=== {name} ===")
    for part in ("who_am_i", "writer", "reader"):
        print(f"  {part:<10}{n_params(getattr(model, part)):>8,}")
    print(f"  {'TOTAL':<10}{total:>8,}   ({total * 2 / 1024:.1f} KB in FP16)")
    print(f"  G = {c.slots} x {c.slot_dim} = {c.g_size:,} values per state "
          f"-> {n_vars / c.g_size:,.0f}x fewer stored values than N = {n_vars:,}")
    print(f"  each variable: {c.n_weights} write + {c.n_weights} read weights + 1 base value, made from its place")
    with torch.no_grad():  # one small forward pass to check the shapes (any N works the same way)
        out, G = model(grid_coords(32, 64), torch.randn(2048, c.n_static), torch.rand(2, 2048) * 2 - 1)
    print(f"  forward pass OK: (2, 2048) -> G {tuple(G.shape)} -> {tuple(out.shape)}")


# ---------------------------------------------------------------- training (Kaggle)

def map_date(i):
    return datetime(1959, 1, 1) + timedelta(hours=6 * int(i))


@torch.no_grad()
def rebuild(model, coords, static, maps, batch=1024):
    """INT8 maps (T, N) -> writer -> INT8 G -> reader -> rebuilt INT8 maps."""
    model.eval()
    out = []
    for i in range(0, len(maps), batch):
        pred = model(coords, static, maps[i:i + batch].float() / 128)[0]
        out.append(torch.clamp(torch.round(pred * 128), -128, 127))
    model.train()
    return torch.cat(out)


def error_stats(rebuilt, maps, kelvin_per_step):
    """Same numbers as v1, computed on the GPU (v1 copied every error to the CPU first)."""
    err = (rebuilt - maps.float()).abs().flatten()
    avg = err.mean().item()
    return {
        "avg_error_int8": avg,
        "avg_error_celsius": avg * kelvin_per_step,
        "within_2pct": (err <= TOL2).float().mean().item() * 100,
        "within_3pct": (err <= TOL3).float().mean().item() * 100,
        "worst_1pct_int8": torch.quantile(err, 0.99).item(),
        "max_int8": err.max().item(),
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


def log_line(h):
    """One ASCII log line with a bar for '% within +-5.1', drawn from 50% (empty) to 100% (full)."""
    filled = int(round(max(0.0, min(1.0, (h["within_2pct"] - 50) / 50)) * 25))
    return (f"step {h['step']:>7,} | {h['minutes']:4.1f} min | loss {h['train_loss']:.6f} | "
            f"val avg error {h['avg_error_int8']:.2f} steps ({h['avg_error_celsius']:.2f} C) | "
            f"within +-5.1: {h['within_2pct']:6.2f}% [{'#' * filled}{'.' * (25 - filled)}]")


def ascii_chart(values, refs, log_seconds, lo=50.0, hi=100.0, rows=20):
    """Text chart of '% within +-5.1' at each log line, so the curve shows in the log itself."""
    size = (hi - lo) / rows
    row_of = lambda v: min(rows - 1, max(0, int((v - lo) / size)))
    ref_rows = {}
    for name, v in refs.items():
        ref_rows.setdefault(row_of(v), []).append(f"{name} {v:.1f}%")
    lines = [f"% within +-5.1 | one column = one log line (about {log_seconds:.0f} s) | * = this run | - = reference line"]
    for r in reversed(range(rows)):
        fill = "-" if r in ref_rows else " "
        cells = "".join("*" if row_of(v) == r else fill for v in values)
        lines.append(f"{lo + r * size:5.1f} |{cells} {', '.join(ref_rows.get(r, []))}".rstrip())
    lines.append("      +" + "-" * len(values) + "> time")
    return "\n".join(lines)


def pyplot():
    import matplotlib
    matplotlib.use("Agg")  # draw to files only; show() puts the saved files into the notebook view
    import matplotlib.pyplot as plt
    return plt


def show(fig, path, inline=True):
    """Save a chart for the Output tab, and also draw it in the Kaggle notebook view."""
    fig.savefig(path, dpi=110)
    pyplot().close(fig)
    if inline:
        try:
            from IPython.display import Image, display
            display(Image(filename=path))
        except ImportError:  # plain Python (e.g. --selftest): the saved file is enough
            pass


def plot_curves(path, history, pca_val, inline=True):
    plt = pyplot()
    steps = [h["step"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.3))
    ax[0].semilogy(steps, [h["train_loss"] for h in history], marker=".")
    ax[0].set(title="Training loss (avg between log lines)", xlabel="step", ylabel="MSE (scaled)")
    for a, key, title, goal in ((ax[1], "avg_error_celsius", f"Val average error ({DEG})", None),
                                (ax[2], "within_2pct", f"Val % of points within {PM}5.1 (2%)", 99.0)):
        a.plot(steps, [h[key] for h in history], marker=".", label="v2 (this run)")
        a.axhline(pca_val[key], color="tab:green", ls="--", label="PCA, same 128 numbers")
        a.axhline(V1_VAL[key], color="tab:blue", ls=":", label="v1 (last run, 26 min)")
        if goal:
            a.axhline(goal, color="black", ls="-.", lw=1, label="goal 99%")
        a.set(title=title, xlabel="step")
        a.legend(loc="best", fontsize=8)
    fig.tight_layout()
    show(fig, path, inline)


def plot_results(path, real, rebuilt, date, meta, bars, inline=True):
    plt = pyplot()
    rows, cols = meta["shape"][1:]
    to_c = lambda q: (meta["kelvin_low"] + (q.reshape(rows, cols).float().cpu().numpy() + 128)
                      * meta["kelvin_per_int8_step"] - 273.15)
    real_c, rebuilt_c = to_c(real), to_c(rebuilt)
    err_c = rebuilt_c - real_c
    lim = max(np.abs(err_c).max(), TOL2 * meta["kelvin_per_int8_step"])
    extent = (0, 360, -90, 90)

    fig, ax = plt.subplots(2, 2, figsize=(13, 7))
    for a, img, title in ((ax[0, 0], real_c, f"Real map ({DEG})"),
                          (ax[0, 1], rebuilt_c, f"Rebuilt from G: 128 INT8 numbers ({DEG})")):
        im = a.imshow(img, origin="lower", extent=extent, cmap="coolwarm",
                      vmin=real_c.min(), vmax=real_c.max())
        a.set_title(f"{title}\n{date:%Y-%m-%d %H:%M}")
        fig.colorbar(im, ax=a, shrink=0.8)
    im = ax[1, 0].imshow(err_c, origin="lower", extent=extent, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[1, 0].set_title(f"Error: rebuilt - real ({DEG})")
    fig.colorbar(im, ax=ax[1, 0], shrink=0.8)
    bar = ax[1, 1].bar(list(bars), list(bars.values()),
                       color=["tab:gray", "tab:orange", "tab:blue", "tab:purple", "tab:green"][:len(bars)])
    ax[1, 1].bar_label(bar, fmt="%.1f%%")
    ax[1, 1].axhline(99, color="black", ls="-.", lw=1, label="goal 99%")
    ax[1, 1].set(title=f"Test 2021-2023: % of points within {PM}5.1 (2%)", ylim=(0, 108))
    ax[1, 1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    show(fig, path, inline)


def load_kaggle_data():
    path = glob.glob("/kaggle/input/**/era5_t2m_64x32_int8.npy", recursive=True)[0]
    with open(os.path.join(os.path.dirname(path), "era5_t2m_64x32_meta.json")) as f:
        meta = json.load(f)
    n_time, rows, cols = meta["shape"]
    maps = torch.from_numpy(np.load(path)).reshape(n_time, rows * cols).cuda()  # int8, 192 MB
    fixed = np.load(glob.glob("/kaggle/input/**/era5_static_64x32.npz", recursive=True)[0])
    assert np.allclose(fixed["latitude"], meta["latitude"]), "fixed maps and temperature maps must share the grid"
    static = np.stack([fixed["height_m"], fixed["land_sea"]], -1).reshape(rows * cols, 2)
    static = (static - static.mean(0)) / static.std(0)  # both facts scaled to mean 0, spread 1
    return maps, torch.from_numpy(static).float().cuda(), meta


def train(maps, static, meta, splits, out_dir, tc=TrainConfig()):
    dev = maps.device
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    n_time, rows, cols = meta["shape"]
    step_k = meta["kelvin_per_int8_step"]
    train_x, val_x, test_x = maps[:splits[0]], maps[splits[0]:splits[1]], maps[splits[1]:]
    print(f"{gpu} | train {len(train_x):,} maps {map_date(0):%Y-%m-%d}..{map_date(splits[0] - 1):%Y-%m-%d} | "
          f"val {len(val_x):,} | test {len(test_x):,} maps "
          f"{map_date(splits[1]):%Y-%m-%d}..{map_date(n_time - 1):%Y-%m-%d}", flush=True)

    c = Config(periodic=(False, True))
    model = LoP(c).to(dev)
    coords = grid_coords(rows, cols).to(dev)
    static = static.to(dev)
    print(f"model {n_params(model):,} params (v1: {V1_PARAMS:,}) | G = {c.slots} x {c.slot_dim} = {c.g_size} values "
          f"| {rows * cols:,} variables per map, each with {c.n_weights} write + {c.n_weights} read weights",
          flush=True)

    # the line to beat: classic PCA with the same 128 numbers per map, measured on the validation maps
    pca_val = error_stats(pca_rebuild(train_x, val_x, c.g_size), val_x, step_k)
    print(f"PCA (same {c.g_size} numbers) on val: avg error {pca_val['avg_error_celsius']:.2f} C | "
          f"within +-5.1: {pca_val['within_2pct']:.2f}%   <- the line to beat", flush=True)
    refs = {"goal": 99.0, "PCA": pca_val["within_2pct"], "v1": V1_VAL["within_2pct"]}

    # fail fast: run every later step once on a few maps before spending GPU time on training
    error_stats(rebuild(model, coords, static, val_x[:8]), val_x[:8], step_k)
    ascii_chart([60.0, 70.0], refs, tc.log_seconds)
    plot_curves(f"{out_dir}/_smoke1.png", [{"step": s, "train_loss": 1.0 / s, **pca_val} for s in (1, 2)],
                pca_val, inline=False)
    plot_results(f"{out_dir}/_smoke2.png", test_x[0], test_x[0].float(), map_date(splits[1]), meta,
                 {"mean map": 50.0, "v0": 80.0, "v1": 88.0, "v2": 92.0, "PCA": 97.0}, inline=False)
    for name in ("_smoke1.png", "_smoke2.png"):
        os.remove(f"{out_dir}/{name}")
    print("smoke test OK", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=0.01)
    history = []
    loss_sum, loss_n = torch.zeros((), device=dev), 0
    t0 = last_log = time.time()

    def log(step):
        nonlocal loss_n
        val = error_stats(rebuild(model, coords, static, val_x), val_x, step_k)
        history.append({"step": step, "minutes": (time.time() - t0) / 60,
                        "train_loss": loss_sum.item() / max(loss_n, 1), **val})
        loss_sum.zero_()
        loss_n = 0
        print(log_line(history[-1]), flush=True)

    steps_done = 0
    for step in range(1, tc.max_steps + 1):
        progress = max(step / tc.max_steps, (time.time() - t0) / (60 * tc.max_minutes))
        if progress > 1:
            break
        for g in opt.param_groups:
            g["lr"] = tc.lr * min(1.0, step / tc.warmup) * 0.5 * (1 + math.cos(math.pi * progress))
        x = train_x[torch.randint(len(train_x), (tc.batch,), device=dev)].float() / 128
        loss = F.mse_loss(model(coords, static, x)[0], x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        loss_sum += loss.detach()
        loss_n += 1
        steps_done = step
        if time.time() - last_log >= tc.log_seconds:
            log(step)
            last_log = time.time()
            if len(history) == 1:
                rate = step / (last_log - t0)
                print(f"speed: {rate:.0f} steps/s (v1: 13) -> about {rate * 60 * tc.max_minutes:,.0f} steps "
                      f"in {tc.max_minutes:.0f} min", flush=True)
            if len(history) % tc.chart_every == 0:
                print(ascii_chart([h["within_2pct"] for h in history], refs, tc.log_seconds), flush=True)
    train_minutes = (time.time() - t0) / 60
    if steps_done and (not history or history[-1]["step"] != steps_done):
        log(steps_done)  # the clock stopped it between two log lines

    test_rebuilt = rebuild(model, coords, static, test_x)
    results = {
        "gpu": gpu,
        "params": n_params(model),
        "config": asdict(c),
        "train_config": asdict(tc),
        "variables_per_map": rows * cols,
        "G_values_per_map": c.g_size,
        "fewer_stored_values": rows * cols / c.g_size,
        "steps": steps_done,
        "train_minutes": train_minutes,
        "kelvin_per_int8_step": step_k,
        "test_model": error_stats(test_rebuilt, test_x, step_k),
        "val_pca_same_G_size": pca_val,
        "history": history,
    }
    torch.save({"config": asdict(c), "state_dict": model.state_dict(), "static": static.cpu(), "data_meta": meta},
               f"{out_dir}/lop_v2.pt")
    with open(f"{out_dir}/results.json", "w") as f:  # saved before the extras, so a late bug can't lose it
        json.dump(results, f, indent=1)

    results["test_v1"] = V1_TEST
    results["test_v0"] = V0_TEST
    results["test_pca_same_G_size"] = error_stats(pca_rebuild(train_x, test_x, c.g_size), test_x, step_k)
    results["test_mean_map_only"] = error_stats(
        torch.round(train_x.float().mean(0)).expand_as(test_x), test_x, step_k)
    results["pca_numbers_stored_once"] = c.g_size * rows * cols + rows * cols
    with open(f"{out_dir}/results.json", "w") as f:
        json.dump(results, f, indent=1)

    if len(history) % tc.chart_every:  # otherwise the loop has just printed this same chart
        print("\n" + ascii_chart([h["within_2pct"] for h in history], refs, tc.log_seconds))
    print(f"\n=== TEST (2021-2023, maps never seen in training) | v2 trained {steps_done:,} steps "
          f"in {train_minutes:.1f} min ===")
    for name, key in (("v2 (this run)", "test_model"), ("v1 (last run)", "test_v1"), ("v0", "test_v0"),
                      ("PCA (same 128 numbers)", "test_pca_same_G_size"), ("mean map only", "test_mean_map_only")):
        r = results[key]
        print(f"{name:<23} avg error {r['avg_error_int8']:5.2f} steps ({r['avg_error_celsius']:.2f} C) | "
              f"within +-5.1: {r['within_2pct']:6.2f}% | within +-7.65: {r['within_3pct']:6.2f}% | "
              f"worst 1%: {r['worst_1pct_int8']:.1f} | max: {r['max_int8']:.0f}")
    print(f"rules: v2 {results['params']:,} params | v1 {V1_PARAMS:,} params | "
          f"PCA {results['pca_numbers_stored_once']:,} numbers", flush=True)

    plot_curves(f"{out_dir}/training_curves.png", history, pca_val)
    per_map = (test_rebuilt - test_x.float()).abs().mean(1)
    i = int(per_map.argsort()[len(per_map) // 2])  # a typical test map: median error
    bars = {"mean map": results["test_mean_map_only"]["within_2pct"], "v0": V0_TEST["within_2pct"],
            "v1": V1_TEST["within_2pct"], "v2": results["test_model"]["within_2pct"],
            "PCA": results["test_pca_same_G_size"]["within_2pct"]}
    plot_results(f"{out_dir}/results.png", test_x[i], test_rebuilt[i], map_date(splits[1] + i), meta, bars)


def selftest():
    """Run every step on tiny fake data on the CPU (seconds). Checks the code, not the accuracy."""
    n_time, rows, cols = 600, 32, 64
    maps = torch.randint(-128, 128, (n_time, rows * cols), dtype=torch.int8)
    static = torch.randn(rows * cols, Config.n_static)
    meta = {"shape": [n_time, rows, cols], "kelvin_low": 191.0, "kelvin_per_int8_step": 133 / 255}
    out_dir = tempfile.mkdtemp(prefix="lop_v2_selftest_")
    train(maps, static, meta, (400, 500), out_dir,
          TrainConfig(batch=4, warmup=2, max_steps=4, log_seconds=0.0, chart_every=2))
    print(f"\nselftest OK -> {out_dir}: {sorted(os.listdir(out_dir))}")


if __name__ == "__main__":
    torch.manual_seed(0)
    if "--selftest" in sys.argv:
        selftest()
    elif os.path.isdir("/kaggle/input"):  # Kaggle: train. Anywhere else: never train.
        maps, static, meta = load_kaggle_data()
        train(maps, static, meta, (TRAIN_END, VAL_END), OUT)
    else:
        report("v2 prototype (ERA5 64x32)", Config(periodic=(False, True)), 2048)
        report("v2 full scale (ERA5 1440x721, G = 64 x 16)",
               Config(slots=64, slot_dim=16, periodic=(False, True)), 1_038_240)
