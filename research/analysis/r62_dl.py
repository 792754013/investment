"""短线：深度学习（TCN / CNN+LSTM）。输入前 300 秒 BTC+ETH 各 10 个通道，同时预测两币 30/60/120 秒波动标准化收益。
用法：r62_dl.py tcn|lstm A|B|C 训练起始年月 轮数。用 ~/lab-data/venv-dl 运行。"""
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn

O = Path.home() / "lab-data/short"; D = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"; W = 300
FOLD = {"A": ("2025-06", "2025-07", "2025-10"), "B": ("2025-10", "2025-11", "2025-12"), "C": ("2025-12", "2026-01", "2026-04"), "D": ("2026-04", "2026-05", "2026-11")}


def months(a, b):
    y, m = map(int, a.split("-")); o = []
    while f"{y}-{m:02d}" <= b: o.append((y, m)); y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return o


class Blk(nn.Module):
    def __init__(s, c, d, p=.1):
        super().__init__(); s.p = 2 * d; s.a = nn.Conv1d(c, 2 * c, 3, dilation=d); s.b = nn.Conv1d(c, c, 1); s.n = nn.GroupNorm(1, c); s.d = nn.Dropout(p)
    def forward(s, x):
        h = nn.functional.glu(s.a(nn.functional.pad(s.n(x), (s.p, 0))), 1); return x + s.d(s.b(h))


class TCN(nn.Module):
    def __init__(s, i=20, c=48):
        super().__init__(); s.i = nn.Conv1d(i, c, 1); s.b = nn.Sequential(*[Blk(c, 2**k) for k in range(7)]); s.o = nn.Sequential(nn.LayerNorm(2 * c), nn.Linear(2 * c, 64), nn.GELU(), nn.Linear(64, 6))
    def forward(s, x):
        h = s.b(s.i(x)); return s.o(torch.cat([h[:, :, -1], h[:, :, -60:].mean(2)], 1))


class CL(nn.Module):
    def __init__(s, i=20, c=48):
        super().__init__(); s.c = nn.Sequential(nn.Conv1d(i, c, 5, stride=2), nn.GELU(), nn.Conv1d(c, c, 5, stride=3), nn.GELU()); s.l = nn.LSTM(c, 64, batch_first=True); s.o = nn.Sequential(nn.LayerNorm(64 + i * 5), nn.Linear(64 + i * 5, 64), nn.GELU(), nn.Linear(64, 6))
    def forward(s, x):
        h = s.l(s.c(x).transpose(1, 2))[0][:, -1]; return s.o(torch.cat([h, x[:, :, -5:].flatten(1)], 1))


def batch(X, idx):
    return torch.from_numpy(X[idx[:, None] + np.arange(-W + 1, 1)].astype("f4")).transpose(1, 2).to(D)


def main(kind, fo, start, ep):
    torch.manual_seed(1); rng = np.random.default_rng(1); end, a, b = FOLD[fo]
    M = [(np.load(O / f"seq_{y}-{m:02d}.npy", mmap_mode="r"), np.load(O / f"seqy_{y}-{m:02d}.npy")) for y, m in months(start, end)]
    X = np.concatenate([x for x, _ in M]); Y = np.concatenate([y for _, y in M]); off = np.cumsum([0] + [len(x) for x, _ in M])[:-1]
    ix = np.concatenate([np.arange(o + 7300, o + len(x), 1) for o, (x, _) in zip(off, M)])
    sc = Y[:, :, 3:4] * np.sqrt(np.array([30, 60, 120], "f4")); T = np.clip(np.nan_to_num(Y[:, :, :3] / sc), -5, 5).reshape(len(Y), 6)
    net = (TCN() if kind == "tcn" else CL()).to(D); B = 1024; n = 700 * ep; opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=n, pct_start=.1)
    print(kind, fo, X.shape, "参数", sum(p.numel() for p in net.parameters()), flush=True); t = time.time(); run = 0
    for k in range(n):
        i = rng.choice(ix, B); x = batch(X, i); y = torch.from_numpy(T[i]).to(D); l = nn.functional.mse_loss(net(x), y); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        if k % 700 == 699: print(k + 1, round(l.item(), 4), round(time.time() - t), "秒", flush=True)
    torch.save(net.state_dict(), O / f"dl_{kind}_{fo}.pt"); net.eval(); R = []; del X, Y, T, x, y, l; V = 2048  # 预测批量：8192 会超出 8 GB 显存，溢出到内存后极慢
    if D == "cuda": torch.cuda.empty_cache()
    with torch.no_grad():
        for y, m in months(a, b):
            x = np.load(O / f"seq_{y}-{m:02d}.npy"); yy = np.load(O / f"seqy_{y}-{m:02d}.npy"); s0 = int(datetime(y, m, 1, tzinfo=UTC).timestamp()) - 7300
            j = np.arange(7300, len(x), 10); q = np.concatenate([net(batch(x, j[u:u + V])).cpu().numpy() for u in range(0, len(j), V)]).reshape(-1, 2, 3); R.append((s0 + j, q, yy[j])); print("预测", y, m, round(time.time() - t), "秒", flush=True)
    s, q, yy = (np.concatenate([r[i] for r in R]) for i in range(3))
    for c, nm in enumerate(("BTC", "ETH")):
        v = yy[:, c, 3]; p = q[:, c] * v[:, None] * np.sqrt([30, 60, 120]) * 1e4
        pl.DataFrame({"s": s, "vol": v, "p30": p[:, 0].astype("f4"), "p60": p[:, 1].astype("f4"), "p120": p[:, 2].astype("f4")}).write_parquet(O / f"pred_{nm}_{fo}_{kind}.parquet")
        if fo in "AB":
            for h in range(3):
                z = yy[:, c, h] * 1e4; k = np.isfinite(z); pp, z = p[k, h], z[k]; print(nm, fo, kind, (30, 60, 120)[h], "IC", round(np.corrcoef(pp, z)[0, 1], 4), {u: round(float((np.sign(pp) * z)[np.abs(pp) >= np.quantile(np.abs(pp), 1 - u)].mean()), 2) for u in (.1, .01, .001)}, flush=True)


if __name__ == "__main__": main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
