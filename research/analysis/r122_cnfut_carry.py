"""D17 商品展期收益横截面多空、D18 基差动量跨期价差（docs/research/deep10/D17-plan.md）。

用法：python r122_cnfut_carry.py plan | panel | check | run17 | run18 | extra | verify | post | final
面板缓存在 C:/Users/79275/lab-data/deep10/r122_panel.pkl。
"""
import hashlib
import math
import pickle
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from lab import lake, trials
from lab.metrics import block_bootstrap_p

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "docs/research/deep10/D17-plan.md"
CACHE = Path("C:/Users/79275/lab-data/deep10/r122_panel.pkl")
E0 = 300_000.0
SECT = {
    "黑色": "RB HC I J JM SF SM SS WR ZC TC",
    "有色": "CU AL ZN PB NI SN AO BC AD",
    "贵金属": "AU AG PT PD",
    "能化": "FU LU BU PG TA PX PR PF EG EB BZ MA ME L PP V PL UR SA FG SH RU NR BR",
    "油脂油料": "A B M Y P OI RO RM RS PK",
    "谷物养殖": "C CS JD LH RR WH WS WT PM RI ER JR LR",
    "软商品": "SR CF CY AP CJ SP OP",
    "新能源": "LC SI PS",
}
SEC = {p: s for s, v in SECT.items() for p in v.split()}


def build():
    """逐合约行情压成扁平数组；每天每个品种的候选合约按两种口径选主力、次主力。"""
    d = (lake.scan("d10_cnfut_contract")
         .filter((pl.col("exch") != "CFFEX") & (pl.col("product") != "SC")
                 & (pl.col("ts") >= pl.datetime(2010, 1, 1, time_zone="UTC")))
         .select("ts", "product", "contract", "open", "high", "low", "close", "settle", "volume", "oi", "mult", "traded")
         .collect().sort("product", "contract", "ts"))
    days = d["ts"].unique().sort()
    d = d.with_columns(t=pl.col("ts").rank("dense").cast(pl.Int64) - 1)
    dates = [x.date() for x in days]
    T = len(dates)
    ordn = np.array([x.toordinal() for x in dates])
    spec = {r["product"]: r for r in lake.scan("d10_cnfut_spec").collect().to_dicts()}
    alias = {"ME": "MA", "TC": "ZC", "RO": "OI", "WS": "WH", "WT": "PM", "ER": "RI", "LR": "RI"}
    names, prod, dlv, mult, s0, off, last = [], [], [], [], [], [], []
    F = {k: [] for k in ("mark", "open", "high", "low", "close", "vol", "ok")}
    pos = 0
    products = d["product"].unique().sort().to_list()
    pid = {p: i for i, p in enumerate(products)}
    cand = defaultdict(list)  # (pid, t) -> [(c, vol, oi, vol5)]
    for (ct,), g in d.group_by("contract", maintain_order=True):
        t = g["t"].to_numpy()
        n = int(t[-1] - t[0] + 1)
        ix = t - t[0]
        c = len(names)
        p = g["product"][0]
        ym = ct[len(p):]
        dl = date(2000 + int(ym[:2]), int(ym[2:]), 1).toordinal()
        tr = g["traded"].to_numpy()
        mk = g.select(pl.when((pl.col("settle") > 0)).then(pl.col("settle"))
                      .when(pl.col("traded")).then(pl.col("close")))["settle"].to_numpy().astype(float)
        a = {k: np.full(n, np.nan) for k in F}
        a["mark"][ix] = mk
        for k in ("open", "high", "low", "close"):
            a[k][ix] = g[k].cast(pl.Float64).to_numpy()
        a["vol"][:] = 0
        a["vol"][ix] = g["volume"].fill_null(0).to_numpy()
        a["ok"][:] = 0
        a["ok"][ix] = tr & ~np.isnan(a["open"][ix])
        m = a["mark"]
        k = np.where(np.isnan(m), 0, np.arange(n))
        np.maximum.accumulate(k, out=k)
        a["mark"] = m[k]
        for key in F:
            F[key].append(a[key])
        cs = np.concatenate([[0], np.cumsum(a["vol"])])
        oi = np.full(n, np.nan)
        oi[ix] = g["oi"].cast(pl.Float64).to_numpy()
        for i in ix[tr]:
            v5 = (cs[i + 1] - cs[max(0, i - 4)]) / 5
            cand[(pid[p], int(t[0] + i))].append((c, a["vol"][i], oi[i], v5))
        names.append(ct); prod.append(pid[p]); dlv.append(dl); mult.append(g["mult"][0])
        s0.append(int(t[0])); off.append(pos); last.append(int(t[-1])); pos += n
    P = {k: np.concatenate(v) for k, v in F.items()}
    P.update(names=names, prod=np.array(prod), dlv=np.array(dlv), mult=np.array(mult, float), s0=np.array(s0),
             off=np.array(off), last=np.array(last), dates=dates, ordn=ordn, products=products, T=T,
             spec={p: spec[alias.get(p, p)] for p in products}, cand=dict(cand))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(P, CACHE.open("wb"), protocol=5)
    print("合约", len(names), "品种", len(products), "天数", T, dates[0], dates[-1])


class Panel:
    def __init__(self):
        self.__dict__.update(pickle.load(CACHE.open("rb")))
        self.sel = {}

    def g(self, key, c, t):
        i = t - self.s0[c]
        if i < 0:
            return math.nan
        n = self.last[c] - self.s0[c]
        if i > n:
            return getattr(self, "mark")[self.off[c] + n] if key == "mark" else (0 if key in ("ok", "vol") else math.nan)
        return getattr(self, key)[self.off[c] + i]

    def select(self, mode="oi", cut=21):
        """返回 main、sec、roll、roll_near、波动、价差波动、日收益差、主次 20 日均量。全部只用当天收盘前的信息。"""
        if (mode, cut) in self.sel:
            return self.sel[(mode, cut)]
        NP, T = len(self.products), self.T
        main = np.full((NP, T), -1); sec = np.full((NP, T), -1)
        roll = np.full((NP, T), np.nan); rnear = np.full((NP, T), np.nan)
        r1 = np.full((NP, T), np.nan); r2 = np.full((NP, T), np.nan); rm = np.full((NP, T), np.nan)
        v1 = np.zeros((NP, T)); v2 = np.zeros((NP, T))
        for p in range(NP):
            cur = -1
            for t in range(T):
                if t and main[p, t - 1] >= 0:   # 昨天选的合约，今天的收益
                    m = main[p, t - 1]
                    rm[p, t] = self.g("mark", m, t) / self.g("mark", m, t - 1) - 1
                    s = sec[p, t - 1]
                    if s >= 0:
                        a, b = (m, s) if self.dlv[m] < self.dlv[s] else (s, m)
                        r1[p, t] = self.g("mark", a, t) / self.g("mark", a, t - 1) - 1
                        r2[p, t] = self.g("mark", b, t) / self.g("mark", b, t - 1) - 1
                full = self.cand.get((p, t))
                if not full:
                    continue
                L = [x for x in full if self.dlv[x[0]] - self.ordn[t] > cut]
                if not L:
                    cur = -1
                    continue
                by_oi = mode == "oi" and all(x[2] > 0 for x in L if x[1] > 0)
                score = {x[0]: ((x[2] if by_oi else x[3]) or 0) for x in L}
                best = max(score, key=score.get)
                if cur in score and self.dlv[best] < self.dlv[cur]:
                    best = cur
                cur = best
                main[p, t] = best
                vol = {x[0]: x[1] for x in L}
                v1[p, t] = vol[best]
                rest = {c: v for c, v in score.items() if c != best}
                if rest:
                    s = max(rest, key=rest.get)
                    sec[p, t] = s; v2[p, t] = vol[s]
                    roll[p, t] = self._roll(best, s, t)
                    nr = [x[0] for x in full if x[1] >= 100 and self.dlv[x[0]] > self.ordn[t]]
                    nr = min(nr, key=lambda c: self.dlv[c]) if nr else best
                    rnear[p, t] = self._roll(best, nr, t) if nr != best else roll[p, t]

        def rstd(x, w=60, k=40):
            o = np.full_like(x, np.nan)
            for t in range(k, x.shape[1]):
                z = x[:, max(0, t - w + 1):t + 1]
                n = (~np.isnan(z)).sum(1)
                with np.errstate(all="ignore"):
                    mu = np.nansum(z, 1) / np.maximum(n, 1)
                    sd = np.sqrt(np.nansum((z - mu[:, None]) ** 2, 1) / np.maximum(n - 1, 1))
                o[:, t] = np.where(n >= k, sd * math.sqrt(243), np.nan)
            return o

        def ma(x, w):
            cs = np.concatenate([np.zeros((NP, 1)), np.cumsum(x, 1)], 1)
            o = np.zeros_like(x)
            for t in range(T):
                o[:, t] = (cs[:, t + 1] - cs[:, max(0, t - w + 1)]) / w
            return o
        S = dict(main=main, sec=sec, roll=roll, rnear=rnear, rd=r1 - r2, rm=rm, sd=rstd(rm), sdd=rstd(r1 - r2),
                 v1=ma(v1, 20), v2=ma(v2, 20))
        self.sel[(mode, cut)] = S
        return S

    def _roll(self, a, b, t):
        if self.dlv[a] > self.dlv[b]:
            a, b = b, a
        return math.log(self.g("mark", a, t) / self.g("mark", b, t)) * 365 / (self.dlv[b] - self.dlv[a])


BASE17 = dict(kind="carry", smooth=5, near=False, q=0.2, keep=0.35, every=1, phase=0, wd=None, mode="oi", cut=21,
              fill="open", slip=1.0, slip2=2.0, fee=2.0, direct=False, cap_lot=1e5, seccap=3, start=2011, vmin=1e4, v2min=0,
              tv=0.10, gross=2.5, integer=True, drop=(), seed=None, flip=False)
BASE18 = dict(BASE17, kind="bm", look=120, keep=0.2, every=2, v2min=1e4, tv=0.06, gross=3.0)


def signal(P, S, k):
    """每品种每天的信号。"""
    if k["seed"] is not None:   # 对照：每 20 个交易日换一次随机排序
        rng = np.random.default_rng(k["seed"])
        z = rng.random((len(P.products), P.T // 20 + 1))
        return np.repeat(z, 20, axis=1)[:, :P.T]
    if k["kind"] == "carry":
        x, w, need = S["rnear"] if k["near"] else S["roll"], k["smooth"], max(1, k["smooth"] * 3 // 5)
    elif k["kind"] == "mom":   # 事后对照：普通截面动量
        x, w, need = S["rm"], k["look"], math.ceil(k["look"] * 100 / 120)
    else:
        x, w, need = S["rd"], k["look"], math.ceil(k["look"] * 100 / 120)
    ok = ~np.isnan(x)
    cs = np.concatenate([np.zeros((len(x), 1)), np.cumsum(np.where(ok, x, 0), 1)], 1)
    cn = np.concatenate([np.zeros((len(x), 1)), np.cumsum(ok, 1)], 1)
    lo = np.maximum(np.arange(P.T) - w + 1, 0)
    s, n = cs[:, 1:] - cs[:, lo], cn[:, 1:] - cn[:, lo]
    out = np.where(n >= need, s / np.maximum(n, 1) if k["kind"] == "carry" else s, np.nan)
    return out


def simulate(P, over=None, base=BASE17):
    k = dict(base, **(over or {}))
    S = P.select(k["mode"], k["cut"])
    sig = signal(P, S, k)
    pair = k["kind"] == "bm" and not k.get("aver")
    wk = np.array([d.isocalendar()[0] * 100 + d.isocalendar()[1] for d in P.dates])
    if k["wd"] is None:
        decide = [t for t in range(P.T - 1) if wk[t] != wk[t + 1]]
    else:   # 每周第一个不早于 wd 的交易日
        decide, seen = [], set()
        for t in range(P.T - 1):
            if P.dates[t].isoweekday() >= k["wd"] and wk[t] not in seen:
                seen.add(wk[t]); decide.append(t)
    decide = {t: i for i, t in enumerate(decide)}
    access = np.array([P.spec[p]["access"] or "直接" for p in P.products])
    secn = [SEC.get(p, "其他") for p in P.products]
    dropid = {P.products.index(p) for p in k["drop"]}
    t0 = next(t for t in range(P.T) if P.dates[t].year >= k["start"])
    T = P.T
    pnl, cost, gross, margin = np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    bysd = np.zeros((2, T))
    byp = np.zeros((len(P.products), T))
    hold = {}      # c -> 手数
    target = {}    # c -> 手数（待成交时用）
    state = {}     # p -> (方向, 合约组)
    pend = {}      # p -> 已等天数
    nheld, blocked, ntr, risk = [], 0, 0, []
    side_of = {}

    def price_ok(c, dl, t):
        if t > P.last[c]:
            return "dead"
        if not P.g("ok", c, t):
            return None
        o, h, l = P.g("open", c, t), P.g("high", c, t), P.g("low", c, t)
        ref = P.g("mark", c, t - 1)
        up = o / ref - 1 if ref == ref else 0
        if h == l and up * dl > 0:
            return None
        if dl > 0 and o >= h and up >= 0.038 or dl < 0 and o <= l and up <= -0.038:
            return None
        if k["fill"] == "close":
            cl = P.g("close", c, t)
            uc = cl / ref - 1 if ref == ref else 0
            if dl > 0 and cl >= h and uc >= 0.038 or dl < 0 and cl <= l and uc <= -0.038:
                return None
            return cl
        return o

    for t in range(t0, T):
        # 1 昨收持仓盯市
        for c, n in hold.items():
            x = n * P.mult[c] * (P.g("mark", c, t) - P.g("mark", c, t - 1))
            pnl[t] += x; byp[P.prod[c], t] += x
            bysd[0 if side_of[P.prod[c]] > 0 else 1, t] += x
        # 2 成交
        for p in list(pend):
            cs = [c for c in set(target) | set(hold) if P.prod[c] == p and abs(target.get(c, 0) - hold.get(c, 0)) > 1e-9]
            px = {c: price_ok(c, target.get(c, 0) - hold.get(c, 0), t) for c in cs}
            if any(v is None for v in px.values()) and pend[p] < 5:
                pend[p] += 1; blocked += 1
                continue
            left = False
            for c, o in px.items():
                if o is None:
                    left = True
                    continue
                dl = target.get(c, 0) - hold.get(c, 0)
                if o == "dead":
                    if hold.get(c, 0) == 0:   # 新仓合约已没有行情，放弃
                        target.pop(c, None); continue
                    o = P.g("mark", c, t)
                sp = P.spec[P.products[p]]
                far = pair and c != S["main"][p, min(t, T - 1) - 1]
                ticks, fl = (k["slip2"], 2e-4 * k["slip2"]) if far else (k["slip"], 2e-4 * k["slip"])
                sl = max(ticks * sp["tick"], fl * o)
                fee = k["fee"] * max(sp["fee_open_rate"] * o * P.mult[c] + sp["fee_open_yuan"],
                                     sp["fee_close_rate"] * o * P.mult[c] + sp["fee_close_yuan"])
                cc = abs(dl) * (sl * P.mult[c] + fee)
                x = dl * P.mult[c] * (P.g("mark", c, t) - o) - cc
                pnl[t] += x; cost[t] += cc; byp[p, t] += x
                bysd[0 if side_of[p] > 0 else 1, t] += x
                ntr += 1
                nv = target.get(c, 0)
                if abs(nv) < 1e-9:
                    hold.pop(c, None); target.pop(c, None)
                else:
                    hold[c] = nv
            if left:
                pend[p] += 1
            else:
                pend.pop(p)
        gross[t] = sum(abs(n) * P.mult[c] * P.g("mark", c, t) for c, n in hold.items())
        margin[t] = sum(abs(n) * P.mult[c] * P.g("mark", c, t) * P.spec[P.products[P.prod[c]]]["margin_broker"] for c, n in hold.items())
        # 3 收盘后决策
        if t not in decide or t == T - 1:
            continue
        resel = decide[t] % k["every"] == k["phase"]
        if not resel:
            if pair:   # 每周检查：近腿临近交割就平掉
                for p in list(state):
                    near = min(state[p][1], key=lambda c: P.dlv[c])
                    if P.dlv[near] - P.ordn[t] <= k["cut"]:
                        for c in state[p][1]:
                            target[c] = 0
                        side_of.setdefault(p, state[p][0]); pend[p] = 0; state.pop(p)
            else:      # 主力换月或临近交割时照常换
                for p in list(state):
                    d0, (c0,) = state[p]
                    m = S["main"][p, t]
                    if m >= 0 and m != c0:
                        target[m] = target.get(c0, hold.get(c0, 0)) * (1 if k["integer"] else P.mult[c0] * P.g("mark", c0, t) / (P.mult[m] * P.g("mark", m, t)))
                        target[c0] = 0; state[p] = (d0, (m,)); pend[p] = 0
            continue
        pool = []
        for p in range(len(P.products)):
            m, s = S["main"][p, t], S["sec"][p, t]
            if (m < 0 or p in dropid or np.isnan(sig[p, t]) or np.isnan(S["sd"][p, t]) or S["v1"][p, t] < k["vmin"]
                    or S["v2"][p, t] < k["v2min"] or access[p] == "50万" or (k["direct"] and access[p] != "直接")):
                continue
            if k["kind"] == "bm" and (s < 0 or np.isnan(S["sdd"][p, t])):
                continue
            if k["cap_lot"] and P.mult[m] * P.g("mark", m, t) > k["cap_lot"]:
                continue
            pool.append(p)
        new = {}
        n = len(pool)
        if n >= 10:
            order = sorted(pool, key=lambda p: -sig[p, t])
            kq, kk = max(2, round(n * k["q"])), max(2, round(n * k["keep"]))
            for dr, seq in ((1, order), (-1, order[::-1])):
                inside = set(seq[:kk])
                pick, cnt = [], defaultdict(int)
                for p in [p for p in seq if p in inside and p in state and state[p][0] == dr] + seq[:kq]:
                    if p in pick or len(pick) >= kq or cnt[secn[p]] >= k["seccap"]:
                        continue
                    pick.append(p); cnt[secn[p]] += 1
                for p in pick:
                    new[p] = dr
        N = len(new)
        want, rank = {}, {}
        med = np.median([sig[p, t] for p in pool]) if pool else 0
        legs = {}
        for p, dr in new.items():
            m, s = S["main"][p, t], S["sec"][p, t]
            if pair:
                a, b = (m, s) if P.dlv[m] < P.dlv[s] else (s, m)
                if p in state and state[p][0] == dr:   # 沿用原来那一对
                    a0, b0 = sorted(state[p][1], key=lambda c: P.dlv[c])
                    if P.dlv[a0] - P.ordn[t] > k["cut"]:
                        a, b = a0, b0
                legs[p] = ((a, dr), (b, -dr))
                w = k["tv"] / (max(S["sdd"][p, t], 0.02) * math.sqrt(N))
            else:
                legs[p] = ((m, dr),)
                w = k["tv"] / (max(S["sd"][p, t], 0.08) * math.sqrt(N))
            want[p] = min(w, 0.25)
            rank[p] = abs(sig[p, t] - med)
        nl = 2 if pair else 1
        tot = sum(want.values()) * nl
        if tot > k["gross"]:
            want = {p: w * k["gross"] / tot for p, w in want.items()}
        lots = {}
        for p, w in want.items():
            c = legs[p][0][0]
            u = P.mult[c] * P.g("mark", c, t)
            x = w * E0 / u
            old = abs(hold.get(c, 0))
            if k["integer"]:
                y = round(x) if x >= 1 else (1 if u <= 2 * w * E0 else 0)
                if old and p in state and state[p][0] == new[p] and abs(x - old) <= 0.3 * old:
                    y = old
            else:
                y = old if old and p in state and state[p][0] == new[p] and abs(x - old) <= 0.3 * old else x
            if y > 0:
                lots[p] = y
        if k["integer"]:
            val = {p: y * P.mult[legs[p][0][0]] * P.g("mark", legs[p][0][0], t) * nl for p, y in lots.items()}
            while val and sum(val.values()) > 1.1 * k["gross"] * E0:
                q = min(val, key=lambda p: rank[p]); val.pop(q); lots.pop(q)
        nheld.append((t, n, N, len(lots)))
        if lots:
            risk.append((t, [y * P.mult[legs[p][0][0]] * P.g("mark", legs[p][0][0], t) * S["sdd" if pair else "sd"][p, t] / E0
                             for p, y in lots.items()]))
        nt = {}
        for p, y in lots.items():
            for c, d1 in legs[p]:
                nt[c] = y * d1
        touched = {P.prod[c] for c in set(nt) | set(hold) if abs(nt.get(c, 0) - hold.get(c, 0)) > 1e-9}
        target.clear(); target.update(nt)
        for c in hold:
            target.setdefault(c, 0)
        pend = {p: 0 for p in touched}
        state = {p: (new[p], tuple(c for c, _ in legs[p])) for p in lots}
        for p in touched | set(state):
            if p in state:
                side_of[p] = state[p][0]
    r = pnl[t0:] / E0
    return dict(k=k, t0=t0, ts=P.dates[t0:], r=r, cost=cost[t0:], pnl=pnl[t0:], gross=gross[t0:], margin=margin[t0:],
                byp=byp[:, t0:], side=bysd[:, t0:], nheld=nheld, blocked=blocked, ntr=ntr, risk=risk)


def sharpe(r):
    s = np.std(r)
    return float(np.mean(r) / s * math.sqrt(243)) if s > 0 else 0.0


def stats(P, R, p=True):
    r, yr = R["r"], np.array([d.year for d in R["ts"]])
    Y = len(r) / 243
    eq = 1 + np.cumsum(r)
    pk = np.maximum.accumulate(np.maximum(eq, 1))
    y = {int(a): round(float(r[yr == a].sum()), 4) for a in np.unique(yr)}
    best = max(y, key=y.get)
    c = R["cost"].sum()
    byp = R["byp"].sum(1)
    top = [P.products[i] for i in np.argsort(-byp)[:2]]
    lots = np.array([x[3] for x in R["nheld"]]) if R["nheld"] else np.array([0])
    o = dict(yuan=round(R["pnl"].sum() / Y), ann=round(float(r.mean() * 243), 4), vol=round(float(r.std() * math.sqrt(243)), 4),
             sr=round(sharpe(r), 3), sr21=round(sharpe(r[yr >= 2021]), 3), mdd=round(float((pk - eq).max()), 4),
             gross_yuan=round((R["pnl"].sum() + c) / Y), cost_yuan=round(c / Y), g2c=round((R["pnl"].sum() + c) / c, 2) if c else None,
             ex_best_year=round(sum(v for a, v in y.items() if a != best) * E0 / (len(y) - 1)), best_year=best,
             pos_years=f"{sum(v > 0 for v in y.values())}/{len(y)}", names=float(np.median(lots)), top2=top,
             lev=round(float(np.median(R["gross"]) / E0), 2), blocked=R["blocked"], years=y)
    if p:
        o["p"] = block_bootstrap_p(r, np.zeros(len(r)), block=20)
    return o


def rec(exp, variant, over, o, note=""):
    trials.record(exp, variant=variant, params={k: v for k, v in over.items()}, metrics={k: v for k, v in o.items() if k != "years"},
                  sample="in_sample", note=note)


G17 = {
    "平滑1": dict(smooth=1), "平滑20": dict(smooth=20), "近月定义": dict(near=True), "分位10": dict(q=.1), "分位30": dict(q=.3),
    "无缓冲": dict(keep=.2), "缓冲50": dict(keep=.5), "周三": dict(wd=3), "两周": dict(every=2), "四周": dict(every=4),
    "按成交量选": dict(mode="vol"), "距交割10": dict(cut=10), "距交割40": dict(cut=40), "收盘成交": dict(fill="close"),
    "滑点翻倍": dict(slip=2., slip2=4.), "手续费4倍": dict(fee=4.), "只无门槛": dict(direct=True), "一手6万": dict(cap_lot=6e4),
    "一手15万": dict(cap_lot=1.5e5), "无板块上限": dict(seccap=99), "2019起": dict(start=2019),
}
G18 = {
    "回看60": dict(look=60), "回看250": dict(look=250), "分位10": dict(q=.1, keep=.1), "分位30": dict(q=.3, keep=.3), "缓冲35": dict(keep=.35),
    "周三": dict(wd=3), "另一半两周": dict(phase=1), "一周": dict(every=1), "四周": dict(every=4), "按成交量选": dict(mode="vol"),
    "距交割10": dict(cut=10), "距交割40": dict(cut=40), "收盘成交": dict(fill="close"), "滑点翻倍": dict(slip=2., slip2=4.),
    "次主力1跳": dict(slip2=1.), "手续费4倍": dict(fee=4.), "只无门槛": dict(direct=True), "次主力5千手": dict(v2min=5e3),
    "次主力2万手": dict(v2min=2e4), "无板块上限": dict(seccap=99), "2019起": dict(start=2019), "A版": dict(aver=True, tv=.10, gross=2.5),
}
THEO = dict(integer=False, cap_lot=None)


def show(tag, o):
    print(f"{tag:<16}元/年{o['yuan']:>7} 夏普{o['sr']:>6.2f} 21后{o['sr21']:>6.2f} 波动{o['vol']:.1%} 回撤{o['mdd']:.1%} 毛{o['gross_yuan']} 费{o['cost_yuan']} "
          f"倍{o['g2c']} 去年{o['ex_best_year']}({o['best_year']}) 正年{o['pos_years']} 品种{o['names']:.0f} 杠杆{o['lev']} p{o.get('p', -1):.3f} 封{o['blocked']} {o['top2']}", flush=True)


def run(P, which):
    exp, base, grid = ("deep10_d17", BASE17, G17) if which == 17 else ("deep10_d18", BASE18, G18)
    for ver, vo in (("整手", {}), ("理论", THEO)):
        R = simulate(P, vo, base)
        o = stats(P, R)
        rec(exp, f"{ver}主口径", vo, o); show(f"{ver}主口径", o); print(o["years"])
        pickle.dump(R, CACHE.with_name(f"r122_{which}_{ver}.pkl").open("wb"))
        dr = dict(vo, drop=tuple(o["top2"]))
        x = stats(P, simulate(P, dr, base)); rec(exp, f"{ver}去掉最好2品种", dr, x); show(f"{ver}去最好2品种", x)
        for nm, g in grid.items():
            g = dict(vo, **g)
            if ver == "理论" and nm.startswith("一手"):
                continue
            x = stats(P, simulate(P, g, base)); rec(exp, f"{ver}{nm}", g, x); show(f"{ver}{nm}", x)
    g = dict(integer=False)
    x = stats(P, simulate(P, g, base)); rec(exp, "理论同池", g, x); show("理论同池", x)


def ols(y, X):
    """带截距回归，Newey-West（20 阶）标准误。返回年化截距、t、斜率。"""
    A = np.column_stack([np.ones(len(y))] + list(X))
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    u = (y - A @ b)[:, None] * A
    V = u.T @ u
    for j in range(1, 21):
        g = u[j:].T @ u[:-j]
        V += (1 - j / 21) * (g + g.T)
    iA = np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(iA @ V @ iA))
    return round(b[0] * 243, 4), round(b[0] / se[0], 2), np.round(b[1:], 3).tolist()


AV = dict(aver=True, tv=.10, gross=2.5)


def extra(P):
    """第 6 节对照（只解释）。"""
    S = P.select()
    ld = {(w, v): pickle.load(CACHE.with_name(f"r122_{w}_{v}.pkl").open("rb")) for w in (17, 18) for v in ("整手", "理论")}
    t0 = ld[(17, "理论")]["t0"]
    ew = np.zeros(P.T)
    for t in range(t0, P.T):
        i = (S["v1"][:, t - 1] >= 1e4) & ~np.isnan(S["rm"][:, t])
        ew[t] = S["rm"][i, t].mean() if i.any() else 0
    ew = ew[t0:]
    for (w, v), R in ld.items():
        yr = np.array([d.year for d in R["ts"]])
        a, b = R["side"][0] / E0, R["side"][1] / E0
        print(w, v, "多头端 年化/夏普", round(a.mean() * 243, 4), round(sharpe(a), 2), "空头端", round(b.mean() * 243, 4), round(sharpe(b), 2),
              "21后 多/空", round(a[yr >= 2021].mean() * 243, 4), round(b[yr >= 2021].mean() * 243, 4), "对等权做多回归", ols(R["r"], [ew]))
        mg = R["margin"][R["margin"] > 0] / E0
        print("   保证金占用 中位/95分位/最大", np.round([np.median(mg), np.quantile(mg, .95), mg.max()], 3),
              "单品种风险占比(最大/平均) 中位", round(float(np.median([max(x[1]) / np.mean(x[1]) for x in R["risk"]])), 2),
              "想做但做不了的品种占比", round(1 - sum(x[3] for x in R["nheld"]) / sum(x[2] for x in R["nheld"]), 3),
              "最差日", round(float(R["r"].min()), 4), "最差20日", round(float(np.convolve(R["r"], np.ones(20), "valid").min()), 4),
              "最近三年夏普", round(sharpe(R["r"][yr >= 2023]), 2))
        top = np.argsort(-R["byp"].sum(1)); tot = R["byp"].sum(1) / (len(R["r"]) / 243)
        print("   最赚", [(P.products[i], round(tot[i])) for i in top[:5]], "最亏", [(P.products[i], round(tot[i])) for i in top[-5:]])
    print("D18理论 对 D17理论 回归", ols(ld[(18, "理论")]["r"], [ld[(17, "理论")]["r"]]), "相关", round(np.corrcoef(ld[(18, "理论")]["r"], ld[(17, "理论")]["r"])[0, 1], 3))
    print("\n一手表（2026-04-30）")
    t = P.T - 1
    rows = []
    for i, p in enumerate(P.products):
        m = S["main"][i, t]
        if m >= 0 and S["v1"][i, t] >= 1e4:
            u = P.mult[m] * P.g("mark", m, t); sp = P.spec[p]
            rows.append((p, sp["access"], round(u), round(u * sp["margin_broker"]), round(u * S["sd"][i, t])))
    for r in sorted(rows, key=lambda r: r[2]):
        print(*r)
    for w, exp, base in ((17, "deep10_d17", BASE17), (18, "deep10_d18", BASE18)):
        z = []
        for s in range(100):
            R = simulate(P, dict(THEO, seed=s), base)
            yr = np.array([d.year for d in R["ts"]])
            z.append((sharpe(R["r"]), sharpe(R["r"][yr >= 2021]), R["pnl"].sum() + R["cost"].sum(), R["cost"].sum()))
        z = np.array(z)
        o = dict(sr_mean=z[:, 0].mean(), sr_q95=np.quantile(z[:, 0], .95), sr_max=z[:, 0].max(), sr21_mean=z[:, 1].mean(), sr21_q95=np.quantile(z[:, 1], .95),
                 gross_mean=z[:, 2].mean() / 15.7, cost_mean=z[:, 3].mean() / 15.7,
                 rank=float((z[:, 0] >= sharpe(ld[(w, "理论")]["r"])).mean()))
        o = {a: round(float(b), 3) for a, b in o.items()}
        trials.record(exp, variant="理论随机排序100组", params=dict(seeds=100), metrics=o, sample="in_sample", note="对照")
        print(w, "随机排序", o, flush=True)


def post(P):
    """事后：D18 的 A 版（只持主力、单边多空）在事先列出的敏感性里表现好，查它稳不稳、是不是普通动量。"""
    runs = {}
    for ver, vo in (("整手", {}), ("理论", THEO)):
        A = dict(vo, **AV)
        R = simulate(P, A, BASE18); o = stats(P, R); runs[ver] = R
        show(f"{ver}A版", o); print(o["years"])
        G = {"去最好2品种": dict(drop=tuple(o["top2"])), "主力2跳": dict(slip=2.)}
        G.update({a: b for a, b in G18.items() if a not in ("A版", "次主力1跳", "滑点翻倍")})
        G["只无门槛2019起"] = dict(direct=True, start=2019)
        for nm, g in G.items():
            g = dict(A, **g)
            x = stats(P, simulate(P, g, BASE18)); rec("deep10_d18", f"事后A版{ver}{nm}", g, x, "事后"); show(f"{ver}A {nm}", x)
        for L in (20, 60, 120, 250):
            g = dict(A, kind="mom", look=L, aver=True)
            Rm = simulate(P, g, BASE18); x = stats(P, Rm); rec("deep10_d18", f"事后截面动量{ver}{L}", g, x, "事后对照"); show(f"{ver}动量{L}", x)
            runs[f"{ver}动量{L}"] = Rm
    c = pickle.load(CACHE.with_name("r122_17_理论.pkl").open("rb"))["r"]
    c2 = pickle.load(CACHE.with_name("r122_17_整手.pkl").open("rb"))["r"]
    for ver, cc in (("理论", c), ("整手", c2)):
        yr = np.array([d.year for d in runs[ver]["ts"]]); q = yr >= 2021
        X = [cc, runs[f"{ver}动量20"]["r"], runs[f"{ver}动量120"]["r"]]
        y = runs[ver]["r"]
        print(ver, "A版 对 D17、动量20、动量120 回归：全段", ols(y, X), "2021后", ols(y[q], [x[q] for x in X]),
              "相关", [round(np.corrcoef(y, x)[0, 1], 2) for x in X])
        print("   A版保证金中位/最大", np.round([np.median(runs[ver]["margin"]) / E0, runs[ver]["margin"].max() / E0], 2), "最差日", round(runs[ver]["r"].min(), 4),
              "多/空年化", np.round(runs[ver]["side"].mean(1) / E0 * 243, 4), "2024后夏普", round(sharpe(y[yr >= 2024]), 2))
        tot = runs[ver]["byp"].sum(1) / (len(y) / 243); top = np.argsort(-tot)
        print("   最赚", [(P.products[i], round(tot[i])) for i in top[:6]], "最亏", [(P.products[i], round(tot[i])) for i in top[-5:]])
    z = []
    for s in range(100):
        z.append(sharpe(simulate(P, dict(THEO, **AV, seed=s), BASE18)["r"]))
    z = np.array(z); trials.record("deep10_d18", variant="事后A版随机排序100组", params=dict(seeds=100), metrics=dict(mean=z.mean(), q95=np.quantile(z, .95), max=z.max()), sample="in_sample", note="事后对照")
    print("A版随机排序 夏普 均值/95分位/最大", np.round([z.mean(), np.quantile(z, .95), z.max()], 2))


def verify(P):
    """自查：独立的向量化复算（理论版毛收益）、现金流对账、信号错后一天。"""
    S = P.select()
    for nm, base, over in (("D17", BASE17, {}), ("A版", BASE18, AV), ("D18", BASE18, {})):
        R = simulate(P, dict(THEO, **over, slip=0., slip2=0., fee=0., fill="close"), base)
        k = R["k"]; sig = signal(P, S, k); pair = nm == "D18"
        wk = [d.isocalendar()[:2] for d in P.dates]
        dec = [t for t in range(P.T - 1) if wk[t] != wk[t + 1]]
        w = np.zeros((len(P.products), P.T)); cur = np.zeros(len(P.products)); jc = {t: i for i, t in enumerate(dec)}
        vol = S["sdd"] if pair else S["sd"]
        for t in range(P.T):
            w[:, t] = cur
            if t in jc and jc[t] % k["every"] == 0 and P.dates[t].year >= 2011:
                ok = (S["v1"][:, t] >= 1e4) & (S["v2"][:, t] >= k["v2min"]) & ~np.isnan(sig[:, t]) & ~np.isnan(vol[:, t])
                i = np.where(ok)[0]; cur = np.zeros(len(P.products))
                if len(i) >= 10:
                    o = i[np.argsort(-sig[i, t])]; q = max(2, round(len(i) * .2))
                    cur[o[:q]] = 1; cur[o[-q:]] = -1
                    cur = cur * k["tv"] / (np.maximum(np.nan_to_num(vol[:, t], nan=1), .02 if pair else .08) * math.sqrt(2 * q))
                    cur = np.clip(cur, -.25, .25); g = np.abs(cur).sum() * (2 if pair else 1)
                    cur *= min(1, k["gross"] / g)
        x = np.nan_to_num(S["rd"] if pair else S["rm"])
        w1 = np.concatenate([np.zeros((len(w), 1)), w[:, :-1]], 1)  # 决策次日收盘才持有
        y = (w1 * x).sum(0)[R["t0"]:]
        w0 = (w * x).sum(0)[R["t0"]:]
        yr = np.array([d.year for d in R["ts"]])
        print(nm, "无成本：模拟", round(sharpe(R["r"]), 2), "独立复算（无缓冲、无板块上限）", round(sharpe(y), 2), "信号当天收盘就成交", round(sharpe(w0), 2),
              "相关", round(np.corrcoef(R["r"], y)[0, 1], 3), "年化", round(R["r"].mean() * 243, 4), round(y.mean() * 243, 4),
              "21后", round(sharpe(R["r"][yr >= 2021]), 2), round(sharpe(y[yr >= 2021]), 2))
        for lag in (1, 5):
            z = np.concatenate([np.zeros((len(w), 1 + lag)), w[:, :-1 - lag]], 1)
            print("   再晚", lag, "天", round(sharpe((z * x).sum(0)[R["t0"]:]), 2))


def final(P):
    """事后：对账和显著性补充，不新增策略。"""
    a = simulate(P, dict(THEO, slip=0., slip2=0., fee=0., fill="close", keep=.2, seccap=99), BASE17)
    b = simulate(P, dict(THEO, slip=0., slip2=0., fee=0., keep=.2, seccap=99), BASE17)
    print("D17 无缓冲无板块上限无成本：收盘成交", round(sharpe(a["r"]), 2), "开盘成交", round(sharpe(b["r"]), 2), "（独立复算 0.91）")
    runs = {n: simulate(P, o, bs) for n, o, bs in (("D17", {}, BASE17), ("D17近月", dict(near=True), BASE17), ("D18", {}, BASE18), ("A版", AV, BASE18))}
    runs["D17理论"] = simulate(P, THEO, BASE17)
    for n, R in runs.items():
        r = R["r"]; yr = np.array([d.year for d in R["ts"]])
        assert abs(R["byp"].sum() - R["pnl"].sum()) < 1 and abs(R["side"].sum() - R["pnl"].sum()) < 1
        u, v = r[yr <= 2020], r[yr >= 2021]
        print(n, "2011-20夏普", round(sharpe(u), 2), "元/年", round(u.mean() * 243 * E0), "2021后", round(sharpe(v), 2), "元/年", round(v.mean() * 243 * E0),
              "2021后p", block_bootstrap_p(v, np.zeros(len(v)), block=20), "HAC", ols(r, [])[:2], "p(5万次)", block_bootstrap_p(r, np.zeros(len(r)), block=20, n=20000),
              "块60 p", block_bootstrap_p(r, np.zeros(len(r)), block=60, n=20000), "偏度", round(float(((r - r.mean()) ** 3).mean() / r.std() ** 3), 2),
              "前后差HAC", ols(r, [(yr >= 2021).astype(float)])[2],
              "回撤区间", (lambda e: (R["ts"][int(np.argmax(e[: int(np.argmax(np.maximum.accumulate(e) - e)) + 1]))], R["ts"][int(np.argmax(np.maximum.accumulate(e) - e))]))(np.cumsum(r)), flush=True)
    R = runs["A版"]   # 手工对账一笔：打印最近两次决策后的持仓变化
    print("A版最近决策 (日期, 池子, 想做, 做成)", [(P.dates[x[0]].isoformat(), *x[1:]) for x in R["nheld"][-3:]])


def check(P):
    """只查数据和选合约，不看收益。"""
    S = P.select()
    for p in ("RB", "M", "CU", "TA", "C"):
        i = P.products.index(p)
        m = S["main"][i]
        ch = [(P.dates[t].isoformat(), P.names[m[t]]) for t in range(1, P.T) if m[t] != m[t - 1] and m[t] >= 0]
        print(p, "换月", len(ch), ch[-6:], "无主力天数", int((m[250:] < 0).sum()))
    for y in range(2011, 2027):
        t = max(t for t in range(P.T) if P.dates[t].year == y)
        ok = (S["main"][:, t] >= 0) & (S["v1"][:, t] >= 1e4) & ~np.isnan(S["sd"][:, t])
        nb = sum(1 for i in np.where(ok)[0] if P.mult[S["main"][i, t]] * P.g("mark", S["main"][i, t], t) <= 1e5)
        print(y, "池子", ok.sum(), "一手≤10万", nb, "可做价差", int((ok & (S["v2"][:, t] >= 1e4)).sum()),
              "roll中位", round(float(np.nanmedian(S["roll"][ok, t])), 3), "极值", np.round([np.nanmin(S["roll"][ok, t]), np.nanmax(S["roll"][ok, t])], 2))
    x = S["rm"]
    bad = np.argwhere(np.abs(x) > .12)
    print("主力日收益 > 12%:", len(bad), [(P.products[a], P.dates[b].isoformat(), round(float(x[a, b]), 3)) for a, b in bad if S["v1"][a, b] > 1e4][:40])


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "plan":
        h = hashlib.sha256(PLAN.read_bytes()).hexdigest()
        for e in ("deep10_d17", "deep10_d18"):
            trials.record(e, variant="plan", params={"sha256": h}, metrics={}, sample="in_sample")
        print(h)
    elif cmd == "panel":
        build()
    elif cmd == "check":
        check(Panel())
    elif cmd in ("extra", "post", "verify", "final"):
        globals()[cmd](Panel())
    elif cmd in ("run17", "run18"):
        run(Panel(), int(cmd[3:]))
