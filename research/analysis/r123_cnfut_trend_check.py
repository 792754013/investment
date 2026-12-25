"""D19 自查：独立实现对照、截断检验、收益拆分。结果都标"事后"，不改变判定。"""

import pickle
from datetime import date

import numpy as np
import polars as pl
import r123_cnfut_trend as r

from lab import lake, metrics

S0 = np.datetime64("2008-01-01")


def independent(X=None, only_roll=False):
    """不用主程序的路径和模拟：按数据说明第 4 节的写法选合约，收盘到收盘算收益，信号次日收盘生效，不处理封板。

    传入 X 时改用主程序的合约路径；only_roll 再把主程序换月日的收益换回本函数的（新合约收盘到收盘），用来拆差距。
    """
    ok = [p for p, a in lake.scan("d10_cnfut_spec").select("product", "access").collect().iter_rows() if a in ("直接", "10万")]
    ok += ["ME", "TC", "RO", "WS", "WT", "ER", "LR", "FUOLD"]
    d = (lake.scan("d10_cnfut_contract")
         .with_columns(ym=pl.col("contract").str.slice(-4).cast(pl.Int32))
         .with_columns(product=pl.when((pl.col("product") == "FU") & (pl.col("ym") < 1901)).then(pl.lit("FUOLD")).otherwise(pl.col("product")))
         .filter(pl.col("product").is_in(ok) & pl.col("traded"))
         .select("product", "contract", "ym", d=pl.col("ts").dt.date(), c="close", v="volume").sort("contract", "d").collect())
    d = d.with_columns(pv=pl.col("v").shift(1).over("contract"), r=pl.col("c") / pl.col("c").shift(1).over("contract") - 1,
                       gap=(pl.col("d") - pl.col("d").shift(1).over("contract")).dt.total_days(),
                       deliv=pl.date(2000 + pl.col("ym") // 100, pl.col("ym") % 100, 1))
    d = (d.filter((pl.col("gap") <= 12) & pl.col("r").is_not_null() & (pl.col("d") < pl.col("deliv") - pl.duration(days=15)))
         .sort("pv", descending=True).unique(["product", "d"], keep="first", maintain_order=True))
    cal = np.array(sorted(d["d"].unique().to_list()), dtype="datetime64[D]")
    pr = sorted(d["product"].unique().to_list())
    R, V = np.zeros((len(cal), len(pr))), np.zeros((len(cal), len(pr)))
    i, j = np.searchsorted(cal, d["d"].to_numpy()), np.array([pr.index(p) for p in d["product"]])
    R[i, j], V[i, j] = d["r"].to_numpy(), d["v"].to_numpy()
    n = (V > 0).cumsum(0)
    if X is not None:
        a, b = [X["prod"].index(p) for p in pr], np.searchsorted(X["cal"], cal)
        rm, rl = X["ret"][a][:, b].T, X["roll"][a][:, b].T
        R = np.where(rl, R, rm) if only_roll else rm
        V, n = X["vol"][a][:, b].T, X["n_hist"][a][:, b].T
    L = np.log1p(R).cumsum(0)
    wk = cal.astype("datetime64[W]").astype(int)   # 周四起算，另行修正为周一
    wk = (cal.astype(int) + 3) // 7
    W, cur, wks = np.zeros_like(R), np.zeros(len(pr)), []
    sec = [r.SEC[p] for p in pr]
    for t in range(251, len(cal)):
        W[t] = cur
        if t + 1 < len(cal) and wk[t + 1] != wk[t]:
            e = (n[t] >= 251) & (np.median(V[t - 59:t + 1], 0) >= 5000)
            if not e.any():
                cur = np.zeros(len(pr))
                continue
            s = np.mean([np.sign(L[t] - L[t - k]) for k in (20, 60, 120, 250)], 0)
            w = np.where(e, s / np.maximum(R[t - 59:t + 1].std(0) * 244**.5, .05), 0)
            gs = {g for g, x in zip(sec, e) if x}
            for g in gs:
                k = np.array([a == g for a in sec])
                w[k] *= min(1, max(.25, 1 / len(gs)) * e.sum() / (e & k).sum())
            pv = (R[t - 119:t + 1] @ w).std() * 244**.5
            cur = w * (.12 / pv if pv > 0 else 0)
    # W[t] 是 t-1 收盘后算出的目标；t 日收盘成交，t+1 日起计收益
    g = (np.roll(W, 1, 0) * R).sum(1)
    return cal, g


def main():
    cal, g = independent()
    X = r.get()
    s = r.signal(X, r.BASE["lbs"])
    c = r.BASE | dict(fill="close", cost=0)
    n, _ = r.simulate(X, c, lambda t: s[:, t][:, None])
    a = {np.datetime64(d): v for d, v in zip(X["days"], n[:, 0])}
    k = cal >= S0
    b = np.array([a[d] for d in cal[k]])
    for lab, m in (("全期", cal[k] >= S0), ("2016起", cal[k] >= np.datetime64("2016-01-01"))):
        print(lab, f"独立实现毛夏普 {r.sr(g[k][m]):.3f}，主程序 {r.sr(b[m]):.3f}，日收益相关 {np.corrcoef(g[k][m], b[m])[0, 1]:.3f}")
    for lab, a in (("主程序路径", (X,)), ("主程序路径，只有换月日用独立实现", (X, True))):
        z = independent(*a)[1]
        m = dict(全期_sharpe=float(r.sr(z[k])), **{"2016起_sharpe": float(r.sr(z[cal >= np.datetime64("2016-01-01")]))})
        print("差距拆分：独立实现的权重 +", lab, {a: round(b, 3) for a, b in m.items()})
        r.trials.record(r.EXP, variant=f"事后-差距拆分-{lab}(毛,次日收盘)", params={"cost": 0, "fill": "close"}, metrics=m,
                        sample="in_sample", note="复核后修正，自查")

    # 截断：把 2019-06-28 之后的数据全部改坏，之前的收益必须一个数都不变
    base, st0 = r.simulate(X, r.BASE, lambda t: s[:, t][:, None])
    cut = np.searchsorted(X["cal"], np.datetime64("2019-06-28")) + 1
    rng = np.random.default_rng(1)
    Y = dict(X)
    Y["ret"] = X["ret"].copy()
    Y["ret"][:, cut:] = rng.normal(0, .05, Y["ret"][:, cut:].shape)
    Y["lr"] = np.cumsum(np.log1p(np.maximum(Y["ret"], -.5)), 1)
    s2 = r.signal(Y, r.BASE["lbs"])
    n2, _ = r.simulate(Y, r.BASE, lambda t: s2[:, t][:, None])
    j = cut - (len(X["cal"]) - len(X["days"]))
    print("截断检验（信号）：之前最大差", np.abs(n2[:j] - base[:j]).max(), "之后是否不同", np.abs(n2[j:] - base[j:]).max() > 1e-6)
    # 截断：原始行情层面，路径不能受未来影响
    mx = 0
    for p in ("RB", "AL", "M", "TA", "SF"):
        m = r.load_product(p, X["cal"])
        full = r.path(p, m, X["cal"])
        m2 = {k: (v.copy() if v.ndim == 2 else v) for k, v in m.items()}
        for z in ("open", "high", "low", "close", "settle", "vol"):
            m2[z][:, cut:] = 0 if z == "vol" else np.nan
        cutp = r.path(p, m2, X["cal"])
        mx = max(mx, np.abs(full["ret"][:cut] - cutp["ret"][:cut]).max(), np.abs(full["con"][:cut] - cutp["con"][:cut]).max())
    print("截断检验（路径）：之前最大差", mx)
    print("理论版因封板或停牌没成交的次数", st0["blocked"])

    R = pickle.load(open(r.OUT / "res_fix.pkl", "rb"))
    days, pr, sec = R["days"], np.array(R["prod"]), R["sec"]
    y = np.array([d.year for d in days])
    for lab in ("主口径-理论", "主口径-整手30万", "等风险持有-理论", "等权持有-理论", "单周期250-理论"):
        print(lab, {k: f"{v:.1%}" for k, v in R["res"][lab][0]["全期"]["years"].items()})
    for lab in ("主口径-理论", "主口径-整手30万"):
        _, x, st = R["res"][lab]
        for per, i in (("全期", y >= 2008), ("2016起", y >= 2016)):
            pp = st["prod_pnl"][:, i]
            tot = pp.sum(1)
            o = np.argsort(-tot)
            ny = i.sum() / 244
            print(lab, per, "合计", round(tot.sum()), "最好", [(pr[a], round(tot[a])) for a in o[:5]], "最差", [(pr[a], round(tot[a])) for a in o[-5:]])
            keep = np.delete(np.arange(len(pr)), o[:3])
            z = pp[keep].sum(0) / 3e5
            print("   去掉最好 3 个品种：夏普", round(float(r.sr(z)), 2), "元/年", round(z.mean() * 244 * 3e5))
            print("   分板块 元/年", {g: round(tot[sec == g].sum() / ny) for g in np.unique(sec) if abs(tot[sec == g].sum()) > 0})
            dr = st["dir"][:, i]
            print("   多头 元/年", round((pp * (dr > 0)).sum() / ny), "空头", round((pp * (dr < 0)).sum() / ny))
        h = R["res"]["等权持有-理论"][1]
        for per, i in (("全期", y >= 2008), ("2016起", y >= 2016)):
            print("   ", per, "主口径夏普高于等权持有 p", metrics.block_bootstrap_p(x[i], h[i]), "相关", round(np.corrcoef(x[i], h[i])[0, 1], 2))
    x = R["res"]["主口径-理论"][1]
    for a, b in ((2008, 2012), (2013, 2015), (2016, 2019), (2020, 2022), (2023, 2026)):
        i = (y >= a) & (y <= b)
        print(f"{a}-{b} 理论夏普 {r.sr(x[i]):.2f}  整手 {r.sr(R['res']['主口径-整手30万'][1][i]):.2f}")
    for lab in ("主口径-理论", "主口径-整手30万"):
        x = R["res"][lab][1]
        e = np.cumsum(x)
        t = int((np.maximum.accumulate(e) - e).argmax())
        print(lab, "回撤：从", days[int(e[:t + 1].argmax())], "到", days[t], "最差一天", days[int(x.argmin())], f"{x.min():.1%}")


if __name__ == "__main__":
    main()
