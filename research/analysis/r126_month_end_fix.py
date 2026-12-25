"""D37 / D40 按独立复核意见补的核对。登记过的配置重跑记"复核后修正"，新加的记"事后"。主口径不变。

用法：.venv/Scripts/python.exe research/analysis/r126_month_end_fix.py
"""

import numpy as np
import polars as pl

import r126_month_end as m0
from lab import lake, trials
from r126_month_end import LAST, N, R, RB, RS, SEG, TS, YM, boot_p, cal_leg, run, signals, stats
from r126_month_end_core import DELTAS, ret
from r126_month_end_post import MONTHS, MS, RF, W, YR, window


def rec(exp, name, metrics, note, **params):
    trials.record(exp, variant=name, params=params, metrics=metrics, sample="in_sample", note=note)


def spread(name):
    """基金月末分红按天摊平后的日收益，和原始复权日收益。"""
    v = W.select("ts").join(lake.scan("d10_us_daily").filter(pl.col("series") == name).select("ts", "close", "adj").collect(), on="ts", how="left")
    pr, tr = ret(v["close"].to_numpy()), ret(v["adj"].to_numpy())
    div = np.nan_to_num(tr - pr); acc = np.zeros(N)
    for k in np.unique(YM):
        i = np.where(YM == k)[0]; acc[i] = div[i].sum() / len(i)
    return tr, pr + acc


def summ(x, cost, base=None):
    out = {}
    for s, m in MS.items():
        m = m & ~np.isnan(x); g = x[m] * 1e4; n = g - cost - (base[s] if base else 0)
        out[s] = {k: round(float(v), 4) for k, v in {"笔": len(n), "毛bp": g.mean(), "净bp": n.mean(), "胜率": (n > 0).mean(), "p": boot_p(n),
                  "去最好5笔": np.sort(n)[:-5].mean(), "每年元": n.mean() * 12 / 1e4 * 3e5}.items()}
    return out


def show(name, o):
    print("\n##", name); [print("  ", k, v) for k, v in o.items()]


def main():
    _, ufix = spread("VUSTX")
    b20 = np.where(np.isnan(R["TLT"]), ufix, np.nan_to_num(R["TLT"])); b20[0] = 0
    ex = b20 - RF; x = window(ex, 1, 3)
    # 必须修 1：D40 成本表
    for c in (10, 12, 15, 17, 18, 20):
        o = summ(x, c); show(f"D40 往返{c}bp", o); rec("deep10_d40", f"复核_更正后往返{c}bp", o, "复核后修正", cost_bp=c)
    g23 = x[MS["2023起"]].mean() * 1e4
    print("年 3,000 元的临界往返 bp", g23 - 3000 / 12 / 3e5 * 1e4, "p<0.05 的整数成本上限", max([c for c in range(0, 25) if boot_p(x[MS['2023起']] * 1e4 - c) < .05], default=None))
    # 应该修 2：D37 敏感性，单次毛收益
    thr, cal = signals(); C = cal_leg(cal); cfg = {"主口径": ((-thr / .015 + C) / 2, RS, RB)}
    t2, c2 = signals(mode="lit"); cfg["附录B字面"] = ((-t2 / .015 + cal_leg(c2)) / 2, RS, RB)
    es, zn = np.nan_to_num(R["ES_F"]), np.nan_to_num(R["ZN_F"]); t2, c2 = signals(rs=es, rb=zn)
    cfg["ES_ZN"] = ((-t2 / .015 + cal_leg(c2)) / 2, es, zn)
    for q in (.5, .7, .8):
        t2, c2 = signals(target=q); cfg[f"目标{int(q * 100)}"] = ((-t2 / .015 / (q * (1 - q) / .24) + cal_leg(c2)) / 2, RS, RB)
    cfg["无反转仓"] = ((-thr / .015 + cal_leg(cal, rev=False)) / 2, RS, RB)
    cfg["只阈值"], cfg["只日历"] = (-thr / .015, RS, RB), (C, RS, RB)
    for nm, dl in (("0-2", DELTAS[:21]), ("1", DELTAS[10:11]), ("2", DELTAS[20:21])):
        cfg[f"δ{nm}"] = ((-signals(deltas=dl)[0] / .015 + C) / 2, RS, RB)
    cfg["权重上限1"] = (np.clip(cfg["主口径"][0], -1, 1), RS, RB)
    cfg["债券腿TLT"] = (cfg["主口径"][0], RS, m0.RT)
    tab = {}
    for k, (w, a, b) in cfg.items():
        g, net, turn, _ = run(w, a, b); r = {s: stats(g, net, turn, m) for s, m in SEG.items()}
        tab[k] = {s: [r[s]["单次毛bp"], r[s]["净年化%"], r[s]["p"]] for s in r}
    show("D37 [单次毛bp, 净年化%, p]", tab); rec("deep10_d37", "复核_单次毛收益汇总", tab, "复核后修正：登记过的配置重算汇总")
    # 应该修 3：次日开盘
    o = ret(W["TLT_o"].to_numpy().astype(float)) - RF
    z = np.array([o[i].sum() if i.max() < N else np.nan for i in (np.where((YM == k) & (LAST <= 3))[0] + 1 for k in MONTHS)])
    print("次日开盘 最后一笔月份", MONTHS[~np.isnan(z)][-1], "数据末日", TS[-1])
    for c in (10, 15, 18):
        r = summ(z, c); show(f"D40 次日开盘 往返{c}bp", r); rec("deep10_d40", f"复核_次日开盘往返{c}bp", r, "复核后修正" if c == 10 else "事后", cost_bp=c)
    ok = ~np.isnan(z); show("同一批月份按收盘成交", summ(np.where(ok, x, np.nan), 10))
    # 应该修 4：最后三天各天
    d = {s: [round(float(ex[(YM >= MONTHS[m][0]) & (YM <= MONTHS[m][-1]) & (LAST == j)].mean() * 1e4), 1) for j in (3, 2, 1)] for s, m in MS.items()}
    show("倒数第 3、2、1 天平均超额 bp", d); rec("deep10_d40", "复核_最后三天拆分", d, "复核后修正")
    # 应该修 5：VFITX、VUSTX 月末日
    for a, b in (("VFITX", "IEF"), ("VUSTX", "TLT")):
        raw, fx = spread(a); k = ~np.isnan(R[b]) & ~np.isnan(raw)
        print(a, "减", b, "月末日/其他日 bp：原始", [round(float((raw - R[b])[k & q].mean() * 1e4), 1) for q in (LAST == 1, LAST > 1)],
              "摊平后", [round(float((fx - R[b])[k & q].mean() * 1e4), 1) for q in (LAST == 1, LAST > 1)])
    # 小问题：减所有日子平均
    base = {s: float(ex[np.isin(YM, MONTHS[m])].mean() * 3e4) for s, m in MS.items()}; print("所有日子 3 天平均 bp", base)
    r = summ(x, 0, base); show("更正后减所有日子平均", r); rec("deep10_d40", "复核_更正后减所有日子平均_毛", r, "复核后修正")


if __name__ == "__main__":
    main()
