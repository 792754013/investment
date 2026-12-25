"""D37 / D40 看过结果之后加做的核对（全部标"事后"）：数据更正、三倍 ETF 能不能替代、成交时刻、月内位置、成本。

用法：.venv/Scripts/python.exe research/analysis/r126_month_end_post.py
"""
import numpy as np
import polars as pl

import r126_month_end as m0
from lab import lake, trials
from r126_month_end import FIRST, LAST, N, R, RB, RS, SEG, TS, YEAR, YM, boot_p, cal_leg, conc, run, signals, stats
from r126_month_end_core import par_ret, ret

W = m0.D["w"]
RF = np.nan_to_num(R["RF"])
MONTHS = np.unique(YM[TS >= m0.START])
YR = MONTHS.astype("datetime64[Y]").astype(int) + 1970
MS = {"全样本": YR > 0, "2000-2012": YR <= 2012, "2013-2022": (YR > 2012) & (YR < 2023), "2023起": YR >= 2023, "2019起(论文样本外)": YR >= 2019}


def rec(exp, name, metrics, **params):
    trials.record(exp, variant=name, params=params, metrics=metrics, sample="in_sample", note="事后")


def window(x, lo, hi):
    """每月倒数第 hi 天到倒数第 lo 天（含）的收益之和。"""
    return np.array([x[(YM == k) & (LAST >= lo) & (LAST <= hi)].sum() for k in MONTHS])


def summ(x, cost, name, exp="deep10_d40"):
    out = {}
    for s, m in MS.items():
        m = m & ~np.isnan(x)
        if m.sum() < 8:
            continue
        n = x[m] * 1e4 - cost; sx = np.sort(n); by = {int(q): n[YR[m] == q].sum() for q in np.unique(YR[m])}; best = max(by, key=by.get)
        out[s] = {k: round(float(v), 4) for k, v in {"笔": len(n), "毛bp": n.mean() + cost, "净bp": n.mean(), "sd": n.std(), "胜率": (n > 0).mean(), "夏普": n.mean() / n.std() * 12 ** .5,
                  "p": boot_p(n), "去最好5笔": sx[:-5].mean(), "去最好年": n[YR[m] != best].mean(), "正年": np.mean([v > 0 for v in by.values()]),
                  "最差": sx[0], "年净%": n.mean() * 12 / 100, "单利回撤%": float((np.maximum.accumulate(np.r_[0, np.cumsum(n)]) - np.r_[0, np.cumsum(n)]).max()) / 100}.items()}
    print("\n##", name)
    for s, v in out.items():
        print("  ", s, v)
    rec(exp, name, out, cost_bp=cost)
    return out


def main():
    # A 数据更正：VUSTX 每月分红记在最后一个交易日，复权收盘在那天多跳约 45 bp；ETF 没有这个问题
    v = lake.scan("d10_us_daily").filter(pl.col("series") == "VUSTX").select("ts", "close", "adj").collect().sort("ts")
    v = W.select("ts").join(v, on="ts", how="left")
    pr, tr = ret(v["close"].to_numpy()), ret(v["adj"].to_numpy())
    div = np.nan_to_num(tr - pr); acc = np.zeros(N)
    for k in np.unique(YM):
        i = np.where(YM == k)[0]; acc[i] = div[i].sum() / len(i)
    vfix = pr + acc
    pre = np.isnan(R["TLT"])
    q = pre & (TS >= m0.START)
    print("2000-2002 VUSTX 分红落在月末最后一天的平均 bp", (div[q & (LAST == 1)]).mean() * 1e4, "其他日合计", div[q & (LAST > 1)].sum() * 1e4)
    b20 = np.where(pre, vfix, np.nan_to_num(R["TLT"])); b20[0] = 0
    x = b20 - RF
    main_fix = window(x, 1, 3)
    summ(main_fix, 10, "更正后主口径_TLT最后3天_往返10bp")
    for c in (0, 5, 15, 20):
        summ(main_fix, c, f"更正后_往返{c}bp")
    ok = MONTHS >= np.datetime64("2002-08"); summ(np.where(ok, main_fix, np.nan), 10, "只用TLT上市后_往返10bp")
    by = {int(q): round(float((main_fix[YR == q] * 100 - .1).sum()), 1) for q in np.unique(YR)}; print("更正后分年净%", by); rec("deep10_d40", "更正后分年", by)
    ty = lake.scan("d10_us_daily").filter(pl.col("series") == "TYX").select("ts", pl.col("close").alias("y")).collect()
    y30 = W.select("ts").join(ty, on="ts", how="left").with_columns(pl.col("y").forward_fill())["y"].to_numpy() / 100
    p30 = np.nan_to_num(par_ret(y30, 30.0)); summ(np.where(MONTHS < np.datetime64("2002-08"), window(p30 - RF, 1, 3), np.nan), 0, "对照_30年期收益率换算_2000至2002-07_毛")
    summ(np.where(MONTHS < np.datetime64("2002-08"), main_fix, np.nan), 0, "更正后VUSTX_2000至2002-07_毛")
    print("\n天数网格（更正后，毛 bp：全样本, 2000-12, 2013-22, 2023起, 2019起；扣10bp后p）"); g = {}
    for k in range(1, 11):
        z = window(x, 1, k); g[k] = [round(float(z[s].mean() * 1e4), 1) for s in MS.values()] + [round(boot_p(z * 1e4 - 10), 4)]; print(k, g[k])
    rec("deep10_d40", "更正后天数网格", g)
    # B TMF
    t = lake.scan("d10_us_daily").filter(pl.col("series") == "TMF").select("ts", "adj").collect(); tm = ret(W.select("ts").join(t, on="ts", how="left")["adj"].to_numpy())
    a = window(np.where(np.isnan(tm), np.nan, tm), 1, 3) if False else np.array([tm[(YM == k) & (LAST <= 3)].sum() / 3 for k in MONTHS])
    m = ~np.isnan(a) & (MONTHS >= np.datetime64("2009-06"))
    print("\nTMF/3 与 TLT 最后3天：笔", m.sum(), "均值bp", a[m].mean() * 1e4, "TLT超额", main_fix[m].mean() * 1e4, "相关", np.corrcoef(a[m], main_fix[m])[0, 1],
          "差sd bp", (a[m] - main_fix[m]).std() * 1e4, "2023起", a[m & (YR >= 2023)].mean() * 1e4, main_fix[m & (YR >= 2023)].mean() * 1e4)
    # C 成交时刻
    o, c = W["TLT_o"].to_numpy().astype(float), W["TLT"].to_numpy().astype(float)
    night = np.r_[np.nan, o[1:] / c[:-1] - 1]; day = c / o - 1
    res = {}
    for s, yy in {"2002-08起": TS >= np.datetime64("2002-08-01"), "2013-2022": SEG["2013-2022"], "2023起": SEG["2023起"]}.items():
        r = {}
        for j in (5, 4, 3, 2, 1):
            z = yy & (LAST == j); r[f"倒数{j}"] = [round(float(np.nanmean(night[z]) * 1e4), 1), round(float(np.nanmean(day[z]) * 1e4), 1)]
        z = yy & (FIRST == 1); r["次月1"] = [round(float(np.nanmean(night[z]) * 1e4), 1), round(float(np.nanmean(day[z]) * 1e4), 1)]
        res[s] = r; print("\nTLT 隔夜/日内 平均bp", s, r)
    rec("deep10_d40", "隔夜日内拆分", res)
    # D 月内位置
    pos = {}
    for s, yy in SEG.items():
        pos[s] = {**{f"-{j}": round(float(x[yy & (LAST == j)].mean() * 1e4), 1) for j in range(12, 0, -1)}, **{f"+{j}": round(float(x[yy & (FIRST == j)].mean() * 1e4), 1) for j in range(1, 9)}}
        print("\nTLT 各日平均超额bp", s, pos[s])
    rec("deep10_d40", "月内各日", pos)
    wins = {f"-{lo+2}..-{lo}": [round(float(window(x, lo, lo + 2)[mm].mean() * 1e4), 1) for mm in MS.values()] for lo in range(1, 17)}
    print("\n连续3天窗口（全样本,三段,2019起）"); [print("  ", k, v) for k, v in wins.items()]; rec("deep10_d40", "各3天窗口", wins)
    # F D37
    thr, cal = signals(); WW = (-thr / .015 + cal_leg(cal)) / 2
    g_, net, turn, p = run(WW, RS, RB); mk = YM != np.datetime64("2020-03")
    r = {s: stats(np.where(mk, g_, 0), np.where(mk, net, 0), np.where(mk, turn, 0), mm) for s, mm in SEG.items()}
    print("\nD37 去掉 2020-03 一个月", r["全样本"], r["2013-2022"]); rec("deep10_d37", "主口径去掉2020-03", r)
    both = np.array([net[YM == k].sum() for k in MONTHS]); b = main_fix - .001
    print("D37 净月收益与 D40 净月收益相关", np.corrcoef(both, b)[0, 1], "2023起", np.corrcoef(both[YR >= 2023], b[YR >= 2023])[0, 1])
    x23 = b[YR >= 2023]; print("D40 2023起净bp 90%区间", x23.mean() * 1e4 - 1.645 * x23.std() / 40 ** .5 * 1e4, x23.mean() * 1e4 + 1.645 * x23.std() / 40 ** .5 * 1e4)


if __name__ == "__main__":
    main()
