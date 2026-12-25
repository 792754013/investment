"""D19 复核后的事后核实：逐项修正的影响、调仓日、换板块划分、持有对照的误差和起算年。都不改变主口径。"""

import pickle
import sys

import numpy as np
import r123_cnfut_trend as r

from lab import metrics

ALT = dict(black="RB HC I J JM SF SM ZC TC WR SS", metal="CU AL ZN PB NI SN BC AO AD SI LC PS", prec="AU AG PT PD",
           energy="FUOLD FU LU BU PG SC EC NR RU BR", chem="TA MA ME V L PP EG EB PF PX PR SA FG UR SH BZ PL SP OP BB FB LG",
           oil="A B M Y P OI RO RM RS PK", agri="C CS WH WS PM WT RI ER LR JR RR CF CY SR AP CJ JD LH")
ALT = {p: k for k, v in ALT.items() for p in v.split()}


def boot(a, b, n=5000, block=20):
    """夏普差（a - b）的分块重抽样标准误和单侧 p。"""
    rng = np.random.default_rng(0)
    ix = (rng.integers(0, len(a) - block, (n, len(a) // block))[:, :, None] + np.arange(block)).reshape(n, -1)
    d = a[ix].mean(1) / a[ix].std(1) - b[ix].mean(1) / b[ix].std(1)
    return d.std() * r.ANN**.5, (d <= 0).mean()


def main(only_old=False):
    """only_old：只补跑修正前口径的调仓日（第一次运行时没有这一段，避免重复登记）。"""
    X = r.get()
    s = r.signal(X, r.BASE["lbs"])
    one = np.ones_like(s)
    yr = np.array([d.year for d in X["days"]])
    i16 = yr >= 2016
    I = {"integer": True}
    R = {}

    def go(name, c, x=X, sg=s, note="事后", keep=False):
        c = r.BASE | c
        n, st = r.simulate(x, c, lambda t: sg[:, t][:, None])
        o = r.stat(x["days"], n, st, c["cap"])
        r.show(name, o)
        if not keep:   # keep：和主程序已登记的配置相同，不重复登记
            r.rec("事后-" + name, c, o, note)
        R[name] = n[:, 0]

    # 1. 逐项修正
    old = dict(X)
    old["margin"] = np.minimum(X["margin"], 0.25)
    fr, fy = X["fr"].copy(), X["fy"].copy()
    sp = r.spec()
    for p in ("TC", "WS", "WT"):
        k = X["prod"].index(p)
        fr[k] = max(sp[p]["fee_open_rate"], sp[p]["fee_close_rate"])
        fy[k] = max(sp[p]["fee_open_yuan"], sp[p]["fee_close_yuan"])
    old["fr"], old["fy"] = fr, fy
    for lab, c in (("理论", {}), ("整手", I)):
        for n, x, g in (("修正前", old, {"renorm": False}),
                        ("只修费率", old | {"fr": X["fr"], "fy": X["fy"]}, {"renorm": False}),
                        ("只修保证金", old | {"margin": X["margin"]}, {"renorm": False}),
                        ("只修板块归一", old, {}), ("三项都修", X, {})):
            go(f"{n}-{lab}", c | g, x, note="复核后修正，拆分影响",
               keep=only_old or n in ("修正前", "三项都修"))

    # 2a. 用修正前的口径重跑调仓日，核对复核报告里的数字
    for d in range(4):
        for lab, c in (("理论", {}), ("整手", I)):
            go(f"修正前口径-周{'一二三四'[d]}调仓-{lab}", c | {"dow": d, "renorm": False}, old, keep=d == 1)
    a = (np.sum([R[f"修正前口径-周{k}调仓-理论"] for k in "一二三四"], 0) + R["修正前-理论"]) / 5
    r.show("修正前口径-五天平均", r.stat(X["days"], a))
    if only_old:
        return

    # 2. 调仓日（周五即主口径）
    for d in range(5):
        go(f"周{'一二三四五'[d]}调仓-理论", {"dow": d}, keep=d == 1)
        go(f"周{'一二三四五'[d]}调仓-整手", I | {"dow": d}, keep=d == 1)
        go(f"周{'一二三四五'[d]}调仓-持有", {"dow": d}, sg=one)
    for lab in ("理论", "整手", "持有"):
        a = np.mean([R[f"周{k}调仓-{lab}"] for k in "一二三四五"], 0)
        o = r.stat(X["days"], a)
        r.show(f"五天平均-{lab}", o)
        r.rec(f"事后-五天平均-{lab}", {"dow": "0-4 平均"}, o, "事后")
        R[f"五天平均-{lab}"] = a
    tue, fri = R["周二调仓-理论"], R["周五调仓-理论"]
    print("周二减周五 夏普差标准误、p", boot(tue[i16], fri[i16]))

    # 3. 换板块划分
    y = X | {"sec": np.array([ALT.get(p, "国债") for p in X["prod"]])}
    go("换板块划分-理论", {}, y)
    go("换板块划分-整手", I, y)

    # 4. 持有对照
    go("持有-理论", {}, sg=one, keep=True)
    b, h, a5 = R["三项都修-理论"], R["持有-理论"], R["五天平均-理论"]
    for lab, i in (("全期", yr >= 2008), ("2016起", i16)):
        for n, a in (("主口径", b), ("五天平均", a5), ("整手", R["三项都修-整手"])):
            print(lab, n, "相关 %.2f" % np.corrcoef(a[i], h[i])[0, 1], "减持有的夏普差 %.2f 标准误 %.2f p(胜过) %.3f" % (
                r.sr(a[i]) - r.sr(h[i]), *boot(a[i], h[i])), "夏普>0 p %.3f" % metrics.block_bootstrap_p(a[i], 0 * a[i]))
    print("起算年：主口径 / 五天平均 / 持有")
    for k in range(2008, 2024):
        print(k, *(f"{r.sr(z[yr >= k]):.2f}" for z in (b, a5, h)))
    # 5. 期末各板块额度占比
    t = r.week_ends(X["cal"])[-2]
    e = r.eligible(X, r.BASE)[:, t]
    g = np.unique(X["sec"][e])
    cnt = np.array([(e & (X["sec"] == k)).sum() for k in g])
    for rn in (False, True):
        w = cnt * r.sector_mult(cnt, .25, rn)
        print("归一" if rn else "原写法", dict(zip(g, (w / w.sum()).round(3))))
    pickle.dump(R, open(r.OUT / "fix.pkl", "wb"))


if __name__ == "__main__":
    main("old" in sys.argv)
