"""OPP-009 G1 第 1、2 条的封存段判定（口径见 OPP009-G1-criteria.md 文末）。
用法：python r47_judge.py dry            # 演练：只用 2026-04-30 之前的数据，假装 2025-09 起是封存段
     LAB_UNSEAL=1 python r47_judge.py judge   # 正式判定，只跑一次
"""
import hashlib
import json
import pickle
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

MODE = sys.argv[1]
sys.argv[1] = "main"
import r33_cn_xs as x  # noqa: E402
import r45_oos as o  # noqa: E402

from lab import lake, trials  # noqa: E402
from lab.metrics import perf  # noqa: E402
from lab.paths import REPO_ROOT, data_root  # noqa: E402

START, END = {"dry": ("2025-09-01", "2026-04-30"), "judge": ("2026-05-01", "2026-12-23")}[MODE]
NEWST = pd.Timestamp("2026-07-06")
SHA = "7595bc98be00bd68c4977bc7edd908ab4c56d13748f4c6f7f51676457c298a03"
OUT = data_root() / "research" / f"r47_{MODE}"
OUT.mkdir(parents=True, exist_ok=True)


class Shim:
    """把样本内与封存段拼成一个数据集给冻结代码用；只解封一次。"""
    df = None

    def scan(self, ds):
        assert ds == "cn_stock_1d"
        if Shim.df is None:
            a = lake.scan(ds).collect()
            if MODE == "judge":
                b = lake.scan("cn_stock_oos_1d", unseal=True, reason="OPP-009 G1 判定，用户 2026-12-24 确认条件并同意判定一次").collect()
                a = pl.concat([a, b.select(a.columns)])
            Shim.df = a
        return Shim.df.lazy()


def run(name, days, codes, M, gone):
    """name=冻结 或 ST修正。返回各组合日收益。"""
    x.OUT = o.x.OUT = OUT / name
    x.OUT.mkdir(exist_ok=True)
    o.load = lambda: (days, codes, M)
    _, me, Z, _ = o.build()
    f = REPO_ROOT / "configs/strategies/opp009_pv_2026.lgb.txt"
    assert hashlib.sha256(f.read_bytes()).hexdigest() == SHA
    b = lgb.Booster(model_file=str(f))
    for t in me:
        if days[t].year == 2026:
            i = np.where(np.isfinite(Z[t]["ml"]))[0]
            p = b.predict(np.column_stack([Z[t][k][i] for k in o.FE]).astype(np.float32))
            assert np.abs(p - Z[t]["ml"][i]).max() < 1e-12, "与冻结模型不一致"
    o.G.update(d=days, M=M, Z=Z)
    t0 = max(t for t in me if days[t] < pd.Timestamp(START))
    cut = lambda s: {t: v for t, v in s.items() if t >= t0}  # noqa: E731
    sel = {k: [cut(o.select(k == "PV", s)) for s in range(24)] for k in ("PV", "随机")}
    res = {}
    for k in sel:
        for tag, slip in (("", .002), (":0.5%", .005)):
            res[k + tag] = pd.concat([x.bt(days, M, s, slip=slip, gone=gone)[0] for s in sel[k]], axis=1)
    res["池等权"] = x.bt(days, M, {t: np.where(Z[t]["ok"])[0] for t in me if t >= t0}, small_ticket=False, gone=gone)[0].to_frame()
    pickle.dump({"sel": sel, "codes": codes, "days": days, "ret": res}, open(OUT / name / "out.pkl", "wb"))
    print(f"\n== {name} 信号月 {[str(days[t].date()) for t in me if t >= t0]} 池 {[int(Z[t]['ok'].sum()) for t in me if t >= t0]}")
    return res


def report(name, res):
    tot = lambda r: float((1 + r).prod() - 1)  # noqa: E731
    out = {}
    for k, R in res.items():
        r = R.mean(axis=1)[START:END]
        q = [perf(R[c][START:END], 244)["max_dd"] for c in R] if R.shape[1] > 1 else []
        out[k] = {"累计": round(tot(r), 4), "回撤": round(perf(r, 244)["max_dd"], 4)}
        if q:
            z = sorted(tot(R[c][START:END]) for c in R)
            out[k] |= {"种子累计 min/中/max": [round(z[0], 3), round(float(np.median(z)), 3), round(z[-1], 3)], "种子回撤中位": round(float(np.median(q)), 3)}
    a, b = out["PV"], out["随机"]
    out["判定"] = {"差": round(a["累计"] - b["累计"], 4), "条件1": a["累计"] > b["累计"], "回撤比": round(a["回撤"] / b["回撤"], 3), "条件2": a["回撤"] <= 1.1 * b["回撤"]}
    m = pd.DataFrame({k: (1 + R.mean(axis=1)[START:END]).groupby(lambda d: d.strftime("%Y-%m")).prod() - 1 for k, R in res.items() if ":" not in k})
    m["差"] = m["PV"] - m["随机"]
    for k, v in out.items():
        print(k, v)
    print((m * 100).round(2).T.to_string())
    trials.record("r47_judge", variant=f"{MODE}:{name}", sample="sealed" if MODE == "judge" else "in_sample", params={"start": START, "end": END, "seeds": 24, "model_sha256": SHA}, metrics=out,
                  note="OPP-009 G1 第 1、2 条；冻结=主口径" if MODE == "judge" else "判定代码演练，不是证据")
    return out


def main():
    if MODE == "judge":
        done = OUT / "judged.json"
        assert not done.exists(), "已经判定过一次"
    sh = Shim()
    x.lake = o.lake = sh
    x.OUT = OUT
    x.feat()
    days, codes, M = x.load()
    basic = json.loads((data_root() / "raw/cn_stock/basic.json").read_text())
    g = {b[0].replace(".", "") for b in basic if b[3] and b[3] <= END}
    gone = np.array([c in g for c in codes])
    last = pd.DataFrame(M["close"]).notna().to_numpy()
    print("末日", days[-1].date(), "只数", len(codes), "退市", int(gone.sum()), "期末停牌未退市", int((~last[-1] & ~gone).sum()))
    res = {"冻结": report("冻结", run("冻结", days, codes, M, gone))}
    if MODE == "judge":
        st = pl.read_parquet(data_root() / "research/r47_st.parquet")
        i = {d: k for k, d in enumerate(days)}
        j = {c: k for k, c in enumerate(codes)}
        k0 = int(np.searchsorted(days, NEWST))
        M2 = dict(M)
        u5 = M["st"].copy()
        u5[k0:] = np.where(np.isfinite(M["close"][k0:]), 0, np.nan)
        for c, d, v in st.select("code", "date", "isST").iter_rows():
            a, b = i.get(pd.Timestamp(d)), j.get(c)
            if a is not None and b is not None and a >= k0 and v == "1":
                u5[a, b] = 1
        M2["st"] = u5
        print("ST 标记（冻结/修正）", [(str(days[t].date()), int((M["st"][t] == 1).sum()), int((M2["st"][t] == 1).sum())) for t in range(k0, len(days), 20)])
        res["ST修正"] = report("ST修正", run("ST修正", days, codes, M2, gone))
        done.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
