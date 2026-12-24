"""E1 费率与跟踪误差：沪深300、标普500、黄金、债券。只比较，不推荐产品。样本内（到 2026-04）。"""
import numpy as np
import pandas as pd

from lab import lake, trials
from lab.paths import data_root

OUT = data_root() / "research" / "e01"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_columns", 30, "display.unicode.east_asian_width", True)
W = {"3年": ("2023-05", "2026-04", 3.0), "降费后": ("2025-01", "2026-04", 4 / 3)}


def piv(ds, k, v):
    a = lake.scan(ds).collect().to_pandas().pivot(index="ts", columns=k, values=v)
    a.index = pd.to_datetime(a.index.date)
    return a.sort_index()


M = lake.scan("fund_e1_meta").collect().to_pandas().set_index("code")
R, PX, NAV, AMT = (piv("fund_e1_nav", "code", c) for c in ("ret", "close", "nav", "amount"))
I, A = piv("idx_long", "index", "close"), piv("alloc_px", "asset", "close")
CAL = I["H00300"].dropna().index


def lvl(s):
    s = s.dropna()
    return s.reindex(CAL.union(s.index)).ffill().reindex(CAL).pct_change()


fx = A["usdcny"].dropna()
sp = A["spx_price"].dropna()
B = {"沪深300": lvl(I["H00300"]), "标普500": lvl(sp * fx.reindex(sp.index.union(fx.index)).ffill().reindex(sp.index)), "债券": lvl(A["cn_bond_all"])}
B["黄金"] = R["518880"]  # 没有 Au99.99，用最大的 ETF 作参照，只看相对差
rows = []
for c, m in M.iterrows():
    if c not in R:
        continue
    r = R[c].dropna()
    o = {"code": c, "名称": m["name"], "类": m["kind"], "场内": m.etf, "费率": round(m.mgmt + m.custody + m.service, 3), "规模亿": m["size"], "指数": m["index"], "申购": m.buy, "日限额": m.day_limit, "申购费": m.buy_fee}
    for w, (a, b, y) in W.items():
        x = r[a:b]
        if r.index[0] > pd.Timestamp(a) + pd.Timedelta(days=5) or len(x) < 200:
            continue
        g = B[m["kind"]][a:b].dropna()
        i = (1 + x).prod() ** (1 / y) - 1
        j = (1 + g).prod() ** (1 / y) - 1
        wk = lambda s: (1 + s).resample("W").prod() - 1  # noqa: E731
        d = (wk(x) - wk(g)).dropna()
        o |= {f"{w}年化": round(i * 100, 2), f"{w}对基准": round((i - j) * 100, 2), f"{w}跟踪误差": round(d.std() * 52**.5 * 100, 2)}
        if m["kind"] == "债券":
            e = (1 + x).cumprod()
            o |= {f"{w}波动": round(x.std() * 244**.5 * 100, 2), f"{w}回撤": round((1 - e / e.cummax()).max() * 100, 2), f"{w}周相关": round(wk(x).corr(wk(g)), 2)}
    if m.etf and c in PX:
        q = (PX[c] / NAV[c] - 1)["2025-05":"2026-04"].dropna()
        q = q[q.abs() < .3]
        am = AMT[c]["2025-05":"2026-04"].dropna()
        if len(q) > 60:
            o |= {"日均成交万": round(am.median() / 1e4), "溢价中位%": round(q.median() * 100, 2), "溢价5%": round(q.quantile(.05) * 100, 2), "溢价95%": round(q.quantile(.95) * 100, 2), "一跳%": round((.001 / PX[c].dropna().iloc[-1]) * 100, 3)}
    rows.append(o)
T = pd.DataFrame(rows).set_index("code")
T.to_csv(OUT / "funds.csv")
print("基准年化", {k: {w: round(((1 + g[a:b].dropna()).prod() ** (1 / y) - 1) * 100, 2) for w, (a, b, y) in W.items()} for k, g in B.items()})
base = ["名称", "费率", "规模亿", "3年年化", "3年对基准", "3年跟踪误差", "降费后对基准", "降费后跟踪误差"]
et = ["日均成交万", "溢价中位%", "溢价5%", "溢价95%", "一跳%"]
bd = ["3年波动", "3年回撤", "3年周相关"]
for k in B:
    a = T[(T["类"] == k)]
    q = a[a["场内"]].sort_values("规模亿", ascending=False)
    print(f"\n### {k} 场内 {len(q)}"); print(q[base + et + (["指数"] + bd if k == "债券" else [])].to_string())
    q = a[~a["场内"]].sort_values("规模亿", ascending=False)
    print(f"\n### {k} 场外 {len(q)}（规模前 14）"); print(q[base + ["申购", "日限额", "申购费"] + (["指数"] + bd if k == "债券" else [])].head(14).to_string())
    z = a.dropna(subset=["3年对基准"])
    if len(z) > 5:
        print("费率与 3 年对基准的相关", round(z["费率"].corr(z["3年对基准"]), 2), "只数", len(z), "对基准 10/50/90 分位", z["3年对基准"].quantile([.1, .5, .9]).round(2).tolist())
if __name__ == "__main__":
    trials.record("e01_fund_cost", variant="费率与跟踪误差", sample="in_sample", params={"funds": len(T), "windows": list(W)}, metrics={"n": len(T)}, note="执行研究 E1，描述性")
