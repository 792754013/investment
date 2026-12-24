"""标普买不到时的替代、买入溢价的影响、债券期限的差别，以及 E1 数据核对。"""
import pandas as pd

from lab import trials
from e01_fund_cost import AMT, B, NAV, PX, R, T  # noqa: F401
from r48_combo_review import X, port, st

F = ["沪深300", "全债", "黄金", "标普"]
D = X[F]["2007-01":"2026-04"].fillna(0)
Z = D.copy(); Z.loc["2008", "全债"] = 0
P = {"原定 15/60/10/15": [.15, .6, .1, .15], "标普部分放债券 15/75/10/0": [.15, .75, .1, 0], "标普部分放沪深300 30/60/10/0": [.3, .6, .1, 0]}
q = {k: {**st(port(D, w)), "债券08不涨回撤%": st(port(Z, w))["回撤%"], "2018起年化%": st(port(D["2018-06":], w))["年化%"]} for k, w in P.items()}
print(pd.DataFrame(q).T.to_string())
trials.record("e02_rebalance", variant="标普替代", sample="in_sample", params={k: v for k, v in P.items()}, metrics=q, note="描述性")
print("全债 2023-05 起", st(B["债券"]["2023-05":"2026-04"].dropna()), "30年国债ETF", {c: st(R[c]["2025-01":"2026-04"].dropna()) for c in ("511090", "511260", "511580")})
s = (PX / NAV - 1)[["513500", "513650", "159655", "159612"]]["2025-05":"2026-04"]
print("标普ETF 溢价分月中位%"); print((s.resample("ME").median() * 100).round(1).T.to_string())
print("溢价低于1%的交易日占比", (s < .01).sum().div(s.notna().sum()).round(2).to_dict())
o = X[["300ETF", "国债ETF", "黄金ETF", "标普ETF"]]["2023-05":"2026-04"]
n = R[["510300", "511260", "518880", "513500"]]["2023-05":"2026-04"]
print("与旧数据集累计收益", ((1 + o.fillna(0)).prod() - 1).round(4).tolist(), ((1 + n.fillna(0)).prod() - 1).round(4).tolist())
m = pd.read_csv("data/research/e01/funds.csv", dtype={"code": str})
c = m[(m["类"] != "标普500") & ~m["场内"]].groupby("类")["申购"].value_counts()
print(c.to_string())
for k in ("沪深300", "黄金"):
    z = m[(m["类"] == k) & m["3年对基准"].notna() & (m["code"] != "519300")]
    print(k, "场内/场外A/场外C 3年对基准中位", z[z["场内"]]["3年对基准"].median(), z[~z["场内"] & ~z["名称"].str.endswith("C")]["3年对基准"].median(), z[~z["场内"] & z["名称"].str.endswith("C")]["3年对基准"].median())
z = m[(m["类"] == "债券") & m["3年对基准"].notna()].copy()
z["期限"] = z["指数"].str.extract(r"(7-10|3-5|1-5|5-10|0-3|1-3|10年|5年)")[0]
print(z.groupby("期限")[["3年年化", "3年波动", "3年回撤", "3年周相关"]].agg("median").assign(n=z.groupby("期限").size()).to_string())
