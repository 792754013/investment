"""标普 ETF 溢价门槛：从任一交易日开始等，多久能等到溢价 ≤ 门槛。用前一日溢价判断、次日买，看次日实际溢价。样本内。"""
import pandas as pd

from lab import lake, trials

C = ["513500", "513650", "159655"]  # 159612 几乎全年高溢价，不列


def piv(v):
    a = lake.scan("fund_e1_nav").collect().to_pandas().pivot(index="ts", columns="code", values=v)
    a.index = pd.to_datetime(a.index.date)
    return a[C].sort_index()


P = (piv("close") / piv("nav") - 1)["2020-01":"2026-04"]
P = P.where(P.abs() < .3)
rows = []
for name, q in {"513500": P["513500"], "三只取最低(2023-07起)": P["2023-07":].min(axis=1)}.items():
    q = q.dropna()
    for a, b in (("2020-01", "2026-04"), ("2024-01", "2026-04")):
        x = q[a:b]
        for t in (.005, .01, .02, .03):
            hit = x <= t
            nxt = pd.Series(x.index.where(hit), index=x.index).bfill()
            w = (nxt - x.index.to_series()).dt.days
            after = x.shift(-1)[hit].dropna()
            rows.append({"基金": name, "起": str(x.index[0].date()), "门槛%": t * 100, "达标日%": hit.mean() * 100, "等待中位天": w.median(), "等待90%天": w.quantile(.9), "最长天": w.max(), "样本末未等到": int(w.isna().sum()), "次日溢价中位%": after.median() * 100, "次日95%": after.quantile(.95) * 100, "4.5万溢价元": 45000 * (1 - 1 / (1 + t))})
T = pd.DataFrame(rows).drop_duplicates(["基金", "起", "门槛%"])
print(T.round(1).to_string(index=False))
trials.record("e01_fund_cost", variant="标普溢价门槛等待时间", sample="in_sample", params={"thresholds": [.005, .01, .02, .03]}, metrics={"rows": len(T)}, note="描述性，不挑最优")
