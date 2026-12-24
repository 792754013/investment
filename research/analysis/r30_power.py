"""D0：过去的判定标准能发现多强的策略（DEEP-2026-12-plan.md 第 2 节）。日收益按独立正态，真实情形更差。"""
import numpy as np
from scipy.stats import norm

from lab import trials

rng = np.random.default_rng(0)
rows = []
for name, yrs, alpha in [("单策略 p<0.05，检验段 3.3 年", 3.33, .05), ("50 个方向 Holm，3.3 年", 3.33, .05 / 50),
                         ("23 项 Holm，4.3 年", 4.33, .05 / 23), ("单策略 p<0.05，8 年", 8, .05), ("封存段 0.65 年 p<0.05", .65, .05)]:
    pw = {}
    for sr in (.3, .5, .7, 1.0, 1.5):
        z = norm.ppf(1 - alpha)
        pw[sr] = round(float((rng.normal(sr * np.sqrt(yrs), 1, 200000) > z).mean()), 3)
    rows.append((name, pw))
    print(name, pw)
need = {sr: round(float(((norm.ppf(.95) + norm.ppf(.8)) / sr) ** 2), 1) for sr in (.3, .5, .7, 1.0, 1.5)}
print("单次检验达到 80% 把握所需年数", need)
trials.record("r30_deep", variant="D0_power", sample="in_sample", params={}, metrics={"power": dict(rows), "need_years": need})
