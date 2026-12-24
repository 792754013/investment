"""D1 之后的诊断：信息漏在哪里。只看开发段（2010～2018），不看检验段。"""
import numpy as np
import pandas as pd

import r33_cn_xs as x
from lab import trials

days, codes, M = x.load()
P = x.prep(days, M)
tr = pd.DataFrame(M["tr"]).ffill().to_numpy()
ts = [t for t in sorted(P)]
rows, stay = [], []
prev = None
for a, b in zip(ts[:-1], ts[1:]):
    if days[b] > pd.Timestamp("2018-12-31"):
        break
    ok, k, q, sm = P[a]
    f = tr[b + 1] / tr[a + 1] - 1
    m = sm & np.isfinite(q) & np.isfinite(f)
    if m.sum() < 100:
        continue
    r = pd.Series(q[m]).rank(pct=True).to_numpy()
    g = np.minimum((r * 10).astype(int), 9)
    ff = f[m]
    rows.append([ff[g == i].mean() for i in range(10)] + [np.median(ff[g == 9]), np.median(ff[g == 0]), ff.mean()])
    top = set(np.where(m)[0][r > .9])
    if prev is not None:
        stay.append(len(top & prev) / len(prev))
    prev = top
D = pd.DataFrame(rows, columns=[f"D{i + 1}" for i in range(10)] + ["D10中位", "D1中位", "全体"])
res = (D.mean() * 100).round(2).to_dict()
print("开发段 小市值内按 QUIET 十分组，月均收益%（D10 最安静）\n", res, "\n最高组留存率", round(np.mean(stay), 2))
ex = D.sub(D["全体"], axis=0)
print("相对全体 t:", (ex.mean() / ex.std() * np.sqrt(len(ex))).round(1).to_dict())
trials.record("r34_cn_leak", variant="dev_deciles", sample="in_sample", params={}, metrics=res, note="只看开发段")
