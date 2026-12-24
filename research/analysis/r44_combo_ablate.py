"""N7 拆解（事后说明）：逐项去掉、替换，看组合表现靠什么。"""
import contextlib
import io

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    from lab import trials
    _r, trials.record = trials.record, lambda *a, **k: None  # 导入 r42 会重跑，避免重复记账
    import r42_combo as c
    trials.record = _r
from r40_misc import rec

D = c.D.copy()
alt = {"小票ML→随机小票": D.assign(ML小票=c.S["随机"].reindex(D.index).fillna(0)), "小票ML→中证1000": D.assign(ML小票=c.I["H00852"].reindex(D.index).fillna(0)),
       "黄金收益每年减10个点": D.assign(**{"黄金(人民币)": D["黄金(人民币)"] - .1 / 244}), "ML小票每年减10个点": D.assign(ML小票=D["ML小票"] - .1 / 244),
       "五项每年都减5个点": D - .05 / 244}
o = {"原等权": c.pf(c.port(np.full(5, .2), D))}
for k in D:
    z = D.drop(columns=k)
    o["去掉" + k] = c.pf(c.port(np.full(4, .25), z))
for k, z in alt.items():
    o[k] = c.pf(c.port(np.full(5, .2), z))
o["股60债40(中证1000+全债)"] = c.pf(c.port([.6, .4], D[["全债"]].assign(a=c.I["H00852"].reindex(D.index).fillna(0))[["a", "全债"]]))
p = c.port(np.full(5, .2), D)
o["原等权2022年"] = c.pf(p["2022"])
for k, v in o.items():
    print(k, v)
rec("N7:拆解", o, "事后说明")
