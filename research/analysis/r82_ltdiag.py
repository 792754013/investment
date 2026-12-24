"""Lighter 口径逐段拆解：价格、成本、资金费；多空；按成交额分组。规则与冻结版相同。"""
import warnings
import numpy as np
import r71_sealed as r
from r68_port2 import U, target
warnings.simplefilter("ignore")
for k, a, b, p, px, hr, un in (("25H2", U(2025,7), U(2026,1), "xs2_pred.parquet", "okx5m.parquet", "lthour.parquet", False), ("26C", U(2026,1), U(2026,5), "xs2_pred.parquet", "okx5m.parquet", "lthour2_2026-01-01.parquet", False), ("26S", U(2026,5), U(2026,10), "xs2_pred_s.parquet", "okx5m_s.parquet", "lthour2_2026-05-01.parquet", True)):
    d = r.mk(a, b, True, p, px, hr, un); r.ltfund(d); d.FU = np.nan_to_num(d.FU); sg = d.S["lgb_12h"] + d.S["lgb_24h"]; A = 1 - .5**.2; n = len(d.ids); w = np.zeros(n); Mx = d.L["mid"].copy()
    for t in range(1, d.nT): Mx[t] = np.where(np.isfinite(Mx[t]), Mx[t], Mx[t-1])
    pr = np.zeros((d.nT-1, n)); co = pr.copy(); fu = pr.copy(); W = pr.copy(); tn = pr.copy()
    for t in range(d.nT-1):
        ok = np.isfinite(d.L["mid"][t]); g = target(d, sg, t, ok=ok); dw = A*(g-w); dw = np.where(np.abs(g-w) < .004, np.where(g==0, dw, 0), dw)
        px_ = np.where(dw>0, d.L["buy15"][t], d.L["sell15"][t]); qv = np.nan_to_num(np.where(dw>0, d.L["qb15"][t], d.L["qs15"][t])); can = np.isfinite(px_) & np.isfinite(Mx[t]); dw = np.where(can, dw, 0); dw = np.sign(dw)*np.minimum(np.abs(dw), .25*qv/5e4)
        co[t] = np.nan_to_num(np.where(dw!=0, dw*(px_/Mx[t]-1), 0)); w = w+dw; tn[t] = np.abs(dw); W[t] = w; R = np.nan_to_num(Mx[t+1]/Mx[t]-1); pr[t] = w*R; fu[t] = w*d.FU[t+1]; w = w*(1+R)
    s = lambda x: round(float(x.sum())*100, 2)
    print(k, "币", n, "净", s(pr-co-fu), "价格", s(pr), "多", s(np.where(W>0,pr,0)), "空", s(np.where(W<0,pr,0)), "成本", s(co), f"{co.sum()/tn.sum()*1e4:.2f}bp", "资金费", s(fu), "日换手", round(tn.sum()/len(tn)*24, 2), "可交易币/小时", round(np.isfinite(d.L['mid']).sum(1).mean(), 1), "毛敞口", round(np.abs(W).sum(1).mean(), 2))
