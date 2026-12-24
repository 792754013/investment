"""短线：次候选 S（BTC 秒级 base+tcn，阈值 1bp，最长 300 秒）的检验。用法：r70_final_s.py A B | C（C 只跑一次）"""
import sys

import numpy as np

from lab import trials
from r58_exec import Tape, run, summ
from r63_port import MS, sig
from r69_final import boot, c_

for fold in sys.argv[1:]:
    T = Tape("BTC", MS[fold]); S = sig("BTC", fold, ["base", "tcn"]); a = MS[fold][0]; res = {}
    for dl in (1000, 3000):
        t = run("BTC", None, None, 1, 0, 300, delay=dl, tape=T, sig=S); r = summ(t); res[dl] = r
        nd = int((S[0][-1] - S[0][0]) // 86400) + 1; x = np.zeros(nd); g = t.group_by(k=(c_("s0") - int(S[0][0])) // 86400).agg(v=c_("net").sum()); x[g["k"].to_numpy()] = g["v"].to_numpy()
        m = t.group_by(m=(c_("s0") * 1000).cast(__import__("polars").Datetime("ms")).dt.strftime("%Y-%m")).agg(n=c_("net").len(), bp=c_("net").mean()).sort("m").rows()
        print(fold, a, "延迟", dl, r, "p", round(boot(x), 4), "月", m, flush=True)
    trials.record("r51_short", variant=f"s_final_{fold}", sample="in_sample", note="C 段首次检验" if fold == "C" else "", params={"enter": 1, "hold": 300, "delay": [1000, 3000]}, metrics=res)
