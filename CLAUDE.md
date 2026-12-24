# investment

方案的唯一来源是 `docs/plan.md`（v3，2026-11-03 确认）：底仓被动配置为主，研究改为服务底仓的执行质量（费率、再平衡、现金管理、税费、账本）；增量机会可以主动寻找、并行推进（2026-12-24 用户取消"被动管道"和"同时最多 1 个"的限制；准入第 7 问"专属门槛"已于 2026-12-08 由用户删除）；以赚钱为主。需要背景时直接读它，不要扫描整个仓库。v2、v1.1 的归档文件已删除，需要时从 git 提交 55fce55 找回。

## 当前阶段

- **已停止的 7 个方向**（2026-12-08 整合：每个方向一份结论，放在 `docs/research/retired/`；原来的分份报告、机会卡片和策略代码已删除，可从 git 提交 55fce55 找回；封存段都没有解封）：
  - OPP-001 加密资金费 carry：G1 不通过。
  - OPP-002 可转债双低 + 事件：证据不足。
  - OPP-003 QDII / LOF 溢价申购：快速否证阶段放弃。
  - OPP-004 封闭 / 定开基金折价收敛：两轮 G1 都不通过。
  - OPP-005 中小盘指数调样：单机会上限调到 30 万元后重启，G1 仍不通过。
  - OPP-006 加密永续插针：三轮都不通过；可按新的结构性理由重开；不建议买收费数据。
  - A 股指数日线趋势（B0 移植，未建卡）：不建议作为增量机会；如果要用作底仓的极端风险开关，属于底仓政策，等用户写好投资政策说明后放进执行研究。
- **新方向开工前先读** `docs/research/LESSONS.md`（反复出现的死因、已证伪的方向、开工清单）和 `docs/data-catalog.md`（现有数据）。市场数据和入库脚本全部保留，属于基建。
- **OPP-007（加密货币日线趋势跟踪）快速否证通过**（`docs/research/OPP007-conclusion.md`）：主策略是 BTC/ETH、8 个信号等权、只做多、目标波动 40%。按永续口径年化 23%，最大回撤 34%（一直持有是 25%、81%）；用现货执行年化约 30%。第 2 轮 50 个方向没有一个显著优于主策略，不再寻找新信号。G1 条件已于 2026-11-05 由用户确认（`docs/research/OPP007-G1-criteria.md`，参数冻结在 `configs/strategies/opp007_b0.toml`）。**封存段已于 2026-12-24 经用户同意解封并判定一次**（`docs/research/OPP007-verify-conclusion.md`）：G1 第 1、2 条通过（回撤 15.7% 对一直持有 51.2%，收益 −0.6% 对 −35.4%）；能控制回撤，但择时超额没有得到证明。检验到此结束；是否按 plan.md 3.3 节限额使用由用户决定。
- **OPP-009（A 股小票机器学习避坑）检验结束，优势未证明**（`docs/research/OPP009-judge-conclusion.md`）：三块历史数据都赢随机小票，但封存段（2026-05～12，已用掉）自身亏 19.0%、随机亏 22.8%，p = 0.20。不能单独投钱。
- **OPP-008（加密永续短线）停止，没有找到能盈利的方法**（`docs/research/OPP008-conclusion.md`）：最好的候选是 Lighter 零手续费山寨币多空对冲、每小时调仓；2026-01～04 为正但不显著，封存段 2026-05～09（用户 2026-12-24 同意解封，只跑一次）亏 17.4%，换到 OKX 全部币也亏。BTC 秒级信号也不通过。OKX 1 分钟线、资金费和 Lighter 的 2026-05～09 已用掉，不能再当样本外。大文件在 `~/lab-data/`。
- **OPP-008 山寨对冲 v3（2026-12-25）：没参与选规则的两段都赚钱，但证据不足**（`docs/research/OPP008-v3-conclusion.md`）：旧版亏损主因是信号失效和换手过高。新版用 Binance 全部永续，2026-05～12-20 赚 12.8%（7bp，p = 0.107），按事先标准没有通过 G1；补充检验（没入选过的小币，15bp）亏 6.4%，也不支持。没有未用过的数据了，不要为降 p 值换参数重试。用户 2026-12-25 决定列入挣钱方案清单并归档，状态是"暂不支持，日后继续研究"（`docs/approved/OPP-008-v3-altcoin-hedge.md`），不是已采用。这段 Binance 小时线和 Lighter 数据已用掉，不要再在上面调参。
- **OPP-008 中周期方案（BTC/ETH 持有几小时，用多空比和持仓量）不通过**（`docs/research/OPP008-mid-conclusion.md`，2026-12-24）：历史年化约 33%，封存段 2026-05～11 为 −0.76%。BTC/ETH 逐秒行情和持仓数据的封存段已用掉；不要再换参数重试。
- **跟随 Lighter 赚钱账户停止，没有可用方案**（`docs/research/ACCT-source.md`，2026-12-25）：照抄吃单和跟仓位都亏；赚钱的主要是高频挂单做市，学不来。"跟近期亏得最多的账户"为正但不显著、利润集中在少数币，只算未证实的线索。自己做市也不做：BTC/ETH 扣掉现行 0.4 bp 挂单费几乎没有利润；冷门市场 3,343 个新做市商按当时实付费率 32%、按现行费率 28% 赚钱，事前挑不出赢家。没有读 2026-05 以后的账户数据。
- **新闻事件与日线保护**（2026-12-13 已归档，入口 [最终结论](docs/research/NEWS-conclusion.md)、[代码与复现](research/analysis/news/README.md)）。旧 NEWS v2 交叉验证未通过，按 G1 停止。系统新闻减半保护有历史增益，仍限提醒。跨标的 23 项主要比较校正后均未通过。保留 BTC/ETH 日线 B0 原配置，不切换标的或成交时钟，不启用 AI 判断或实盘。事件与行情数据留供复用，按 docs/data-catalog.md 第 3.14 节查找。
- **v3（2026-11-03）**：5 个机会 0 个通过。原"停止主动挖掘""不做价格预测、机器学习择时、高频""增量研究每月约 10 小时"的限制已于 2026-12-24 由用户取消。
  - 研究主线是 plan.md 4.2 节的执行研究 E1～E5，每项写出"每年能省多少元"，由用户决定是否采用；不需要 G1 和解封，但回测性质的计算照样记录试验次数。E3（现金管理，`docs/research/E03-cash-management.md`）、E4（税费与持有规则，`docs/research/E04-tax-fees.md`，2026-11-06）已完成；E4 的开户费率清单在该文第 6 节，开户拿到书面费率后改 `research/analysis/e04_tax_fees.py` 重算。为帮助用户写投资政策说明，已做配置的历史回看（`docs/research/ALLOC-history.md`，2026-11-06；交互页面 https://claude.ai/artifact/Fn47Z3Eyvx3pAVEpAX5EBX，模板在 `research/analysis/a01_page/`），只给示意组合的历史表现，不替用户选比例。用户 2026-12-24 定：最多亏 20%、股票合计 30%（对照 `docs/research/LOSSCAP20-conclusion.md`）；E1（`docs/research/E01-fund-cost.md`）、E2（`docs/research/E02-rebalance.md`）已完成，E5 未做。**底仓方案已采用并归档：`docs/approved/BASE-001-portfolio.md`**（挣钱方案清单是 `docs/approved/README.md`，能不能用看状态栏）。
  - 增量机会：按准入六问、G0、G1 走，可以主动寻找，不限制同时推进的数量；没有合格候选时管道为空是正常状态。
- **不做任何前向记录或纸面跟踪**（用户 2026-12-24）：不提议、不询问、不列为下一步或通过条件；只找有用的方案。
- **用户的决定**（plan.md 第 9 节）：以赚钱为主；A 股资金最多约 30 万元，前提是风险可控（plan.md 3.3 节限额，单机会上限 30 万元）；研究时间按 plan.md 3.4 节按需投入（执行研究前 2～3 个月每月约 5～10 小时，之后每季度约 2 小时）；1 个月内开户；加密方向不再以法律风险为前置条件（用户 2026-11-03 决定，由用户自行判断），和其他增量机会一样按准入六问、G0、G1 走。
- **底仓政策由用户自定**，不替用户选配置比例，也不替用户选产品；执行研究只给比较和结论。
- **本项目以 Windows 台式机为主**（用户 2026-12-24 决定，原来在 Mac 上跑）：仓库在 `C:\Users\79275\github\investment`，大文件在 `C:\Users\79275\lab-data`。研究只在这台上跑，不要和 Mac 同时跑，避免 `research/trials.csv` 冲突。其他文档里写的"本地 Mac"都按这台理解。
- **默认在本地跑**：可以用 VPS，可以写自动下单代码（用户 2026-12-25 取消原来的两条限制）；不搭 Go 平台；不买付费数据。定时任务用 Windows 任务计划程序（`ops/launchd/` 只适用于 Mac），电脑休眠或断网造成的缺口如实记录，不插值。
- `research/` 下的代码是一次性原型，够用即可，不要为将来做抽象。各方向共用的只有 `research/src/lab/`：数据湖 `lake`、封存 `seal`、试验日志 `trials`、收益指标和显著性 `metrics`、交易成本 `costs`（默认悲观）、A 股交易日历 `calendar`；新代码优先用这些，不要再各写一遍。

## 研究纪律（硬性规定）

1. **封存样本外**：`research/seal.toml` 的 `start` 之后的数据封存。
   - 分析代码只能通过 `lab.lake.scan()` 读数据，不得直接读取 `data/raw/` 或 `data/sealed/` 下的文件。
   - 解封需要 `LAB_UNSEAL=1` 加 `reason`，只有在参数已冻结、该机会的 G1 条件文件已提交之后才允许，而且必须先征得用户同意。解封只有一次。
   - 不得修改 `seal.toml` 的 `start`，不得自行把数据集加入 `exempt`。
2. **试验日志**：每跑一次回测，每换一次参数或规则，都调用 `lab.trials.record()`。`research/trials.csv` 只追加，不删改。报告里的试验次数从这里统计，如实写出。
3. **G1 门槛先于结果**：每个机会的 G1 条件文件（如 `G1-criteria.md`、`CB-G1-criteria.md`）由用户确认并提交后，才能开始规则回测。提交后不得为了让结果通过而修改门槛。同一个机会不设轮数上限（用户 2026-11-04 决定）：每轮结论写明是否还有研究价值，有新的结构性理由就继续，只换参数不算（plan.md 第 6 节）。
4. **悲观成本**：手续费按实际可得的最差档，加密按 taker；最低收费要计入；滑点或冲击成本取悲观值。
5. **选高原，不选尖峰**：报告参数敏感性，不要只报告最优点。
6. **不要只找支持性证据**：结论对"做"不利时同样要写清楚。G1 结论出来后，需要由一个不带前文的 agent 独立复核。
7. **用户提出的思路按原意检验**（plan.md 第 6 节，2026-12-08）：先给"要素 → 实现 → 原样还是替代"的对照表和标准案例，用户确认后再写代码；样本从用户指定的条件出发，不从价格结果倒推；需要人工判断的部分先做案例研究，不先拍固定阈值；缺数据就补或告诉用户，不换成好测的近邻问题，近邻问题的结论不得用来否定原思路。

## 数据约定

- 时间一律使用 UTC，列类型为 `Datetime(time_zone="UTC")`。`lab.lake.write()` 会拒绝不带时区的时间列。
- `data/raw/`：下载的原始文件，只给入库脚本读。`data/lake/`：封存起点之前的数据。`data/sealed/`：封存段。`data/` 不进 git。
- 入库时一律调用 `lab.lake.write(dataset, df, ts_col=..., part=...)`。同一个 part 重复写入会覆盖，结果是幂等的。
- 历史数据必须包含已下架、已退市、已到期的品种，否则会有幸存者偏差。

## 产出位置

- 研究代码：`research/analysis/`（每个研究问题一个模块，例如 `r08_trend_daily.py`），一次性 notebook 放 `research/notebooks/`
- 报告和结论：`docs/research/`（每个研究问题写一份结论文件，后续会话读结论，不重新读原始数据）；方向停止后合并成一份放进 `docs/research/retired/`
- 执行研究：代码 `research/analysis/e0X_*.py`，结论 `docs/research/E0X-*.md`
- 机会卡片：`docs/opportunities/OPP-XXX.yaml`（模板见 plan.md 附录 A，必须回答准入六问）
- 冻结的策略参数：`configs/strategies/`

## 命令

在 PowerShell 里、仓库根目录下运行：

```powershell
$env:PYTHONUTF8 = '1'       # 每个新终端先设一次，否则读写中文文件会报错或乱码
uv sync --all-packages      # 安装或更新环境
uv run pytest -q            # 跑测试
uv run jupyter lab          # notebook
```

Windows 上要注意：

- Python 用官方安装版（`C:\Program Files\Python313`），项目环境的解释器是 `.venv\Scripts\python.exe`。文档里的 `.venv/bin/python` 和 `export X=...` 是 Mac 写法，要换成对应的 Windows 写法。
- 深度学习用单独的环境 `C:\Users\79275\lab-data\venv-dl`（PyTorch CUDA 版，显卡 RTX 5060 Ti 8 GB），训练日志在 `C:\Users\79275\lab-data\logs`。
- `research/ingest/bybit_ob.py` 还不能在这台上跑：缺 `unzip` 和 C 编译器；而且 `ob_sec.c` 用 `long` 存毫秒时间戳，在 Windows 上只有 32 位，会算错。要在 WSL2 里跑，或者先改代码。
- `test_result_page.py` 会因为路径里的反斜杠失败，是已知的系统差异，和研究结果无关。

只在 Mac 上：如果出现 `ModuleNotFoundError: No module named 'lab'`，是 macOS 给 `.venv` 里的 `.pth` 文件加了 hidden 标记，Python 3.13 会跳过它。运行 `chflags nohidden .venv/lib/python3.13/site-packages/*.pth` 即可。这个标记会被系统反复加回来（疑似 iCloud 同步 Documents），所以每次运行脚本前都先执行一次。

## 安全

- API Key、token 只放在 `.env`（变量名见 `.env.example`），由用户本人填写。不要读取、打印或提交 `.env`。
- 研究数据基本走公开接口，不需要 Key。
