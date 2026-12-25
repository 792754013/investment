# 数据目录

- 2026-12-08 初版，2026-12-13 补充[新闻及跨标的行情](#news-data)。
- 用途：新方向开工前，先查这里判断现有数据够不够，不要重新扫描 `data/`。
- 统计口径：时间范围、行数、品种数都只统计 lake（封存起点之前）。sealed 只用 `ls` 看过分区名，没有读内容。大小用 `du -sh` 量。
- 本文取代 `docs/research/data-okx.md`、`docs/research/data-cb.md`，两份的内容和已知的坑已经并进来。

## 1. 数据湖约定

### 目录结构

| 目录 | 内容 | 谁能读 | 当前大小 |
|---|---|---|---|
| `data/raw/` | 下载的原始文件（zip、parquet、json、csv），含封存段 | 只给入库脚本读 | 约 15 GB（2026-12-24 删除 Binance 逐笔原始包后） |
| `data/lake/` | 封存起点之前的数据，每个数据集一个目录，每个分区一个 parquet | 分析代码，经 `lab.lake.scan()` | 约 12 GB |
| `data/sealed/` | 封存起点之后的数据，目录结构和 lake 相同 | 未解封前不得读取 | 约 1.1 GB |

- `data/` 不进 git。根目录可以用环境变量 `LAB_DATA_ROOT` 改（`research/src/lab/paths.py`）。
- 时间一律是 UTC，时间列类型是 `Datetime(time_zone="UTC")`，列名统一叫 `ts`。
- 各市场的 `ts` 取法不同，用之前看第 3 节：
  - A 股、基金、可转债的日线：交易日 07:00 UTC，即北京时间 15:00 收盘。
  - 加密日线：当天 00:00 UTC，是这根 K 线的开始时刻。
  - 外部日度序列（`ext_*`）：数值所属那一天的 00:00 UTC，这个值通常要到当天结束后才知道。
  - 小时线、分钟线、秒线：区间的开始时刻。
  - 公告：实际发布时刻。

### 读数据

```python
from lab import lake
df = lake.scan("cb_daily").filter(...).collect()   # 返回 polars LazyFrame，只含 lake 部分
```

- 分析代码只能这样读，不得直接读 `data/raw/` 或 `data/sealed/` 下的文件。
- 运行前先执行 `chflags nohidden .venv/lib/python3.13/site-packages/*.pth`，否则可能 `No module named 'lab'`。

### 封存规则

封存起点写在 `research/seal.toml`：`start = 2026-05-01T00:00:00Z`，`exempt = []`。入库时 `lake.write()` 按 `ts >= start` 自动把行分到 `data/sealed/`，其余写进 `data/lake/`。`scan()` 默认只读 lake；读封存段要同时满足环境变量 `LAB_UNSEAL=1` 和传入 `reason`，每次解封都会记进 `research/trials.csv`。解封只允许在参数已冻结、该机会的 G1 条件文件已提交、并征得用户同意之后进行，每个机会只有一次。不得修改 `start`，不得自行把数据集加进 `exempt`。

### 新增数据集

1. 入库脚本放 `research/ingest/<来源>.py`，模块文档字符串写清来源接口、字段、单位、用法。分两步：`download` 只写 `data/raw/<来源>/`，可断点续跑、已下载的跳过；`ingest` 只读 raw，写 lake。
2. 写入一律用 `lake.write(dataset, df, ts_col="ts", part=...)`：
   - `ts_col` 必须是 `Datetime(time_zone="UTC")`，否则直接报错。
   - 按 `part` 覆盖写，重复入库结果相同（幂等）。某个 part 切完后为空，会删掉对应文件。
   - 分区的习惯：日频面板按年（`part="2024"`），按品种的长序列按品种（`part="BTCUSDT"`），小表用 `part="all"`。
3. 历史数据必须包含已下架、已退市、已到期的品种；做不到的，在本文"已知的坑"里写明。
4. 入库后在本文总表加一行，在第 3 节加一节。

## 2. 总表

下表是 2026-12-08 的初版快照，时间为 UTC，品种数按不同代码统计。封存列仅记录当时的目录状态。后续新闻和跨标的行情见[第 3.14 节](#news-data)，本次未检查封存目录。

| 数据集 | 内容 | 市场 | 频率 | 品种数 | lake 时间范围 | sealed | lake 大小 | 入库脚本 | 当前使用方 |
|---|---|---|---|---|---|---|---|---|---|
| `okx_funding` | OKX USDT 永续资金费 | 加密 | 每次结算 | 400 | 2022-01-16 ～ 2026-04-30 | 有 | 10 MB | `okx_history.py` | — |
| `okx_swap_1h` | OKX 永续 1 小时 K 线 | 加密 | 1h | 393 | 2021-12-31 ～ 2026-04-30 | 有 | 127 MB | `okx_history.py` | — |
| `okx_spot_1h` | OKX 现货 1 小时 K 线 | 加密 | 1h | 277 | 2021-12-31 ～ 2026-04-30 | 有 | 127 MB | `okx_history.py` | — |
| `okx_swap_1m` | OKX 永续 1 分钟 K 线 | 加密 | 1m | 393 | 2021-12-31 ～ 2026-04-30 | 有 | 4.6 GB | `okx_history.py ingest1m` | — |
| `bn_spot_1d` | Binance 现货日线，全部 USDT 交易对（含已下架） | 加密 | 1d | 587 | 2017-08-17 ～ 2026-04-30 | 仅 BTC/ETH，到 2026-12-23（2026-12-24 已解封使用） | 27 MB | `binance_daily.py` | r08、r09、r28 |
| `bn_funding` | Binance U 本位永续资金费 | 加密 | 每次结算 | 469 | 2020-01-01 ～ 2026-04-30 | 无 | 16 MB | `binance_daily.py` | r08、r09 |
| `bn_swap_1h` | Binance U 本位永续小时线，全部 USDT 合约（含已下架），带主动买入额 | 加密 | 1h | 935 | 2020-01-01 ～ 2026-04-30 | 有，到 2026-12-20（2026-12-25 已用掉） | — | `binance_perp1h.py` | r83～r90_v3 |
| `bn_swap_fund` | Binance 永续资金费，全部 USDT 合约；2026-12 来自接口（part 带 `@2026-12`） | 加密 | 每次结算 | 935 | 2020-01-01 ～ 2026-04-30 | 有，到 2026-12-20（已用掉） | — | `binance_perp1h.py` | r83～r90_v3 |
| `bn_swap_1s` | Binance 永续 BTC/ETH 逐笔聚合的 1 秒 K 线 | 加密 | 1s | 2 | 2022-01-01 ～ 2026-04-30 | 无 | 6.9 GB | `binance_trades.py` | — |
| `bn_metrics` | Binance 永续 BTC/ETH 持仓量、多空比 | 加密 | 5m | 2 | 2022-01-01 ～ 2026-04-30 | 无 | 26 MB | `binance_trades.py` | — |
| `ext_sentiment` | 恐惧贪婪指数 | 外部 | 1d | 1 序列 | 2018-02-01 ～ 2026-04-30 | 有 | 20 KB | `ext_daily.py` | r09 |
| `ext_news` | GDELT 新闻量、情绪 | 外部 | 1d | 6 序列 | 2017-01-01 ～ 2026-04-30 | 有 | 168 KB | `ext_daily.py` | r09 |
| `ext_onchain` | 链上指标（blockchain.com、CoinMetrics 免费档） | 外部 | 1d | 38 序列 | 2009-01-03 ～ 2026-04-30 | 有 | 2.0 MB | `ext_daily.py` | r09 |
| `ext_stable` | 稳定币总流通量 | 外部 | 1d | 1 序列 | 2017-11-29 ～ 2026-04-30 | 有 | 28 KB | `ext_daily.py` | r09 |
| `ext_macro` | 美股指数、VIX、美元指数、美债 10 年、黄金 | 外部 | 1d | 6 序列 | 1962-01-02 ～ 2026-04-30 | 有 | 412 KB | `ext_daily.py` | r09 |
| `ext_coinbase` | Coinbase BTC/ETH 日收盘价 | 外部 | 1d | 2 序列 | 2015-07-20 ～ 2026-04-30 | 有 | 64 KB | `ext_daily.py` | r09 |
| `cb_list` | 可转债清单（含已退市） | A 股 | 静态 | 1,012 | 2007-07-02 ～ 2026-04-20（申购日） | 有 | 36 KB | `cb_akshare.py` | — |
| `cb_daily` | 可转债日线 OHLCV | A 股 | 1d | 989 | 2007-07-12 ～ 2026-04-30 | 有 | 11 MB | `cb_akshare.py` | — |
| `cb_value` | 转债纯债价值、转股价值、溢价率 | A 股 | 1d | 996 | 2007-07-02 ～ 2026-04-30 | 有 | 23 MB | `cb_akshare.py` | — |
| `cb_issue` | 转债发行条款 | A 股 | 静态 | 1,018 | 2006-12-30 ～ 2026-04-16（公告日） | 有 | 164 KB | `cb_akshare.py` | — |
| `cb_index` | 中证转债指数 000832、中证货币基金指数 H11025 | A 股 | 1d | 2 | 2002-01-01 ～ 2026-04-30 | 有 | 128 KB | `cb_akshare.py` | — |
| `stock_daily` | 转债正股日线，不复权 | A 股 | 1d | 963 | 2006-01-04 ～ 2026-04-30 | 有 | 50 MB | `cb_akshare.py` | — |
| `cb_notices` | 转债下修、强赎公告（分类后） | A 股 | 事件 | 825 | 2018-03-09 ～ 2026-04-30 | 有 | 340 KB | `cb_notices.py` | — |
| `lof_list` | 当前上市 LOF 清单 | A 股 | 静态 | 389 | 2004-10-14 ～ 2025-07-08（首个净值日） | 无 | 12 KB | `lof_akshare.py` | — |
| `lof_price` | LOF 场内收盘价、成交额 | A 股 | 1d | 389 | 2021-01-04 ～ 2026-04-30 | 有 | 2.8 MB | `lof_akshare.py` | — |
| `lof_nav` | LOF 单位净值 | A 股 | 1d | 389 | 2004-10-14 ～ 2026-04-30 | 有 | 2.6 MB | `lof_akshare.py` | — |
| `lof_status_events` | LOF 申购状态事件（按公告标题） | A 股 | 事件 | 34 | 2011-02-16 ～ 2026-04-16 | 有 | 104 KB | `fund_notices_em.py` | — |
| `cfund_events` | 封闭 / 定开基金开放期公告 | A 股 | 事件 | 56 | 2019-04-13 ～ 2026-03-06 | 有 | 8 KB | `cfund_em.py` | — |
| `cfund_accnav` | 封闭 / 定开基金累计净值 | A 股 | 1d | 60 | 2017-08-11 ～ 2026-04-30 | 有 | 324 KB | `cfund_em.py` | — |
| `idx_rebal` | 中证 500 / 1000、国证 2000 定期调样名单 | A 股 | 事件 | 3,206 只股票 | 2021-06-11 ～ 2026-04-12（生效日） | 有 | 40 KB | `idx_rebal.py` | — |
| `eq_daily` | 调样名单内个股日线，后复权 | A 股 | 1d | 3,205 | 2020-01-02 ～ 2026-04-30 | 有 | 31 MB | `idx_rebal.py ingest-px` | — |
| `idx_daily` | 中证 500 / 1000 / 2000、国证 2000 价格指数 | A 股 | 1d | 4 | 2020-01-01 ～ 2026-04-30 | 有 | 40 KB | `idx_rebal.py ingest-px` | — |
| `idx_long` | 沪深 300 / 中证 500 / 上证 50 / 中证 1000 全收益指数、创业板指 | A 股 | 1d | 5 | 2004-01-01 ～ 2026-04-30 | 有 | 176 KB | `cn_index_long.py` | a01 |
| `alloc_px` | 中证全债、中证国债财富指数，标普 500 价格指数，美元兑人民币 | A 股 / 外部 | 1d | 4 | 1981-01-02 ～ 2026-04-30 | 有 | 336 KB | `alloc_assets.py` | a01 |
| `repo_daily` | 沪深交易所国债逆回购日线（18 个期限代码） | A 股 | 1d | 18 | 2016-11-24 ～ 2026-04-30 | 有 | 532 KB | `cash_mm.py` | e03 |
| `mmf_daily` | 货币基金每万份收益、7 日年化（样本） | A 股 | 1d | 72 | 2004-01-29 ～ 2026-04-30 | 有 | 1.5 MB | `cash_mm.py` | e03、a01 |
| `cash_idx` | 中证同业存单 AAA 指数 931059 | A 股 | 1d | 1 | 2016-01-01 ～ 2026-04-30 | 有 | 20 KB | `cash_mm.py` | e03 |
| `trade_cal` | A 股交易日历 | A 股 | 1d | — | 1990-12-19 ～ 2026-04-30 | 有 | 44 KB | `cash_mm.py` | e03 |

使用方简称：r08 = `research/analysis/r08_trend_daily.py`，r09 = `r09_trend_families.py`，e03 = `e03_cash.py`，a01 = `a01_alloc_history.py`。"—"表示这四个脚本都没有用到。

## 3. 按入库脚本分节

脚本都在 `research/ingest/`，都用 `uv run python research/ingest/<脚本> <命令>` 运行。除非另外说明，`download` 都可以重复运行，已下载的文件跳过；`ingest` 只读 raw，不联网（`okx_history.py ingest` 例外，见下）。所有来源都是公开免费接口，不需要 API Key。

### 3.1 `okx_history.py`：OKX 永续、现货、资金费

- **来源**：OKX `public/market-data-history` 月度归档。module=3 是资金费，module=2 是 1 分钟 K 线（永续和现货），文件从 `static.okx.com/cdn/okex/traderecords` 下载。
- **命令**：
  - `manifest`：确认合约族和月份，写 `data/raw/okx/manifest.parquet`，约 20 分钟。
  - `download`：下载约 3.2 万个 zip，可断点续跑。404 记成 `.missing` 文件。
  - `ingest`：写 `okx_funding`、`okx_swap_1h`、`okx_spot_1h`。
  - `ingest1m`：永续 1 分钟原样写 `okx_swap_1m`。
  - 覆盖率检查：`uv run python research/ingest/okx_coverage.py`，只看样本内。
- **更新方式**：全量重下 manifest，再增量下载缺的月份。月份从 2022-01 到运行时的上个月，当月归档还没有生成。分区 = 合约（`BTC-USDT-SWAP`、`BTC-USDT`）。
- **raw**：`data/raw/okx/`，约 14 GB（`swap_1m` 7.0 GB，`spot_1m` 6.7 GB，`funding` 42 MB）。
- **字段**：
  - `okx_funding`：`inst_id`、`ts`（结算时刻）、`funding_rate`（单次费率，小数）。
  - `okx_swap_1h` / `okx_spot_1h`：`ts`、`open/high/low/close`、`vol_quote`（USDT 成交额）、`n_1m`（这一小时有几根 1 分钟线，不足 60 表示有缺口）、`inst_id`。
  - `okx_swap_1m`：`ts`、`open/high/low/close`、`vol_quote`、`inst_id`。
- **覆盖**：候选合约取三处并集：OKX 当前永续、Bybit 当前永续、Binance 有过的全部 USDT 永续，共 1,081 个。在 OKX 归档里确认存在的有 579 个，合约×月份 10,769 条。样本内有资金费的 400 个：在线 304 个，已下架 96 个（"已下架"指最后一次资金费早于 2026-04-28）。其余 179 个在 2026-05 之后才上线，只在封存段（sealed 有 484 个分区）。
  - 结算间隔（每个合约取众数）：8h 有 202 个，4h 有 192 个，1h 有 6 个。
  - 上线年份（按首次资金费）：2022 年 111 个，2023 年 40 个，2024 年 75 个，2025 年 109 个，2026 年 65 个。
- **已知的坑**：
  1. **2022-01-16 之前没有资金费**，2021 年牛市不在样本内。K 线从 2021-12-31 16:00 UTC 开始，是因为归档按 UTC+8 的自然月切文件；时间戳是绝对毫秒，入库后统一为 UTC，不受影响。
  2. **结算间隔会变**：同一个合约的间隔会随时间变化，回测要按每次结算的实际时间算，不能假设固定间隔。
  3. **全市场缺一次结算的有两处**：2022-02-25 08:00 那次缺失（97 个合约）；2022-12-18 16:00 那次推迟到 18:54 左右（约 135 个合约）。归档原样，没有插值。
  4. **时间戳不在整点**：约 22% 的资金费时间戳带秒级偏移（如 `00:00:04`、`08:05:19`），主要在早期。和 K 线对齐时按结算时间向下取整到小时。
  5. **下架后又重新上线的合约，中间有很长的断档**：DASH、ZEC、ZEN 在 2023-12 到 2025-11 之间断档，ENJ、PIPPIN、KITE 也有数月断档。每段上线期要当成独立的一段，不能跨断档持仓。
  6. **永续成交额有空值的合约有 7 个**：早期归档只有张数，已下架合约查不到合约面值，换算不出成交额。全空的是 ANC、KDA；部分为空的是 BNT（42%）、CVC（42%）、LRC（38%）、TON（19%）、CETUS（11%）。空值保留为 null，没有当成 0。
  7. **成交量列的含义随时间变化**：早期只有 `vol`（永续是张数，现货是币数）；后期 `vol_quote` 是计价币成交额。入库时按 `vol_quote` → `vol_ccy` → `vol × 面值 × 价格` 的顺序换算。面值用的是**入库时当前在线合约的面值**，所以 `ingest` 会联网查一次 OKX 合约列表。
  8. **7 个已下架合约只有资金费，没有永续 K 线**（如 SRM），所以 `okx_funding` 400 个而 `okx_swap_1h` 393 个。这类有时有现货 K 线。
  9. **没有现货 1h 的合约**，是 OKX 没有对应的 USDT 现货。现货只下载永续存续的月份。
  10. **没有历史持仓量（OI）**：OKX 不提供 OI 历史归档。
  11. **仍有少量幸存者偏差**：只在 OKX 上线过、而且在 2026-10 之前就已下架的合约，不在候选来源里，可能被漏掉。

### 3.2 `binance_daily.py`：Binance 现货日线、永续资金费

- **来源**：`data.binance.vision` 月度归档；全币种面板用它的 S3 列表接口（`s3-ap-northeast-1.amazonaws.com/data.binance.vision`）先列出存在的文件，再下载，不盲猜 URL。
- **命令**：
  - `download` / `ingest`：只处理 10 个主流币（BTC、ETH、XRP、ADA、LTC、EOS、XLM、NEO、TRX、BNB）。
  - `panel-download` / `panel-ingest`：全部 USDT 现货交易对。面板是前者的超集，写的是同两个数据集。
- **更新方式**：月份固定为 2017-08 ～ 2026-04（代码里写死 `LAST`），**没有下载封存段**。要更新得改 `LAST`。分区 = 交易对（`BTCUSDT`）。列表结果缓存在 `data/raw/binance_daily/panel/listing/`。
- **raw**：`data/raw/binance_daily/`，约 160 MB（`klines`、`funding`、`panel`）。
- **字段**：
  - `bn_spot_1d`：`ts`（UTC 日开始）、`open/high/low/close`、`volume`（基础币数量）、`quote_volume`（USDT 成交额）、`inst_id`。
  - `bn_funding`：`ts`、`funding_rate`（单次费率，小数）、`inst_id`。
- **覆盖**：现货 587 个交易对，其中 160 个在 lake 末尾前 10 天以上就没有数据了（已下架或停牌）。每年有数据的交易对：2017 年 6 个，2018 年 21 个，2019 年 84 个，2020 年 186 个，2021 年 303 个，2022 年 341 个，2023 年 373 个，2024 年 420 个，2025 年 478 个，2026 年（1～4 月）444 个。资金费 469 个交易对，88 个提前结束。
- **已知的坑**：
  1. **剔除规则**：面板剔除了杠杆代币（UP/DOWN/BULL/BEAR）、稳定币和法币、2026 年上线的代币化美股/ETF（名单写在代码里）。UST（脱锚前）剔除，USTC（脱锚后的投机代币）保留。剔除明细在 `data/raw/binance_daily/panel/symbols.json`。
  2. **资金费 2020-01 才开始**：Binance 资金费归档从 2020-01 起，2017～2019 年只有现货。没有永续的交易对在 raw 里记为 `ALL.missing`。
  3. **2025 年起现货归档的时间戳改为微秒**，入库时已统一换算。
  4. **只有现货日线**：没有现货小时线、没有永续 K 线（BTC/ETH 的永续见 3.3 节的 1 秒线）。
  5. 只覆盖 USDT 计价；BTC 计价、币本位合约都没有。

### 3.3 `binance_trades.py`：Binance 永续 BTC/ETH 逐笔、持仓量

- **来源**：`data.binance.vision/data/futures/um`。逐笔 aggTrades 月度归档；metrics 日度归档。
- **命令**：`download`（大文件 3 个并发，小文件 12 个）、`ingest`。
- **更新方式**：固定 2022-01-01 ～ 2026-04-30，只有 BTCUSDT、ETHUSDT，**没有封存段**。`bn_swap_1s` 分区 = 合约-月份（`BTC-USDT-SWAP-2024-03`），`bn_metrics` 分区 = 合约。
- **raw**：`data/raw/binance/`，现在只有 `metrics`（44 MB）。`aggTrades`（118 个月度 zip，2022-01 ～ 2026-11，约 62 GB）已于 2026-12-24 由用户确认删除，1 秒聚合全部保留在 `bn_swap_1s`。
  - **不要直接运行 `download`**：它会把缺失的 62 GB 逐笔包全部重新下载。只补个别月份时，先改脚本里的 `FIRST/LAST`。
  - 需要毫秒级单笔明细时，从 data.binance.vision 重新下载。
- **字段**：
  - `bn_swap_1s`（2.64 亿行）：`ts`（秒）、`open/high/low/close`、`vol_quote`（USDT 成交额）、`buy_quote`（主动买入的 USDT 成交额）、`n_trades`（aggTrade 笔数）、`max_trade_quote`（这一秒最大一笔的 USDT 金额）、`inst_id`。
  - `bn_metrics`（5 分钟一条）：`ts`、`oi_value`（持仓价值，USDT）、`ls_ratio`（账户多空比）、`top_ls_ratio`（大户多空比）、`taker_ls_vol`（主动买卖量比）、`inst_id`。
- **已知的坑**：
  1. **`inst_id` 命名沿用 OKX 风格**（`BTC-USDT-SWAP`），但数据是 Binance 的，和 `okx_*` 拼表时不要混淆。
  2. **没有成交的秒不出现**，不是缺数据。要等间隔序列需自己补齐，价格前向填充、成交额填 0。
  3. **只有成交，没有盘口**：没有买一卖一价差、没有深度。
  4. `bn_metrics` 有空值：`ls_ratio` 10,776 条，`top_ls_ratio` 183,562 条，`taker_ls_vol` 73,697 条（共 91 万条）。

### 3.4 `ext_daily.py`：外部日度数据

- **来源**（都是免费接口，遇到要 Key 或人机验证的源直接跳过）：
  - `ext_sentiment`：alternative.me 恐惧贪婪指数（`fng`）。
  - `ext_news`：GDELT DOC 2.0，关键词 bitcoin、cryptocurrency，每日新闻量（`_vol`）、同期监测到的全部文章数（`_total`）、情绪（`_tone`）。
  - `ext_onchain`：blockchain.com charts（`bc_*`，6 条）；CoinMetrics community 免费档（`cm_btc_*`、`cm_eth_*`，各 16 条）。
  - `ext_stable`：DefiLlama 稳定币总流通量（`stable_total_usd`，美元）。
  - `ext_macro`：首选 FRED；FRED 不通时改用 akshare（新浪、东方财富）和 CBOE 官网。黄金始终走 akshare（新浪 XAU）。
  - `ext_coinbase`：Coinbase Exchange 日 K，只取收盘价。
- **命令**：`download`、`ingest`。每个来源的结果（成功、跳过、失败原因）记在 `data/raw/ext/status.json`。
- **更新方式**：单文件的全量快照只在不存在时下载，所以**要更新得先删掉 raw 里的旧文件**；Coinbase 每次重下最后一段；GDELT 按年分块，缺的块重跑可补。分区 = 序列名。
- **raw**：`data/raw/ext/`，约 16 MB。
- **字段**：统一长表 `ts`、`series`、`value`（Float64），同一天多个值取最后一个。
- **lake 里实际有的序列**：
  - `ext_macro`：`sp500`（2016-11 起）、`nasdaq`（1971 起）、`vix`（1990 起）、`usd_broad`（FRED 广义美元指数，2006 起）、`us10y`（1962 起，%）、`gold`（2006-11 起）。
  - `ext_news`：`gdelt_bitcoin_{vol,total,tone}` 各 3,386 天；`gdelt_cryptocurrency_tone` 3,386 天，`_vol`、`_total` 只有 3,022 天。
  - `ext_onchain`：`cm_eth_HashRate` 到 2022-09-14 截止（以太坊转 PoS），其余到 2026-04-30。
- **已知的坑**：
  1. **`ts` 是数值所属那天的 00:00 UTC**，大多数值要到当天结束才知道。r09 的做法是按日对齐后晚 1 天使用，新代码也应如此。
  2. **FRED 的 `sp500` 只有最近约 10 年**（2016-11 起，FRED 的授权限制）。要更长的标普 500 用 `alloc_px` 的 `spx_price`（2004 起，价格指数）。
  3. **GDELT 有 429 限流**：`cryptocurrency` 的量序列缺约 364 天，原因是部分年块没下到。
  4. **lake 里没有维基百科浏览量**（`wiki_*`）：代码会写，但 lake 的 `ext_sentiment` 只有 `fng`。原因没查（不读 raw），可能是下载失败。
  5. CoinMetrics 只取免费档里有的指标；NVT 类、`TxTfrValAdjUSD` 不在免费档。r09 会请求 `cm_btc_TxTfrValAdjUSD`，拿到的是空。
  6. 美股、宏观序列只有美国交易日，和加密日线（7×24）对齐时要前向填充。

### 3.5 `cb_akshare.py`：可转债和正股

- **来源**：akshare 1.20.22。
  - `cb_list`：东方财富 `bond_zh_cov`。
  - `cb_daily`：新浪 `bond_zh_hs_cov_daily`。
  - `cb_value`：东方财富 `bond_zh_cov_value_analysis`。
  - `cb_issue`：巨潮 `bond_cov_issue_cninfo`。
  - `stock_daily`：东方财富 `stock_zh_a_hist`，不复权。
  - `cb_index`：中证指数官网 `stock_zh_index_hist_csindex`（新浪源只到 2018 年，不用）。
- **命令**：`download`（→ `data/raw/cb/`）、`ingest`。
- **更新方式**：每只一个文件，已存在就跳过，所以**已下载过的转债不会自动补新数据**；要更新得删掉对应 raw 文件后重下。空结果也落一个空文件，避免反复请求。日线类按年分区，清单类 `part="all"`，指数按代码分区。
- **raw**：`data/raw/cb/`，约 194 MB（`stock` 118 MB，`value` 42 MB，`daily` 32 MB，`notices` 652 KB 属于 3.6 节）。
- **字段和单位**：
  - `cb_list`：`bond_code`、`bond_name`、`subscribe_date`、`stock_code`、`stock_name`、`conv_price_now`、`issue_size_100m`（亿元）、`list_date`、`rating_now`；`ts` = 申购日。
  - `cb_daily`：`open/high/low/close`（元，面值 100）、`volume`（**张**）、`bond_code`。
  - `cb_value`：`close`、`bond_value`（纯债价值）、`conv_value`（转股价值）、`bond_premium`、`conv_premium`（溢价率，东方财富原样，百分数）、`bond_code`。
  - `cb_issue`：`bond_code`、`announce_date` 加巨潮原始中文列（初始转股价格、转股起止日、发行规模等，全是字符串）；`ts` = 公告日。
  - `stock_daily`：`open/high/low/close`（元，不复权）、`volume`（**手**，1 手 = 100 股；`amount ÷ (volume × close)` 的中位数约 100）、`amount`（元）、`turnover`（换手率，%）、`stock_code`。
  - `cb_index`：`open/high/low/close`、`index_code`（`000832` 中证转债，`H11025` 中证货币基金）。
- **覆盖**：每年有日线的转债只数：

  | 年份 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026（1～4 月） |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 只数 | 39 | 113 | 217 | 401 | 451 | 522 | 601 | 590 | 548 | 396 |

  2017 年以前每年只有 6～37 只，横截面研究没有意义。样本内清单里已上市的 1,011 只中，989 只有日线，996 只有价值序列。新浪日线和东方财富价值序列共有 735,204 个交易日，收盘价相差超过 1% 的只占 0.003%。
- **已知的坑**：
  1. **幸存者偏差已处理**：清单含已退市转债，正股含已退市股票。
  2. **成交量单位是张**：已用实时行情核对，成交额 ≈ volume × 价格，比值中位数 0.997。正股的 `volume` 单位是手，两者不同。
  3. **`cb_list` 的快照字段有前视**：`rating_now`、`conv_price_now` 是 2026-11 下载时的值，回测里不得用来筛选或计算。
  4. **退市板价格缺失**：404001～404004（蓝盾、搜特、鸿达等退市后的代码）没有数据。原代码的日线到退市日都有，缺的是退市后的最终回收价值，要从公告里补；补不到的按悲观口径（全损，或退市前最后价格打折）。
  5. **分离交易可转债（126xxx、115003，2007～2010 年）没有日线**，这类不是普通可转债，直接剔除。
  6. **少数新券缺数据**：113702、123267～123269，以及 2026 年新上市的几只。
  7. **没有转股价历史表**：只能按"转股价 = 100 × 正股收盘价 / 转股价值"逐日反推，跳变点就是下修或除权调整，只能得到生效日，得不到提议日和公告日（公告见 3.6 节）。
  8. **没有评级历史**。
  9. **纯债价值是数据商口径**，折现率曲线和方法不透明。
  10. **正股不复权**：算转股价值是对的；算正股收益要另外处理除权。
  11. **没有盘口或日内数据**，冲击成本只能用日成交额粗估。

### 3.6 `cb_notices.py`：可转债下修、强赎公告

- **来源**：巨潮资讯公告检索（akshare `stock_zh_a_disclosure_report_cninfo`），关键词"向下修正""提前赎回"，全市场按年拉取，2017 年起。
- **命令**：`download`（→ `data/raw/cb/notices/`）、`ingest`。`ingest` 会读 lake 的 `cb_list`、`cb_daily` 来匹配转债，所以要在 `cb_akshare.py ingest` 之后运行。
- **更新方式**：按"关键词_年份"一个文件，已存在就跳过；**当年的文件要删掉才会重下**。按年分区。
- **字段**：`bond_code`、`bond_name`、`stock_code`、`kind`、`title`、`ann_time`（北京时间字符串）、`pre_open`、`ts`（发布时刻，UTC）、`url`。
- **分类**（`kind`，只看标题）：`down_warn` 1,819、`down_propose` 495、`down_done` 465、`down_no` 2,272、`call_warn` 358、`call_yes` 281、`call_reminder` 1,784、`call_no` 873。样本内共 8,347 条。
- **已知的坑**：
  1. **时间**：巨潮标注为 00:00:00 的，记 `pre_open = True`，视为开盘前已可得（通常是前一晚发布）；有具体时分的按发布时刻。
  2. **匹配**：标题里有转债简称的按简称匹配；没有简称时，公告日该正股只有一只存续转债才匹配，否则丢弃（约 179 条未能匹配）。
  3. **覆盖率**：用转股价反推，2018 年以来下调超过 8% 的有 782 次，能对上公告或属于送转除权的约 95%。lake 里最早一条是 2018-03。
  4. 分类全靠标题正则，券商核查意见、律师意见书等重复公告已剔除，但分类不保证 100% 准确。

### 3.7 `lof_akshare.py`：LOF 场内价格和净值

- **来源**：akshare（东方财富）。清单 `fund_lof_spot_em` + `fund_name_em`（基金类型）+ `fund_purchase_em`（申购状态）；价格 `fund_lof_hist_em`；净值 `fund_open_fund_info_em`（单位净值走势）。
- **命令**：`download`（→ `data/raw/lof/`）、`ingest`。
- **更新方式**：每只一个文件，已存在跳过，要更新得删 raw。价格从 2021-01-01 起。按年分区。
- **raw**：`data/raw/lof/`，约 42 MB（含 3.8 节的 `notices` 468 KB）。
- **字段**：
  - `lof_list`：`code`、`name`、`fund_type`、`purchase_status_now`、`daily_limit_now`、`fee_now`、`first_nav_date`、`is_qdii`（33 只）；`ts` = 首个净值日。
  - `lof_price`：`close`（元，不复权）、`amount`（元）、`code`。
  - `lof_nav`：`nav`（单位净值）、`code`。
- **已知的坑**：
  1. **有幸存者偏差**：只有下载时仍上市的 389 只 LOF，已终止上市的不在里面。
  2. **申购状态、限额、费率是 2026-11 的快照**，有前视，回测不得用来筛选。
  3. **净值日期和收盘时间的对应**：净值日期 T 对应 T 日收盘后的净值，QDII 对应境外 T 日收盘。入库的 `ts` 是 T 日 07:00 UTC，但净值实际在 T 日晚上公布（QDII 常到 T+1 甚至 T+2），**按 `ts` 直接和当天收盘价比，会用到当时还没有的信息**。
  4. 用的是单位净值，不含分红还原；要还原分红用累计净值（见 3.9 节，但只有少数基金）。
  5. `is_qdii` 按基金类型判断，东方财富把多数 QDII 指数 LOF 归为"指数型-海外股票"，代码里已一并算进去。

### 3.8 `fund_notices_em.py`：LOF 申购状态事件

- **来源**：东方财富基金 F10 公告接口 `api.fund.eastmoney.com/f10/JJGG`，type=5（基金销售）。
- **命令**：`download <代码> <代码> ...`（→ `data/raw/lof/notices/`）、`ingest`。**代码要手工传入**，当时传的是 OPP-003 选出的 34 只。
- **字段**：`code`、`title`、`date`（公告日）、`state`、`ts`（公告日 07:00 UTC）。
- **分类**（`state`）：`holiday` 1,366、`limited` 259、`open` 81、`suspend` 90。
- **已知的坑**：
  1. **只看标题，不解析正文**，所以拿不到限额的具体金额，只分暂停、限大额、开放三种状态。
  2. 节假日、境外休市类公告单独记为 `holiday`，不改变状态。
  3. 生效日要自己定：OPP-003 的做法是公告日之后的第一个交易日（悲观）。
  4. 只覆盖 34 只基金，不是全市场。

### 3.9 `cfund_em.py`：封闭 / 定开基金

- **来源**：东方财富 F10 公告接口（type=0，全部类别）；累计净值 akshare `fund_open_fund_info_em(indicator="累计净值走势")`。
- **命令**：`download <代码> ...`（→ `data/raw/cfund/`）、`ingest`。**代码要手工传入**，当时是 OPP-004 从 LOF 里挑出的折价基金（60 只）。
- **字段**：
  - `cfund_events`：`code`、`title`、`kind`（只有 `open_window` 一类，99 条）、`ts`（公告日）。
  - `cfund_accnav`：`accnav`（累计净值）、`code`。
- **raw**：`data/raw/cfund/`，约 2.1 MB。
- **已知的坑**：开放期的具体起止日写在正文里，标题拿不到，只能以公告日为准。不是全市场样本。

### 3.10 `idx_rebal.py`：指数调样名单和相关日线

- **来源**：
  - 中证：中证指数官网公告接口 `www.csindex.com.cn/csindex-home/announcement`，名单在附件（PDF / xlsx）或正文表格里。只取每年 5、6、11、12 月发布的定期调整（与沪深 300 同一份公告）。
  - 国证：akshare `index_detail_hist_adjust_cni`（399303 国证 2000）。
  - 个股日线：akshare，前 126 只来自东方财富 `stock_zh_a_hist`，其余来自新浪 `stock_zh_a_daily`，都是后复权。
  - 指数日线：中证三条用 `stock_zh_index_hist_csindex`，国证 2000 用新浪 `stock_zh_index_daily`。
- **命令**：`list`（只列公告，检查用）、`download`、`ingest`、`download-px`、`ingest-px`。`download-px` 读 lake 的 `idx_rebal` 决定下哪些股票。
- **更新方式**：每个公告、每只股票一个文件，已存在跳过。`idx_rebal`、`eq_daily` 按年分区，`idx_daily` 是 `part="all"`。
- **raw**：`data/raw/idx/`，约 241 MB（`px` 236 MB）。
- **字段**：
  - `idx_rebal`：`index`、`code`、`side`（in / out）、`ann_ts`（公告日 07:00 UTC，国证为空）、`ts`（生效日 07:00 UTC，这一天收盘是最后一个旧样本交易日）。
  - `eq_daily`：`close`（后复权）、`amount`（元）、`code`。
  - `idx_daily`：`close`、`index`（中文名）。
- **覆盖**：中证 500 调入 / 调出各 500 条（2021-06 ～ 2025-12），中证 1000 各 900 条（2021-12 ～ 2025-12），国证 2000 各 1,618 条（2021-12 ～ 2026-04）。`eq_daily` 每年 2,535～3,162 只。
- **已知的坑**：
  1. **没有中证 2000 的调样名单**：代码里列了中证 2000，但它的名单不在这几份公告里，lake 里一条都没有。指数日线（`idx_daily`）里有中证 2000。
  2. 代码按 2020 年起筛公告，但 lake 里中证最早是 2021-06 生效的那一期，2020 年的几期不在 lake 里（可能是名单或生效日没有解析出来，原因没查）。
  3. **国证 2000 没有公告日**，只有生效日（由"新样本第一天"减一天得到，下游按交易日对齐）。
  4. **`eq_daily` 不是全市场**：只有在调样名单里出现过的 3,205 只股票，只有收盘价和成交额，没有开高低、成交量，从 2020 年起。
  5. 个股两个来源的复权基准不同；每只只用一个来源，按比值算收益不受影响，但**不能跨股票比价格水平**。
  6. 东方财富 push2 接口在 2026-11-03 被限流过，后面改用新浪。

### 3.11 `cn_index_long.py`：A 股宽基指数长历史

- **来源**：中证全收益指数（含分红再投资）`stock_zh_index_hist_csindex`：H00300（沪深 300）、H00905（中证 500）、H00016（上证 50）、H00852（中证 1000），2004 年起；创业板指 399006（价格指数，新浪 `stock_zh_index_daily`），2010-06 起。
- **命令**：`download`（→ `data/raw/cn_index_long/`，324 KB）、`ingest`。
- **更新方式**：`download` 每次全量覆盖。按年分区。
- **字段**：`index`（代码）、`ts`、`close`。
- **已知的坑**：创业板指是价格指数，不含分红，和另外四条全收益指数不可直接比。H00016 有 5,423 行，比其他三条中证指数多 242 行，原因没查。

### 3.12 `alloc_assets.py`：配置回看用的债券、美股、汇率

- **来源**：中证全债 H11001、中证国债 H11006（财富指数，含利息再投资），`stock_zh_index_hist_csindex`，2002 年起；标普 500 价格指数（新浪 `.INX`），2004 年起；美元兑人民币 FRED `DEXCHUS`（纽约中午买入价），1981 年起。
- **命令**：`download`（→ `data/raw/alloc_assets/`，368 KB）、`ingest`。
- **更新方式**：`download` 每次全量覆盖。按年分区。
- **字段**：`asset`（`cn_bond_all`、`cn_bond_gov`、`spx_price`、`usdcny`）、`ts`、`close`。
- **已知的坑**：
  1. **`ts` 的时刻不同**：A 股指数 07:00 UTC，标普 500 21:00 UTC，汇率 17:00 UTC（纽约中午）。按日期合并时注意美股收盘晚于 A 股。
  2. **标普 500 不含分红**，分析时另加假设的股息。

### 3.13 `cash_mm.py`：现金管理

- **来源**：
  - 逆回购：akshare `bond_zh_hs_daily`（新浪），沪市 204001～204182、深市 131800～131811，共 18 个代码。
  - 货币基金：`fund_money_fund_info_em`（每只要翻页，约 30 秒）。
  - 同业存单指数：中证 931059。
  - 交易日历：新浪 `tool_trade_date_hist_sina`。
- **命令**：`download`（→ `data/raw/cash/`，6.8 MB）、`ingest`。
- **更新方式**：每个文件已存在就跳过，要更新得删 raw。`repo_daily`、`mmf_daily` 按年分区，其余 `part="all"`。
- **字段和单位**：
  - `repo_daily`：`code`、`exch`（sh / sz）、`tenor`（名义期限，天）、`open/high/low/close`（**年化利率，%**）、`volume`（单位没有核对）。
  - `mmf_daily`：`code`、`name`、`w_income`（每万份收益，元）、`y7`（7 日年化，%）、`on_exch`（场内货基）。
  - `cash_idx`：`index`（"同业存单AAA"）、`close`。
  - `trade_cal`：只有 `ts`。
- **已知的坑**：
  1. **货币基金只是样本，有幸存者偏差**：场内货基（511 / 159 开头，剔除 B 类）全取，共 27 只；场外货基按代码排序每 6 只取 1 只。只覆盖下载时仍存续的基金。每年有数据的只数：2013 年 16 只，2016 年 61 只，2017 年以后约 71～72 只；2012 年以前不到 10 只。
  2. **交易日历包含未来日期**（算逆回购计息天数要用），但入库后 2026-05-01 之后的部分进了封存段，lake 只到 2026-04-30。
  3. 逆回购日线的收盘利率受尾盘影响大（例如 2026-04-29 的 204001 最低 0.235%），按收盘价估收益偏乐观或偏悲观都有可能。

<a id="news-data"></a>

### 3.14 新闻与跨标的历史行情

2026-12-13 通过 lab.lake.scan 核对的开放部分。保留全部既有分区，未来研究可直接按下表查找。[研究结论](research/NEWS-conclusion.md) · [入库脚本](../research/ingest/news_markets.py) · [复现说明](../research/analysis/news/README.md)

|数据集|内容|UTC 日期范围|行数|来源或入库子命令|
|---|---|---|---:|---|
|`news_items`|12 个来源的标题、链接、可知时点等|2011-06-20 至 2026-04-30|119,364|news_sources.py|
|`news_spot_1m`|币安 BTC、ETH 现货分钟|2022-01-01 至 2026-04-30|4,553,120|spot|
|`timing_early_1m`|币安 BTC、ETH 早期现货分钟|2017-08-17 至 2021-12-31|4,584,797|timing|
|`timing_okx_1m`|OKX BTC、ETH 现货分钟|2021-12-31 至 2026-04-30|4,553,233|timing|
|`transfer_spot`|币安 30 个代码的现货分钟及成交额|2021-01-01 至 2026-04-30|63,027,221|transfer|
|`transfer_z`|币安 30 个代码的永续小时成交额和主动买额|2022-01-01 至 2026-04-30|945,046|transfer|
|`transfer_okx`|OKX 15 个代码的现货分钟|2021-12-31 至 2026-04-30|26,273,643|transfer|

- 新闻用 known_at，2022 年起本次纳入 103,098 条。来源覆盖不均，标题和链接不能替代历史全文或真实接收快照。
- 分钟表用 ts。spot 和 timing 按 inst_id 查，transfer 按 asset 查。代码数含改名，不代表独立资产数。BTC、ETH 在两套现货表中有重叠，不能直接拼接。OKX 最后一天仅部分时段。
- transfer_z 存储成交额，需按币计算标准化卖压。旧 LUNA 和新 LUNA 共用过相同代码。复用前先核对 [事件时点](research/news/transfer/04-windows.csv)、[报价缺口](research/news/transfer/05-quotes.csv) 和 [迁移处理](../research/analysis/news/r25_prepare.py)。
- data/research 下历史归档及中间计算全部保留。行情查询仍经 lab.lake.scan，避免把已有研究输出当独立样本。

## 4. 缺口

以下是现有数据明显没覆盖的，只列事实。

**A 股**
- 没有全市场个股日线。现有的只有：转债正股 963 只（不复权，2006 起）、调样名单个股 3,205 只（后复权，只有收盘和成交额，2020 起）。两者都不是按"全部上市过的股票"取的。
- 没有任何分钟线、逐笔、盘口（个股、转债、基金、指数都没有）。
- 没有财务数据、估值（PE、PB）、股本、分红送转表、ST 和停牌标记、涨跌停价。
- ETF 只有 33 只跨境 ETF 的价格和净值（`d10_etfprem_*`）、7 只宽基 ETF 的净值（`d10_etf_nav`），见文末，没有全市场公募基金净值（货基只有 72 只样本）。
- 没有指数成分股和权重的完整历史（只有中证 500 / 1000、国证 2000 的调入调出，2021 起）。
- 没有转债转股价历史表、评级历史（见 3.5 节）。
- 没有国债收益率曲线、Shibor、LPR（只有逆回购、同业存单指数、中证债券指数）。
- 没有北向资金、融资融券、龙虎榜。
- 没有中国宏观数据（CPI、PMI、社融等）。

**期货、期权**
- 没有 A 股股指期货。商品期货、国债期货逐合约日线已于 2026-12-25 补上（`d10_cnfut_contract`，见文末）。
- 没有境内期权数据（上交所 ETF 期权、中金所股指期权）。Deribit BTC 期权已于 2026-12-25 补上一部分（`d10_drb_*`，见文末）。

**加密**
- 没有订单簿深度和买卖价差。
- OKX 没有历史持仓量；Binance 持仓量、多空比只有 BTC/ETH（5 分钟，2022 起）。
- 秒级数据只有 Binance BTC/ETH 永续。币安、OKX 部分标的已有现货分钟线，币安部分永续有小时成交额，覆盖见第 3.14 节。没有币本位合约。
- 新闻及跨标的研究只核对开放样本，不能据此推断封存期覆盖。
- 2021 年及以前：OKX 没有数据；Binance 资金费从 2020 年起。

**海外和其他**
- 没有港股、美股个股。美股只有指数（标普 500 价格指数 2004 起，FRED 的 `sp500` 只有 2016 起；纳斯达克综合指数）。
- 汇率只有美元兑人民币。
- 黄金只有一条国际金价序列（2006 起），没有国内金价（上海金交所）。

### 附：`market_scan.py`、`tender_events.py`（2026-12-24 全市场方向复核）

- **数据集**：`scan_ipo`（新股申购、中签率、首日表现，东方财富）、`scan_cb`（转债申购）、`dvol_1d`（Deribit BTC/ETH 波动率指数，2021-03 起）、`unlock_daily`（代币累计解锁量，DefiLlama）、`tender_events`（A 股要约收购事件，2014 年起，巨潮原文）、`tender_px`（对应股票不复权日线，含退市）。都有封存段。
- **命令**：`market_scan.py ipo|cb|dvol|unlock|unlock_ingest|tender`；`tender` 需要 `uv run --with pypdf`，随后跑 `tender_events.py`。raw 在 `data/raw/scan/`。
- **已知的坑**：
  1. `unlock_daily` 是现在的解锁表，不是当时的快照，有前视风险；已去掉挖矿激励。
  2. `tender_events` 由正则抽取，人工修正写在 `r20_market_scan.py` 的 `FIX`、`EXTRA`、`VOID`，直接用原表会有错。
  3. `scan_ipo` 的 `PROFIT` 按首日均价一类口径，不是收盘收益；申购在封存前、上市在封存后的行要按 `LISTING_DATE` 过滤。

### A 股主板个股与财报（2026-12-24）

| 数据集 | 内容 | 范围 | 入库脚本 |
|---|---|---|---|
| `cn_stock_1d` | 主板（60、00）日线，含退市，3,380 只 | 2009-01～2026-04 | `cn_stock_panel.py` |
| `cn_stock_gem_1d` | 创业板、科创板日线，含退市，2,003 只，字段同上 | 2009～2026-04 | `cn_stock_panel.py … gem` |
| `cn_stock_old_1d` | 早期主板日线，含退市，1,662 只，字段同上 | 1999～2009 | `cn_stock_panel.py … old` |
| `cn_stock_oos_1d` | OPP-009 判定用的主板日线，3,180 只；**2026-05 起在封存段，已为 OPP-009 解封一次** | 2025-06～2026-12-23 | `cn_stock_panel.py … oos` |
| `cn_etf_nav` | 5 只代表性 ETF 的净值日收益、单位净值、场内收盘价（510300、512100、511260、518880、513500） | 上市起 | `cn_etf_nav.py` |
| `fund_e1_meta`、`fund_e1_nav` | 沪深 300、标普 500、黄金、国债 / 政金债共 305 只存续基金：费率、规模、申购状态（2026-12-24 快照）；净值日收益、场内价和成交额 | 上市起；净值含封存段 | `cn_fund_e1.py` |
| `cn_report` | 业绩报表：EPS、ROE、BPS、现金流、公告日 | 报告期 2008 起 | `cn_fund_em.py` |
| `cn_holders` | 股东户数及公告日 | 2013 起 | `cn_fund_em.py` |

- `cn_stock_1d`：`close` 不复权，总回报 = `close × adj`（新浪乘法因子）；`volume` 单位手，`turn` 为 %，`amount` 单位元；流通市值 ≈ `amount ÷ turn%`。腾讯自带后复权是加法口径，不能算收益。没有当时的 ST 名单。
- `cn_report`、`cn_holders`：**退市公司没有记录**，缺失本身就含未来信息，不能当信号。数值可能是重述后的。
- 都没有下载封存段。

### 短线数据（2026-12-24，放在 `~/lab-data/`，不在 `data/` 里）

| 位置 | 内容 | 范围 | 入库脚本 |
|---|---|---|---|
| `lighter/trades/日期.parquet` | Lighter 全部市场逐笔成交，7.6 GB | 2025-07-01～2026-12-20（2026-05～09 已用于 OPP-008 最终检验） | `lighter_trades.py` |
| `lighter/funding.parquet`、`funding_s.parquet` | Lighter 每小时资金费，多头付为正（小数） | 2025-07～2026-04；2026-05～12-20 | `lighter_funding.py` |
| `lighter/markets.json` | Lighter 市场编号和价格、数量小数位（2026-12-24 快照） | — | 公开接口 `orderBooks` |
| `lighter/liq/日期.parquet` | Lighter 爆仓、自动减仓标记：`ts`、`m`、`is_maker_ask`、`kind`、`n`（该键下爆仓笔数）、`nall`（该键下全部笔数），按前三列和逐笔对接 | 2025-01-17～2026-04-30 | `lighter_liq.py` |
| `lighter/trades_early/日期.parquet` | 同 `trades`，另有 `trade_type` | 2025-01-17～2025-06-30 | `lighter_liq.py` |
| `lighter/fees/日期.parquet` | Lighter 逐笔实付手续费，按 市场 × 账户 汇总：`mq`/`tq` 挂单/吃单额，`mf`/`tf` 费用，`lf` 强平罚金，`fi` 接入方费用（美元）；收费档 2026-02-08 起上调 | 2025-07-01～2026-04-30 | `lighter_fees.py` |
| `bybit/ob1s/{BTCUSDT,ETHUSDT}/日期.parquet` | Bybit 订单簿整理成每秒一行：买一卖一、1～10bp 深度、吃单冲击、挂单变化 | 2025-08-21～2025-09-28，未下完 | `bybit_ob.py`、`ob_sec.c` |
| `short/` | OPP-008 的中间特征、模型和预测，20 GB，可以重算 | 见 [OPP008-interim.md](research/OPP008-interim.md) | `r51`～`r61` |

- Lighter 的 `price`、`size` 是整数，要按 `markets.json` 的小数位换算；`is_maker_ask=True` 表示吃单买入；有少量价格为 0 的记录，要过滤。
- Bybit 的 200 档在 BTC 上大约只覆盖中价两侧 8bp，所以 `db10`、`da10` 常等于 `db5`、`da5`。2025-08-21 以前是 500 档包，每天每币约 0.35～0.7 GB。
- 这些数据不经过 `lab.lake`，没有封存保护，用的时候自己把好日期。

### 旧方向重审用的数据（2026-12-25）

- `fund_enh_nav`（lake，封存段自动分开）：沪深 300、中证 500、中证 1000 指数增强基金 A 类共 203 只的净值日收益，字段 `ts`、`code`、`name`、`idx`、`ret`、`nav`。只有现存基金，有幸存者偏差。入库脚本 `cn_fund_enh.py`；并发太高会漏抓。
- `~/lab-data/lighter/hexec/日期.parquet`：Lighter 每个整点后 10 分钟内的主动买、卖均价和金额，2025-07-01～2026-04-30。脚本 `lighter_hour_exec.py`。

### 十个方向深入研究的数据（2026-12-25）

数据集名都以 `d10_` 开头，行情截至 2026-04-30。结论见 `docs/research/DEEP10-conclusion.md`。

| 数据集 | 内容 | 入库脚本 | 注意 |
|---|---|---|---|
| `d10_cnfut_contract`、`d10_cnfut_spec` | 国内商品、国债期货逐合约日线（2002 起）；品种的乘数、费率、保证金、开户门槛 | `deep10_cnfut.py` | 先读 `docs/research/deep10/cnfut-data.md`。大商所结算价、持仓量 2018-12 起才有；费率和保证金只有现在的快照；没有连续合约；先过滤 `traded` |
| `d10_etfprem_px`、`_nav`、`_notice`、`_halt` | 33 只跨境 ETF 的场内价、净值、公告、临时停牌日 | `deep10_etfprem.py`、`deep10_etfprem_halt.py` | 拆分在净值 T 日生效，场内价 T+1 才变；美股类净值 T+1 晚才公布 |
| `d10_cb_terms`、`d10_cb_notice`、`d10_cb_abort` | 可转债发行条款（含退市）、发行公告、中止类公告 | `deep10_cbrights.py` | 5 只退市券换了代码；2021 年公告漏得多 |
| `d10_fund_size`、`d10_fund_nav`、`d10_etf_nav` | 指数增强基金的季度规模、净值（含已清盘），7 只宽基 ETF 净值 | `deep10_fund.py` | `d10_fund_size` 的 `ts` 是可用日，不是报告期 |
| `d10_ipo`、`d10_ipo_alloc` | 新股发行和首日表现；公募网下逐户获配（2023-02 起） | `deep10_fund.py`、`deep10_ipo_alloc.py` | `d10_ipo` 有重复行，先去重；获配明细起点是脚本写死的，仍缺 10 只新股 |
| `d10_ex_events`、`_perp`、`_min`、`_fund` | OKX、Bybit、Binance 下架和监控标签公告，事件前后的分钟线和资金费 | `deep10_exevents.py`（下载用 `deep10_exann.py` 等） | 有同名不同币和已停牌的合约，按价格比和成交额过滤 |
| `d10_us_daily` | SPY、TLT、IEF、先锋国债基金、期货连续等 17 个美国序列 | `deep10_yahoo.py`、`deep10_yahoo_tmf.py` | VUSTX、VFITX 的整月分红记在月末最后一天，月末研究要按天摊开（`r126_month_end_fix.py` 的 `spread()`）；期货连续有换月跳空 |
| `d10_vx_contract`、`d10_vix_index` | VIX 期货逐合约（2004 起）；VIX、VIX3M 和相关 ETF | `deep10_cboe.py` | `settle` 为 0 的有 1,001 行，先用 `close` 代替，仍为 0 的丢弃 |
| `d10_uvxy_funding` | UVXY 永续资金费，2026-06 起 | `deep10_uvxyfund.py` | 全部在封存段，只用于核实费率 |
| `d10_drb_*` | Deribit BTC 期权：合约表、结算价、DVOL、永续分钟线、逐笔成交、分钟线 | `deep10_deribit.py` | 带方向的逐笔只有 2024-11-22 以后，更早只有分钟线 |
| `d10_tardis_drb_trades`、`d10_tardis_drb_quotes` | Tardis 免费样本：每月 1 日逐笔；盘口只有 6 天 | `deep10_deribit.py` | 盘口样本太少，只能粗估价差 |

另外查到一个旧数据的坑：`bn_swap_1h` 里已停牌、已下架的合约会一直补价格不动、成交为零的 K 线，使用前要按成交额剔除。
