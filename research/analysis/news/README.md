# NEWS 研究归档与复现

[最终结论](../../../docs/research/NEWS-conclusion.md) · [阶段记录](../../../docs/research/news/history.md) · [数据目录](../../../docs/data-catalog.md#news-data)

仓库根目录下运行。已有报告可直接阅读，交互页可离线打开。只核对历史结果用第一条命令。第二条使用本地已有的回放数组重建页面，无需联网、模型调用或重跑交易。

```sh
uv run python research/analysis/news_study.py verify
uv run python research/analysis/news_study.py view
```

## 文件分工

|阶段|程序|归档证据|
|---|---|---|
|冻结日线与早期 NEWS|上级目录 r08、r09 和 r12 至 r18 原位保留，避免改变 G1 引用、提示词和冻结哈希|[日线](../../../docs/research/OPP007-conclusion.md)、[NEWS 原方案](../../../docs/research/NEWS-plan.md)、[事件编码](../../../docs/research/NEWS-step0-coding.md)|
|事实与信号复核|r19 至 r20 使用已归档的标题、标签、模型回答和成交记录|[事前约定](../../../docs/research/news/NEWS-P35-protocol.md)、[证据](../../../docs/research/news/news-audit/)|
|仓位与事实确认|r21 至 r22 复核高仓位门槛和新闻增益|[方案](../../../docs/research/news/NEWS-high-exposure-plan.md)、[证据](../../../docs/research/news/news-exposure/)|
|执行时机|r23 回放，r24 分块统计|[登记与输出](../../../docs/research/news/timing-stability/)|
|跨标的|r25 名单、新闻、行情、现金账与回放，r26 成交容量，r27 统计，r28 新闻剔除，r29 离线展示|[登记与输出](../../../docs/research/news/transfer/)|

## 有意重跑时

各阶段可单独执行。复现命令会覆盖对应结果和部分本地计算缓存，回测会追加 trials.csv。只整理资料或查看报告无需运行。使用统一入口以加载上级目录的冻结模块。未将付费推理、旧 G1 测试或前向任务接入入口。

```sh
uv run python research/analysis/news_study.py audit
uv run python research/analysis/news_study.py exposure
uv run python research/analysis/news_study.py timing
uv run python research/analysis/news_study.py transfer
```

- `audit` 从已保存的 r19 人工标签、模型缓存和上下文开始，离线重算评分及历史交易。r19_model、r19_panel、r19_replay 中的外部推理代码只作历史留档。缺失缓存时不能把重新询问模型当成复现。
- `exposure` 和 `timing` 复用前序事件表。跨标的复用历史 G 信号和 BTC、ETH 退出时钟，编译现金账需要本地 C 编译器。时间均为 UTC，收益仅覆盖开放期。
- 原始归档在 Git 提交 `7f2e0cd`。整理后 R19 至 R29 模块移入本目录。阶段协议与试验日志保留原值，日志中的旧代码路径及哈希以相应历史提交为准。
- `transfer/08-all.csv` 是 3,552 行主回放的唯一汇总表。旧 06-main、07-stress 是它的前 294 和 1,482 行。按 tag 取 single、whole、core、scale 可复原主表，增加 omit、cost、param、venue 即原压力表。用 id 对齐本地 `data/research/r25/08-all.npz`。09 和 16 是额外试验，不能计入主矩阵重复统计。
- 如需在新环境补行情，三份原入库脚本合为 `uv run python research/ingest/news_markets.py <stage>`。spot 对应旧 news_spot_minutes，timing 对应 timing_spot，transfer 对应 transfer_markets。需要本地 OKX 月包和 bn_spot_1d 名单，运行会下载公开月包并写入数据湖。此次归档未执行入库。
