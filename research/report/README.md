# 本地投资研究总览

直接在浏览器打开 [docs/result.html](../../docs/result.html)。文字源为 [docs/result.md](../../docs/result.md)。改动研究摘要、相关 Markdown 或回放表后，在仓库根目录执行以下命令。

```sh
uv run python research/report/build_result.py
uv run pytest -q research/tests/test_result_page.py
```

构建器仅读取 docs 下的文档和已归档的 CSV，不连接行情、模型或交易平台。结果页内嵌图表、样式、净值、事件和报告。跳转到原始代码、文件和扩展对照页依赖仓库相对路径，外部原文链接需要联网。

- result.md 的五个二级标题依次对应已采用方案与正向成果、其他策略、配置与执行、停止方向、未来计划。首页卡片读取首张表，完整摘要在侧栏内可读。
- 组合来自 transfer/08-all.csv 和 14-nav.csv，另取 timing-stability 的 BTC＋ETH 次日执行加新闻。最大回撤直接采用回放的小时统计。年份只筛选曲线及导出区间，指标和排名均为全期。初始点为期初，后续点按前一 UTC 日收盘显示，CSV 保留实际 UTC 边界。
- 新闻列表固定使用 G 组 22 条历史信号及高仓位复核中 C 组交易的每万元净差，独立于页面顶端的组合切换。
- vendor 下的 echarts.common.min.js、LICENSE、NOTICE 来自 Apache ECharts 5.6.0 的 npm 发布包。构建时内嵌，不依赖 CDN。
