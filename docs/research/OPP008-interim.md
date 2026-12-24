# OPP-008 加密永续短线：阶段结论与迁移说明

> 已有最终结论：[OPP008-conclusion.md](OPP008-conclusion.md)。以下是 2026-12-24 迁移前的中间记录。

- 日期：2026-12-24。用户要求停止，转到配置更高的台式机继续。
- **状态：未完成，没有证明能盈利。** 深度学习和带订单簿的模型都没有结果，也没有做独立复核。
- 方案见 [OPP008-shortterm-plan.md](OPP008-shortterm-plan.md)。试验记录在 `research/trials.csv`，实验名 `r51_short`，179 行（包括一次有 NaN 的重复运行，以及 HYPE 的 4 行无效结果）。

## 1 目前的结果

以下都是开发期结果，门槛和持有时间在同一段数据上比较过，**不能当作样本外成绩**。

| 方向 | 结果 | 判断 |
|---|---|---|
| 普通交易所，BTC/ETH 1～15 分钟信号（验证 2025 上半年） | 5 分钟、最强 5% 的信号毛利 1.5～1.7bp | 付不起约 14bp 的来回成本 |
| 普通交易所，BTC 240 分钟信号 | 最强 5% 的信号毛利 19bp | 只有一个验证段，独立样本少，可能是噪声 |
| 山寨横截面 LightGBM，24 小时模型、信号半衰期 72 小时（2023-07～2025-06） | 每边 10bp 扣费后年化 8.9%，夏普 0.74，回撤 15%；四个半年夏普 −1.29、1.55、1.12、1.70 | 不算短线，也不稳 |
| Lighter 零手续费，BTC 秒级（2025-07～12） | 门槛 1bp、最长持有 300 秒：7～10 月每笔 +0.54bp，11～12 月 +0.79bp，6 个月都为正 | **最有希望，但很薄** |
| Lighter，ETH 秒级 | 门槛 1bp 时亏；门槛 3bp 时 7～10 月 +5.85bp，11～12 月只有 +0.21bp | 不稳定 |
| Lighter，SOL / XRP / BNB | 扣掉真实成交成本后大多为负 | 没有优势 |
| Lighter，HYPE | 预测出现 NaN | 结果无效，原因未查 |
| BTC 加第二层（Lighter 基差和买卖流） | 8～10 月相关系数从 0.068 降到 0.056 | 没有帮助 |

Lighter 的成交口径：决策后 1 秒起，取别人同方向吃单的真实成交价，凑满 2 万 USDT 名义。每笔 0.5～0.8bp 折合约 1～1.6 USDT。

**还没算进去的**：5 倍仓位下的止损、单日停手和累计停手规则；Lighter 的资金费和强平规则；接口限速和断线。

## 2 没做完的部分

1. **TCN 深度学习**：A 段训练到约 2,100 / 7,000 步时停止，没有存模型。CNN+LSTM 没跑。
2. **订单簿**：BTC、ETH 完成 2025-08-21～09-28，缺 09-29 到 2026-04-30。`r60_ob.py` 写好了，但从未运行过。
3. **候选冻结和测试段**：2026-01～04 的预测已经生成（`pred_{BTC,ETH}_C.parquet`），**收益没有看过**。规则冻结之前不要对 C 段运行 `r58`、`r63`。
4. 5 倍账户逐笔模拟、独立复核、最终结论。2026-05 起的封存段没有读过。

## 3 换机器继续

### 3.1 要复制的数据

| 源 | 大小 | 说明 |
|---|---|---|
| 仓库里的 `data/` | 约 39 GB | 不在 git 里，放回仓库根目录的 `data/` |
| `~/lab-data/lighter/` | 7.6 GB | Lighter 全市场逐笔成交，2025-07-01～2026-04-30 |
| `~/lab-data/bybit/` | 0.4 GB | 订单簿每秒特征 |
| `~/lab-data/short/` | 20 GB | 中间结果和模型。可以重算，复制更省时间 |
| `.env` | 很小 | 不在 git 里，由用户自己复制 |

- 不要复制 `.venv`、`~/lab-data/venv-dl`、`~/lab-data/bin`，它们跟机器和系统绑定，在新机器上重建。
- `~/lab-data` 在新机器上也要放在用户主目录下，代码按这个位置找。`data/` 可以用环境变量 `LAB_DATA_ROOT` 改位置。
- 台式机如果是 Windows，建议在 WSL2 里运行：订单簿脚本用到 `curl`、`unzip` 和 C 编译器。

### 3.2 重建环境（在仓库根目录）

```bash
uv sync --all-packages
uv run pytest -q
mkdir -p ~/lab-data/bin && cc -O3 -o ~/lab-data/bin/ob_sec research/ingest/ob_sec.c -lm
uv venv ~/lab-data/venv-dl --python 3.13
uv pip install --python ~/lab-data/venv-dl/bin/python torch numpy polars pyarrow
```

有 NVIDIA 显卡时，按 PyTorch 官网选对应 CUDA 版本的安装命令。`r62_dl.py` 会依次选用 CUDA、Apple 显卡、CPU；CUDA 没有实际试过。

### 3.3 接着跑

```bash
export PYTHONPATH=research/src:research/analysis
# 订单簿，已有日期自动跳过；这台 Mac 上受网速限制，约 14 MB/s
.venv/bin/python research/ingest/bybit_ob.py 2025-08-21 2026-04-30 BTCUSDT,ETHUSDT 5
# 深度学习，A、B 两段
~/lab-data/venv-dl/bin/python research/analysis/r62_dl.py tcn A 2024-07 10
~/lab-data/venv-dl/bin/python research/analysis/r62_dl.py tcn B 2024-07 10
~/lab-data/venv-dl/bin/python research/analysis/r62_dl.py lstm A 2024-07 10
~/lab-data/venv-dl/bin/python research/analysis/r62_dl.py lstm B 2024-07 10
# 带与不带订单簿对比
.venv/bin/python research/analysis/r60_ob.py BTC B,B2
.venv/bin/python research/analysis/r60_ob.py ETH B,B2
# 组合比较：base 是现有 LightGBM，加号表示取平均
.venv/bin/python research/analysis/r63_port.py A base tcn base+tcn
.venv/bin/python research/analysis/r63_port.py B base tcn ob base+tcn+ob
```

之后冻结最多 4 个候选，在 C 段只跑一次，再按方案第 2 节的 5 倍规则模拟。

### 3.4 代码对应关系

| 文件 | 作用 |
|---|---|
| `r50_*` | 成本门槛、5 倍杠杆风险 |
| `r51_bars`、`r51_ts` | BTC/ETH 分钟信号 |
| `r51_xs`、`r52_xs`、`r53_xsml` | 山寨横截面 |
| `r54_sec`、`r55_secml` | Binance 与 Lighter 秒级对齐、短样本模型 |
| `r56_long`、`r57_wf` | 2023 年起长样本、滚动训练 |
| `r58_exec`、`r63_port` | Lighter 逐笔成交模拟、两币合并 |
| `r59_stack` | 第二层（无效） |
| `r60_ob` | 订单簿模型（未运行） |
| `r61_seqdata`、`r62_dl` | 深度学习输入和训练（未完成） |
