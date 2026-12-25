# 研究代码

模型是怎么训练的、每个版本怎么测的，代码都在这里。

## 思路一句话

不预测 BTC 涨跌，预测「接下来几天，16 个币里谁相对更强、谁更弱」：
监督学习（Ridge 线性模型）给每个币打分，买前 4、空后 4。

## 训练方式

- 数据：AlphaPilot 公开数据（data.alphapilot.tech），1 小时 K 线、资金费率、
  持仓量、多空比例、主动买入量，2020 年至今。
- 每天半夜（上海时间）做一次决策，只用决策前已完成的数据，没有未来函数。
- 每个币 32 项特征：涨跌幅、波动、成交量、离高点距离、RSI、资金费率、
  持仓量变化、多空拥挤度、主动买入强度、和 BTC 的相关性等。
  特征在当天 16 个币之间做横截面标准化。
- 标签（考题）：接下来 5 天的收益，扣掉大盘涨跌乘以该币敏感度（beta），
  再除以自身波动。也就是说只奖励「跑赢大盘的部分」，模型没法靠长期看空大盘赚钱。
- 模型：Ridge 回归（alpha=10），用全部币的历史样本一起训练一个打分表。
  试过 LightGBM、LambdaRank、强化学习，都不如这个简单线性模型稳。
- 验证：走步向前（walk-forward），测 2025 年只用 2025 年之前的数据训练，
  测 2026 年只用 2026 年之前的数据训练，边界留 3 天隔离带防泄漏。

## 目录

- `relative_strength/`：相对强弱模型全部实验代码
  - `rank_model.py`：特征工程 + 模型 + 回测框架（核心）
  - `user_universe_variant.py`：16 币名单版（当前模拟盘用的）
  - `residual_label_variant.py`：换考题（扣大盘）版
  - `largecap_oi_taker_variant.py`：加持仓量/主动买入特征
  - `long_history_validation.py`：拉长到 2020 年验证
  - `horizon_variant.py`：持有天数对比（1/2/3/5/7 天）
  - `four_hour_variant.py`：4 小时调仓（更差，没采用）
  - `fear_greed_variant.py`：恐慌贪婪指数（没帮助，没采用）
  - 其余为各版本对比实验，结论见同目录 README.md
- `volatility/`：波动率预测模型（仓位大小按波动调整）
- 2026-12-26 优化测试（`ensemble_wide_variant.py`、`five_ideas_variant.py`）：
  模型平均、多币训练、3+5天混合、打分平滑、大盘疯时降仓均未采用；
  **单币仓位上限15% + 近期数据权重更高（2年半衰期）**采用，回测
  +365.5%/夏普1.92/回撤-11.4%（原版+252%/1.73/-15.0%），模拟盘同日重启。
  注意：该改法是看着回测挑的，成绩可能虚高。
- `../strategy/`：线上模拟盘运行代码（每天自动更新用的就是这套）
  - `update_github.py`：GitHub Actions 每日更新入口
  - `paper_engine.py`：本地模拟盘引擎

## 本地跑

```bash
pip install -r ../requirements.txt
```

数据文件不在仓库里（太大），脚本会从 data.alphapilot.tech 下载月度 parquet。
