# 量化策略广场

公开站：https://ibook000.github.io/quant-platform/

监督学习相对强弱策略的回测对比与模拟盘展示。

## 自动更新

- GitHub Actions 工作流 `.github/workflows/daily-update.yml` 每 4 小时运行一次（每次在第 17 分钟，即上海时间 00:17、04:17、08:17、12:17、16:17、20:17，避开整点高峰；GitHub 定时任务不保证准点，可能延迟或偶尔跳过，可在 Actions 页面手动触发补跑），也可以手动触发（workflow_dispatch）。
- 每次运行都会刷新两个模拟盘的最新价格、浮动盈亏（`floating_pnl_usd`、`price_updated_at`）和 `updated_at`。
- 调仓仍是每个完整的上海日一次：
  - 主策略（16币相对强弱 5天版）：`last_decision` 推进到上海当天，面板截止日期按当天动态计算。
  - 超级趋势：只使用已收完的日线（上海当天未完成的日线和不足 24 根小时线的币-日会被剔除），`last_decision` 为上海昨天。
  - 同一天内重复运行不会重复记账、重复成交或重复扣费。
- 模拟盘账本（`paper_state.json`、`paper_state_supertrend.json`）和 `data.json` 只由 GitHub Actions 计算和提交。本地 `deploy.py` 不再上传这三个文件。
- 推送前会先同步远端；如果远端在运行期间有新提交，会以远端为准重新计算账本后再推送，推送失败会自动重试。

## 添加新策略

1. 在 `registry.json` 的 `strategies` 里加一条：`id`、`name`、`status`（回测/模拟盘运行中/对照）、`since`、`desc`、`total`（总收益%）、`sharpe`、`maxdd`、`fees`、`yearly`（逐年收益%）。未知指标填 `null`，页面显示 —。
2. 把该策略的周度净值曲线（`[{date, equity}]`，$1,000 起算）按相同 `id` 加进 `strategy_curves.json`。
3. 提交 `registry.json` 和 `strategy_curves.json`（或用 `deploy.py` 上传；`deploy.py` 会先从本地引擎的曲线文件同步 `strategy_curves.json`）。下一次 Actions 运行会据此重建 `data.json` 里的策略列表，页面自动出现新策略并参与排序、对比图。

回测收益不代表未来表现。模拟盘为纯模拟，不涉及真实资金。
