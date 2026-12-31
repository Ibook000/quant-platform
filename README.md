# 量化策略广场

公开站：https://ibook000.github.io/quant-platform/

监督学习相对强弱策略的回测对比与模拟盘展示。数据每天早上自动更新。

## 添加新策略

1. 在 `registry.json` 的 `strategies` 里加一条：`id`、`name`、`status`（回测/模拟盘运行中/对照）、`since`、`desc`、`total`（总收益%）、`sharpe`、`maxdd`、`fees`、`yearly`（逐年收益%）。未知指标填 `null`，页面显示 —。
2. 把该策略的周度净值曲线（`[{date, equity}]`，$1,000 起算）按相同 `id` 加进曲线文件。
3. 重新部署，页面自动出现新策略并参与排序、对比图。

回测收益不代表未来表现。模拟盘为纯模拟，不涉及真实资金。
