# 从一个校准测试读懂 PPGBP-Bench

如果你正在看 `test_aggregate.py`，可以先跳到最后一个测试。它构造了一个能手算的例子，前两个测试再检查统计程序的细节。你可以在仓库根目录用 Python 和 NumPy 运行这三个测试。[校准测试源码](../code/calibration_statistics_partial/test_aggregate.py)

```sh
python -m unittest discover -s code/calibration_statistics_partial -p test_aggregate.py -v
```

## 为什么测试预期得到 2.5 和 1？

在测试构造的 `remaining_dates`、`k=1` 条件下，三位模拟参与者用个人均值预测时，`Mean` 误差依次为 1.5、2.5 和 3.5 mmHg。每人权重相等，因此群体误差是 **2.5 mmHg**。这里的 `Mean` 指一个人收缩压和舒张压两项平均绝对误差的均值。

测试又把**每位参与者**的微调误差都设为其个人均值基线误差加 1。于是无论有放回地抽到哪几个人，只要两种方法抽到的是同一批人，“微调减个人均值”就总是 **+1 mmHg**，置信区间两端也都是 +1。正号表示微调误差更高。真实比较通常不会得到这么整齐的数字；这个构造使配对错误很容易被测试发现。

| 代码里看到的量 | 应该怎样读 |
| --- | --- |
| `matrix[i, j, t]` | 第 `i` 位参与者、第 `j` 种方法、第 `t` 个指标的误差。方法顺序是微调、个人均值、冻结的源模型；指标顺序是 SBP、DBP、Mean。 |
| `weights[b, i]` | 第 `b` 次 bootstrap 中，第 `i` 位参与者被抽中的次数。比如从三个人中抽三次，次数可以是 `[2, 0, 1]`，同一行次数用于所有方法和指标。 |
| `boot[:, left, t] - boot[:, right, t]` | 先在每次重采样内计算两种方法的差，再对这 2,000 个差取第 2.5 和 97.5 百分位，得到配对差的区间。 |
| `k` 和 `fixed22plus` | `k` 是校准使用的最初几个记录日。`remaining_dates` 在各自剩余日期测试，合格人群可随 `k` 改变；`fixed22plus` 的五个预算共用第 22 个记录日起的同一批测试窗口。 |

读实现时，可以先看 `paired_bootstrap` 如何把参与者抽样次数乘到误差矩阵上，再看 `stats` 如何从这些结果生成方法误差和方法间差值。组装论文表格的工作在后一步进行，公开的模型级 JSON 已经包含这些估计和区间。[统计实现](../code/calibration_statistics_partial/aggregate.py) · [用公开汇总重建两张校准表](../examples/matched_calibration/README.md)

## 读其他实验时，先认清“一行代表谁”

| 你想了解的内容 | 从哪里读起 |
| --- | --- |
| VitalDB 如何避免同一患者跨集合？ | [公开基线的训练脚本](../examples/vitaldb_baseline/train.py)中，`split_patients` 先分配患者，再把这个人的所有窗口归到同一个集合。论文中四模型、三种子复核的患者划分见[源域身份映射](../code/source_v3/identity.py)，两项实验采用各自的划分协议。 |
| 模型何时能看测试集？ | [源域训练入口](../code/source_v3/run_seed_job.py)把 `train` 与 `score` 分开。`train` 把每轮验证 MAE 交给 [`selected_epoch`](../code/source_v3/common.py) 按改善阈值选定轮次，`score` 再读取已选定的权重评估测试集。 |
| 为什么跨数据集排名要按模型抽样？ | [排名计算](../examples/rank_transfer/reproduce.py)中，一行是一个模型在五个数据集上的得分。抽中该行就同时保留该模型的源域和目标域成绩。这里的 25 个观测是模型实现。 |
| 为什么持续更新会得到两个不同的平均误差？ | [持续更新的合成测试](../code/e68_aggregate/test_e68_aggregate.py)给一个人安排一天，误差为 1；给另一个人安排三天，误差为 3、5、7。四个人日等权得到 4，先逐人平均再让两人等权得到 3。对应算法见[持续更新统计](../code/e68_aggregate/e68_aggregate.py)。 |
| 不同窗口是否可能共享一次测量？ | [时间分组核查](../code/prepared_time_group/audit.py)按参与者检查测试窗口的预处理时间戳是否出现于拟合历史。更新前只对照以往日期，更新后还要纳入当天用于更新的窗口。时间戳相同是一条线索；据此不能确认两个窗口是否来自同一次袖带测量。 |
