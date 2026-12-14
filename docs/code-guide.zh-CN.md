# PPGBP-Bench 中文代码导读

这里的 `source` 是**源域 VitalDB**，就是研究用来训练起始模型的数据集。`v3`、`004` 和 `001` 是原实验路径中的标识。第一次阅读可以按论文问题找目录。下表的脚本都能直接点开阅读；要在自己的电脑上运行，先看[四个公开示例及其所需输入](reproduction.md)。[英文代码目录总览](../code/README.md)

## 按论文问题找脚本

| 想了解什么 | 目录 | 从哪里开始 |
| --- | --- | --- |
| RQ1，表 A13–A14：如何重新划分 VitalDB，让同一个患者的多次手术都留在同一集合？ | `source_v3` | [identity.py](../code/source_v3/identity.py) 负责按患者划分。[run_seed_job.py](../code/source_v3/run_seed_job.py) 对四个模型各用三个优化种子独立训练，在同一批测试患者上评估。 |
| RQ1，表 A13–A14：如何把这 12 次复核的预测变成患者等权的误差和区间？ | `source_statistics_v3` | [analyze_source12_v3.py](../code/source_statistics_v3/analyze_source12_v3.py) 读取已完成的预测，按患者汇总，再与训练集均值预测比较。 |
| RQ1–RQ2，表 A12、A27–A28：原来 25 个模型按手术病例划分，改为按患者汇总会怎样？ | `historical_source_patient` | [prepare_identity_subset.py](../code/historical_source_patient/prepare_identity_subset.py) 区分全部测试患者和未出现在训练或验证集的患者。这项分析沿用原预测按手术病例保存的汇总统计。 |
| §4.5，表 4、A7：不同模型推理一次要多久？ | `latency` | 从 `run_forward_passes` 看同一输入的 50 次预热和 200 次计时。用 CPU 可检查同步和计时的调用顺序，复测论文中的毫秒数还需要原模型、权重和可比的 GPU 环境。[计时代码](../code/latency/run_unified_latency.py) · [测试命令与复现条件](../code/latency/README.md) |
| RQ3–RQ4：哪些日期用于拟合，哪些窗口用于评估？ | `core` | [canonical_manifest.py](../code/core/canonical_manifest.py) 生成窗口分配清单。在同目录分别读 `run_calibration_ft.py`（按预算独立拟合）和 `run_ft_prepost.py`（沿日期连续更新）。 |
| RQ3，§4.3：13 个校准模型各自调用什么实现？ | `model_factory_13` | [revision_model_factory_v2.py](../code/model_factory_13/revision_model_factory_v2.py) 将配置中的模型名映射到外部实现的构造函数。 |
| RQ3，表 A9、A22：如何由原始 ResNet 校准预测得到配对统计？ | `calibration_statistics` | [analyze_calibration_full.py](../code/calibration_statistics/analyze_calibration_full.py) 核对已完成的运行，计算剩余日期和固定测试集的结果。 |
| RQ3：原 13 模型运行队列怎样核验？ | `calibration_statistics_all13` | [analyze_all13.py](../code/calibration_statistics_all13/analyze_all13.py) 依赖整批原始任务完成。若要用公开材料重建表格，直接用下方的 `complete`。 |
| RQ3：怎样从一个模型已核验的逐人误差得到配对区间？ | `calibration_statistics_partial` | [aggregate.py](../code/calibration_statistics_partial/aggregate.py) 实现参与者重采样；下节用一个可手算的测试讲解。 |
| RQ3，表 A9、A24 和 A22 上半部分：怎样从公开汇总重建两张 CSV？ | `calibration_statistics_complete` | [merge_tables.py](../code/calibration_statistics_complete/merge_tables.py) 将 13 个模型的汇总组装成表。[运行命令](../examples/matched_calibration/README.md) |
| RQ3–RQ4，表 A19、A21：18 名开发参与者用于什么环节？ | `adaptation` | [campaign_tools.py](../code/adaptation/campaign_tools.py) 定义候选配置和选择步骤，包括批归一化对照。 |
| §3.2.3、附录 G/I：微调、EWC、LwF、LoRA 更新哪些参数，用什么损失？ | `adaptation/methods_004` | 先看 [methods.py](../code/adaptation/methods_004/methods.py) 的参数和损失，再看 [run_adaptation.py](../code/adaptation/methods_004/run_adaptation.py) 怎样把方法应用到日期序列。 |
| RQ3–RQ4：更新代码如何按指定次序读入正确的窗口？ | `adaptation/utils` | [manifest_data.py](../code/adaptation/utils/manifest_data.py) 将清单中的窗口身份对应到模型实际读取的数组。 |
| 附录 I，表 A25–A26：如何在未参与选参的 68 人中汇总四种方法？ | `e68_aggregate` | [e68_aggregate.py](../code/e68_aggregate/e68_aggregate.py) 在同一人内配对，并在重采样时保留其各日期。 |
| 表 A20、A26：EWC 和 LwF 的惩罚项相对任务损失有多大？ | `adaptation_loss_ratios` | [loss_ratios.py](../code/adaptation_loss_ratios/loss_ratios.py) 从每轮损失累加得到每次拟合的比值。 |
| §3.2.3、附录 A：历史 EWC 日志能说明实际用了什么系数吗？ | `ewc_history_audit` | [audit.py](../code/ewc_history_audit/audit.py) 对照日志和汇总。日志中的配置值不能单独证实当次训练实际施加的权重。 |
| RQ4，§4.4.1：测试窗口的时间戳在拟合窗口中出现过吗？ | `prepared_time_group` | [audit.py](../code/prepared_time_group/audit.py) 统计时间戳重合情况。相同的预处理时间戳不能单独确认同一次袖带测量。 |
| RQ4，§4.4.1：只看与前一个记录日相隔一天的日期，更新前误差如何？ | `next_day_sensitivity_001` | [analyze_next_day.py](../code/next_day_sensitivity_001/analyze_next_day.py) 筛选日期并重算已存预测的误差。导入时也会读取原运行文件并创建结果目录，阅读时直接打开源码即可。 |
| 各实验共用：怎样给配置模板填入本机目录？ | `portable` | [configure_paths.py](../code/portable/configure_paths.py) 展开数据、权重和输出目录的占位符，自带 `--self-test`。 |

如果关心论文主文的**跨数据集排名**（RQ2），从 [examples/rank_transfer/reproduce.py](../examples/rank_transfer/reproduce.py) 开始。它从表 9 中 25 个模型在五个数据集上的得分出发，重算表 7 中四个 Spearman 相关系数和区间。这里的抽样单位是模型，与 `source_statistics_v3` 按患者估计误差区间是两个问题。

## 跟着一个校准测试读代码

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
