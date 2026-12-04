# HelixPair 读者使用指南

如果你有一对转录因子的结合富集数据，先确定自己测到了什么，再选命令。查论文结果、统计新测序样本、检验独立结合解释、分解双因子结合效应需要的输入不同。详细字段、假设和英文示例见 [英文使用指南](usage.md)。

## 第一次运行

在包含 `pyproject.toml` 的仓库根目录中，使用 Python 3.11 或以上版本。安装后可以在任意目录运行。

如果只下载了 wheel，可在其所在目录运行 `python -m pip install ./helixpair_reader-1.0.1-py3-none-any.whl`，然后从下面的 `helixpair examples` 开始。英文指南有可直接复制的两条 FASTQ 读段，用于检查正反两条链的计数。[两条读段的例子](usage.md#count-configurations-in-your-own-fastq)

```sh
python -m pip install .
helixpair examples my-example
helixpair atlas POU4F1 ERG
helixpair bank my-example/references.csv --out my-example/atlas-example.csv
helixpair panel my-example/panel.json --out my-example/decision.json
helixpair four-state my-example/four_state.csv --reference CGCATTGTTAATGCTAATAGA --out my-example/effects.csv
```

| 你的问题 | 从哪里开始 | 怎样解读 |
|---|---|---|
| 论文如何判定某一对人类转录因子？ | 用 `atlas` 输入两个因子的原始顺序 | POU4F1–ERG 的首选间隔为 0 bp，至少一个通过训练约束的参考模型达到计数阈值。图谱覆盖 980 个有序标签，缺失结果代表研究未评估这个有序组合。 |
| 我自己的 FASTQ 里哪些间距更常见？ | 用 `profile` 指定插入长度、确切的两段 motif 以及最大间距 | 先看过滤前后读段数，再比较每个可用位置的出现率。对输入和筛选文库采用相同规则。富集本身不能确定协同机制。 |
| 我的高多样性文库里，哪些单因子模型能解释富集？ | 用 `bank` 输入每个模型的预测富集、两端各自的 KL 和 BCE 损失增量及预先确定的计数阈值 | 只用两端均通过门槛的模型判断。示例中 POU4F1–ERG 有可行解释，ATOH1–ERG 仍待判定。也可以用 `--opportunities` 从你的富集前机会权重和两个单因子对数分数计算预测富集。 |
| 我的有限面板能否排除独立结合？ | 将 `panel.json` 替换成自己的单因子概率、两套富集前联合输入概率、独立确认计数及相对机会数 | 同时查看确认下限、可行参考值和保守上界。缺少完整输入分布时标记 `complete_joint_support=false`。重复使用发现数据时标记 `independent_confirmation=false`。 |
| 两个构建体间的信号差来自单体结合还是相互作用？ | 用 `four-state` 输入每个重复的 U、S、P、D 四种计数，用 `--reference` 指定同反应对照 | 比较每个重复中的 `delta_total`、`delta_monomers`、`delta_interaction`。后两项之和等于第一项。最低计数不足的行保留，效应留空。 |

### 用一个小例子看懂判定

示例面板有两个左端状态和两个右端状态，目标构型和背景构型的边际频率相同，联合分布不同。只改变独立确认的计数，保持参考、机会数和单因子测量固定。

| 目标 / 背景计数 | 输出 | 含义 |
|---|---|---|
| 170 / 130 | `feasible_witness` | 有一个符合两端约束的独立结合模型能达到确认下限。 |
| 172 / 128 | `unresolved` | 已检查的模型达不到下限，保守上界仍包含它。 |
| 180 / 120 | `independent_excluded` | 确认下限 0.16893 超过上界 0.07846，排除了面板中指定的独立结合模型类。 |

对自己的面板，应在看到目标结果前选定单因子容差。机会数必须对应实际设计。两张联合概率表使用相同的行列顺序，各自总和为 1。确认计数必须能分成互斥的目标与背景两类。对同一读段反复命中的 motif 出现次数直接使用二项置信限会高估独立观测数。真实 40 碱基图谱没有全类上界，`passed_examined` 只描述已经检查的参考模型。

四态表用同一反应中的匹配读数。U、S、P、D 依次是未结合、仅因子一结合、仅因子二结合和双结合。先检查两次重复的变化是否同向，再试提高 `--min-count`。默认每一态至少 5 条读段，每一态加 0.5 的连续性校正。某个重复的参考构建体缺失时，程序会指出具体的因子对和重复。

## 在公开读段上检查间距统计

从仓库根目录运行以下命令。ERR943321 共含 77,771 条记录，按长度和碱基过滤后为 77,768 条。输出有 100 行，覆盖 4 种方向和 25 种间距。

```sh
helixpair profile reproduction/data/binding/example/ERR943321.fastq.gz --length 40 --max-gap 24 --motif TATGCA.ACCGGA --motif ACCGGA.TATGCA --motif TGCATA.ACCGGA --motif TATGCA.TCCGGT --out my-example/profile.csv
```

将路径换成自己的定长 FASTQ，按实验设计填写 motif 和间距。复核论文图表时可使用单独的 Python 环境。[论文复现命令](../reproduction/README.md)
