# Financial Machine Learning Reproduction Lab

[在线交互实验](https://albert7519.github.io/projects/financial-ml/)

## 选对了，为什么还会被筛掉？

第一轮模拟中，16 个策略只有一个有正期望。128 次搜索里，125 次找到了它，其中 66 次没有跨过调整后的夏普比率门槛。把这两步合并成一个通过率，恰好掩盖了最值得追的问题。

[后续实验](reports/screen.md)用新种子生成 2,048 个独立样本世界，交叉改变样本长度、候选规模、信号强度和相关性，共 96 组设定。固定 16 个独立候选、单期信号 0.30 和 192 期样本，2,012 次选对，994 次选对且过线。信号本身也会拉大候选夏普比率的离散程度，进而抬高门槛。

保持冠军、收益和矩估计不变，只在估计离散程度时撤去人为加入的均值偏移，有 575 次从未通过变为通过。这个对照依赖模拟器给出的真值，只用于解释机制。实际数据中信号大小未知。运行 `python -m fml_lab.experiments.screen` 可从头生成[结果](reports/screen.json)。

[中文交互研究](https://albert7519.github.io/zh/projects/financial-ml/) · [对照代码](src/fml_lab/experiments/screen.py) · [标量交叉核验](tests/test_screen.py)

## 早期复现

一个独立、可安装的 Python 研究库。五篇期刊论文对应五份推导、一组可执行的合成实验和独立测试。研究关注策略择优如何改变 Sharpe 的证据强度、事件标签何时成熟，以及清除区间重叠后验证成绩能否延续到前推时段。

[实验报告](reports/report.md) · [逐路径结果与环境](reports/results.json) · [文献核查与后续研究](docs/literature.md) · [时间约定、边界与复杂度](docs/protocol.md)

| 研究 | 可复核的对象 | 推导与实现 |
| --- | --- | --- |
| Lo，2002 | 表 2 的时间聚合系数，已知自相关的 AR(1) 对照 | [推导](docs/papers/01-aggregation.md) · [Sharpe](src/fml_lab/sharpe.py) |
| Bailey、López de Prado，2014 | 正态极值门槛、PSR/DSR、债券拍卖的已发表算例 | [推导](docs/papers/02-deflation.md) · [DSR](src/fml_lab/sharpe.py) |
| Bailey 等，2017 | CSCV 排名、原文零均值条件实验、独立未来段的选择误差 | [推导](docs/papers/03-pbo.md) · [PBO](src/fml_lab/overfitting.py) |
| Joubert，2022 | 主方向、首次触及标签、元模型过滤和仓位的配对消融 | [推导](docs/papers/04-labels.md) · [标签](src/fml_lab/labeling.py) · [元模型](src/fml_lab/meta.py) |
| Arian 等，2024 | 双状态随机波动与跳跃、四种验证设计、组合路径、封存时段 PBO/DSR | [推导及复现范围](docs/papers/05-validation.md) · [验证器](src/fml_lab/validation.py) · [模拟器](src/fml_lab/simulation.py) |

《Advances in Financial Machine Learning》是本库的补充方法来源。三重障碍和元标签对应第 3 章，purging 与 embargo 对应第 7 章，CPCV 对应第 12 章。[Wiley 目录](https://uat.store.wiley.com/en-ca/shop/general-finance-investments/advances-in-financial-machine-learning-p-9781119482086)

## 运行

在本目录运行下列命令。核心库依赖 NumPy 和 SciPy，实验不需要行情账户或联网取数。已归档结果使用 Python 3.12.2 与 [固定版本](requirements-reproduction.txt)。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements-reproduction.txt -e '.[test,figures]'
python -m pytest -q
python examples/event_replay.py
fml-lab --seed 1729 --replications 128 --output reports
python examples/plot_results.py --input reports/results.json --output reports/comparison.png
```

`python -m fml_lab.experiments` 和 `fml-lab` 是同一入口。独立一轮可写到新目录，例如 `fml-lab --replications 4 --output /tmp/fml-smoke`。结果文件保留每条路径的样本边界、所有方案的选择投票、组合路径 Sharpe 和封存时段指标。复算报告可直接调用 `fml_lab.experiments.report.render`。

## 已归档的实验

在同一 Python 与数值依赖版本下，从源码安装和单独安装本地构建的 wheel 各运行了一次完整实验，两次生成的 Markdown 报告和 JSON 记录逐字节一致。基线测试共 73 项。

128 次独立重复中，在 16 个无技能的独立候选里挑出样本 Sharpe 最大者，普通 PSR 达到 0.95 的比例为 59.4%，DSR 达到该值的有 0 次。在一个候选有已知优势时，这两个比例为 100.0% 和 46.1%。完整报告给出了不确定区间。

有可观察的方向可靠性信号时，元模型过滤后每个预定机会平均增加 21.79 个基点的模拟净收益。去掉植入信号后，过滤降低了交易次数和费用，过滤策略的净收益仍为每机会 −3.25 个基点。这里的收益覆盖了所有预定机会，包括空仓。

![四类随机搜索的 PBO 分布与三个市场中加入公开代理变量的配对效果](reports/comparison.png)

## 时间契约

- 样本有最早特征时间 `start`、决策时间 `decision` 和结果可见时间 `end`。拟合截止为 `a` 时，只读取 `0 ≤ end < a` 的标签及相应训练特征。未结算标签的 `end = -1`。
- 主方向、波动率、过滤决定和仓位都在决策时可见。预定下一报价入场，之后按第一个可观测的障碍触及或到期报价结算。特征矩阵和标签通过不同接口构造。
- CSCV 与原版 Purged K-Fold/CPCV 在全部结算的历史档案上运行。组合可以含比测试组更晚的日期。实验先冻结候选预测，再在档案内评价选择规则，最终成绩来自选择日之后的同一时段。
- 全部项目实验使用合成数据。代码库实现了选定的方法、两个已发表的数值基准和受控机制实验。Joubert 与 Arian 等论文的模型、数据生成及搜索规模与本库的具体差异列在逐篇说明中。

## 扩展接口

方法在 `src/fml_lab`，数据生成在 `simulation.py`，研究设计集中在 `experiments`。新增研究可以复用 `EventTimes`、`label_events`、`fit_gate_asof`、`cscv_pbo` 和 `stitch_paths`。每项研究使用固定的种子流编号，增加情景时可保持已有路径不变。用成对的模拟创新比较方法，用单独的测试验证数学或时间不变量。文献可直接导入参考文献管理器。[BibTeX](docs/references.bib)
