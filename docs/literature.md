# 原始文献、版本与后续证据

核查日期为 2026 年 12 月 1 日。五个 DOI 均已通过 Crossref 注册记录核验，再以期刊目录、作者存档及机构库补全卷期与版本。下表列出原文及核对材料。[Crossref 登记字段快照](publication-records.json) · [可导入的书目](references.bib)

| 键 | 作者与题名 | 正式发表信息与 DOI | 原文与核查依据 |
| --- | --- | --- | --- |
| 01 | Andrew W. Lo. *The Statistics of Sharpe Ratios* | *Financial Analysts Journal*, 2002, **58**(4), 36–52. [10.2469/faj.v58.n4.2453](https://doi.org/10.2469/faj.v58.n4.2453) | [MIT 作者目录](https://alo.mit.edu/publications/page/18/) · [原文全文，表 2](https://traders.studentorg.berkeley.edu/papers/The-Statistics-of-Sharpe-Ratios.pdf) |
| 02 | David H. Bailey、Marcos López de Prado. *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality* | *The Journal of Portfolio Management*, 2014, **40**(5), 94–107，四十周年特刊。[10.3905/jpm.2014.40.5.094](https://doi.org/10.3905/jpm.2014.40.5.094) | [作者全文，2014 年 7 月稿](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf) · [SSRN 2460551](https://ssrn.com/abstract=2460551) |
| 03 | David H. Bailey、Jonathan M. Borwein、Marcos López de Prado、Qiji Jim Zhu. *The Probability of Backtest Overfitting* | *The Journal of Computational Finance*, 2017, **20**(4), 39–69。[10.21314/JCF.2016.322](https://doi.org/10.21314/JCF.2016.322) | [期刊当期目录](https://www.risk.net/journal-of-computational-finance/volume-20-number-4-april-2017) · [大学机构库](https://escholarship.org/uc/item/4w1110bb) · [作者存档全文](https://carmamaths.org/resources/jon/backtest2.pdf) |
| 04 | Jacques Francois Joubert. *Meta-Labeling: Theory and Framework* | *The Journal of Financial Data Science*, 2022, **4**(3), 31–44。[10.3905/jfds.2022.1.098](https://doi.org/10.3905/jfds.2022.1.098) | [作者工作稿](https://ssrn.com/abstract=4032018) · [出版者当期导言](https://www.pm-research.com/content/iijjfds/4/3/1.full.pdf) |
| 05 | Hamid Arian、Daniel Norouzi Mobarekeh、Luis Seco. *Backtest overfitting in the machine learning era: A comparison of out-of-sample testing methods in a synthetic controlled environment* | *Knowledge-Based Systems*, 2024, **305**, 文章号 112477。[10.1016/j.knosys.2024.112477](https://doi.org/10.1016/j.knosys.2024.112477) | [Elsevier 期刊记录](https://www.sciencedirect.com/science/article/pii/S0950705124011110) · [作者工作稿](https://ssrn.com/abstract=4686376) |

Lo 一文按 2002 年印刷卷期引用，数字版登记日期为 2019 年。PBO 的 Crossref 在线发表字段为 2016 年 9 月，期刊将该文编入 2017 年 4 月的第 20 卷第 4 期，页码经作者书目核对。DSR、PBO 及 Arian 等的 SSRN 存档有各自的标识符。正式引用采用上表的期刊 DOI。[Lo 出版记录](https://www.tandfonline.com/doi/full/10.2469/faj.v58.n4.2453) · [PBO 作者书目](https://www.davidhbailey.com/dhbpapers/index.html) · [PBO 登记记录](https://api.crossref.org/works/10.21314/JCF.2016.322)

**专著来源。** Marcos López de Prado，*Advances in Financial Machine Learning*，Wiley，2018 年第一版，精装 ISBN 978-1-119-48208-6。第 3 章详述 triple barrier 与 meta-labeling，第 7 章处理交叉验证中的重叠与隔离，第 12 章构造 CPCV 回测路径。Joubert 给出后来的受控实验与归因框架，Arian 等给出后来的验证方案比较。专著用版次与 ISBN 定位，五篇论文单独计数。[Wiley 书目及章节目录](https://uat.store.wiley.com/en-ca/shop/general-finance-investments/advances-in-financial-machine-learning-p-9781119482086)

**PSR 的前置论文。** Bailey 与 López de Prado 的 *The Sharpe Ratio Efficient Frontier* 在 2012 年系统给出 PSR 和最短记录长度。2014 年的 DSR 在该统计量中引入搜索后的门槛。本库复现 PSR 以验证 DSR 的组成部分。[作者全文](https://www.davidhbailey.com/dhbpapers/sharpe-frontier.pdf) · [Journal of Risk 当期目录](https://www.risk.net/journal-of-risk/volume-15-number-2-december-2012)

## 近年批评、改进与证据边界

| 后续研究 | 论文实际研究的问题与结论 | 对本库设计的影响 |
| --- | --- | --- |
| Cerqueira、Torgo、Mozetič，2020，*Machine Learning* **109**, 1997–2028 | 时间序列预测比较发现，非平稳情景中重复、按时间排序的留出往往更接近未来预测误差。研究的目标量是预测损失。 | 在全部比较之外复用相同的封存时段。Arian 的档案内风险统计和这里的未来损失可以产生不同排序。[作者全文](https://kt.ijs.si/igor_mozetic/papers/CerTorMoz-TimeSer-MACH-20.pdf) |
| Harvey、Liu，2020，*The Journal of Finance* **75**(5), 2503–2553 | 双重 bootstrap 同时研究发现错误和漏报，给出与两类代价有关的阈值。PBO 的相对排名与这些错误率对应不同事件。 | 用总体无优势及一列有优势两个实验，分别报告统计量过线比例。[Duke 记录与正式 DOI](https://scholars.duke.edu/publication/1307916) |
| Thumm、Barucca、Joubert，2023，*The Journal of Financial Data Science* **5**(1), 10–26 | 集成元模型在其多状态、非线性模拟上有收益，融合方法和可用特征影响改善幅度。 | 分开考察仅用主策略信息、额外公开代理、二元过滤和概率仓位，以逐项测量贡献。[UCL 作者存档](https://discovery.ucl.ac.uk/id/eprint/10169066/) |
| Arian、Norouzi Mobarekeh、Seco，2024 | 作者在指定的合成市场和模型搜索中观察到 CPCV 的 PBO 和 DSR 优势。比较包含 Heston、跳跃、状态切换和 drift burst。 | 重建组合、purging 和路径，在锁定的未来收益上重算指标并检验排名是否延续。[期刊原文](https://doi.org/10.1016/j.knosys.2024.112477) |
| Paskaramoorthy、van Zyl、Gebbie，2025，*Investment Analysts Journal* **54**(3), 338–363 | 对滚动均值–方差组合，独立重采样会打乱训练与测试的时间依赖。均值和方差的偏差有时互相抵消。 | 除了列间选择，还单独改变时间序列的自相关并用已知真值做比较。这个结果的范围限于论文研究的组合机制。[期刊原文](https://doi.org/10.1080/10293523.2025.2552592) |
| Kili、Raouyane、Rachdi、Bellafkih，2025，*Applied Sciences* **15**(24), 13204 | 作者比较自适应事件标签、固定期限与三重障碍。部分低波动标的无法产生足够频繁的自适应事件，覆盖率影响可比较的样本。 | 所有标签方案事先共享事件日历，保留未结算状态、零交易机会以及每个指标的分母。[期刊原文](https://doi.org/10.3390/app152413204) |
| Grądzki，2026，*The Journal of Finance and Data Science* **12**, 100205 | 固定超参数并多次训练金融 DRL 策略，比较择优种子导致的收益膨胀。训练随机性、市场路径不确定性和多次选择是三个误差来源。 | 保存全部独立重复和候选集合。主实验报告跨路径误差，筛选种子也应计入相应搜索台账。[期刊原文，2026 年 8 月上线](https://doi.org/10.1016/j.jfds.2026.100205) |

以上文献的实证观察归属原作者。本库独立生成的数值见 [模拟报告](../reports/report.md)。本文献表为针对这些方法的定向检索。
