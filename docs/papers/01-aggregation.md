# Lo (2002) · Sharpe 的时间聚合

**复现对象。** 同一序列的单期 Sharpe 与多期 Sharpe 如何换算。对应原文的时间聚合推导、AR(1) 特例及表 2。代码使用单期超额收益，模拟设无风险利率为零。Lo 还研究了 Sharpe 的抽样分布并分析实际基金，本库的实证对象是具有已知总体参数的 AR(1)。[期刊记录](https://doi.org/10.2469/faj.v58.n4.2453) · [原文](https://traders.studentorg.berkeley.edu/papers/The-Statistics-of-Sharpe-Ratios.pdf)

## 推导

假定 $r_t$ 二阶平稳，均值为 $\mu$，方差 $\gamma_0>0$，滞后协方差 $\gamma_h=\mathrm{Cov}(r_t,r_{t-h})$。对 $q$ 期加总量 $R_t(q)=\sum_{j=0}^{q-1}r_{t-j}$，期望为 $q\mu$。展开方差的双重求和，每个非零滞后 $h$ 在主对角线上下各出现 $q-h$ 次。于是

$$
\mathrm{Var}\{R_t(q)\}=q\gamma_0+2\sum_{h=1}^{q-1}(q-h)\gamma_h,\qquad
SR_q=SR_1\frac{q}{\sqrt{q+2\sum_{h=1}^{q-1}(q-h)\rho_h}}.
$$

$\rho_h=\gamma_h/\gamma_0$。相关项全为零时乘数为 $\sqrt q$。正自相关会增大加总方差并压低乘数。若 $r_t-\mu=\phi(r_{t-1}-\mu)+\epsilon_t$ 且 $|\phi|<1$，重复代入得 $\rho_h=\phi^h$。给定边际波动率 $\sigma$，创新方差取 $\sigma^2(1-\phi^2)$，首期直接从平稳边际抽样。

## 估计、适用条件与检验

- `sharpe` 取 $\bar r/s$，分母用 $T-1$。`aggregated_sharpe` 取 $\hat\rho_h=\sum_{t=h+1}^T(r_t-\bar r)(r_{t-h}-\bar r)/\sum_{t=1}^T(r_t-\bar r)^2$。两项都只对调用者传入的已完成窗口计算。
- 对数收益的时间加总是精确的。若直接输入简单收益，目标量是其加总。逐期复利的长期资产收益须另行建模。时变均值或协方差、过长滞后以及方差接近零都会影响精度。
- 用 $q=12$ 和 $\phi=-0.2,0,0.2$ 核对期刊表中三项。独立测试显式构建 Toeplitz 协方差矩阵并求所有元素之和，另外用有限样本双重循环检查自相关估计。控制实验逐路径比较平方根法与估计相关法对总体 $SR_{12}$ 的绝对误差，$\phi=0$ 情景可看出估计额外滞后的抽样代价。

[实现](../../src/fml_lab/sharpe.py) · [独立测试](../../tests/test_sharpe.py) · [结果第 1、6 节](../../reports/report.md)
