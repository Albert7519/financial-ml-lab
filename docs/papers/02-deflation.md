# Bailey 与 López de Prado (2014) · 从 PSR 到 DSR

**复现对象。** 同一位研究者在多次尝试后报告表现最好的方案，如何给它设置选择后的基准。本文采用作者的零均值零假设、单期 Sharpe 尺度和 Pearson 峰度约定。[期刊记录](https://doi.org/10.3905/jpm.2014.40.5.094) · [原文与附录](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf)

## 单次估计的误差

令 $z=(r-\mu)/\sigma$，$S=\mu/\sigma$。将均值及方差的一阶扰动代入 $g(\mu,v)=\mu/\sqrt v$，得到影响函数 $\psi=z-\tfrac S2(z^2-1)$。在独立同分布、有限四阶矩和常规大样本条件下，均值的抽样方差按样本数衰减。展开 $E[\psi^2]$ 得

$$
V(S)=1-\gamma_3S+\tfrac14(\gamma_4-1)S^2,\qquad
PSR(S_*)=\Phi\!\left(\frac{(\hat S-S_*)\sqrt{T-1}}{\sqrt{V(\hat S)}}\right).
$$

$\gamma_3=E[z^3]$，$\gamma_4=E[z^4]$。正态情形 $V(S)=1+S^2/2$。实现以中心矩比值估计偏度和峰度，以样本标准差估计 Sharpe。源码用等价的平方完成式减轻抵消。比较门槛必须和 $\hat S$ 采用相同频率。[PSR 原始作者稿](https://www.davidhbailey.com/dhbpapers/sharpe-frontier.pdf)

## 从多次搜索导出门槛

若零假设下各候选样本 Sharpe 近似独立同分布 $N(0,s_{\rm trials}^2)$，标准正态最大值的分布函数是 $\Phi(x)^N$。其密度为 $N\phi(x)\Phi(x)^{N-1}$。通过对密度加权积分得到精确数值期望。论文采用极值分布位置和尺度的分位数近似，以欧拉常数 $\gamma$ 加权，

$$
S_0 \approx s_{\rm trials}\big[(1-\gamma)\Phi^{-1}(1-1/N)
             +\gamma\,\Phi^{-1}(1-1/(Ne))\big],\qquad DSR=PSR(S_0).
$$

实现显式接收独立试验数和单期试验间标准差。示例对所有候选的样本 Sharpe 取列间标准差，`ddof=1`。一次试验时最大值期望就是零。尾部分位数直接按小概率计算，避免在大 $N$ 时把 $1-\epsilon$ 舍入成 1。

## 可验证数值与局限

- 论文债券拍卖算例给出年化 $\hat S=2.5$、年化试验方差 $0.5$、每年 250 期、$T=1250$、偏度 $-3$、峰度 $10$。故输入为 $2.5/\sqrt{250}$ 和 $\sqrt{0.5/250}$。分别核对 $N=100$、$N=46$ 及正态矩 $N=88$ 时的文稿数值。[原文数值算例](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf)
- 报告给出 $N=2,16,100$ 的密度积分参照。小试验数下极值近似的误差可大于浮点误差很多。分布偏斜、厚尾或强时间依赖会损害正态近似，四阶矩不存在时上述方差失去依据。
- 候选高度相关时，搜索次数与独立试验数可能相差很大。全体策略必须进入试验台账。实验在同一组 16 个候选上给出 $N=4$ 与 $16$ 的敏感性。DSR 衡量超过搜索门槛的一侧证据，0.95 阈值的错误率、检验功效及市场盈利概率都需要单独评价。

[实现](../../src/fml_lab/sharpe.py) · [独立测试](../../tests/test_sharpe.py) · [结果第 3、6 节](../../reports/report.md)
