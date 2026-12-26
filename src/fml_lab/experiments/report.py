"""Render Markdown from one simulation ledger; uncertainty is over independent paths."""

from math import sqrt

import numpy as np


def _mean(values):
    return float(np.mean(values))


def _with_se(values, digits=3):
    x = np.asarray(values, dtype=float)
    return f"{x.mean():.{digits}f} ± {x.std(ddof=1) / sqrt(len(x)):.{digits}f}"


def _rate(values):
    n = len(values)
    p = sum(values) / n
    z = 1.95996398454
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return f"{p:.1%} [{max(0, center - radius):.1%}, {min(1, center + radius):.1%}]"


def _table(headers, rows):
    return "\n".join(
        [
            "| " + " | ".join(map(str, row)) + " |"
            for row in [headers, ["---"] * len(headers), *rows]
        ]
    )


def render(result):
    runs = result["runs"]
    b = result["benchmarks"]
    lo_rows = []
    for i, record in enumerate(runs[0]["lo"]):
        rows = [r["lo"][i] for r in runs]
        true = record["truth"]
        iid_err = [abs(r["iid"] - true) for r in rows]
        adj_err = [abs(r["adjusted"] - true) for r in rows]
        lo_rows.append(
            [
                record["phi"],
                f"{true:.4f}",
                _with_se(iid_err),
                _with_se(adj_err),
                _with_se(np.subtract(iid_err, adj_err)),
            ]
        )
    dsr_rows, pbo_rows = [], []
    for i, record in enumerate(runs[0]["selection"]):
        rows = [r["selection"][i] for r in runs]
        pbo_rows.append(
            [
                record["scenario"],
                _with_se([r["pbo"] for r in rows]),
                _rate([r["half_holdout_below_median"] for r in rows]),
                _rate([r["forward_below_median"] for r in rows]),
                _with_se([r["archive_sr"] - r["forward_sr"] for r in rows]),
            ]
        )
        dsr_rows.append(
            [
                record["scenario"],
                _rate([r["psr"] >= 0.95 for r in rows]),
                _rate([r["dsr"] >= 0.95 for r in rows]),
                _rate([r["dsr_if_four_independent"] >= 0.95 for r in rows]),
            ]
        )
    trade_tables, cv_tables, paired_rows, touch_rows, family_rows, forward_diffs = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for i, market in enumerate(runs[0]["markets"]):
        name = market["scenario"]
        markets = [r["markets"][i] for r in runs]
        paired_sr = []
        for trial in markets:
            scores = {row["method"]: row["outer_sr"] for row in trial["cv"]}
            paired_sr.append(scores["cpcv"] - scores["forward"])
        forward_diffs.append([name, _with_se(paired_sr, 4)])
        trade_rows = []
        for key in market["variants"]:
            variants = [r["variants"][key] for r in markets]
            trades = sum(r["trades"] for r in variants)
            tp = sum(r["tp"] for r in variants)
            winners = sum(r["winners"] for r in variants)
            slots = sum(r["slots"] for r in variants)
            valid = [r["sr"] for r in variants if r["sr"] is not None]
            trade_rows.append(
                [
                    key,
                    f"{trades / slots:.1%}",
                    f"{tp / trades:.1%}" if trades else "—",
                    f"{tp / winners:.1%}" if winners else "—",
                    _with_se([r["net_bps"] for r in variants], 2),
                    f"{_mean(valid):.3f} ({len(valid)})" if valid else "—",
                    f"{_mean([r['drawdown'] for r in variants]):.1%}",
                ]
            )
        trade_tables.extend(
            [
                f"### {name}",
                _table(
                    [
                        "执行规则",
                        "交易覆盖率",
                        "precision",
                        "recall",
                        "净 bp/机会",
                        "机会 SR (有效路径数)",
                        "平均最大回撤",
                    ],
                    trade_rows,
                ),
            ]
        )

        def delta(key, control):
            return [
                r["variants"][key]["net_bps"] - r["variants"][control]["net_bps"]
                for r in markets
            ]

        paired_rows.append(
            [
                name,
                _with_se(delta("barrier_primary", "fixed_primary"), 2),
                _with_se(delta("barrier_gate", "barrier_primary"), 2),
                _with_se(delta("barrier_gate", "barrier_no_proxy"), 2),
                _with_se(delta("barrier_sized", "barrier_gate"), 2),
            ]
        )
        opportunities = sum(r["variants"]["barrier_primary"]["slots"] for r in markets)
        touch_rows.append(
            [
                name,
                *[
                    f"{sum(r['touches'].get(k, 0) for r in markets) / opportunities:.1%}"
                    for k in ("profit", "stop", "vertical")
                ],
                f"{_mean([r['label_agreement'] for r in markets]):.1%}",
            ]
        )
        cv_rows = []
        for j, first in enumerate(market["cv"]):
            rows = [r["cv"][j] for r in markets]
            family_rows.append(
                [
                    name,
                    first["method"],
                    _with_se([r["outer_family_pbo"] for r in rows]),
                    _with_se([r["outer_family_psr"] for r in rows]),
                    _with_se([r["outer_family_dsr4"] for r in rows]),
                ]
            )
            cv_rows.append(
                [
                    first["method"],
                    f"{first['folds']}/{first['paths']}/{first['path_slots']}",
                    f"{_mean([r['mean_overlap'] for r in rows]):.2f}",
                    f"{_mean([r['mean_later_rows'] for r in rows]):.1f}",
                    f"{_mean([r['fold_rank_failure'] for r in rows]):.1%}",
                    f"{_mean([np.median(r['archive_path_srs']) for r in rows]):.3f}",
                    _with_se([r["outer_sr"] for r in rows]),
                ]
            )
        cv_tables.extend(
            [
                f"### {name}",
                _table(
                    [
                        "方案",
                        "折/路径/每路径机会",
                        "每折相交训练行",
                        "晚于首测试决策的训练行",
                        "折内排名失败率",
                        "档案路径 SR 中位数的均值",
                        "锁定后前推 SR",
                    ],
                    cv_rows,
                ),
            ]
        )
    ds = b["dsr_example"]
    numeric = b["event_methods"]
    max_rows = [
        [
            r["n"],
            f"{r['approximation']:.7f}",
            f"{r['integral']:.7f}",
            f"{r['abs_error']:.7f}",
            f"{r['quadrature_error']:.2e}",
        ]
        for r in b["expected_max"]
    ]
    return (
        "\n\n".join(
            [
                "# 合成实验报告",
                f"主种子 {result['seed']}，每种情景 {len(runs)} 条独立路径。所有行情、收益和预测均为模拟。"
                "同一路径的模型共享冲击、事件日历和费用。表中 ± 表示跨路径均值的一个 Monte Carlo 标准误，"
                "比例后的区间为跨路径二元试验的 Wilson 95% 区间。组合折和重建路径共享观测。",
                "## 1　序列相关对 Sharpe 聚合的影响",
                "Lo 的 12 期理论 SR 来自已知 AR(1) 自相关。每条路径有 1,440 次观测，边际均值 0.0008，"
                "标准差 0.01。误差以理论 SR 为参照，差值为同路径两种绝对误差之差。",
                _table(
                    [
                        "AR 系数",
                        "理论 SR",
                        "平方根法绝对误差",
                        "估计自相关后绝对误差",
                        "配对误差减少量",
                    ],
                    lo_rows,
                ),
                "## 2　策略选择和 PBO",
                "每个搜索有 16 个候选、192 期档案和随后独立的 192 期锁定评估。CSCV 在档案上穷举 8 块的 70 个有向半划分。"
                "单次留出用档案前半选、后半排，最终前推用整段档案选、下一段排。档案赢家的 SR 差为档案减前推。",
                _table(
                    [
                        "面板",
                        "CSCV PBO 均值",
                        "单次留出排名失败",
                        "最终前推排名失败",
                        "赢家 SR 差",
                    ],
                    pbo_rows,
                ),
                f"原论文第 6.1 节另外指定每列整段样本均值恰为零。按此约束顺序生成的 1,000 × 100 面板得到 PBO "
                f"{b['pbo_paper_null']['probability']:.3f}。自由抽样的 iid_null 只在总体上均值为零。"
                "在条件样本里，一半的均值为正会迫使互补半段的均值为负。[原文第 6 节](https://carmamaths.org/resources/jon/backtest2.pdf)",
                "## 3　单次 PSR 与多次搜索后的 DSR",
                "表中为取档案最高样本 Sharpe 后达到 0.95 的路径比例。one_edge 的首列有 0.30 的单期总体 SR，"
                "correlated_null 的总体两两相关为 0.6，skewed_null 用中心化的负卡方噪声。四次独立试验是假设敏感性，"
                "面板实际搜索始终为 16 列。DSR 使用全部候选单期 SR 的样本标准差。0.95 是统计量阈值。",
                _table(
                    ["面板", "PSR(0)", "DSR，假定 16 次独立", "DSR，假定 4 次独立"],
                    dsr_rows,
                ),
                "## 4　固定期限、三重障碍与元标签",
                "每次最后评估含 240 个互不重叠的持仓机会。费用为单位入场名义金额的往返 6 bp，"
                "未交易的机会收益为零。precision 是被保留交易中的净盈利比例，recall 是所有潜在净盈利交易中被保留的比例。"
                "这两项和覆盖率池化计数，其余先在每条路径计算。SR 使用每个机会的简单净收益，最大回撤使用复利权益并含起点。",
                *trade_tables,
                "配对差值以每个预定机会的净 bp 表示。正数表示该项操作在当前数据生成机制下增加收益。",
                _table(
                    [
                        "市场",
                        "三重障碍 − 固定到期",
                        "全特征过滤 − 主信号",
                        "加入公开代理 − 基础特征过滤",
                        "概率仓位 − 二元过滤",
                    ],
                    paired_rows,
                ),
                _table(
                    [
                        "市场",
                        "首次止盈",
                        "首次止损",
                        "到期",
                        "两种方法的净盈利标签一致率",
                    ],
                    touch_rows,
                ),
                "## 5　验证方案与严格前推",
                "四种方案在同一段 240 个已结算的档案机会中比较八种已冻结候选策略。每折用训练侧 Sharpe 选候选，"
                "在测试侧评价排名。按训练侧赢家的众数锁定一个候选，平票取预定列序。随后的 240 个共同机会只用于评价。"
                "相交指闭合信息区间共享至少一根 bar。前推折可能共享已公开的特征历史，训练标签都在测试决策前结算。"
                "档案折内失败率是各方案自己的排名诊断，CSCV PBO 另见第 2 节。",
                *cv_tables,
                "前推方案首组没有候选收益历史，档案拼接从第二组开始。普通、净化及组合折允许档案内较晚的训练日期，"
                "这些折只重排早已生成的候选收益。最终前推成绩采用完全相同的时段、费用和评估标尺。",
                "四个预先固定的策略族分别覆盖主信号、概率阈值、状态或动量规则、方向规则。每种验证方案在档案内为每族选一个成员。"
                "四列锁定后的前推收益均已逐期产生。待整段结束后，对这四列再做 8 块 CSCV，以及表现最好一列的 PSR 和 DSR。"
                "四列复用同一行情，DSR(4) 表示假设四次独立时的敏感性端点。此项审计发生在最后一个决策之后。",
                _table(
                    [
                        "市场",
                        "档案选择方案",
                        "前推四列的 PBO",
                        "最佳列 PSR 均值",
                        "最佳列 DSR(4) 均值",
                    ],
                    family_rows,
                ),
                "下表按同一未来行情直接相减，量化使用 CPCV 或前推档案投票后所选策略的差距。"
                "净化去除了已记录的信息区间交集，最终策略的经济表现还取决于搜索集合与生成机制。",
                _table(["市场", "封存 SR 配对差，CPCV − 前推"], forward_diffs),
                "## 6　数值核对",
                _table(
                    ["Lo 表 2 的 ρ", "期刊列示值", "计算值", "绝对差"],
                    [
                        [
                            r["phi"],
                            r["published"],
                            f"{r['value']:.8f}",
                            f"{r['abs_error']:.3g}",
                        ]
                        for r in b["lo_table2"]
                    ],
                ),
                f"债券拍卖算例的单期阈值为 {ds['threshold']:.9f}，DSR 为 {ds['computed']:.9f}，"
                f"和原文四位小数 {ds['published']:.4f} 的绝对差为 {ds['abs_error']:.2e}。"
                "下表将期望最大标准正态的极值近似和密度积分独立对照。[DSR 作者原稿](https://davidhbailey.com/dhbpapers/deflated-sharpe.pdf)",
                _table(
                    [
                        "独立试验数",
                        "极值近似",
                        "密度积分",
                        "近似绝对误差",
                        "积分误差估计",
                    ],
                    max_rows,
                ),
                f"确定性小面板上，样本 Sharpe 与 60 位 Decimal 基准的绝对差为 {b['sharpe_abs_error_decimal']:.2e}。"
                f"20 个划分同标量穷举的最大 logit 差为 {b['max_logit_error']:.2e}，PBO 差为 {b['pbo_abs_error']:.2e}。"
                "计算采用 float64。有限样本误差、论文的渐近近似误差和浮点误差具有不同来源。",
                f"九个手工报价事件同十进制逐笔比较，退出时点差异数为 {numeric['end_mismatches']}，"
                f"单位净收益最大绝对差为 {numeric['max_net_error_decimal']:.2e}。对称 logistic 样本同一维驻点求根的"
                f"斜率差为 {numeric['slope_error']:.2e}。五组留二的全部组合对显式区间枚举的训练索引差异数为 "
                f"{numeric['purged_index_differences']}，路径中“划分、组”配对的集合差异数为 {numeric['path_incidence_differences']}。",
                "## 复算",
                "本报告由同目录的 results.json 生成。根目录 README 提供运行命令、五篇文献、方法推导及复杂度表。"
                "逐路径记录含选择结果、实际时间边界和所有档案路径 SR，可按相同路径编号重算配对差异。",
            ]
        )
        + "\n"
    )
