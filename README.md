# 基于动态领先滞后网络的 A 股 Alpha 因子挖掘与有效性研究

[研究报告](report.html) · [基础因子定义](NETWORK.md) · [Signature 网络](SIGNATURE.md) · [消融实验](PEER.md) · [交易成本检验](OPTIMIZATION.md)

**领先股的走势能否提供超出个股自身反转、动量和波动率的信息？** 本项目以沪深 300 和中证 500 历史成分股为样本，构建日频有向网络，比较保留、移除及打乱股票连接后对未来收益的排序能力。

## 主要结果

2023–2025 年每个股票池包含 709 个信号日。收盘后生成信号，从次日开盘起计算未来收益。表中 RankIC 为逐日截面 Spearman 相关系数的均值。

| 因子 | 股票池 | 预测期 | RankIC | 对照与解释 |
|---|---|---|---:|---|
| [网络相对波动偏离](artifacts/network/single_comparisons.csv) | 中证 500 | 五日 | 0.0417 | 去掉领先股后达到 0.0479，主要预测信息来自个股低波动 |
| [反向图 PageRank](artifacts/network/summary.csv) | 沪深 300 | 五日 | −0.0118 | 连续三年为负，IC 均值检验校正 p = 0.0076，控制传统暴露后回归未通过校正 |
| [双向净传导](artifacts/network/signature/net_summary.csv) | 沪深 300 | 一日 | 0.0090 | 控制传统暴露后回归 t = 3.59，相对随机图的差异未通过联合校正 |
| [时点对齐的双向净传导](artifacts/network/peer/aligned_summary.csv) | 沪深 300 | 一日 | 0.0070 | 高于节点置换均值 0.0002，未显著超过原始净传导 |

在[一日反转的配对消融](PEER.md)中，沪深 300 加入时点对齐的净传导后，RankIC 从 0.00576 提升至 0.00797。与无向图的差异未达到显著水平，中证 500 未复现显著增量。历史评估期曾用于多轮探索，这些结果仍需独立样本验证。

## 研究设计

- **多阶网络**　对过去 60 日市场和行业去均值后的收益计算 1–3 阶双向滞后相关差，构建稀疏加权有向图。检验收益传导、相对偏离、网络中心性等 5 类 15 个基础因子。
- **Signature 网络**　比较两个方向滞后一期相关系数的绝对值，保留较强方向的符号，分别汇总入边和出边信息。两类网络的估计窗口及边权定义详见各自的方法文档。
- **对照实验**　比较随机、静态和无向网络，开展行业与市值中性化、分层收益、因子衰减和 Fama–MacBeth 回归，采用 Newey–West 标准误与 Holm 校正。各实验的校正范围单独披露。
- **扩展检验**　比较[中心性与反转变体](artifacts/network/variants.csv)、[关联股与波动传导](PEER.md)，另用[交易费用与换股约束](OPTIMIZATION.md)检验交易表现。组合收益与因子预测力分别报告。

## 运行

使用 Python 3.11 和 CPU 即可运行。在项目根目录创建环境并安装依赖。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B run.py --start report
```

仓库包含用于重建报告的逐日统计和汇总表。上述命令会运行测试并生成 `report.html`，无需原始行情。将文件下载到本地后可直接用浏览器打开。

| 命令（使用已安装依赖的 Python） | 作用 |
|---|---|
| `python -B run.py --start report` | 运行测试并离线重建报告 |
| `python -B release.py` | 核对统计及文档链接，在临时目录解压并复现报告，生成 `LeadLagAlpha.zip` |
| `python -B run.py` | 使用下列行情与行业数据从头重算全部实验 |

原始行情、全量特征、逐股分数和交易账本不随仓库分发。具备完整前序输入时，可用 `python -B run.py --start 模块名` 从指定步骤继续。模块按下表顺序执行。

## 输入约定

- `data/hs300_zz500_2018_2025/` 为日频数据目录。交易日历为 `qlib/calendars/day.txt`，`status.json` 记录 stocks 和 rows。每个 `csv/sh600000.csv` 类文件提供 date、symbol、复权 open/close/high/low/vwap/volume、turn、tradestatus、is_st、float_cap_proxy。对应的 `raw/sh.600000_raw.csv` 提供 date、code、未复权 open、preclose。价格指数为 `metadata/sh.000300.csv` 与 `metadata/sh.000905.csv` 的 date 和 close。
- `membership_intervals.csv` 以 index、code、start、end、snapshot_query_date 定义成分的闭区间。按查询日期之后才生效的周度记录还原，存在周内调样误差。5 次中证500快照只返回 499 只，保留实际记录。共 1,377 只历史股票、2,515,411 行个股行情，覆盖 2018–2025 年，另含 2017 年 10 月起的预热期。
- `data/industry/industry_YYYY-12-31.csv` 为 2017–2024 年共八期年末历史查询，使用上年末行业，全年冻结，更新日不得晚于查询日。缺失归入未分类桶。行业覆盖率按成分股日计算，沪深300为 99.75%，中证500为 99.82%。可选的 `fetch_industry.py` 依赖 baostock==0.9.4，只补缺少的快照。主流程不发起网络请求。

## 代码入口

| 模块 | 任务 |
|---|---|
| [data](leadlag/data.py) | 对齐交易日历、历史成分、行业和行情 |
| [network](leadlag/network.py) | 计算四种网络及原始因子，核对中心性 |
| [network_eval](leadlag/network_eval.py) | 滚动合成、正交化、分层、衰减和统计检验 |
| [network_book](leadlag/network_book.py) | 按分数选股并独立核对账本 |
| [network_overlap](leadlag/network_overlap.py) | 匹配覆盖股票，检验领先股收益和新增三项各自的贡献 |
| [network_variants](leadlag/network_variants.py) | 对照检验中心性与反转组合、放量传导及中心性平滑 |
| [network_single](leadlag/network_single.py) | 在有向图上筛选单指标差值，冻结公式并核对无领先股与置换网络对照 |
| [signature](leadlag/signature.py) | 基于有序滞后相关构图并分五种收益时点检验 |
| [signature_check](leadlag/signature_check.py) | 双向净传导、联合多重检验及次日开盘成本模拟 |
| [signature_opt](leadlag/signature_opt.py) | 比较七种净传导分数，分期选择分数和换股上限 |
| [signature_placebo](leadlag/signature_placebo.py) | 99 组随机图、同池等权、建仓日敏感性及分年收益 |
| [peer](leadlag/peer.py) | 四类有向图上的邻居特征与上下游差值 |
| [spillover](leadlag/spillover.py) | 日内与隔夜的传出、接收强度和时序错位对照 |
| [aligned](leadlag/aligned.py) | 用已实现的开盘到开盘收益估计有向边 |
| [correction](leadlag/correction.py) | 对个股反转做网络修正及配对消融 |
| [report](leadlag/report.py) | 从汇总表重建离线报告 |
