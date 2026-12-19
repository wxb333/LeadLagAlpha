"""A standalone factor research report, generated from shareable summaries."""
import pandas as pd
from . import TITLE
from .data import ROOT
from .network import OUT, POOLS, KINDS, FACTORS
from .network_eval import PORTFOLIOS, SCORES
from .network_single import METRICS
from .signature import OUT_SIG, NAMES as SIGNATURE_NAMES, LABELS as TIMING
from .signature_opt import DEST, NAMES as OPT_NAMES

NAMES = dict(zip(FACTORS,["1 日传导","5 日传导","量比增强","1 日收益差","5 日收益差","20 日收益差",
                         "出度中心性","加权出强度","反向 PageRank","邻居重合率","权重相似度","持续关系收益",
                         "信息接收强度","入边集中度","净影响力"],strict=True))
NAMES.update(dynamic="滚动 IC", equal="方向等权",max_icir="最大 ICIR",orthogonal="正交后滚动 IC",
             static="静态网络",random="随机置换",undirected="无向相关",reversal="个股反转")
POOL = dict(hs300="沪深300",zz500="中证500")
COLORS = ["#b55626","#007367","#415eaa","#885389"]


def table(head,rows):
    header = "".join(f"<th>{c}</th>" for c in head)
    body = "".join("<tr>"+"".join(f"<td>{c}</td>" for c in row)+"</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def chart(decay):
    lo = min(-.01,decay[PORTFOLIOS].min().min()-.002)
    hi = max(.01,decay[PORTFOLIOS].max().max()+.002)
    y = lambda v: 242-220*(v-lo)/(hi-lo)
    x = lambda i: 85+i*149
    svg = ['<div class="scroll"><svg viewBox="0 0 872 282" role="img" aria-label="复合因子各持有期 Rank IC">']
    for tick in (lo,0,hi):
        svg.append(f'<path d="M70 {y(tick)}H855" stroke="#bbc9cd"/><text x="0" y="{y(tick)+5}">{tick:.4f}</text>')
    for i,h in enumerate(decay.index):
        svg.append(f'<text x="{x(i)}" y="271" text-anchor="middle">{h} 日</text>')
    for k,c in zip(PORTFOLIOS,COLORS):
        pts = " ".join(f"{x(i)},{y(v)}" for i,v in enumerate(decay[k]))
        svg.append(f'<polyline points="{pts}" stroke="{c}" stroke-width="2.5" fill="none"/>')
        for i,v in enumerate(decay[k]):
            svg.append(f'<circle cx="{x(i)}" cy="{y(v)}" r="4" fill="{c}"><title>{NAMES[k]} {v:.5f}</title></circle>')
    return "".join(svg)+'</svg></div>'


def single_section(p):
    data = pd.read_csv(OUT/"single_summary.csv")
    comparisons = pd.read_csv(OUT/"single_comparisons.csv")
    scores,checks = [],[]
    subset = data[data.pool==p]
    for row in subset.to_dict("records"):
        key = row["signal"]
        family,metric,n = key.split("_")
        gradient = family=="gradient"
        label = ("跟随股减领先股" if gradient else "个股减领先股") if row["sign"]<0 else (
            "领先股减跟随股" if gradient else "领先股减个股")
        name = f"{n} 日{METRICS[metric]} · {label}"
        scores.append([name,*[f"{row[k]:.5f}" for k in ("train_ic","2023","2024","2025","ic")],
                       f"{row['nw4_t']:.2f}",f"{row['holm_p']:.4g}",f"{row['reg_holm_p']:.4g}"])
        for c in comparisons[(comparisons.pool==p)&(comparisons.signal==key)].itertuples():
            ref = dict(gap5="原五日收益差",shuffled="打乱网络",
                       no_leader="仅跟随股" if gradient else "仅个股")[c.reference]
            checks.append([name,ref,f"{c.baseline:.5f}",f"{c.delta:+.5f}",
                           f"[{c.low:+.5f}, {c.high:+.5f}]",f"{c.holm_p:.4f}"])
    note = ""
    if p=="zz500":
        factor = subset[subset.signal=="gap_abs_20"].iloc[0]
        own = comparisons[(comparisons.pool==p)&(comparisons.signal==factor.signal)&
                          (comparisons.reference=="no_leader")].iloc[0]
        note = f"""<p><strong>领先股与个股的 20 日平均绝对收益差</strong>在中证 500 的五日 RankIC 为 {factor.ic:.4f}。按日对最近 20 个交易日的绝对收益取均值，在行业内去均值后，计算领先股加权值与目标股之差，再做行业和规模中性化。去掉领先股后 IC 为 {own.baseline:.4f}，网络版低 {abs(own.delta):.4f}，配对检验校正 p = {own.holm_p:.4f}。低波动暴露可以解释较强的排序表现，尚无网络增益证据。</p>"""
    return ("""<h3>动态网络单因子筛选</h3>
    <p>每个股票池比较两类有向网络差值。每类在 2020–2022 年的 24 个单指标公式中，限定年度 IC 同号，按全期平均 IC 绝对值选一项并固定方向。后续三年使用相同规则，历史区间已用于其他研究。</p>"""
    + note + table(["指标与方向","开发期","2023","2024","2025","三年 IC","NW t","IC 校正 p","回归校正 p"],scores)
    + """<p>下表用同日配对检验区分单因子的排序能力与领先关系本身的增量。打乱网络一列使用每日五次随机置换后的平均 IC。</p>"""
    + table(["单因子","对照","对照 IC","IC 差","95% 区间","校正 p"],checks))


def optimization(p):
    def read(name):
        data = pd.read_csv(DEST/(name+".csv"))
        return data[data.pool==p]
    book = read("book")
    chosen = book[book.chosen & (book.scenario=="normal")].iloc[0]
    cap = int(chosen.limit)
    frame = book.set_index(["signal","limit","scenario"])
    base = frame.loc[("base",30,"normal")]
    stats = read("stats")
    one = stats[stats.horizon==1].set_index("signal")
    five = stats[stats.horizon==5].set_index("signal")
    screen = pd.read_csv(DEST/"signal_screen.csv").set_index("signal")
    placebo,years,starts = read("placebo"),read("years"),read("starts")
    equal = placebo.loc[placebo.signal=="equal","cagr"].item()
    h = f"""<h3 id="opt-{p}">双向净传导 · 分数与交易成本</h3>
    <p>2020–2022 年按两池平均一日 IC 选择{OPT_NAMES[chosen.signal]}，再按扣费后平均年化收益率差，选择每日最多主动替换 {cap} 只目标股票。持有 30 只，退出股票池等被动替换另计。以下为 2023–2025 年的历史模拟。</p>
    <div class="metrics"><div>冻结规则 · 扣费年化<b>{chosen.cagr:.2%}</b></div>
    <div>对应价格指数年化<b>{chosen.index_cagr:.2%}</b></div>
    <div>日均单边换手<b>{chosen.turnover:.2%}</b></div></div>
    <p>原始净传导每日重新选前 30 名时，单边换手为 {base.turnover:.2%}。每日等权持有全体合格股票并计费的年化收益为 {equal:.2%}。净值图以 1 为初值。</p>"""
    nav = read("nav")
    nav = nav[nav.scenario=="normal"]
    selected = nav[nav.chosen]
    lines = [("冻结规则",selected.nav),("原始分数限换股",nav[(nav.signal=="base")&(nav.limit==cap)].nav),
             ("价格指数",selected.benchmark),("原始分数不限换股",nav[(nav.signal=="base")&(nav.limit==30)].nav)]
    low=min(x.min() for _,x in lines)-.04
    high=max(x.max() for _,x in lines)+.04
    height=lambda x: 228-202*(x-low)/(high-low)
    left=lambda i: 61+770*i/(len(selected)-1)
    h+="".join(f'<span style="color:{c}">● {label}　</span>' for (label,x),c in zip(lines,COLORS))
    h+='<div class="scroll"><svg viewBox="0 0 860 270" role="img" aria-label="净传导组合及基准净值">'
    for v in [low,1.,high]:
        h+=f'<path d="M60 {height(v)}H831" stroke="#cdd7db"/><text x="7" y="{height(v)+5}">{v:.2f}</text>'
    for i,d in enumerate(selected.date):
        if i==0 or d[:4]!=selected.date.iloc[i-1][:4]:
            h+=f'<text x="{left(i)}" y="253">{d[:4]}</text>'
    for (label,x),c in zip(lines,COLORS):
        pts=" ".join(f"{left(j):.1f},{height(v):.2f}" for j,v in enumerate(x))
        h+=f'<polyline stroke="{c}" fill="none" stroke-width="1.8" points="{pts}"><title>{label}</title></polyline>'
    h+="</svg></div>"
    h+=table(["信号","每日替换上限","单边换手","零费年化","扣费年化","双倍费用年化","年化差 pp","信息比率","最大回撤"],
      [[OPT_NAMES[r.signal],"不限" if r.limit==30 else str(r.limit),f"{r.turnover:.2%}",
        f"{frame.loc[(r.signal,r.limit,'free'),'cagr']:.2%}",f"{r.cagr:.2%}",
        f"{frame.loc[(r.signal,r.limit,'double'),'cagr']:.2%}",f"{100*r.excess_cagr:+.2f}",
        f"{r.ir:.2f}",f"{r.drawdown:.2%}"] for r in book[book.scenario=="normal"].itertuples()])
    checks=[]
    for k in ("base","smooth5"):
        actual = frame.loc[(k,cap,"normal")].cagr
        sims = placebo[(placebo.signal==k)&(placebo.rep>0)].cagr
        shifts = starts[starts.signal==k].cagr
        checks.append([OPT_NAMES[k],f"{actual:.2%}",f"{sims.mean():.2%}",f"{sims.max():.2%}",
                       f"{(sims<actual).sum()} / {len(sims)}",f"{shifts.min():.2%} 至 {shifts.max():.2%}"])
    h+=table(["同一换股上限","真实图年化","重排图均值","重排图最高","胜出次数","年初入场延迟 0–4 日"],checks)
    h+=f"""<p>每天重排网络的股票身份并重新计算分数，保持交易规则和费用不变。胜出次数只描述这 99 条模拟路径。历史区间已经反复研究，仍需新数据验证。</p>
    <details><summary>因子筛选、边稳定性与逐年收益</summary>
    <p>当日入边中，有 {one.keep5.iloc[0]:.1%} 在五个交易日前方向及符号相同，二十日前为 {one.keep20.iloc[0]:.1%}。开发期 IC 是两池均值。下列评估期 IC 为本池结果，比较的是一日信号相对原始净传导的差异。</p>"""
    h+=table(["方法","开发期 IC","一日 IC","五日 IC","一日差值","差值校正 p"],
        [[label,f"{screen.loc[k,'mean_ic']:.5f}",f"{one.loc[k,'ic']:.5f}",f"{five.loc[k,'ic']:.5f}",
          "—" if k=="base" else f"{one.loc[k,'delta']:+.5f}",
          "—" if k=="base" else f"{one.loc[k,'delta_holm']:.4f}"] for k,label in OPT_NAMES.items()])
    h+=table(["年度","组合","扣费收益","指数收益","差值 pp"],
        [[r.year,OPT_NAMES.get(r.signal,"合格股票等权"),f"{r.net:.2%}",f"{r.benchmark:.2%}",f"{100*r.difference:+.2f}"]
         for r in years.sort_values(["year","signal"]).itertuples()])
    return h+"</details>"


def signature_section(p):
    def read(name):
        data = pd.read_csv(OUT_SIG/(name+".csv"))
        return data[data.pool==p]
    stat = read("summary").set_index(["signal","label"])
    net = read("net_summary").set_index("label")
    pairs = read("comparisons")
    book = read("book").set_index(["signal","scenario"])
    top = stat.loc[("sig10","open1")]
    raw = pd.read_csv(OUT_SIG/f"{p}_daily.csv",parse_dates=["date"])
    avg = raw[raw.date.dt.year>=2023].groupby("label").paper_raw.mean()
    rows = [["原始传导 10%",*[f"{avg[k]:.5f}" for k in TIMING]]]
    rows += [[name,*[f"{stat.loc[(key,l),'ic']:.5f}" for l in TIMING]]
             for key,name in SIGNATURE_NAMES.items()]
    rows.append(["双向净传导（探索）",*[f"{net.loc[l,'ic']:.5f}" for l in TIMING]])
    h = f"""<h3 id="sig-{p}">Signature 动态领先滞后网络</h3>
    <p>对 60 日收益窗口内两个方向的滞后一期相关性比较绝对值，保留较强方向和原符号，再按绝对强度筛选入边。主信号聚合领先股当日收益，保留最强的 10%。下表按 709 个信号日计算平均 RankIC。原始传导未中性化，其他主实验分数均已做行业及市值中性化。</p>
    <p>次日开盘至再下一次开盘，10% 传导信号的 2023、2024、2025 年 RankIC 分别为 {top['2023']:.5f}、{top['2024']:.5f}、{top['2025']:.5f}。RankIC 均值校正 p = {top.holm_p:.4g}，传统暴露控制后回归 t = {top.beta_t:.2f}，回归校正 p = {top.holm_beta_p:.4g}。两类检验各对 110 项做 Holm 校正。</p>"""
    h += table(["信号","收盘至收盘","隔夜","次日日内","开盘起 1 日","开盘起 5 日"],rows)
    n = net.loc["open1"]
    h += f"""<p><strong>双向净传导</strong>将标准化后的正向传导分数减去反向分数，原始计算不包含目标股自身收益项。开盘起一日的三个年度 RankIC 分别为 {n['2023']:.5f}、{n['2024']:.5f}、{n['2025']:.5f}。全期为 {n.ic:.5f}，随机重排为 {n.ic-n.vs_random:.5f}。</p>
    <p>将追加实验并入主实验后，平均 RankIC 和控制风格后的回归各做 120 项 Holm 校正，p 值分别为 {n.ic_joint:.4f} 和 {n.beta_joint:.4f}。与重排图的配对差异按 290 项校正，p = {n.vs_random_joint:.4f}。这些结果来自已分析过的历史样本，仍需新数据验证。</p>"""
    h += """<p>收盘至收盘及隔夜收益用于诊断，收盘后生成的信号无法按当日收盘价成交。双向净传导是观察正反向结果后追加的实验。相对波动偏离包含目标股自身的低波动项。</p>
    <details><summary>哪些信息来自网络？</summary>"""
    refs = dict(perm_sig10="重排节点",rev_sig10="反向边",legacy="旧版面积分数",
                no_sign="忽略边权符号",plain="不比较双向强度",frozen="前日冻结图",
                perm_gap="重排节点",rev_gap="反向边",own_risk="仅个股低波动")
    subset = pairs[((pairs.signal=="sig10")&(pairs.label=="open1"))|
                   ((pairs.signal=="gap")&(pairs.label=="open5"))]
    h += table(["候选","对照","对照 IC","IC 差","差值 95% 区间","校正 p"],
       [["传导 1 日" if r.signal=="sig10" else "偏离 5 日",refs[r.reference],
         f"{r.baseline:.5f}",f"{r.delta:+.5f}",f"[{r.low:+.5f}, {r.high:+.5f}]",f"{r.holm_p:.4g}"]
        for r in subset.itertuples()])
    h += """<p>正反向边比较使用筛选后矩阵的转置。重排节点取五次独立置换的平均 IC。配对比较在 270 项中校正。</p></details>
    <details><summary>一日信号的成本检验</summary><p>每个信号日选前 30 只股票，次日开盘等权调仓。按原有费用和成交限制模拟，和下文五日持仓的错峰组合分别核算。</p>"""
    h += table(["信号","无费用年化","扣费年化","指数年化","扣费年化差 pp","日均单边换手"],
       [[label,f"{book.loc[(k,'free'),'cagr']:.2%}",f"{r.cagr:.2%}",f"{r.index_cagr:.2%}",
         f"{r.excess_cagr*100:+.2f}",f"{r.turnover:.1%}"]
        for k,label in (("sig10","传导 10%"),("net_flow","双向净传导"))
        for r in [book.loc[(k,"normal")]]])
    return h+"</details>"+optimization(p)


def peer_section(pool):
    def read(prefix):
        frame = pd.read_csv(OUT/"peer"/(prefix+"summary.csv"))
        return frame.loc[frame.pool==pool]
    names = {"daily.down.ret5":"跟随股五日反转","absolute.net.day5":"波动网络日内收益差",
             "day_night.net.turn20":"日内至隔夜换手率差","day_night.return.out":"日内至隔夜传出强度（负向）",
             "night_day.return.in":"隔夜至日内接收强度","close.top":"开盘时点对齐的净传导",
             "original":"原始网络","aligned":"时点对齐网络"}
    h = f"""<h3 id="peer-{pool}">网络信息能否提高 RankIC？</h3>
    <p>2020–2022 年筛选，2023–2025 年每池 709 日历史评估。前四行为五日目标，最后一行为一日目标。
    传出或接收强度与错开时间的网络比较，其余与每日 20 组随机置换的均值比较。校正 p 检验的是配对差值。</p>"""
    rows = []
    for prefix in ("","strength_","aligned_"):
        for r in read(prefix).itertuples():
            shifted = prefix=="strength_"
            ref = r.shifted if shifted else r.shuffle
            p = r.vs_shift_holm if shifted else r.vs_random_holm
            rows.append([names.get(r.key,r.key),f"{r.ic_2023:.5f}",f"{r.ic_2024:.5f}",
                         f"{r.ic_2025:.5f}",f"{r.ic:.5f}",f"{ref:.5f}",f"{r.ic-ref:+.5f}",
                         f"{p:.4f}",f"{r.beta_t:.2f}"])
    h += table(["网络因子","2023","2024","2025","RankIC","对照","差值","校正 p","回归 t"],rows)
    h += """<p>事后探索。在个股一日反转上加 0.25 倍标准化双向净传导。比较同一批股票上去除网络、打乱节点和消除边方向的结果。各类比较在两池、两张图共四项内校正。混合分数的 IC 包含个股反转的贡献。</p>"""
    h += table(["网络","仅反转","加入网络","增量","增量 95% 区间","校正 p","打乱节点","去掉方向","对无向校正 p"],
        [[names[r.key],f"{r.own:.5f}",f"{r.ic:.5f}",f"{r.delta:+.5f}",
          f"[{r.delta_lo:+.5f}, {r.delta_hi:+.5f}]",f"{r.delta_holm:.4f}",
          f"{r.random:.5f}",f"{r.symmetric:.5f}",f"{r.vs_symmetric_holm:.4f}"]
         for r in read("correction_").itertuples()])
    return h


def section(p):
    def frame(name,index):
        d = pd.read_csv(OUT/(name+".csv"))
        return d[d.pool==p].drop(columns="pool").set_index(index)
    s = frame("summary","signal")
    f = frame("fmb","signal")
    dec = frame("decay","horizon")
    groups = frame("quintiles","signal")
    comp = frame("comparisons",["signal","reference"])
    matched = frame("overlap","signal")
    perf = frame("performance",["scenario","model"])
    sheets = frame("sleeves","model")
    best = s.loc[FACTORS,"ic"].idxmax()
    d = s.loc["dynamic"]
    graph = pd.read_csv(OUT/f"{p}_graphs.csv")
    coverage = graph[graph.date>="2023"].groupby("graph").coverage.mean()
    html = f"""<section id="{p}"><h2>{POOL[p]} · {int(d.days)} 个信号日</h2>
    <div class="metrics"><div>原 15 项最高 · {NAMES[best]}<b>{s.loc[best,"ic"]:.4f}</b></div>
    <div>滚动 IC 加权 · Rank IC<b>{d.ic:.4f}</b></div>
    <div>滚动 IC 加权 · 年化 ICIR<b>{d.annual_hac:.2f}</b></div></div>
    <p>单因子按 {len(FACTORS)} 个候选原方向的五日平均 Rank IC 取最大值，含事后筛选。年化 ICIR 使用 Newey–West 四阶长期方差。</p>
    <h3>哪类因子值得保留？</h3>"""
    if p == "hs300":
        central = s.loc["leader_rank"]
        html += f"""<p><strong>中心性越高，后续收益排名越低。</strong> 沪深300 反向 PageRank 因子的年度 IC 分别为 {central['2023']:.4f}、{central['2024']:.4f}、{central['2025']:.4f}。全期 IC 的 Holm 校正 p 值为 {central.holm_p:.4f}。控制传统因子后的回归校正 p 值为 {f.loc['leader_rank','holm_p']:.3f}，独立预测能力仍待验证。</p>"""
    html += table(["因子","Rank IC","正交后 IC","年化 ICIR","五日更替率","高减低","IC 校正 p","回归 t","回归校正 p"],
                  [[NAMES[k],f"{r.ic:.5f}",f"{r.pure_ic:.5f}",f"{r.annual_hac:.2f}",f"{r.top20_turn5:.1%}",
                    f"{groups.loc[k,'spread']:.3%}",f"{r.holm_p:.4f}",f"{f.loc[k,'nw4_t']:.2f}",f"{f.loc[k,'holm_p']:.3f}"]
                   for k,r in s.loc[FACTORS].iterrows()])
    change = matched.loc["full"]
    if abs(change.ic-d.ic)>1e-10:
        raise ValueError("Unmatched dynamic IC")
    html += f"""<h3>新增的三个因子能改善排序吗？</h3>
    <p>信息接收强度是原始入边得分之和。入边集中度是归一化入边权重的平方和，越高表示越依赖少数领先股，无入边时取零。净影响力是原始出边总分减去原始入边总分。</p>
    <p>在同一批股票和日期上，滚动 IC 加权组合从 12 个因子扩展到 15 个因子，Rank IC 从 {change.reference_ic:.5f} 变为 {change.ic:.5f}，差值为 {change.delta:+.5f}，95% 区间为 [{change.low:+.5f}, {change.high:+.5f}]，配对检验未校正 p = {change.p:.3f}。</p>"""
    html += """<p>正交后 IC 使用去除行业、规模、反转、动量、波动和流动性暴露后的分数。更替率比较间隔五个评估信号日的前 20% 名单（跨年间隔可能更长），未计权重漂移。回归 t 值来自逐信号 Fama–MacBeth 回归。</p>
    <h3>三种合成与正交检验</h3>"""
    html += table(["方法","2023","2024","2025","全期 IC","日 ICIR","年化 ICIR","回归 t"],
        [[NAMES[k],*[f"{r[y]:.5f}" for y in ("2023","2024","2025","ic")],f"{r.icir:.3f}",
          f"{r.annual_hac:.2f}",f"{f.loc[k,'nw4_t']:.2f}"] for k,r in s.loc[PORTFOLIOS].iterrows()])
    html += '<h3>持有期与预测力</h3>'+ "".join(f'<span style="color:{c}">● {NAMES[k]}　</span>' for k,c in zip(PORTFOLIOS,COLORS))
    html += chart(dec)
    html += f"<p>横轴为离散持有期，纵轴为日均 Rank IC。只使用全部端点都可观测的股票日，共 {int(dec.days.iloc[0])} 日，与五日主表的样本不同。</p>"
    html += "<details><summary>五分组毛收益与因子衰减明细</summary>"
    html += table(["信号","低分组","第 2 组","第 3 组","第 4 组","高分组","高减低"],
                  [[NAMES[k],*[f"{v:.3%}" for v in groups.loc[k]]] for k in SCORES])
    html += table(["信号",*[f"{h} 日" for h in dec.index]],
                  [[NAMES[k],*[f"{v:.5f}" for v in dec[k]]] for k in SCORES])+"</details>"
    html += "<h3>有向网络能提供独立信息吗？</h3>"
    html += table(["同日配对","Rank IC 差","95% 区间","NW t","Holm p"],
                  [[NAMES[a]+" − "+NAMES[b],f"{r.delta:+.5f}",f"[{r.low:+.5f}, {r.high:+.5f}]",
                    f"{r.nw4_t:.2f}",f"{r.holm_p:.3f}"] for (a,b),r in comp.iterrows()])
    m,r = matched.loc["dynamic"],matched.loc["gap5"]
    html += f"""<p>动态与静态图有入边的比例分别为 {coverage.dynamic:.1%}、{coverage.static:.1%}。只看两图都有来源的目标股，日均 {m.avg_stocks:.0f} 只，IC 分别为 {m.ic:.5f} 和 {m.reference_ic:.5f}。去掉领先股信息，五日收益差的 IC 从 {r.ic:.5f} 变为纯反转的 {r.reference_ic:.5f}，配对差异的未校正 p 值为 {r.p:.3f}。</p>
    <details><summary>经济有效性 · 按因子分数直接选股</summary>
    <p>五个错峰子组合各自等权持有前 30 名，次日开盘执行，持有五个交易日。年化收益率差按组合与价格指数复合年化收益率相减。</p>"""
    turnover = sheets[sheets.scenario=="normal"].groupby(level=0).turnover.mean()
    html += table(["分数","三年净收益","年化收益","年化差 pp","信息比率","最大回撤","年换手","零费累计","双倍累计"],
                  [[NAMES[k],f"{r.net:.2%}",f"{r.cagr:.2%}",f"{100*r.excess_cagr:+.2f}",f"{r.ir:.2f}",
                    f"{r.drawdown:.2%}",f"{turnover[k]:.1f}×",
                    f"{perf.loc[('free',k),'net']:.2%}",f"{perf.loc[('double',k),'net']:.2%}"]
                   for k,r in perf.loc["normal"].iterrows()])
    html += "</details>"+peer_section(p)+signature_section(p)+single_section(p)
    v = frame("variants",["signal","reference"])
    beta = frame("variant_slopes","signal")
    labels = dict(NAMES,blend="低中心性＋反转",periphery="边缘股加权反转",
                  low_rank="低中心性",burst="放量传导",smooth="20 日低中心性")
    turnover = frame("variants_daily","date").loc["2023":,["turn5_low_rank","turn5_smooth"]].mean()
    html += """<h3>改进实验 · 网络信息何时有用？</h3>
    <p>边缘股加权按中心性排名给反转信号约 0.5 到 1.5 倍的权重。等权合成直接取低中心性与反转的均值。放量传导只计入量比达到 1.5 的来源股，保留原边权。</p>
    <p>下表比较同一股票池、同一信号日的五日 Rank IC。差值为候选减去参照。早期列为 2020–2022 年差值，其余统计对应 2023–2025 年。历史数据已经用于研究，结果仅供探索。</p>"""
    html += table(["候选","参照","早期差值","候选 IC","参照 IC","差值","95% 区间","Holm p"],
        [[labels[a],labels[b],f"{r.early_delta:+.5f}",f"{r.ic:.5f}",f"{r.baseline:.5f}",
          f"{r.delta:+.5f}",f"[{r.low:+.5f}, {r.high:+.5f}]",f"{r.holm_p:.4f}"]
          for (a,b),r in v.iterrows()])
    html += f"""<p>将低中心性按股票取最近 20 个交易日的可用均值并重新中性化。高分前 20% 名单与五个交易日前相比，平均更替率从 {turnover.turn5_low_rank:.2%} 变为 {turnover.turn5_smooth:.2%}。该指标不等于实际成交换手率。</p>
    <details><summary>控制已有信号后还有增量吗？</summary>
    <p>在行业和传统风格控制项以外，边缘股加权同时控制反转与中心性，等权合成控制反转，放量传导控制原一日传导与量比增强传导，平滑版本控制当日低中心性。回归斜率按一倍截面标准差计。</p>"""
    html += table(["候选","平均回归系数","NW t","Holm p"],
        [[labels[k],f"{r.beta:.6f}",f"{r.nw4_t:.2f}",f"{r.holm_p:.4f}"] for k,r in beta.iterrows()])
    return html+"</details></section>"


def generate():
    html = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>@title</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1100px;padding:3%;background:#f2f5f5;color:#193443;font:15px/1.75 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header,section{padding:3.8%;border-radius:14px;background:white;margin:0 0 22px}
header{background:#133746;color:#fff}header p{color:#deebef}a,small{color:#91e1cd;text-decoration:none}h1{line-height:1.45;font-size:clamp(23px,3vw,34px)}
h2{margin-top:0}h3{margin:28px 0 10px}p{color:#455f6c}.metrics{display:flex;flex-wrap:wrap;gap:12px}.metrics div{padding:16px;background:#eaf5f2;flex:1 1 200px;color:#176454;border-radius:10px}
b{display:block;font-size:25px}.scroll{overflow:auto}svg{width:100%;min-width:620px;fill:#496471;font-size:14px}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap}
td,th{padding:8px 9px;border-bottom:1px solid #dfe6e9;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#eef3f5}tr:hover{background:#fef6e2}
summary{padding:10px 0;cursor:pointer;color:#006b60;font-weight:bold}details{border-top:1px solid #d6e0e4}
@media print{body{padding:0}section{break-before:page}td,th{padding:4px;font-size:11px}svg,tr{break-inside:avoid}}
</style></head><body><header><small>LEADLAG ALPHA　 /　 A 股日频　 /　 2023–2025</small><h1>@title</h1>
<p>把领先股信息从收益差中拿掉，排序能力还剩多少？比较 5 类 15 个中性化因子、三种合成规则和网络对照，最后用交易费用检验分数能否转化为收益。</p>
<a href="#peer-hs300">沪深300 因子增量</a>　<a href="#peer-zz500">中证500 因子增量</a>　<a href="#opt-hs300">沪深300 限制换股</a>　<a href="#opt-zz500">中证500 限制换股</a>　<a href="#hs300">沪深300</a>　<a href="#zz500">中证500</a>　<a href="#sig-hs300">Signature</a>　<a href="#methods">研究口径</a></header>
@body
<section id="methods"><h2>如何阅读结果</h2>
<p>按历史周度快照恢复股票池，行业取上年末快照。用过去 60 日市场及行业去均值后的收益计算 1、2、3 阶双向滞后相关差。保留每只股票得分最高的至多十条正向入边。信号于收盘后生成，标签从次日开盘起算。</p>
<p>逐日仅取此前已兑现的 252 个五日 IC。等权法按历史符号定向，主方法按历史平均 IC 加权，最大 ICIR 法对协方差矩阵做 25% 对角收缩。对照图沿用滚动 IC 加权。静态图冻结于 2019-12-25。组间收益为重叠五日毛收益。</p>
<p>同日横截面回归的系数用 Newey–West 四阶标准误检验，Holm 校正在各检验表内跨两池进行。滚动样本外结果来自已多次研究的历史行情，没有全新盲测期。</p>
<p>组合模拟按单边 8 bp 摩擦，卖出另计 10 bp，2023-08-28 起为 5 bp。限制涨停买入和跌停卖出，停牌延续估值。价格指数与个股复权口径存在股息差异。开盘成交、连续份额是简化假设，未考虑排队、整手及容量。</p></section></body></html>"""
    html = html.replace("@title",TITLE).replace("@body","".join(section(p) for p in POOLS))
    if html.count("<table>")!=38 or "nan%" in html.lower() or html.count("<polyline")!=16:
        raise ValueError("Incomplete factor report")
    (ROOT/"report.html").write_text(html,encoding="utf-8")
    print("report.html")


if __name__=="__main__":
    generate()
