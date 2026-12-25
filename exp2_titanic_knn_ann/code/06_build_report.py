"""06 生成实验报告：读取 results/ 的全部结果，套模板输出 HTML，再用 Edge 打印成 PDF。

运行：python code/06_build_report.py
产物：report/实验报告.html, <姓名><学号>.pdf（如 王昕宁_实验二报告.pdf）
"""
from __future__ import annotations

import base64
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
REPORT_DIR = ROOT / "report"
REPORT_DIR.mkdir(exist_ok=True)

# 提交前改这里
STUDENT = "王昕宁"
STUDENT_ID = "REDACTED"

def find_browser() -> str | None:
    cands = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for c in cands:
        if Path(c).exists():
            return c
    for name in ("msedge", "chrome", "chromium"):
        p = shutil.which(name)
        if p:
            return p
    return None


EDGE = find_browser()


# ---------------------------------------------------------------------------
# 数据装载
# ---------------------------------------------------------------------------
def load():
    d = {}
    d["audit_tr"] = pd.read_csv(RESULTS / "audit_train.csv")
    d["audit_te"] = pd.read_csv(RESULTS / "audit_test.csv")
    d["summary"] = pd.read_csv(RESULTS / "cleaning_summary.csv")
    d["ablation"] = pd.read_csv(RESULTS / "knn_ablation.csv")
    d["knn"] = pd.read_csv(RESULTS / "knn_results.csv").set_index("k")
    d["ann"] = pd.read_csv(RESULTS / "ann_results.csv").set_index("学习率")
    d["supp"] = pd.read_csv(RESULTS / "ann_supp_lr1.csv").iloc[0]
    d["cmp"] = pd.read_csv(RESULTS / "model_comparison.csv")
    d["cmp_json"] = json.loads((RESULTS / "model_comparison.json").read_text(encoding="utf-8"))
    d["knn_cm"] = json.loads((RESULTS / "knn_confusion.json").read_text(encoding="utf-8"))
    d["ann_cm"] = json.loads((RESULTS / "ann_confusion.json").read_text(encoding="utf-8"))
    d["meta"] = json.loads((RESULTS / "run_meta.json").read_text(encoding="utf-8"))
    d["clean_tr"] = pd.read_csv(RESULTS / "cleaned_train.csv")
    d["clean_te"] = pd.read_csv(RESULTS / "cleaned_test.csv")
    d["timing"] = json.loads((RESULTS / "knn_timing.json").read_text(encoding="utf-8"))
    d["raw_tr"] = pd.read_csv(ROOT / "titanic_student_train_polluted.csv")
    d["raw_te"] = pd.read_csv(ROOT / "titanic_student_test_polluted.csv")
    d["gt"] = pd.read_csv(ROOT / "titanic_teacher_test_ground_truth.csv")
    return d


D = load()


def f4(x) -> str:
    return f"{float(x):.4f}"


def f3(x) -> str:
    return f"{float(x):.3f}"


def pct(x, nd=1) -> str:
    return f"{float(x) * 100:.{nd}f}%"


def sci(x) -> str:
    """1.004e-08 -> 1.0×10⁻⁸"""
    mant, exp = f"{float(x):.1e}".split("e")
    table = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{mant}×10{str(int(exp)).translate(table)}"


def img_b64(name: str) -> str:
    data = (FIGS / f"{name}.png").read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


# ---------------------------------------------------------------------------
# HTML 组件
# ---------------------------------------------------------------------------
class Doc:
    def __init__(self):
        self.parts: list[str] = []
        self.fig_n = 0
        self.tab_n = 0

    def add(self, html: str) -> None:
        self.parts.append(html)

    def h2(self, text: str) -> None:
        self.add(f'<h2>{text}</h2>')

    def h3(self, text: str) -> None:
        self.add(f'<h3>{text}</h3>')

    def p(self, text: str) -> None:
        self.add(f"<p>{text}</p>")

    def figure(self, name: str, caption: str, width: str = "100%") -> None:
        self.fig_n += 1
        self.add(
            f'<figure><img src="{img_b64(name)}" style="width:{width}">'
            f'<figcaption>图 {self.fig_n}　{caption}</figcaption></figure>'
        )

    def table(self, caption: str, headers: list[str], rows: list[list[str]],
              note: str = "", cls: str = "tbl") -> None:
        self.tab_n += 1
        head = "".join(f"<th>{h}</th>" for h in headers)
        body = ""
        for r in rows:
            body += "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
        note_html = f'<div class="tbl-note">{note}</div>' if note else ""
        self.add(
            f'<div class="tbl-wrap"><div class="tbl-cap">表 {self.tab_n}　{caption}</div>'
            f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'
            f"{note_html}</div>"
        )


A = D["audit_tr"].set_index("列名")
B = D["audit_te"].set_index("列名")
KNN = D["knn"]
ANN = D["ann"]
CMP = D["cmp"]
CJ = D["cmp_json"]
SUPP = D["supp"]

# 补充实验（lr=1.0）的震荡起点与末段极差，由结果文件实时计算，避免写死数字
supp_hist = pd.read_csv(RESULTS / "ann_history_supp.csv").sort_values("epoch")
sup_loss = supp_hist["train_loss"].to_numpy()
OSC_EPOCH = int(np.argmax(np.abs(np.diff(sup_loss)) > 0.05) + 1)
LAST500 = sup_loss[-500:]
OSC_MIN, OSC_MAX = float(LAST500.min()), float(LAST500.max())

n_train = len(D["raw_tr"])
n_test = len(D["raw_te"])
pos_train = int(D["raw_tr"]["Survived"].sum())
pos_test = int(D["gt"]["Survived"].sum())
kcm = D["knn_cm"]["confusion"]
k_correct = int(kcm[0][0] + kcm[1][1])
k_fp, k_fn = int(kcm[0][1]), int(kcm[1][0])
miss_tr, miss_te = int(D["raw_tr"].isna().sum().sum()), int(D["raw_te"].isna().sum().sum())
age_min = min(D["clean_tr"]["Age"].min(), D["clean_te"]["Age"].min())
age_max = max(D["clean_tr"]["Age"].max(), D["clean_te"]["Age"].max())
fare_min = min(D["clean_tr"]["Fare"].min(), D["clean_te"]["Fare"].min())
fare_max = max(D["clean_tr"]["Fare"].max(), D["clean_te"]["Fare"].max())


def audit_row(col: str, clean_label: str | None = None) -> list[str]:
    a, b = A.loc[col], B.loc[col]
    detail = []
    for x in (a, b):
        txt = str(x["非法值明细"])
        detail.append(txt if txt != "nan" else "-")
    return [
        col,
        f'{int(a["清洗前缺失"])}／{int(b["清洗前缺失"])}',
        f'{int(a["清洗前非法值"])}：{detail[0]}<br>{int(b["清洗前非法值"])}：{detail[1]}',
        f'{int(a["清洗前取值数"])}→{int(a["清洗后取值数"])}／'
        f'{int(b["清洗前取值数"])}→{int(b["清洗后取值数"])}',
    ]


# ---------------------------------------------------------------------------
# 正文
# ---------------------------------------------------------------------------
doc = Doc()

doc.add(f"""
<div class="cover">
  <div class="course">数据分析方法 · 2026 年秋</div>
  <div class="cover-rule"></div>
  <h1 class="cover-title">实验二　基于 Titanic 数据的<br>KNN 与神经网络存活预测</h1>
  <div class="cover-sub">数据清洗与特征工程 · KNN 参数实验 · numpy 手写神经网络</div>
  <table class="cover-meta">
    <tr><td>姓名</td><td>{STUDENT}</td></tr>
    <tr><td>学号</td><td>{STUDENT_ID}</td></tr>
    <tr><td>课程名称</td><td>数据分析方法</td></tr>
    <tr><td>完成日期</td><td>2026 年 11 月</td></tr>
  </table>
</div>
<div class="page-break"></div>
""")

doc.add(f"""
<div class="abstract">
  <div class="abs-title">摘　要</div>
  <p>训练集 {n_train} 行、测试集 {n_test} 行，两份数据都带着污染：写法不统一（Pclass 有 6／7 种写法、Sex 有 10 种）、
  不可能取值（年龄 −5／150／999，票价 −1／−10／9999，SibSp=99）以及缺失（Age 缺 90／97 行，Cabin 缺 346／341 行）。
  处理顺序是把写法归一、把越界值置为缺失，最后只用训练集统计量填补，得到 16 维特征。KNN 在 k=3／5／7／11 上的测试准确率依次为
  {f4(KNN.loc[3, '测试准确率'])}／{f4(KNN.loc[5, '测试准确率'])}／{f4(KNN.loc[7, '测试准确率'])}／{f4(KNN.loc[11, '测试准确率'])}，
  以 k=7 为最优；446 条样本的预测耗时在 {KNN['预测耗时_ms'].min():.2f}–{KNN['预测耗时_ms'].max():.2f} ms 之间，四个 k 没有可分辨的差别。
  自建的 16-16-8-1 神经网络在 0.1／0.01／0.001／0.0001 四组学习率下的测试准确率为
  {f4(ANN.loc[0.1, '测试准确率'])}／{f4(ANN.loc[0.01, '测试准确率'])}／{f4(ANN.loc[0.001, '测试准确率'])}／{f4(ANN.loc[0.0001, '测试准确率'])}，
  学习率取 0.001 及以下时，3000 轮内几乎没有更新。两模型相比，ANN 在 5 折交叉验证上平均高
  {CJ['cv_fold_diff_mean'] * 100:.1f} 个百分点，但测试集只多对 4 条，McNemar 检验 p={CJ['mcnemar']['p_value']:.2f}，
  这个差距不足以说明谁更好。本文的结论是两者精度在同一水平，选型取决于精度之外的成本：要精度和推理速度选 ANN，
  要少调参、可解释选 KNN。</p>
  <div class="abs-key"><b>关键词：</b>数据清洗；特征工程；KNN；多层感知机；学习率；交叉验证</div>
</div>
""")

# ---------------- 1 ----------------
doc.h2("1　数据与任务")
doc.h3("1.1　数据概况")
doc.p(
    "这份数据是 Titanic 乘客名单的衍生版本，最早由 Kaggle 竞赛公开（Kaggle, 2012），课程在此基础上做了污染处理。"
    f"训练集 {n_train} 行 9 列，标签 Survived 之外还有 Pclass、Sex、Age、SibSp、Parch、Fare、Cabin、Embarked 八个字段；"
    f"测试集 {n_test} 行，只有这八个字段，标签由教师单独提供的 ground truth 文件给出。"
    f"训练集正类 {pos_train} 例（{pct(pos_train / n_train)}），测试集 {pos_test} 例（{pct(pos_test / n_test)}），"
    f"比例几乎一样，两份数据同分布，划分应该也接近分层。测试集没有 ID 列，只能按行号对齐——两边都是 {n_test} 行，行序一致，"
    f"后面所有的评估都用这份对齐，没有再动过。"
)
doc.p(
    f"如果什么都不做、把全部测试样本判成未幸存，准确率是 {pct(CJ['majority_baseline'])}。这个数字是后面所有结果的参照，低于它就没有意义。"
    "任务本身有两件：把两份脏数据洗成能进模型的特征矩阵；在同一份特征上比较 KNN 和自建神经网络的精度与代价。"
    "数据污染又不提供清单，所以第一步不是建模型，而是把每一列的取值逐个清点一遍。"
)

doc.h3("1.2　污染审计")
doc.p(
    "审计的做法很直接：先去掉首尾空格、统一转小写，再看这个值是否落在该列允许的集合里；数值列则核对是否在常识范围内。"
    "结果见表 1 和图 1，问题大致分三类。"
)
doc.p(
    "写法不统一是最好处理的一类。Pclass 本应只有 1、2、3 三个等级，实际混进了 “First”“Third”；"
    "Sex 有 10 种写法，“ male”（前面带空格）、“Male”“MALE”“man”“M” 都在其中；"
    "Embarked 里既有全称 “Southampton”“Cherbourg”，也有小写。这些问题不用删样本，建一张映射表就能还原。"
)
doc.p(
    "第二类是不可能取值。Age 出现 −5、150、999，Fare 出现 −1、−10、9999，SibSp 和 Parch 出现 99 和 20。"
    "负年龄、一万英镑的票价、99 个兄弟姐妹，都不属于“极端但真实”的情形，只能当作录入错误。"
)
doc.p(
    "第三类是缺失。Age 缺 90 行（20.2%），Cabin 缺 346 行（77.8%），测试集另有 2 行 Embarked 为空。"
    "这里有一点容易忽略：缺失和非法值要分开统计。非法值在置为缺失之前并不算缺失，所以 Age 的缺失数在置 NaN 之后从 90 变成了 98。"
)

doc.table(
    "逐列污染审计（训练集／测试集）",
    ["列名", "原始缺失", "非法取值个数：明细", "不同取值数（清洗前→后）"],
    [audit_row(c) for c in ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Cabin", "Embarked"]],
    note="说明：Cabin 的“取值数”指原始舱位字符串个数与清洗后甲板层类别数；Age、Fare 的取值数是不同数值的个数。",
)

doc.figure("fig1_data_audit", "清洗前的缺失数（a）与非法取值数（b）。缺失集中在 Age 与 Cabin，非法值则遍布 7 列。")

# ---------------- 2 ----------------
doc.h2("2　数据处理与特征工程")
doc.h3("2.1　清洗规则")
doc.p(
    "清洗的总顺序是先把写法归一，再校验取值是否越界，越界的统一置为缺失，最后交给一套填补规则。"
    "归一解决大小写、空格、同义词和全称的问题，校验解决 −5、9999 这类物理上不可能的值，置缺失则把“不能用的值”变成同一种状态，"
    "后面的填补只面对一种情况。要处理的问题可以归成三类：写法不统一、越界值（也就是异常值）、缺失；"
    "除此之外还要单独检查行级重复和数据类型。具体规则见表 2。"
)
doc.p(
    "有一个方向是没做的，原因如下：我认为不能用均值或中位数直接替换非法值。原因不在统计量本身，而在于那样做会把“记录错误”和“正常取值”混在一起，"
    "事后无法还原；比如说如果统计量还是在置 NaN 之前算的，那么−5、150、999 这些值会先把中位数带偏。而且如果我强行填补，可能会导致一些极端但是正常的值最终被认定为一个普通值，变成一个人为制造的偏差，从而导致过于自信的伪精度。"
    "所以我选择统一置为缺失、再用训练集的统计量填补，"
    "规则只写一遍，测试集也能原样套用。另一个选择是删掉含非法值的行，但训练集只有 "
    f"{n_train} 行，删掉 20 多行代价太大，最后一行未删（详情见表 5）。"
)

doc.table(
    "清洗规则",
    ["列", "检测到的污染", "处理规则"],
    [
        ["Pclass", "“First”×1、“Third”×2、“0”×1；测试集另有“4”×3", "同义词映射为 1／2／3；“0”“4”判为非法，置缺失后补众数 3"],
        ["Sex", "“Male”“MALE”“ male”“man”“M”“F” 等 10 种写法", "映射到 male／female 两类，全部可还原，无缺失"],
        ["Embarked", "“X”×3、“southampton”“Southampton”、小写 s／c", "全称与小写映射为 S／C／Q；“X”判为未知，置缺失后补众数 S"],
        ["Cabin", "“UNKNOWN”、多舱位字符串（如 “C23 C25 C27”）、缺失 346 行",
         "取第一个舱室首字母作甲板层，只保留 A–G、T；缺失记为 U 类（不填补）"],
        ["Age", "−5×3、150×3、999×2（测试集 7 个）", "限定在 [0, 100]，越界置缺失，按 Pclass×Sex 分组中位数填补"],
        ["Fare", "−1×3、9999×3（测试集 −10×5、9999×1、−1×1）", "限定在 [0, 600]，越界置缺失，按 Pclass 中位数填补"],
        ["SibSp／Parch", "SibSp=20、Parch=99／20（测试集另有 −1）", "SibSp 限定 [0,8]、Parch 限定 [0,6]，越界置缺失后补中位数 0"],
    ],
)

doc.p(
    "表 2 之外还有两件事。一是数据类型：Pclass、Age、Fare 读进来是字符串，里面还夹着非法值，映射和校验之后统一转成数值型；"
    "Sex、Embarked、Deck 保持类别型，进模型前再做编码。如果不先转类型，后面的分组、求中位数都没法做。"
)
doc.p(
    "二是重复行。原始数据里有 31 行完全重复，写法归一之后变成 38 行；按 8 个清洗后字段分组，是 27 组、涉及 71 行。"
    "但其中 6 组的标签相反——同样 2 等舱、19 岁、男性、票价 10.5 的乘客，一个幸存一个没有。Titanic 数据里没有姓名和票号，"
    "无法判断两行是不是同一个人，按行去重会把真实乘客删掉；而且这 6 组的标签冲突本身说明，重复行里混着不同的个体。"
    "所以全部保留，只在报告里记下这个事实。"
)

doc.h3("2.2　缺失值填补")
doc.p(
    "填补规则见表 3。所有统计量只在训练集上算，测试集直接套用，避免把测试集的分布信息带进训练（Kaufman et al., 2012）。"
    "Age 缺了两成，用 (Pclass, Sex) 分组中位数而不是全局中位数：头等舱女性和三等舱男性的年龄分布本来就不同，"
    "全局中位数会把小孩和老人一起拉向中年。Fare 缺得少，用 Pclass 中位数就够了，票价和舱位的关系最直接。"
    "Cabin 缺了将近八成，补出来的舱位基本是假的，所以不补——把“有没有舱位记录”本身编码成甲板层 U，信息反而留住了。"
)

doc.table(
    "缺失值填补规则",
    ["列", "填补前缺失（训练／测试）", "填补方法（训练集拟合）", "依据"],
    [
        ["Age", "98／104", "按 (Pclass, Sex) 分组中位数，组内无值回退全局中位数", "年龄与舱位、性别强相关"],
        ["Fare", "6／7", "按 Pclass 中位数", "票价与舱位相关性最强"],
        ["Pclass", "1／4", "补众数 3", "非法值极少，补众数不改变分布"],
        ["SibSp／Parch", "1／2、3／3", "补中位数 0", "绝大多数乘客无亲属同行"],
        ["Embarked", "3／4", "补众数 S", "南安普顿登船占七成"],
        ["Cabin", "346／341", "不填补，缺失单列为甲板层 U", "78% 缺失，补值会制造假信号"],
    ],
)

doc.h3("2.3　特征构造")
doc.p(
    "最终进入模型的是 16 维特征（表 4）。编码方式按“这个类别有没有序”来定。"
    "Pclass 有序，1 等高于 2 等、2 等高于 3 等，所以用序数编码再标准化，距离上保留了“等级越近越相似”的关系。"
    "若做 one-hot，1 等与 2 等的距离会被拉得和 1 等与 3 等一样大，顺序信息就丢了。"
    "Sex 是二值，直接 0／1。Embarked 和 Deck 无序，用 one-hot；Deck 以“无记录”为基准类，A 到 G 加 T 共 8 个甲板层各占一列。"
)
doc.p(
    "Fare 右偏得厉害（中位数 14.5，最大 512.3），先取 log(1+Fare) 再标准化，长尾被压了下来。"
    "FamilySize = SibSp + Parch + 1，配合 IsAlone 描述家庭规模。连续变量统一做 z-score，参数只在训练集上拟合——"
    "KNN 靠距离，量纲不统一时票价会独占距离；神经网络里尺度不一致，Sigmoid 会提前饱和，梯度变得很小。"
)

doc.table(
    "最终进入模型的特征（16 维）",
    ["特征", "类型", "构造方式", "进模型前处理"],
    [
        ["Pclass", "序数", "1／2／3，1 等舱最高", "标准化"],
        ["Sex_male", "二值", "男性 1，女性 0", "不变"],
        ["Age", "连续", "清洗 + 分组中位数填补", "标准化"],
        ["FareLog", "连续", "log(1 + Fare)", "标准化"],
        ["Emb_Q／Emb_S", "二值", "Q／S 各一列，C 为基准", "不变"],
        ["FamilySize", "连续", "SibSp + Parch + 1", "标准化"],
        ["IsAlone", "二值", "FamilySize = 1", "不变"],
        ["Deck_A … Deck_T", "二值（8 列）", "首字母为甲板层，A–G、T 各一列，缺失 U 为基准", "不变"],
    ],
    note="合计 1 + 1 + 1 + 1 + 2 + 1 + 1 + 8 = 16 维。Deck 的 T 层只在测试集出现（训练集该列全为 0），为保证两份数据列对齐仍保留。",
)

doc.h3("2.4　清洗前后对照")
doc.p(
    "清洗前后的对照见表 5 和图 2。行数一行没删，缺失单元格从 436／440 个降到 0（Deck 的缺失并入 U 类，不算缺失）；"
    "Pclass 的取值从 6 种收到 3 种，Sex 从 10 种到 2 种，Embarked 从 7 种到 3 种，Cabin 的 89 种字符串变成 7／8 个甲板层；"
    "Age 从 −5～999 收到 0.42～80，Fare 从 −10～9999 收到 0～512.33。图 2 的箱线图能直接看出这一步的效果："
    "清洗前那几根长尾巴，全是 −5、999、9999 撑出来的。"
)
doc.table(
    "清洗前后对照",
    ["项目", "清洗前", "清洗后"],
    [
        ["行数（训练／测试）", f"{n_train}／{n_test}", f"{n_train}／{n_test}（未删行）"],
        ["缺失单元格（训练）", str(miss_tr), "0（Cabin 缺失转为 Deck=U）"],
        ["缺失单元格（测试）", str(miss_te), "0（Cabin 缺失转为 Deck=U）"],
        ["Pclass 取值数", "6／7", "3／3（1、2、3）"],
        ["Sex 取值数", "10／10", "2／2（male、female）"],
        ["Embarked 取值数", "7／9", "3／3（S、C、Q）"],
        ["Cabin 取值数", "89／88", "7／8 个甲板层 + U"],
        ["Age 取值范围", "−5 ～ 999", f"{age_min:.2f} ～ {age_max:.0f}"],
        ["Fare 取值范围", "−10 ～ 9999", f"{fare_min:.2f} ～ {fare_max:.2f}"],
        ["进入模型的特征数", "—", "16"],
    ],
)

doc.figure("fig2_clean_effect", "清洗前后的 Age 与 Fare 分布（箱线图，symlog 纵轴）。左：999、150、−5 被剔除；右：9999、−1 被剔除，512 为真实高价票故保留。")

doc.h3("2.5　特征集消融")
doc.p(
    "加特征是不是真的有用，需要验证。在训练集上固定 k=7 做 5 折分层交叉验证，比较四套特征，结果见表 6。"
    "这一组对比其实也就是一次简单的特征选择：候选集不是靠感觉定的，而是让 CV 说话。"
)
doc.p(
    "V1 的 6 维特征 CV 准确率 0.7908；加上家庭规模（V2）到 0.7998；再加上甲板层（V3）到 0.8110。"
    "V4 在 V3 的基础上把 SibSp、Parch 的原始计数又加回去，反而掉到 0.8000。原因不难理解："
    "FamilySize 就是 SibSp + Parch + 1，三者完全线性相关，放进欧氏距离等于把“家庭”这一维重复算了三次，权重被放大，"
    "Age、Fare 这些更有区分度的特征就被淹没了。最终用的是 V3。"
)
doc.p(
    "这里有个插曲。第一次跑消融时，V3 的 CV 只有 0.5751，比 V2 低了二十多个百分点，连多数类基线都没到。"
    "查了半天才发现问题不在模型：Deck 缺失时，(df[\"Deck\"] == \"T\") 返回的是 NA 而不是 False，astype(float) 之后整列变成 NaN，"
    "距离矩阵全被污染。改成 fillna(\"U\") 再比较，才得到表 6 的结果。这件事说明特征清洗和特征工程之间不能只靠肉眼检查，"
    "所以后面在 make_matrices 里加了一句 assert，特征矩阵出现 NaN 或 Inf 就直接报错。"
)
abl = D["ablation"]
doc.table(
    "特征集消融（5 折分层 CV，k=7）",
    ["特征集", "维度", "包含特征", "CV 准确率（均值 ± 标准差）"],
    [
        ["V1_core", "6", "Pclass、Sex、Age、FareLog、Embarked", f"{f4(abl.loc[0, 'CV准确率均值'])} ± {f4(abl.loc[0, 'CV准确率标准差'])}"],
        ["V2_family", "8", "＋FamilySize、IsAlone", f"{f4(abl.loc[1, 'CV准确率均值'])} ± {f4(abl.loc[1, 'CV准确率标准差'])}"],
        ["V3_deck", "16", "＋Deck_A…Deck_T（8 列）", f"<b>{f4(abl.loc[2, 'CV准确率均值'])} ± {f4(abl.loc[2, 'CV准确率标准差'])}</b>"],
        ["V4_raw_counts", "18", "＋SibSp、Parch 原始计数", f"{f4(abl.loc[3, 'CV准确率均值'])} ± {f4(abl.loc[3, 'CV准确率标准差'])}"],
    ],
    note="加粗为最终采用的特征集。同一套折划分、同一随机种子。",
)

doc.h3("2.6　本章小结")
doc.p(
    "这一章的数据处理分三步：先把 8 列里的写法问题和越界值统一置为缺失，训练集、测试集分别有 "
    f"{miss_tr}、{miss_te} 个缺失单元格；再用训练集的统计量把它们补齐，同时把 Cabin 的缺失保留成甲板层 U；"
    "最后把 8 个原始字段扩成 16 维，并在四套候选特征里用 CV 选了 V3。"
    "整个过程行数没有变化，类别取值数从 6／10／7／89 收到 3／2／3／8，Age 和 Fare 的取值范围分别收到 "
    f"{age_min:.2f}～{age_max:.0f} 和 {fare_min:.2f}～{fare_max:.2f}（表 5）。"
)

# ---------------- 3 ----------------
doc.h2("3　KNN 实验")
doc.h3("3.1　实现")
doc.p(
    "KNN 用 numpy 手写，没有调用 sklearn。预测分两步：先算出查询样本到全部训练样本的平方欧氏距离，"
    "写成 (‖x‖² + ‖x′‖² − 2x·x′) 的形式交给 BLAS；再用 argpartition 取前 k 小，按距离排序后投票。"
    "k 全部取奇数，二分类不会平票，代码里仍然保留了“平票取最近邻标签”的兜底。"
)
doc.p(
    "KNN 没有显式的训练过程，fit 只是把训练样本存下来，所以表 7 里的训练耗时只有微秒级。"
    "真正花时间的是预测：每次都要和全部训练样本算一遍距离。这种“惰性学习”是 KNN 的基本性质（Hastie et al., 2009；周志华, 2016）。"
)
doc.h3("3.2　实验设置")
doc.p(
    "特征固定为 V3 的 16 维，k 取 3、5、7、11，距离度量、投票方式、标准化参数完全一致，唯一变化的是近邻个数。"
    "每个 k 先在训练集上做 5 折分层交叉验证（Kohavi, 1995），再到测试集上算准确率和预测耗时。k 的选择以 CV 为准，测试集只用来报告；"
    "这一次 CV 和测试集恰好都选中 k=7。"
)
doc.p(
    "计时是个麻烦事。单次预测只有 2 毫秒左右，墙钟时间很容易被 CPU 调频和后台进程带偏，前后两次测同一段代码差出 20% 是常事。"
    "做法是四个 k 交替测 15 轮、每轮 60 次，取最快一轮的中位数；距离矩阵对所有 k 完全相同，单独测一次就行。"
)
doc.h3("3.3　结果")
doc.p(
    f"四个 k 的结果见表 7 和图 3。k=7 的测试准确率最高，{f4(KNN.loc[7, '测试准确率'])}（{k_correct}／{n_test}），"
    f"比 k=3 高 {(KNN.loc[7, '测试准确率'] - KNN.loc[3, '测试准确率']) * 100:.1f} 个百分点，比 k=11 高 "
    f"{(KNN.loc[7, '测试准确率'] - KNN.loc[11, '测试准确率']) * 100:.1f} 个百分点；"
    f"5 折 CV 也在 k=7 取到最高值 {f4(KNN.loc[7, 'CV准确率'])}。两种口径指向同一个点，至少说明这个最优点不是测试集上的偶然。"
)
rows = []
for k in [3, 5, 7, 11]:
    r = KNN.loc[k]
    rows.append([
        str(k), f4(r["CV准确率"]), f4(r["测试准确率"]), f4(r["精确率"]),
        f4(r["召回率"]), f4(r["F1"]), f4(r["AUC"]), f"{r['预测耗时_ms'] / 1000:.5f}",
    ])
doc.table(
    "KNN 在不同 k 下的结果（测试集 446 条）",
    ["k", "5 折 CV 准确率", "测试准确率", "精确率", "召回率", "F1", "AUC", "预测耗时（秒）"],
    rows,
    note=f"预测耗时为 446 条样本的总耗时，约 {KNN['预测耗时_ms'].mean():.1f} ms，两种单位并存只为便于阅读；耗时随 k 的变化见 3.4。",
)

doc.figure("fig3_knn", "（a）准确率随 k 的变化，误差棒为 5 折标准差；（b）446 条样本的预测总耗时，虚线为其中距离计算部分。")

doc.h3("3.4　最佳 k 与 k 的影响")
doc.p(
    "对于k值的选取，k=3 的问题在方差。邻居只来自最近的一小片区域，决策边界很碎，训练集里任何一个标签噪声样本都能把预测翻过来。"
    f"表 7 里 k=3 的精确率 {f4(KNN.loc[3, '精确率'])}、召回率 {f4(KNN.loc[3, '召回率'])}，对幸存者这一类既不敢判、判了也不准。"
)
doc.p(
    "k 增大到 11，情况反过来。邻居覆盖的范围变宽，投票结果向多数类（未幸存，61.66%）收缩，"
    f"召回率从 {f4(KNN.loc[3, '召回率'])} 一路降到 {f4(KNN.loc[11, '召回率'])}，精确率从 {f4(KNN.loc[3, '精确率'])} 升到 {f4(KNN.loc[11, '精确率'])}——"
    f"模型越来越保守，k=11 时准确率回落到 {f4(KNN.loc[11, '测试准确率'])}。k=7 正好落在这条曲线的顶点："
    f"召回率和精确率折中，F1 最高（{f4(KNN.loc[7, 'F1'])}），CV 也最高。"
)
DIST_MS = D["timing"]["dist_ms"]
TOTAL_MS = KNN["预测耗时_ms"]
_t = KNN.sort_index()["预测耗时_ms"].to_numpy()
_mono = bool(np.all(np.diff(_t) > 0)) or bool(np.all(np.diff(_t) < 0))
_trend = ("而且不随 k 单调变化" if not _mono
          else "变化方向虽然和 k 一致，但幅度只有百分之几，仍属于测量噪声")
doc.p(
    f"耗时的情况和直觉不太一样。四个 k 的总耗时都在 {TOTAL_MS.min():.2f}–{TOTAL_MS.max():.2f} ms，"
    f"差异约 {(TOTAL_MS.max() - TOTAL_MS.min()) / TOTAL_MS.mean() * 100:.1f}%，{_trend}。"
    f"单独测距离计算，它占了 {DIST_MS:.2f} ms 左右，约六成；剩下的 "
    f"{TOTAL_MS.min() - DIST_MS:.2f}–{TOTAL_MS.max() - DIST_MS:.2f} ms 才是搜索和投票，"
    f"k 从 3 到 11 的变化不到 {(TOTAL_MS.max() - TOTAL_MS.min()) * 1000:.0f} 微秒。"
    "原因是这个实现的距离矩阵是 O(n_train × n_test × d) 的稠密计算，投票只是 O(n_test × k)，k ≤ 11 时后者可以忽略。"
    "所以在这份数据上，耗时不能用来选 k；训练集大一个数量级、或者 k 取到几百，投票那部分才会变得可感知。"
)
doc.figure("fig4_knn_cm", "KNN（k=7）在测试集上的混淆矩阵。括号内为该行真实类别的占比。", width="62%")
doc.p(
    f"混淆矩阵（图 4）里，{k_correct} 条判对，{k_fp} 条假阳性（真没幸存被判成幸存），{k_fn} 条假阴性。"
    f"召回率（{f4(KNN.loc[7, '召回率'])}）明显低于精确率（{f4(KNN.loc[7, '精确率'])}），这在类别不平衡时很常见："
    "幸存者只占 38%，模型证据不足时倾向于判 0。"
)

# ---------------- 4 ----------------
doc.h2("4　神经网络实验")
doc.h3("4.1　网络结构")
doc.p(
    "网络是 16 → 16 → 8 → 1，两个隐层分别用 ReLU 和 Sigmoid，输出层 Sigmoid，参数 417 个（表 8）。"
    "规模压得比较小，是因为样本只有 445 条，参数再多就容易把训练集背下来。两个隐层用不同的激活，"
    "一方面 ReLU 在正区间梯度恒为 1、训练快，另一方面也把题目允许的两种激活都用了一遍。"
    "权重初始化按激活函数分开：ReLU 层用 He 初始化（He et al., 2015），Sigmoid 层用 Xavier 初始化（Glorot &amp; Bengio, 2010），"
    "两套缩放的差别来自各自激活函数对前向方差的影响。"
)
doc.table(
    "神经网络结构（参数量 417）",
    ["层", "输入维度", "输出维度", "激活函数", "参数量"],
    [
        ["隐层 1", "16", "16", "ReLU", "16×16 + 16 = 272"],
        ["隐层 2", "16", "8", "Sigmoid", "16×8 + 8 = 136"],
        ["输出层", "8", "1", "Sigmoid", "8×1 + 1 = 9"],
        ["合计", "—", "—", "—", "417"],
    ],
)

doc.h3("4.2　前向传播与损失")
doc.p("记第 <i>l</i> 层的输入为 <i>a</i><sup>(<i>l</i>−1)</sup>、权重为 <i>W</i><sup>(<i>l</i>)</sup>、偏置为 <i>b</i><sup>(<i>l</i>)</sup>，则前向传播为：")
doc.add(
    '<div class="eq">z<sup>(1)</sup> = xW<sup>(1)</sup> + b<sup>(1)</sup>，　a<sup>(1)</sup> = ReLU(z<sup>(1)</sup>)</div>'
    '<div class="eq">z<sup>(2)</sup> = a<sup>(1)</sup>W<sup>(2)</sup> + b<sup>(2)</sup>，　a<sup>(2)</sup> = σ(z<sup>(2)</sup>)</div>'
    '<div class="eq">z<sup>(3)</sup> = a<sup>(2)</sup>W<sup>(3)</sup> + b<sup>(3)</sup>，　ŷ = σ(z<sup>(3)</sup>)</div>'
)
doc.p("损失函数取二元交叉熵（N 为样本数）：")
doc.add('<div class="eq">L = −(1/N) Σ<sub>i</sub> [ y<sub>i</sub> log ŷ<sub>i</sub> + (1 − y<sub>i</sub>) log(1 − ŷ<sub>i</sub>) ]</div>')
doc.p(
    "输出层没有用 Softmax：标签只有两类，一个概率就够，而且 Sigmoid 和交叉熵配在一起时梯度形式最简单。"
    "二元交叉熵本质上就是逻辑回归的负对数似然（李航, 2019）。"
)

doc.h3("4.3　反向传播")
doc.p("对 Sigmoid + 交叉熵，链式法则里 σ′ 和 log 的导数正好抵消，输出层的误差项化简成一步：")
doc.add('<div class="eq">δ<sup>(3)</sup> = ∂L/∂z<sup>(3)</sup> = (ŷ − y) / N</div>')
doc.p("之后逐层回传：")
doc.add(
    '<div class="eq">∂L/∂W<sup>(l)</sup> = (a<sup>(l−1)</sup>)<sup>T</sup> δ<sup>(l)</sup>，　∂L/∂b<sup>(l)</sup> = Σ<sub>i</sub> δ<sup>(l)</sup></div>'
    '<div class="eq">δ<sup>(l−1)</sup> = ( δ<sup>(l)</sup> (W<sup>(l)</sup>)<sup>T</sup> ) ⊙ f ′( z<sup>(l−1)</sup> )</div>'
)
doc.p(
    "隐层 1 用 ReLU，f ′(z) = 1[z &gt; 0]；隐层 2 用 Sigmoid，f ′(z) = σ(z)(1 − σ(z))。参数沿梯度反方向更新，"
    "步长由学习率 η 决定，这也是本实验唯一改变的量。这一组公式与 Bishop（2006）第 5 章的推导一致。"
)
doc.p(
    "写完之后用中心差分数值梯度校验了 10 个随机权重，最大相对误差 "
    f"{sci(D['ann_cm']['gradcheck']['max_rel_error'])}。这一步不是走形式：最初我把两个隐层的导数都按 ReLU 写了，"
    "校验直接报出 0.4 的相对误差，改成按层取激活函数的导数之后才降到 1e−8。如果只看 loss 曲线，"
    "这个错误要等到训练效果明显不对才会暴露。"
)

doc.h3("4.4　训练设置")
doc.p(
    "训练用全批量梯度下降（Goodfellow et al., 2016），一次喂 445 条样本，固定 3000 轮，不做早停、不加动量、也不做学习率衰减。"
    "这样安排是因为本实验只改学习率，其他设置必须一模一样。四组实验共用同一个初始化种子 42，网络起点相同，"
    "曲线之间的差别只能来自学习率。每轮记录训练损失、测试损失和测试准确率；四组学习率另外各做了 5 折交叉验证，"
    "折划分与 KNN 共用同一套。"
)

doc.h3("4.5　四组学习率的结果")
doc.p(f"结果见表 9、图 5 和图 6。lr=0.1 在 3000 轮后训练损失 {f4(ANN.loc[0.1, '最终训练损失'])}，测试准确率 {f4(ANN.loc[0.1, '测试准确率'])}；"
      f"lr=0.01 训练损失 {f4(ANN.loc[0.01, '最终训练损失'])}，测试 {f4(ANN.loc[0.01, '测试准确率'])}；"
      f"lr=0.001 与 0.0001 的损失几乎停在初始值附近（{f4(ANN.loc[0.001, '最终训练损失'])}、{f4(ANN.loc[0.0001, '最终训练损失'])}），"
      f"测试集上的输出概率全部落在 0.5 以下，模型把所有样本都判成未幸存，准确率正好等于多数类基线 {pct(CJ['majority_baseline'], 2)}。")
doc.p(
    "图 5 是四条训练损失曲线（纵轴对数）。四条线起点完全相同（0.6643，随机初始化后的熵），之后按学习率分开："
    "0.1 降得最快也最低；0.01 形状相近但整体右移，3000 轮还没走完；0.001 和 0.0001 基本是水平线。"
    "图 6 的测试准确率走势类似，lr=0.1 在 1000 轮左右就到过 0.82，之后小幅回落再回升，属于轻微过拟合，幅度不大。"
)
rows = []
for lr in [0.1, 0.01, 0.001, 0.0001]:
    r = ANN.loc[lr]
    rows.append([
        f"{lr:g}",
        f4(r["CV准确率"]) + " ± " + f"{r['CV标准差']:.3f}",
        f"{r['epoch500损失']:.3f}／{r['epoch1000损失']:.3f}／{r['epoch3000损失']:.3f}",
        f4(r["测试准确率"]), f4(r["精确率"]), f4(r["召回率"]), f4(r["F1"]), f4(r["AUC"]),
    ])
doc.table(
    "四组学习率的训练与测试结果（其余设置完全相同）",
    ["学习率", "5 折 CV 准确率", "训练损失 @500／@1000／@3000", "测试准确率", "精确率", "召回率", "F1", "AUC"],
    rows,
    note="lr=0.001 与 0.0001 两组把全部测试样本判为 0，精确率、召回率的分母为 0，故记 0；AUC 仍高于 0.5，说明这两组的输出概率排序里还有一点信号，只是整体落在判决阈值以下。",
)
doc.figure("fig5_ann_loss", "四组学习率的训练集损失曲线（对数纵轴）。结构、初始化、轮数完全相同，唯一差别是学习率。")
doc.figure("fig6_ann_testacc", "四组学习率的测试集准确率随训练轮次的变化。")

doc.h3("4.6　学习率过大、过小时曲线为何不同")
doc.p(
    "学习率的本质是每一步走多远：更新量等于 η 乘梯度。梯度只给方向，步长由 η 定，"
    "固定轮数下能走多远、会不会走过头，都由它决定。"
)
doc.p(
    "步子太小的时候（0.0001、0.001），每步的更新量只有梯度的 10⁻³～10⁻⁴ 倍，3000 步累积下来的位移不足以让权重离开初始化附近。"
    "曲线几乎是平的，结果是网络始终输出接近先验的概率——lr=0.001 在测试集上的概率全部落在 0.30 到 0.46 之间，没有一个超过 0.5，"
    f"自然全部判 0，准确率停在基线 {pct(CJ['majority_baseline'], 2)}。这不是模型不好，而是在给定的轮数预算里没走到；"
    "把轮数放大到几万轮，0.001 也能收敛，代价是时间。"
)
doc.p(
    "0.1 属于合适的一档，每步足够大，3000 轮走完了大部分下降路程，曲线平滑单调，最终损失和测试准确率都是四组里最好的。"
)
doc.p(
    "题目要求的四组里，0.1 已经是最优，并没有真正出现“过大”的情况。为了看到另一端，本文补做了一组 lr=1.0（图 7）。"
    f"它前 500 轮降得比 0.1 还快，损失一度到 {sup_loss[:600].min():.2f} 附近，但大约在第 {OSC_EPOCH} 轮开始出现明显震荡，"
    f"最后 500 轮的损失在 {OSC_MIN:.3f} 到 {OSC_MAX:.3f} 之间来回，极差 {OSC_MAX - OSC_MIN:.2f}；"
    f"测试准确率从 0.81 附近回落到 {f4(SUPP['测试准确率'])}，训练准确率却升到 {f4(SUPP['训练准确率'])}。"
    "步长超过了局部曲率允许的范围，更新在极小值两侧来回跳，同时把训练集的噪声也拟合了进去。"
)
doc.figure("fig7_ann_lr_supp", "补充对照：lr=1.0 的损失曲线在后期出现明显锯齿（a），测试准确率随之回落（b）。")
doc.p(
    "四组曲线的行为可以概括成一个可用窗口：窗口内（0.1）收敛最快也最稳，窗口下沿（0.01）只是慢，窗口上沿（1.0）会震荡并过拟合；"
    "0.001 和 0.0001 已经掉出窗口，得到的模型和“全判 0”没有区别。所以学习率不能凭感觉取，得用验证集选——"
    "本实验按 5 折 CV 选中了 0.1。"
)

# ---------------- 5 ----------------
doc.h2("5　结论：两种模型谁更合适")
doc.h3("5.1　指标对比")
doc.p("把两个模型各自的最优配置放在一起比较，结果见表 10 和图 8。")
rows = []
labels = [
    ("测试正确数", "测试正确数（／446）", "{:.0f}"),
    ("测试准确率", "测试准确率", "{:.4f}"),
    ("95%CI下界", "95% 置信区间（Wilson）", None),
    ("精确率", "精确率", "{:.4f}"),
    ("召回率", "召回率", "{:.4f}"),
    ("F1", "F1", "{:.4f}"),
    ("AUC", "AUC", "{:.4f}"),
    ("CV准确率", "5 折 CV 准确率", None),
    ("训练耗时_s", "训练耗时（秒）", None),
    ("预测耗时_ms(446条)", "预测耗时（446 条，毫秒）", "{:.3f}"),
    ("模型容量", "模型容量", None),
]
for key, label, fmt in labels:
    a, b = CMP.loc[0, key], CMP.loc[1, key]
    if key == "95%CI下界":
        va = f"[{CMP.loc[0, '95%CI下界']:.3f}, {CMP.loc[0, '95%CI上界']:.3f}]"
        vb = f"[{CMP.loc[1, '95%CI下界']:.3f}, {CMP.loc[1, '95%CI上界']:.3f}]"
    elif key == "CV准确率":
        va = f"{CMP.loc[0, 'CV准确率']:.4f} ± {CMP.loc[0, 'CV标准差']:.4f}"
        vb = f"{CMP.loc[1, 'CV准确率']:.4f} ± {CMP.loc[1, 'CV标准差']:.4f}"
    elif key == "训练耗时_s":
        va, vb = "&lt; 0.001（仅存储样本）", f"{float(b):.3f}"
    elif key == "模型容量":
        va, vb = str(a), str(b)
    elif fmt:
        va, vb = fmt.format(float(a)), fmt.format(float(b))
    else:
        va, vb = str(a), str(b)
    rows.append([label, va, vb])
doc.table(
    "KNN 与 ANN 的最终对比（测试集 446 条）",
    ["指标", "KNN（k=7）", "ANN（lr=0.1，16-16-8-1）"],
    rows,
    note=f"两模型测试准确率相差 {CJ['accuracy_diff'] * 100:.1f} 个百分点；McNemar 精确检验 p={CJ['mcnemar']['p_value']:.3f}；区间为 Wilson 区间（Wilson, 1927）。",
)
doc.figure("fig8_model_compare", "两模型在测试集上的五项指标对比。")

doc.h3("5.2　差异是否显著")
doc.p(
    f"测试集上 ANN 多对 {CMP.loc[1, '测试正确数'] - CMP.loc[0, '测试正确数']:.0f} 条（{CMP.loc[1, '测试正确数']:.0f} 对 {CMP.loc[0, '测试正确数']:.0f}）。"
    f"McNemar 检验（McNemar, 1947）只看两个模型判断不一致的 {CJ['mcnemar']['b'] + CJ['mcnemar']['c']} 条："
    f"KNN 对而 ANN 错 {CJ['mcnemar']['b']} 条，反过来 {CJ['mcnemar']['c']} 条，p={CJ['mcnemar']['p_value']:.3f}。"
    "这个 p 值不足以拒绝“两者准确率相同”的原假设，0.9 个百分点的差距完全可能来自这 446 条样本的抽样波动。"
)
fold_diffs = [a - b for a, b in zip(CJ["cv_fold_ann"], CJ["cv_fold_knn"])]
doc.p(
    f"交叉验证给出的证据方向相反。同一套 5 折划分上，ANN 在 {CJ['cv_fold_ann_wins']} 折更好"
    f"（逐折差值 {'、'.join(f'{x*100:+.1f}' for x in fold_diffs)} 个百分点），"
    f"平均高 {CJ['cv_fold_diff_mean'] * 100:.1f} 个百分点，配对 t 检验 t({CJ['paired_df']})={CJ['paired_t']:.2f}，"
    f"超过 5% 临界值 {CJ['t_critical_0.05']}。CV 的估计方差比单次测试小，所以“ANN 略好”这个方向大概是真的，但幅度不大。"
)
doc.h3("5.3　结论与依据")
doc.p(
    "回到题目要回答的问题：这份数据上两种模型谁更合适。本文的判断是，两者精度在同一水平，ANN 略优但不显著；"
    "必须二选一且以精度为先，选 ANN；如果要把现场时间、可复现性和稳健性算进去，KNN 更合适。依据有四条。"
)
doc.p(
    f"精度上，ANN 测试准确率 {f4(CMP.loc[1, '测试准确率'])}，KNN {f4(CMP.loc[0, '测试准确率'])}，"
    f"差 {(CMP.loc[1, '测试准确率'] - CMP.loc[0, '测试准确率']) * 100:.1f} 个百分点，McNemar p={CJ['mcnemar']['p_value']:.2f}，"
    f"统计上分不出高下；F1 几乎相同（{f4(CMP.loc[1, 'F1'])} 对 {f4(CMP.loc[0, 'F1'])}）；"
    f"AUC 上 ANN 略高（{f4(CMP.loc[1, 'AUC'])} 对 {f4(CMP.loc[0, 'AUC'])}），排序能力稍好。"
)
doc.p(
    f"稳定性上，KNN 在 k=5、7、11 上都落在 0.79–0.81，换个 k 结果基本不变；"
    f"ANN 的学习率从 0.1 降到 0.001，准确率就从 {f4(ANN.loc[0.1, '测试准确率'])} 掉到基线 {f4(ANN.loc[0.001, '测试准确率'])}。"
    "后者对超参数更敏感，需要验证集兜底。"
)
doc.p(
    f"成本上，KNN 训练只存样本（微秒级），但每次预测要遍历全部训练样本，446 条要 {CMP.loc[0, '预测耗时_ms(446条)']:.2f} ms；"
    f"ANN 训练 {CMP.loc[1, '训练耗时_s']:.2f} s，预测只要 {CMP.loc[1, '预测耗时_ms(446条)']:.3f} ms，快约 "
    f"{CMP.loc[0, '预测耗时_ms(446条)'] / CMP.loc[1, '预测耗时_ms(446条)']:.0f} 倍，模型只有 417 个参数。"
    "需要频繁预测时 ANN 优势明显；只交一次结果时 KNN 的训练成本可以忽略。"
)
doc.p(
    "可解释性上，KNN 能直接说出“和哪些乘客最像”，ANN 的 417 个权重很难解释。"
    "本题只有 16 维特征、445 条样本，KNN 的相似乘客对业务方更友好。"
)
doc.p(
    "局限也需要说明：本文没有做超参数的系统搜索（ANN 只换了学习率，结构固定为 16-8），也没有尝试集成；"
    "测试集只有 446 条，0.9 个百分点的差异落在置信区间内。更可靠的比较要在更大的留出集上重复，或者用嵌套交叉验证。"
)

# ---------------- 参考文献 ----------------
doc.h2("参考文献")
doc.add("""<div class="refs">
<p>[1] Kaggle. Titanic: machine learning from disaster[EB/OL]. (2012)[2026-11-02]. https://www.kaggle.com/c/titanic.</p>
<p>[2] HASTIE T, TIBSHIRANI R, FRIEDMAN J. The elements of statistical learning: data mining, inference, and prediction[M]. 2nd ed. New York: Springer, 2009.</p>
<p>[3] 周志华. 机器学习[M]. 北京: 清华大学出版社, 2016.</p>
<p>[4] 李航. 统计学习方法[M]. 2版. 北京: 清华大学出版社, 2019.</p>
<p>[5] BISHOP C M. Pattern recognition and machine learning[M]. New York: Springer, 2006.</p>
<p>[6] GOODFELLOW I, BENGIO Y, COURVILLE A. Deep learning[M]. Cambridge, MA: MIT Press, 2016.</p>
<p>[7] HE K, ZHANG X, REN S, et al. Delving deep into rectifiers: surpassing human-level performance on ImageNet classification[C]//Proceedings of the IEEE International Conference on Computer Vision. 2015: 1026-1034.</p>
<p>[8] GLOROT X, BENGIO Y. Understanding the difficulty of training deep feedforward neural networks[C]//Proceedings of the 13th International Conference on Artificial Intelligence and Statistics. 2010: 249-256.</p>
<p>[9] MCNEMAR Q. Note on the sampling error of the difference between correlated proportions or percentages[J]. Psychometrika, 1947, 12(2): 153-157.</p>
<p>[10] WILSON E B. Probable inference, the law of succession, and statistical inference[J]. Journal of the American Statistical Association, 1927, 22(158): 209-212.</p>
<p>[11] KOHAVI R. A study of cross-validation and bootstrap for accuracy estimation and model selection[C]//Proceedings of the 14th International Joint Conference on Artificial Intelligence. 1995: 1137-1145.</p>
<p>[12] KAUFMAN S, ROSSET S, PERLICH C, et al. Leakage in data mining: formulation, detection, and avoidance[J]. ACM Transactions on Knowledge Discovery from Data, 2012, 6(4): 1-21.</p>
</div>""")

# ---------------- 附录 ----------------
doc.add('<div class="page-break"></div>')
doc.h2("附录 A　核心脚本")
doc.p("以下为模型与特征部分的核心代码，完整可运行脚本见 <code>code/</code> 目录（pipeline.py、models.py、01～05 号脚本）。")

models_src = (ROOT / "code" / "models.py").read_text(encoding="utf-8")
pipeline_src = (ROOT / "code" / "pipeline.py").read_text(encoding="utf-8")


def slice_src(src: str, start: str, end: str | None = None) -> str:
    i = src.index(start)
    j = src.index(end) if end else len(src)
    return src[i:j].rstrip()


import html as _html

feat_code = slice_src(pipeline_src, "def build_features", "class Standardizer")
knn_code = slice_src(models_src, "class KNNClassifier", "# ---------------------------------------------------------------------------\n# MLP")
mlp_code = slice_src(models_src, "def sigmoid", "def gradient_check")

doc.add(f'<pre class="code">{_html.escape(feat_code)}</pre>')
doc.add(f'<pre class="code">{_html.escape(knn_code)}</pre>')
doc.add(f'<pre class="code">{_html.escape(mlp_code)}</pre>')

doc.h2("附录 B　随机种子、依赖版本与复现步骤")
meta = D["meta"]
doc.p(
    "随机性只有三处：KNN 的 5 折分层划分、ANN 的权重初始化（四组学习率共用同一种子）、以及神经网络交叉验证的折划分（与 KNN 共用同一套）。"
    "全部固定为 42。除此之外没有采样、没有 dropout、没有 mini-batch 打乱，所以同一环境下重复运行结果完全一致。"
)
doc.table(
    "运行环境与依赖版本",
    ["项目", "版本／取值"],
    [
        ["Python", meta["python"]],
        ["NumPy", meta["numpy"]],
        ["pandas", meta["pandas"]],
        ["Matplotlib", meta["matplotlib"]],
        ["随机种子", str(meta["seed"])],
        ["操作系统", meta["platform"]],
        ["训练样本／测试样本", f"{meta['train_rows']}／{meta['test_rows']}"],
        ["特征维度", str(meta["n_features"])],
    ],
)
doc.p("复现只需一条命令（工作目录为作业根目录）：")
doc.add('<pre class="code">python code/run_all.py</pre>')
doc.p(
    "该脚本依次执行：01 数据审计与清洗 → 02 KNN 实验 → 03 神经网络实验 → 04 两模型对比 → 05 生成图表 → 06 生成本报告。"
    "全部产物写入 results/ 与 report/。核心脚本清单如下："
)
doc.table(
    "脚本清单",
    ["文件", "作用"],
    [
        ["code/pipeline.py", "清洗规则、缺失填补、特征构造、评价指标（含 AUC、分层分折、Wilson 区间）"],
        ["code/models.py", "KNN 与 MLP 的 numpy 实现、梯度校验"],
        ["code/01_audit_clean.py", "逐列污染审计、清洗与填补、导出 cleaned_*.csv"],
        ["code/02_knn.py", "特征集消融、k=3/5/7/11 实验、CV 与计时"],
        ["code/03_ann.py", "四组学习率训练、梯度校验、补充 lr=1.0 对照"],
        ["code/04_model_compare.py", "McNemar 检验、Wilson 区间、配对 t 检验"],
        ["code/05_figures.py", "全部图表"],
        ["code/06_build_report.py", "本报告的 HTML → PDF 生成"],
    ],
)
doc.h2("附录 C　过程中的问题与处理")
doc.p(
    "下面四条是这次实验里真正卡住过的地方，按出现顺序记下来。写进附录是因为报告里的数字都经过这些核对，"
    "而且同类问题在后续脚本里大多用断言挡住了。"
)
doc.table(
    "调试记录",
    ["现象", "定位", "处理"],
    [
        ["特征消融中 V3 的 CV 只有 0.5751，比 V2 低二十多个百分点，甚至低于多数类基线",
         "打印特征矩阵发现 Deck_T 整列是 NaN：缺失舱位时 (df['Deck'] == 'T') 返回 NA 而不是 False，astype(float) 后变成 NaN",
         "改成 df['Deck'].fillna('U') 再比较；并在 make_matrices 里加 np.isfinite 断言，特征矩阵出现 NaN 或 Inf 直接报错"],
        ["梯度校验的最大相对误差 0.4",
         "逐层核对导数：第二隐层是 Sigmoid，却按 ReLU 的 f′(z)=1[z&gt;0] 写了",
         "按 self.acts[i-1] 选择 ReLU 或 Sigmoid 的导数，误差降到 1e−8"],
        ["同一段预测代码两次计时能差出 20%",
         "单次预测约 2 ms，墙钟时间受 CPU 调频和后台进程影响",
         "四个 k 交替测 15 轮、每轮 60 次，取最快一轮的中位数；距离矩阵单独测一次"],
        ["lr=0.001 与 0.0001 把所有样本判为未幸存",
         "查看输出概率，落在 0.30–0.46 之间，没有跨过 0.5",
         "判定为固定轮数下没走到，而不是模型失效；报告里说明扩大轮数仍可收敛，并保留这一组作为对照"],
    ],
    note="记录这些不是为了展示踩坑，而是说明表 6、表 9 的数字是在排除这些问题之后得到的。",
)
#doc.add('<div class="endnote">— 报告完 —</div>')

# ---------------------------------------------------------------------------
# 组装 HTML 并打印 PDF
# ---------------------------------------------------------------------------
CSS = r"""
@page { size: A4; margin: 19mm 17mm 17mm 17mm; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: "Times New Roman", "SimSun", "宋体", serif; font-size: 10.5pt;
       line-height: 1.72; color: #1a1a1a; margin: 0; }
p { margin: 0 0 6pt 0; text-indent: 2em; text-align: justify; }
h2 { font-family: "SimHei", "黑体", "Microsoft YaHei", sans-serif; font-size: 14pt;
     font-weight: 400; margin: 15pt 0 7pt; page-break-after: avoid; }
h3 { font-family: "SimHei", "黑体", "Microsoft YaHei", sans-serif; font-size: 11.5pt;
     font-weight: 400; margin: 11pt 0 4pt; page-break-after: avoid; }
figure { margin: 9pt 0 12pt; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; }
figcaption { font-size: 9pt; color: #333; margin-top: 3pt; line-height: 1.5; }
.tbl-wrap { margin: 8pt 0 12pt; page-break-inside: avoid; }
.tbl-cap { font-family: "SimHei", "黑体", sans-serif; font-size: 9.4pt; text-align: center;
           margin-bottom: 3pt; }
table.tbl { width: 100%; border-collapse: collapse; font-size: 8.6pt; line-height: 1.45; }
table.tbl th { background: #edf1f5; border: 0.6pt solid #93a0ad; padding: 3pt 4pt;
               font-family: "SimHei", "黑体", sans-serif; font-weight: normal; }
table.tbl td { border: 0.6pt solid #b3bcc6; padding: 2.6pt 4pt; vertical-align: middle; }
table.tbl tbody tr:nth-child(even) { background: #fafbfc; }
.tbl-note { font-size: 8pt; color: #555; margin-top: 3pt; text-indent: 0; }
.eq { text-align: center; font-size: 10.5pt; margin: 4pt 0;
      font-family: "Cambria Math", "Times New Roman", serif; text-indent: 0; }
pre.code { font-family: Consolas, "Courier New", monospace; font-size: 7.3pt; line-height: 1.34;
           background: #f7f8fa; border: 0.6pt solid #d9dde3; padding: 6pt 8pt;
           white-space: pre-wrap; word-break: break-word; margin: 5pt 0 10pt; }
.abs-title { font-family: "SimHei", "黑体", sans-serif; font-size: 12pt; text-align: center;
             margin-bottom: 6pt; }
.abstract { margin: 0 2mm; }
.abstract p { font-size: 10pt; line-height: 1.7; }
.abs-key { font-size: 9.5pt; margin-top: 3pt; text-indent: 0; }
.cover { text-align: center; padding-top: 46mm; }
.cover .course { font-family: "SimHei", "黑体", sans-serif; font-size: 12pt; letter-spacing: 2pt; }
.cover-rule { width: 55mm; height: 1.6pt; background: #333; margin: 6mm auto 0; }
.cover-title { font-family: "SimHei", "黑体", sans-serif; font-size: 22pt; line-height: 1.65;
               margin: 14mm 0 6mm; font-weight: normal; }
.cover-sub { font-size: 10.5pt; color: #444; margin-bottom: 26mm; }
.cover-meta { margin: 0 auto; font-size: 11pt; border-collapse: collapse; }
.cover-meta td { padding: 3.5pt 7pt; text-align: left; }
.cover-meta td:first-child { text-align: left; white-space: nowrap; width: 24mm;
                             color: #333; }
.cover-foot { margin-top: 34mm; font-size: 9pt; color: #666; }
.page-break { page-break-before: always; height: 0; }
code { font-family: Consolas, "Courier New", monospace; font-size: 9pt; }
.endnote { text-align: center; color: #666; margin-top: 18pt; font-size: 9.5pt; }
.refs p { text-indent: -2em; padding-left: 2em; margin: 0 0 3pt 0; font-size: 8.9pt;
          line-height: 1.55; text-align: left; }
"""

html_doc = (
    '<!DOCTYPE html>\n<html lang="zh-CN"><head><meta charset="utf-8">'
    "<title>实验二：基于 Titanic 数据的 KNN 与神经网络存活预测</title>"
    f"<style>{CSS}</style></head><body>"
    + "".join(doc.parts)
    + "</body></html>"
)

html_path = REPORT_DIR / "实验报告.html"
html_path.write_text(html_doc, encoding="utf-8")
print(f"已生成 {html_path}（{len(html_doc) / 1024:.0f} KB，其中图表以 base64 内嵌）")
print(f"图表 {doc.fig_n} 幅、表格 {doc.tab_n} 张")
assert doc.fig_n == 8 and doc.tab_n == 13, "图表编号数量与正文引用不一致，请检查"

pdf_name = f"{STUDENT}{STUDENT_ID}.pdf"
pdf_path = ROOT / pdf_name
if pdf_path.exists():
    pdf_path.unlink()
if not EDGE:
    raise SystemExit("未找到 Edge/Chrome，无法打印 PDF；可改用浏览器手动打印 report/实验报告.html")

tmp_dir = Path(tempfile.mkdtemp(prefix="dsh_pdf_"))
cmd = [
    EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
    f"--print-to-pdf={pdf_path}", f"--user-data-dir={tmp_dir / 'profile'}",
    "--virtual-time-budget=20000", html_path.as_uri(),
]
print("正在用 Edge 打印 PDF …")
subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=240)

for _ in range(30):
    if pdf_path.exists() and pdf_path.stat().st_size > 10000:
        break
    import time as _t
    _t.sleep(1)

if not pdf_path.exists():
    raise SystemExit("PDF 生成失败：请检查 Edge 是否可用")

# ---- 加页脚页码（Chromium 无法用 CSS 生成页码，这里用 PyMuPDF 后处理） ----
try:
    import pymupdf
    pdf_doc = pymupdf.open(str(pdf_path))
    total = len(pdf_doc)
    for i in range(1, total):  # 封面不页码
        page = pdf_doc[i]
        w, h = page.rect.width, page.rect.height
        page.insert_text((w / 2 - 16, h - 26), f"- {i + 1} -", fontsize=8.5,
                         fontname="helv", color=(0.42, 0.42, 0.42))
    # 元数据里也写上姓名与学号，便于评阅系统读取
    pdf_doc.set_metadata({
        "author": f"{STUDENT}（{STUDENT_ID}）",
        "title": "实验二：基于 Titanic 数据的 KNN 与神经网络存活预测",
        "subject": "数据分析方法 2026 年秋 实验二",
        "keywords": "Titanic; KNN; 神经网络; 数据清洗; 特征工程",
    })
    tmp_pdf = pdf_path.with_suffix(".tmp.pdf")
    pdf_doc.save(str(tmp_pdf))
    pdf_doc.close()
    tmp_pdf.replace(pdf_path)
    print(f"已加页码：正文共 {total - 1} 页（不含封面）")
except Exception as exc:
    print(f"页码后处理跳过：{exc}")

try:
    from pypdf import PdfReader
    reader = PdfReader(str(pdf_path))
    first = reader.pages[0].extract_text() or ""
    all_text = "".join((reader.pages[i].extract_text() or "") for i in range(len(reader.pages)))
    print(f"PDF 生成成功：{len(reader.pages)} 页，{pdf_path.stat().st_size / 1024:.0f} KB")
    print("封面标题：", "OK" if "实验二" in first else "异常")
    print("姓名/学号：", "OK" if ("姓名" in first and "学号" in first) else "异常")
    print("参考文献：", "OK" if "参考文献" in all_text else "缺失")
    print("附录：", "OK" if ("附录" in all_text) else "缺失")
except Exception as exc:  # pypdf 缺失时只提示，不阻断
    print(f"PDF 已生成，但未做页数校验：{exc}")
finally:
    shutil.rmtree(tmp_dir, ignore_errors=True)

print("\n完成。提交前请把封面上的姓名、学号、班级改成自己的（见脚本顶部 STUDENT 等常量），再重新运行本脚本。")


