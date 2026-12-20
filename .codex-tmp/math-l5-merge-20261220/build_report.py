"""Rebuild the existing four-model HTML presentation from the two supplied Level 5 reports."""
from collections import Counter
from copy import deepcopy
from datetime import date
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
os.environ["MPLCONFIGDIR"] = str(WORK / "matplotlib")
from bs4 import BeautifulSoup
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

TEMPLATE = ROOT / "runs/fps-3vm-summary/combined/report.html"
OUTPUT = ROOT / "math_L5_report_combined.html"
FILES = {
    "A100": Path("C:/Users/xek20/Desktop/math_L5_reportA100.html"),
    "5090": Path("C:/Users/xek20/Desktop/k16_m20_math_L5_report.html"),
}
GROUPS = ("k04-m80", "k08-m40", "k16-m20", "k32-m10")
LABELS = ("K4 · M80", "K8 · M40", "K16 · M20", "K32 · M10")
EPOCHS = (1, 3, 5, 7, 9, 13, 19, 25, 30)
SUBJECTS = {"Intermediate Algebra": 36, "Algebra": 30, "Prealgebra": 19, "Geometry": 13,
            "Number Theory": 12, "Precalculus": 12, "Counting & Probability": 12}
COLORS = ("#ac4f0a", "#8641a3", "#057568", "#3856b0")
METRICS = (
    ("pass_at_4", "Pass@4", "134 道题中，四次采样至少一次正确的题目比例。"),
    ("pass_at_1", "Pass@1", "全部 536 次回答的平均正确率。"),
    ("pass_at_2", "Pass@2", "每题从四次采样中任选两次，对六种组合的至少一次成功率取平均。"),
    ("pass_at_3", "Pass@3", "每题从四次采样中任选三次，对四种组合的至少一次成功率取平均。"),
    ("first_attempt_accuracy", "首次正确率", "每道题只看第一次采样，共 134 次回答。"),
    ("length_limit_rate", "截断率", "536 次回答中达到长度上限且未生成结束符的比例。"),
    ("extraction_rate", "提取率", "536 次回答中能提取最终答案的比例。"),
    ("mean_generated_tokens", "平均长度", "每次回答的平均生成 token 数，保留源报告的一位小数。"),
    ("eos_end_rate", "EOS 率", "536 次回答中以聊天结束符或 Base EOS 结束的比例。"),
    ("chat_end_rate", "ChatEnd", "536 次回答中以聊天结束符 <|im_end|> 结束的比例。"),
    ("base_eos_rate", "BaseEOS", "536 次回答中以 <|endoftext|> 结束的比例。由两种结束符对应的计数相减计算。"),
)


def percent(text):
    if not re.fullmatch(r"\d+\.\d{2}%", text):
        raise ValueError(f"Unexpected percent {text!r}")
    return float(text[:-1]) / 100


def check_rate(display, value):
    if display != f"{value:.2%}":
        raise ValueError(f"Rate mismatch: {display} versus {value:.2%}")


def count_from_percent(display, denominator):
    # A 1/536 increment is much larger than a 0.01 percentage-point rounding interval.
    value = round(percent(display) * denominator)
    check_rate(display, value / denominator)
    return value


def cells(tr):
    return [c.get_text(" ", strip=True) for c in tr.find_all("td", recursive=False)]


def read_report(machine, path):
    raw = path.read_bytes()
    page = BeautifulSoup(raw.decode("utf-8"), "html.parser")
    tables = page.find_all("table")
    if len(tables) != 3 or "MATH500 Level 5" not in page.title.text:
        raise ValueError("Unexpected source report")
    if ("27/27" if machine == "A100" else "9/9") not in page.get_text():
        raise ValueError("Incomplete source")
    meta = [p.text for p in page.find_all("p") if p.text.startswith(machine + " · ")]
    if len(meta) != 1:
        raise ValueError("Missing machine provenance")
    (WORK / path.name).write_bytes(raw)
    source = {"name": path.name, "sha256": hashlib.sha256(raw).hexdigest(), "machine": machine,
              "metadata": meta[0], "input_path": str(path), "format": "HTML"}
    output = {}
    detail_headers = [th.get_text() for th in tables[1].select("thead th")]
    expected_headers = ["配置", "Epoch", "题数", "首次正确率", "Pass@1", "Pass@2", "Pass@3",
                        "Pass@4", "通过题数", "平均 token", "EOS 率", "Chat end 率", "截断率", "提取率",
                        "答对 0/1/2/3/4 次的题数"]
    if detail_headers != expected_headers:
        raise ValueError("Different metric definitions or columns")
    for tr in tables[1].select("tbody tr"):
        v = cells(tr)
        group, epoch, n, passed = v[0], int(v[1]), int(v[2]), int(v[8])
        key = (group, epoch)
        if key in output or n != 134 or group not in GROUPS or epoch not in EPOCHS:
            raise ValueError(f"Duplicate or unexpected result {key}")
        hist = [int(x) for x in v[14].split("/")]
        if len(hist) != 5 or sum(hist) != n or n - hist[0] != passed:
            raise ValueError(f"Inconsistent histogram {key}")
        row = {"group": group, "epoch": epoch, "questions": n, "passed_questions": passed,
               "histogram": hist, "machine": machine, "display_cells": v,
               "mean_generated_tokens": float(v[9]), "subjects": {}}
        for k in range(1, 5):
            rate = sum(h * (1 - (math.comb(4-c, k) / math.comb(4, k) if 4-c >= k else 0))
                       for c, h in enumerate(hist)) / n
            check_rate(v[3+k], rate)
            row[f"pass_at_{k}"] = rate
        for column, field, denominator in [
            (3, "first_attempt_accuracy", n), (10, "eos_end_rate", n*4),
            (11, "chat_end_rate", n*4), (12, "length_limit_rate", n*4), (13, "extraction_rate", n*4),
        ]:
            count = count_from_percent(v[column], denominator)
            row[field] = count / denominator
            row[field + "_count"] = count
        if (row["eos_end_rate_count"] < row["chat_end_rate_count"]
                or row["eos_end_rate_count"] + row["length_limit_rate_count"] != n*4):
            raise ValueError(f"Inconsistent ending behavior {key}")
        row["base_eos_rate"] = (row["eos_end_rate_count"]-row["chat_end_rate_count"]) / (n*4)
        output[key] = row
    overview_headers = [th.text for th in tables[0].select("thead th")]
    for tr in tables[0].select("tbody tr"):
        v = cells(tr)
        for group, cell in zip(overview_headers[1:], v[1:]):
            rate, hits, total = re.fullmatch(r"([\d.]+%) \((\d+)/(\d+)\)", cell).groups()
            row = output[(group, int(v[0]))]
            assert (int(hits), int(total)) == (row["passed_questions"], 134)
            check_rate(rate, row["pass_at_4"])
    subject_headers = [th.text for th in tables[2].select("thead th")][2:]
    assert subject_headers == list(SUBJECTS)
    for tr in tables[2].select("tbody tr"):
        v = cells(tr)
        row = output[(v[0], int(v[1]))]
        for subject, cell in zip(subject_headers, v[2:]):
            pct, hits, total = re.fullmatch(r"([\d.]+%) \((\d+)/(\d+)\)", cell).groups()
            hits, total = int(hits), int(total)
            assert total == SUBJECTS[subject] and 0 <= hits <= total
            check_rate(pct, hits/total)
            row["subjects"][subject] = {"passed": hits, "questions": total, "display": cell}
        assert sum(r["passed"] for r in row["subjects"].values()) == row["passed_questions"]
    expected_groups = ("k16-m20",) if machine == "5090" else ("k04-m80", "k08-m40", "k32-m10")
    assert set(output) == {(g,e) for g in expected_groups for e in EPOCHS}
    return source, output


def chart(rows, field, compact):
    matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": field+str(compact),
                               "font.size": 10, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(5.4, 2.65) if compact else (10.8, 2.85))
    try:
        for i, group in enumerate(GROUPS):
            values = [rows[(group, e)][field] for e in EPOCHS]
            if field != "mean_generated_tokens":
                values = [100*v for v in values]
            ax.plot(EPOCHS, values, color=COLORS[i], marker=("^","s","o","D")[i],
                    markersize=4.2, markeredgecolor="white", markeredgewidth=.5, linewidth=1.6,
                    linestyle=("-","--",":","-.")[i], label=LABELS[i].split(" · ")[0], zorder=3)
        ax.set_xlim(0,31)
        ax.set_xticks(EPOCHS)
        ax.set_xlabel("Epoch", color="#52677b")
        ax.set_ylabel("Tokens" if field == "mean_generated_tokens" else "%", rotation=0,
                      labelpad=13, color="#52677b")
        if field == "mean_generated_tokens":
            bottom = math.floor(min(r[field] for r in rows.values()) / 200) * 200
            ax.set_ylim(bottom, 8192)
        elif field in ("eos_end_rate", "chat_end_rate", "base_eos_rate"):
            top = max(1, math.ceil(max(r[field] for r in rows.values())*100))
            ax.set_ylim(0, top)
        else:
            ax.set_ylim(0,100)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.tick_params(colors="#52677b", length=0, labelsize=9 if compact else 10)
        ax.grid(axis="y", color="#e3ebf0", linewidth=.7, zorder=0)
        for side in ("top","right"):
            ax.spines[side].set_visible(False)
        for side in ("left","bottom"):
            ax.spines[side].set_color("#c6d4df")
        fig.subplots_adjust(left=.095 if compact else .065, right=.98, bottom=.21, top=.95)
        target = io.StringIO()
        fig.savefig(target, format="svg", metadata={"Date": None})
        text = target.getvalue()
        svg = BeautifulSoup(text[text.index("<svg"):], "html.parser").svg
        svg["role"] = "img"
        svg["aria-label"] = field + " by epoch, four training groups"
        return svg
    finally:
        plt.close(fig)


def make_report(sources, rows):
    page = BeautifulSoup(TEMPLATE.read_text(encoding="utf8"), "html.parser")
    page.title.string = "MATH500 Level 5 · 四组训练曲线"
    page.body.clear()
    if page.head is None:
        head = page.new_tag("head")
        for node in page.select("meta, title, style"):
            head.append(node.extract())
        page.html.insert(0, head)

    def el(tag, text=None, **attrs):
        node = page.new_tag(tag, attrs=attrs)
        if text is not None:
            node.string = str(text)
        return node

    def table(headers, records):
        wrapper = el("div", **{"class":"scroll"})
        tb = el("table")
        head = el("thead")
        tr = el("tr")
        for h in headers:
            tr.append(el("th", h, scope="col"))
        head.append(tr)
        tb.append(head)
        body = el("tbody")
        for record in records:
            tr = el("tr")
            for value in record:
                tr.append(value if getattr(value, "name", None) == "td" else el("td", value))
            body.append(tr)
        tb.append(body)
        wrapper.append(tb)
        return wrapper

    top = el("div", **{"class":"main"})
    header = el("header")
    meta = el("div", **{"class":"meta"})
    meta.append(el("strong", "结构 FPS · MATH500 Level 5 / Pass@4"))
    meta.append(el("span", "合并于 2026-12-20 · 4 组 · 每组 9 个检查点 · 134 道题"))
    header.append(meta)
    header.append(el("h1", "MATH500 Level 5 · 四组训练曲线"))
    best = max(r["passed_questions"] for r in rows.values())
    winners = [(r["group"],r["epoch"]) for r in rows.values() if r["passed_questions"] == best]
    names = "、".join(f"{LABELS[GROUPS.index(g)]} 的 epoch {e}" for g,e in winners)
    header.append(el("p", f"两份报告覆盖全部 36 个评测节点。最高 Pass@4 为 {best/134:.2%}（{best}/134），"
                     f"由 {names} 达到。", **{"class":"lead"}))
    header.append(el("p", "本页依据两份 HTML 汇总合并，保留显示精度。逐题回答和题单、提示词的完整校验信息仍在服务器。",
                     **{"class":"note"}))
    top.append(header)
    metric_section = el("section", id="keyrates", **{"aria-label":"四组指标对比"})
    metric_section.append(el("h2", "按训练轮数比较四组结果"))
    for field, name, _ in METRICS:
        attrs = {"id": "tab-"+field, "name":"metric", "type":"radio", "aria-controls":"view-"+field}
        if field == "pass_at_4":
            attrs["checked"] = ""
        metric_section.append(el("input", **attrs))
        metric_section.append(el("label", name, **{"for":"tab-"+field}))
    old = BeautifulSoup(TEMPLATE.read_text(encoding="utf8"), "html.parser")
    key = deepcopy(old.select_one("#keyrates .key"))
    if key.small:
        key.small.decompose()
    metric_section.append(key)
    for field, name, description in METRICS:
        view = el("div", id="view-"+field, **{"class":"view"})
        view.append(el("p", name + "　" + description + " 横轴按实际 epoch 间距绘制。"))
        for compact in (False, True):
            div = el("div", **{"class":"chart compact" if compact else "chart"})
            div.append(chart(rows, field, compact))
            view.append(div)
        matrix = []
        for e in EPOCHS:
            vals = [rows[(g,e)][field] for g in GROUPS]
            best_value = min(vals) if field == "length_limit_rate" else max(vals)
            record = [e]
            for i,(g,value) in enumerate(zip(GROUPS, vals)):
                attrs = {"class":f"top{i}"} if abs(value-best_value)<1e-12 and field != "mean_generated_tokens" else {}
                td = el("td", **attrs)
                td.append(el("b", f"{value:.1f}" if field == "mean_generated_tokens" else f"{value:.2%}"))
                if field == "pass_at_4":
                    td.append(el("small", f'({rows[(g,e)]["passed_questions"]}/134)'))
                record.append(td)
            matrix.append(record)
        view.append(table(["Epoch", *LABELS], matrix))
        if field == "mean_generated_tokens":
            note = "长度按全部回答统计。"
        elif field == "length_limit_rate":
            note = "底色标示该轮截断率最低的组，并列时同时标示。"
        else:
            note = "底色标示该轮数值最高的组，并列时同时标示。"
        view.append(el("p", note, **{"class":"note"}))
        metric_section.append(view)
    top.append(metric_section)
    subjects = el("section", id="subjects")
    subjects.append(el("h2", "各题型 Pass@4"))
    subjects.append(el("p", "各表每行对应同一个 epoch。题型名称沿用 MATH500 原始标签，每个题型的题数保持固定。",
                       **{"class":"note"}))
    for subject,n in SUBJECTS.items():
        details = el("details")
        details.append(el("summary", f"{subject} · {n} 题"))
        records = []
        for e in EPOCHS:
            counts = [rows[(g,e)]["subjects"][subject]["passed"] for g in GROUPS]
            record = [e]
            for count in counts:
                td = el("td", f"{count/n:.2%} ({count}/{n})")
                if count == max(counts):
                    td["class"] = "subject-best"
                record.append(td)
            records.append(record)
        details.append(table(["Epoch", *LABELS],records))
        subjects.append(details)
    top.append(subjects)
    page.body.append(top)
    detailed = el("section", id="details")
    detailed.append(el("h2", "36 个评测节点的完整指标"))
    detailed.append(el("p", "每个节点评测 134 题，每题采样四次，共 536 次回答。两台机器合计 19,296 次回答。"
                       "表格按 epoch 升序排列，同一 epoch 下按 K4、K8、K16、K32 排列。", **{"class":"note"}))
    headers = ["配置","Epoch","题数","首次正确率","Pass@1","Pass@2","Pass@3","Pass@4","通过题数",
               "平均 token","EOS 率","ChatEnd","BaseEOS","截断率","提取率","答对 0/1/2/3/4 次的题数"]
    detail_rows = []
    for e in EPOCHS:
        for g in GROUPS:
            r = rows[g,e]
            v = r["display_cells"][:]
            v.insert(12,f'{r["base_eos_rate"]:.2%}')
            detail_rows.append(v)
    detailed.append(table(headers, detail_rows))
    page.body.append(detailed)
    bottom = el("div", **{"class":"main"})
    disclosure = el("details")
    disclosure.append(el("summary", "指标定义、来源与核对范围"))
    for text in [
        "四组训练分别使用 4×80、8×40、16×20、32×10 条数据，每组均为 320 条。"
        "各组共用原有结构簇划分，K 表示覆盖的结构簇数，M 表示每簇样本数。",
        "Pass@1–3 根据每题四次结果的全部等大小组合估计。Pass@4 是四次中至少一次正确的题目比例。"
        "首次正确率仅使用每题第一次采样。EOS 包含 <|im_end|> 和 <|endoftext|>。",
        "已核对 36 个节点的题数、通过题数、0–4 次答对分布、Pass@1–4、各题型题数与通过数。"
        "各题型通过数之和等于总通过数。结束率和截断率的计数也与每节点 536 次回答一致。",
        "来源为显示到小数点后两位的 HTML 百分比及一位小数的平均长度。"
        "Pass@1–4 由完整的答对次数分布复算。BaseEOS 根据可唯一还原的 EOS 与 ChatEnd 计数相减获得。",
        "两份 HTML 未包含完整的题单哈希、提示词 token 哈希与模型版本。"
        "本次可核对汇总结构与数值，完整运行身份校验需使用原始 summary.json。"
        "七种题型的 HTML 仅提供 Pass@4，逐题答案及分题型 Pass@1 仍需原始结果。",
        "推理硬件与并发有差异，汇总结果无法单独区分硬件、采样与训练配置的影响。"
    ]:
        disclosure.append(el("p", text))
    for src in sources:
        disclosure.append(el("p", src["name"] + "　" + src["metadata"], **{"class":"note"}))
        disclosure.append(el("p", "文件 SHA-256 " + src["sha256"], **{"class":"note"}))
    bottom.append(disclosure)
    footer = el("footer")
    footer.append(el("p", "此文件可离线打开，已内嵌所有图表和合并数据。源文件的服务器相对链接未纳入本页。"))
    footer.append(el("button", "下载完整指标 CSV", type="button", id="download-csv"))
    footer.append(el("button", "下载合并数据 JSON", type="button", id="download-json"))
    bottom.append(footer)
    page.body.append(bottom)
    extra = el("style", """
    #tab-chat_end_rate:checked ~ #view-chat_end_rate,#tab-base_eos_rate:checked ~ #view-base_eos_rate{display:block}
    .chart svg{overflow:hidden}#subjects .subject-best{background:#e5f6f1;font-weight:650;color:#057568}
    footer button{font:inherit;border:1px solid #c6d4df;background:white;color:#204761;border-radius:6px;padding:7px 12px;margin:0 10px 8px 0;cursor:pointer}
    #subjects table{font-variant-numeric:tabular-nums}#subjects summary{font-size:15px}
    @media(max-width:680px){#details table{font-size:11px}#subjects th,#subjects td{padding:7px 5px}#subjects table{font-size:11px}}
    """)
    page.head.append(extra)
    payload = {"format":"math500-level5-merged-html-v1","questions":134,"attempts":4,"sources":sources,
               "epochs":EPOCHS,"groups":GROUPS,"rows":[rows[g,e] for e in EPOCHS for g in GROUPS],
               "csv_headers":headers,"csv_rows":detail_rows}
    embedded = el("script", id="report-data", type="application/json")
    embedded.string = json.dumps(payload,ensure_ascii=False).replace("<","\\u003c")
    page.body.append(embedded)
    page.body.append(el("script", """
    const merged = JSON.parse(document.querySelector('#report-data').textContent);
    function saveFile(name, content, type) {
      const url = URL.createObjectURL(new Blob([content], {type}));
      const link = document.createElement('a'); link.href = url; link.download = name;
      document.body.appendChild(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1500);
    }
    document.querySelector('#download-json').onclick = () => saveFile('math_L5_merged_data.json', JSON.stringify(merged,null,2),'application/json');
    document.querySelector('#download-csv').onclick = () => {
      const quote = x => '"' + String(x).replace(/"/g, '""') + '"';
      const csv = [merged.csv_headers, ...merged.csv_rows].map(r => r.map(quote).join(',')).join('\\r\\n');
      saveFile('math_L5_accuracy.csv','\\ufeff'+csv,'text/csv;charset=utf-8');
    };
    """))
    OUTPUT.write_text(str(page),encoding="utf-8",newline="\n")
    (WORK / "verification.json").write_text(json.dumps({
        "sources":sources,"nodes":len(rows),"subject_nodes":len(rows)*len(SUBJECTS),
        "attempts":len(rows)*536,"max_pass4":best/134,"max_nodes":winners,"all_arithmetic_checks":True,
        "output_sha256":hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    },ensure_ascii=False,indent=2),encoding="utf8")
    return payload


def main():
    sources, rows = [], {}
    for machine, path in FILES.items():
        src, result = read_report(machine,path)
        if rows.keys() & result.keys():
            raise ValueError("Duplicate model and epoch across sources")
        sources.append(src)
        rows.update(result)
    assert len(rows) == 36
    payload = make_report(sources,rows)
    print(OUTPUT)
    print("Validated 36 model/epoch rows and 252 subject rows")
    for g in GROUPS:
        group = [r for r in payload["rows"] if r["group"] == g]
        best = max(r["pass_at_4"] for r in group)
        print(g, f"peak={best:.2%}", [r["epoch"] for r in group if r["pass_at_4"] == best])


if __name__ == "__main__":
    main()
