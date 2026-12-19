"""Self-contained HTML for auditing question-only labels, plus joinable JSONL files."""
from collections import Counter
from html import escape

from dataset.action_annotation import atomic_text
from dataset.math_topics import TAXONOMY, TOPICS
from recipe.common import write_json, write_jsonl

STATUS = {'labeled': '已分类', 'pending': '待回收', 'no_question': '无可用题干',
          'invalid_output': '输出格式错误', 'api_error': 'API 错误', 'missing_response': '缺少回包'}
FLAGS = {'removed_section': '已去除附加段落', 'check_figure': '请核对图示', 'no_question': '无可用题干'}
STYLE = """<style>
body{margin:30px auto;padding:0 20px;max-width:1120px;background:#f5f7fa;color:#192c41;font:16px/1.55 system-ui,sans-serif}
h1{font-size:26px}h2{font-size:20px;margin:0}small{color:#526679}section,article{padding:18px;border:1px solid #dae2ea;
border-radius:12px;background:white;margin:10px 0}table{border-collapse:collapse;width:100%}td,th{text-align:left;
border-bottom:1px solid #e9edf1;padding:7px}th{font-size:14px;color:#526679}button,select,input{font:inherit;
padding:6px;border-radius:6px;border:1px solid #b9ccd8;background:white;color:#163b60;max-width:100%}
button{cursor:pointer;padding:2px 7px;margin:2px;font-size:14px}button:hover,button[aria-pressed=true]{background:#dbf3ed;color:#115646}
nav{position:sticky;top:0;padding:10px 0;background:#f5f7fa;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
pre{font:16px/1.55 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7fa;padding:12px}
article,details{overflow-wrap:anywhere}summary{cursor:pointer;color:#315b82}.review{color:#98410b}.ok{color:#066350}
@media(max-width:650px){nav{position:static}body{padding:0 6px}td,th{padding:3px;font-size:13px}section{padding:6px}}
</style>"""
SCRIPT = """<script>
const cards = Array.from(document.querySelectorAll('article')), filter = document.querySelector('#filter'),
      search = document.querySelector('#search'), buttons = document.querySelectorAll('button[data-topic]');
let topic = '';
function show() {
  let count = 0;
  const text = search.value.toLowerCase().trim();
  for (const card of cards) {
    card.hidden = (topic && !card.dataset.topic.startsWith(topic)) ||
      (filter.value && !card.dataset.flags.split(' ').includes(filter.value)) ||
      (text && !card.textContent.toLowerCase().includes(text));
    if (!card.hidden) count++;
  }
  for (const button of buttons) button.setAttribute('aria-pressed', String(button.dataset.topic === topic));
  document.querySelector('#count').textContent = '显示 ' + count + ' 题';
}
for (const button of buttons) button.onclick = () => {
  topic = button.dataset.topic;
  if (!topic) {filter.value = ''; search.value = '';}
  document.querySelector('#selection').textContent = topic || '全部';
  show();
};
filter.onchange = show; search.oninput = show; show();
</script>"""


def card(row):
    tid = row.get('topic_id', '')
    title = f'{tid} · {row["domain"]} / {row["topic"]}' if tid else STATUS[row['status']]
    reasons = [FLAGS[f] for f in row['input_flags']]
    if row.get('model_review'):
        reasons.append('模型建议复核')
    if tid == 'O01':
        reasons.append('其他')
    alt = row.get('alternative_topic_id')
    if alt:
        reasons.append(f'备选 {alt} · {TOPICS[alt][0]} / {TOPICS[alt][1]}')
    flags = [row['status'], *row['input_flags']]
    if row.get('escape_repaired'):
        flags.append('escape_repaired')
        reasons.append('已离线修复 JSON 转义')
        if row.get('reason_control_chars'):
            reasons.append('分类理由含控制字符，请核对原文')
    if row['needs_review']:
        flags.append('review')
    if row['status'] not in ('labeled', 'pending'):
        flags.append('failed')
    if alt:
        flags.append('alternate')
    original = ''
    if 'original_question' in row:
        original = ('<details><summary>查看清理前的 question 字段</summary>'
                    f'<pre>{escape(row["original_question"])}</pre></details>')
    note = row.get('reason') or row.get('error') or ''
    return (f'<article data-topic="{tid}" data-flags="{" ".join(flags)}">'
            f'<small>原始行号 {row["row_index"]} · {row["question_id"]}</small>'
            f'<h2>{escape(title)}</h2><span class="review">{escape(" · ".join(reasons))}</span>'
            f'<pre>{escape(row["question"] or "未提交")}</pre>{escape(note)}{original}</article>')


def report(out, plan, rows, *, repair_stats=None):
    folder = out / 'report'
    labeled = [r for r in rows if r['status'] == 'labeled']
    review = [r for r in rows if r['needs_review']]
    domain = Counter(r['domain'] for r in labeled)
    topic = Counter(r['topic_id'] for r in labeled)
    status = Counter(r['status'] for r in rows)
    n = len(labeled)
    failed = len(rows) - n - status['pending']
    summary = {'mode': plan['spec']['mode'], 'seed': plan['spec']['seed'], 'pool_size': plan['pool_size'],
               'pool_no_question': plan['pool_no_question'], 'total': len(rows), 'requests': plan['requests'],
               'reused_from_pilot': plan['reused'], 'labeled': n, 'pending': status['pending'],
               'failed_or_no_question': failed, 'status_counts': dict(status), 'needs_review': len(review),
               'alternative_labels': sum(bool(r['alternative_topic_id']) for r in labeled),
               'input_flags': dict(Counter(f for r in rows for f in r['input_flags'])),
               'domain_counts': {d: domain[d] for d in TAXONOMY}, 'topic_counts': {t: topic[t] for t in TOPICS}}
    if repair_stats is not None:
        summary['offline_repair'] = repair_stats
    write_jsonl(folder / 'results.jsonl', rows)
    write_jsonl(folder / 'needs_review.jsonl', review)
    fields = ('question_id', 'row_index', 'domain', 'topic_id', 'topic', 'alternative_topic_id', 'reason',
              'needs_review', 'reused_from_pilot')
    write_jsonl(folder / 'annotations.jsonl', ({k: r[k] for k in fields} for r in labeled))
    write_json(folder / 'summary.json', summary)
    phase = '试标' if plan['spec']['mode'] == 'pilot' else '全量'
    title = f'数学题领域与主题 · {phase} {len(rows)} 题'
    if repair_stats is not None:
        title += ' · 离线修复版'
    page = [f'<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{title}</title>{STYLE}<body><h1>{title}</h1>',
            f'<p class="ok">已分类 {n}　待回收 {status["pending"]}　未分类 {failed}　需复核 {len(review)}'
            f'　复用试标 {plan["reused"]}</p>',
            '<p>占比以已分类题目为分母，每题只计主标签。需复核可与已分类重叠。此处未与人工标签比对。</p>',
            '<section><h2>点击领域或主题筛选题目</h2><table><thead><tr><th>领域</th><th>题数</th>'
            '<th>占比</th><th>二级主题与题数</th></tr></thead><tbody>']
    repair_filter = ''
    if repair_stats is not None:
        page.insert(1, f'<p>原有 {repair_stats["labeled_before"]} 题已分类。'
                       f'本次检查 {repair_stats["attempted"]} 条 JSON 转义错误，'
                       f'修复 {repair_stats["repaired"]} 条，仍有 {repair_stats["unresolved"]} 条未通过校验。</p>')
        repair_filter = '<option value="escape_repaired">已离线修复</option>'
    for d, group in TAXONOMY.items():
        pct = f'{domain[d]/n:.1%}' if n else '—'
        buttons = ''.join(f'<button data-topic="{k}">{k} {v} · {topic[k]}</button>' for k, v in group.items())
        page.append(f'<tr><td><button data-topic="{next(iter(group))[0]}">{escape(d)}</button></td>'
                    f'<td>{domain[d]}</td><td>{pct}</td><td>{buttons}</td></tr>')
    page.append('</tbody></table></section><nav><button data-topic="">重置筛选</button><b id="selection"></b>'
                '<select id="filter" aria-label="复核筛选"><option value="">全部状态</option>'
                f'{repair_filter}'
                '<option value="review">需复核</option><option value="alternate">有备选标签</option>'
                '<option value="failed">未分类</option><option value="removed_section">已去除附加段落</option>'
                '<option value="check_figure">核对图示</option></select>'
                '<input type="search" id="search" placeholder="搜索行号、题干、题号或理由"><span id="count"></span></nav>')
    page.extend(card(r) for r in sorted(rows, key=lambda r: not r['needs_review']))
    atomic_text(folder / 'report.html', '\n'.join(page) + SCRIPT + '</body></html>')
    if repair_stats is None:  # Offline repair publishes the staged report before printing its final path.
        print(f'REPORT labeled={n}/{len(rows)} review={len(review)} pending={status["pending"]} '
              f'failed_or_no_question={failed} {folder / "report.html"}', flush=True)
