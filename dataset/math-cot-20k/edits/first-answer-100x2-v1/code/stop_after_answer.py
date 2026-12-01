"""CPU-only, reviewed first-answer edits of the actual high/low 100-example lists."""
from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recipe.common import digest, file_hash, iter_jsonl, read_json, write_json, write_jsonl
from recipe.data import adapt_sft

STOP = "Now we have the final answer, so we should stop thinking."
SOURCE = ROOT / 'dataset/math-cot-20k/manual-curation/high-low-5-v1/selection.json'
REVIEW = ROOT / 'dataset/first_answer_review.json'
OUTPUT = ROOT / 'dataset/math-cot-20k/edits/first-answer-100x2-v1'
HEADING = re.compile(r'(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*)?Final Answers?:?(?:\*\*)?:?[ \t]*$')


def boxes(text):
    result = []
    for match in re.finditer(r'\\(?:boxed|fbox)\s*\{', text):
        depth = 1
        for i in range(match.end(), len(text)):
            if text[i] not in '{}':
                continue
            back = i - 1
            while back >= 0 and text[back] == '\\':
                back -= 1
            if (i - back - 1) % 2:
                continue
            depth += 1 if text[i] == '{' else -1
            if depth == 0:
                result.append({'start': match.start(), 'end': i + 1,
                               'content': text[match.end():i].strip()})
                break
        else:
            raise ValueError('Unclosed boxed command')
    return result


def normalized(text):
    # Only typographic normalization, never a general mathematical equivalence claim.
    text = re.sub(r'\\(?:left|right)\b', '', str(text))
    text = text.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
    text = text.replace('\\ ', ' ').replace('\\,', '').replace('\\!', '')
    text = re.sub(r'([_^])\{([a-zA-Z0-9]+)\}', r'\1\2', text)
    return re.sub(r'\s+', '', text)


def end_of_answer(text, after, limit):
    """Keep the full enclosing sentence, including units, +C and closing math marks."""
    blank = re.search(r'\n[ \t]*\n', text[after:limit])
    end = after + blank.start() if blank else limit
    # Decimal dots are not sentence boundaries; punctuation must precede space/end.
    punctuation = re.search(r'[.!?](?=\s|$)', text[after:end])
    return after + punctuation.end() if punctuation else end


def edit(raw, decision=None):
    decision = decision or {}
    text = raw['response']
    if not text.startswith('<think>') or text.count('<think>') != 1 or text.count('</think>') != 1:
        raise ValueError('Expected exactly one original think section')
    close = text.index('</think>')
    spans = boxes(text)
    nonempty = [(i, b) for i, b in enumerate(spans) if b['content']]
    if not nonempty:
        raise ValueError('No answer box; requires an explicit reviewed decision')
    first_index, first = nonempty[0]
    last_index = decision.get('last_box_index', first_index)
    last = spans[last_index]
    if first['start'] >= close:
        if 'reason_end_after' not in decision:
            raise ValueError('First box is outside think; review earlier unboxed conclusion')
        start = text.rfind('\n\n', 0, first['start']) + 2
    else:
        start = max(7, text.rfind('\n\n', 0, first['start']) + 2)
    preceding = [m for m in HEADING.finditer(text[:first['start']])]
    heading = preceding[-1] if preceding else None
    if heading and first['start'] - heading.end() < 350:
        start, body_start = heading.start(), heading.end()
    else:
        body_start = start
        # The paragraph may contain a long derivation before its last conclusion.
        # Move only the complete sentence containing the answer out of think.
        boundaries = list(re.finditer(r'[.!?][ \t\n]+(?=[A-Z])', text[start:first['start']]))
        if boundaries:
            start = body_start = start + boundaries[-1].end()
    limit = close if first['start'] < close else len(text)
    end = end_of_answer(text, last['end'], limit)
    final = text[body_start:end].strip()
    reason_end = start if first['start'] < close else close
    if 'reason_end_after' in decision:
        anchor = decision['reason_end_after']
        reason_end = text.index(anchor) + len(anchor)
        if reason_end > close:
            raise ValueError('Reviewed reasoning boundary is outside think')
    if 'final' in decision:
        final = decision['final']
    reasoning = text[7:reason_end].strip()
    # Quoted formatting instructions sometimes contain an empty \boxed{} template.
    empty_templates = len(re.findall(r'\\boxed\s*\{\s*\}', reasoning))
    reasoning = re.sub(r'\\boxed\s*\{\s*\}', 'a box', reasoning)
    result = '<think>\n' + reasoning + '\n\n' + STOP + '\n</think>\n\n**Final Answer**\n' + final + '\n'
    audit = {'original_boxes': spans, 'first_nonempty_box_index': first_index,
             'last_retained_box_index': last_index, 'reasoning_original_span': [7, reason_end],
             'final_original_span': [body_start, end], 'final_rewritten': 'final' in decision,
             'empty_format_placeholders_removed': empty_templates, 'review': decision,
             'original_characters': len(text), 'edited_characters': len(result),
             'retained_boxes': [b['content'] for b in boxes(final)]}
    return result, audit


def validate_response(text):
    if (text.count('<think>') != 1 or text.count('</think>') != 1
            or not text.startswith('<think>\n') or text.count(STOP) != 1
            or not text.split('</think>')[0].endswith(STOP + '\n')
            or len(list(HEADING.finditer(text))) != 1):
        raise ValueError('Expected one think, one closing sentence and one Final Answer')
    thought, final = text.split('\n</think>\n\n**Final Answer**\n')
    if boxes(thought) or not boxes(final) or any(not b['content'] for b in boxes(final)):
        raise ValueError('Only the final answer may contain nonempty boxes')
    if '</think>' in final or '<think>' in final:
        raise ValueError('Repeated thought after final answer')
    if final.count('$') % 2 or final.count('\\(') != final.count('\\)') or final.count('\\[') != final.count('\\]'):
        raise ValueError('Incomplete math delimiters in final answer')
    if re.search(r'\b(?:But wait|However|Let me|think again|check again)\b', final, re.I):
        raise ValueError('Continued reasoning after answer')


def source_rows(selection=SOURCE):
    import pyarrow.parquet as pq
    selection = Path(selection)
    manifest = read_json(selection)
    source = (selection.parent / manifest['source_file']).resolve()
    if file_hash(source) != manifest['source_sha256']:
        raise ValueError('Original dataset hash differs from the saved training lists')
    table = pq.read_table(source)
    rows = []
    for group in ('high', 'low'):
        ids = manifest['actual_training_lists'][group]
        if len(ids) != 100 or len(set(ids)) != 100:
            raise ValueError('Require the actual 100-row training list for each group')
        for index in ids:
            rows.append({'group': group, 'row_index': index, 'raw_record': table.slice(index, 1).to_pylist()[0]})
    if len({r['row_index'] for r in rows}) != 200:
        raise ValueError('The high/low training groups overlap')
    return rows, manifest


def build(out=OUTPUT, selection=SOURCE, reviews=REVIEW):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'Use a new output directory; preserving existing edits: {out}')
    originals, source = source_rows(selection)
    review = read_json(reviews)
    if review['source_sha256'] != source['source_sha256']:
        raise ValueError('Reviews are for another dataset version')
    rows, audits = [], []
    for original in originals:
        raw, index, group = original['raw_record'], original['row_index'], original['group']
        decision = review['decisions'].get(str(index), {})
        response, audit = edit(raw, decision)
        validate_response(response)
        different = len({re.sub(r'\s+', '', b['content']) for b in audit['original_boxes']}) > 1
        if different and not decision.get('different_boxes_review'):
            raise ValueError(f'Unreviewed differing boxes at row {index}')
        retained = audit['retained_boxes']
        if not (len(retained) == 1 and normalized(retained[0]) == normalized(raw['answer'])):
            if not decision.get('answer_verification'):
                raise ValueError(f'Nonliteral answer needs review at row {index}: {retained!r} vs {raw["answer"]!r}')
        parent = adapt_sft(raw, index)
        row = adapt_sft({**raw, 'response': response}, index)
        old_metrics = {k: row['original_metadata'].pop(k) for k in ('response_length', 'advantage') if k in row['original_metadata']}
        row['curation'] = {'revision': 'first-answer-100x2-v1', 'historical_group': group,
                          'original_sample_id': parent['sample_id'], 'original_response_sha256': digest(raw['response'].encode()),
                          'edited_response_sha256': digest(response.encode()), 'original_metrics': old_metrics,
                          'source_revision': source['source_revision'], 'stop_sentence': STOP}
        audit.update(group=group, row_index=index, sample_id=row['sample_id'], original_sample_id=parent['sample_id'],
                     gold_answer=raw['answer'], differing_box_contents=different,
                     answer_check='reviewed' if decision.get('answer_verification') else 'typographic_match_to_dataset_gold')
        rows.append(row)
        audits.append(audit)
    out.mkdir(parents=True)
    write_jsonl(out / 'originals.jsonl', originals)
    write_jsonl(out / 'edits.jsonl', audits)
    write_json(out / 'review_decisions.json', review)
    for group in ('high', 'low'):
        group_rows = [r for r in rows if r['curation']['historical_group'] == group]
        write_jsonl(out / group / 'train.jsonl', group_rows)
        for row in group_rows:
            path = out / group / 'samples' / f'row-{row["row_index"]:05d}.md'
            path.parent.mkdir(exist_ok=True)
            path.write_text(f'# {group} · row {row["row_index"]}\n\n## 题目\n\n{row["question"]}\n\n'
                            f'## 数据集短答案\n\n{row["answer"]}\n\n## 修改后回答\n\n{row["response"]}', encoding='utf-8')
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>High/Low 首次答案停止版</title>',
            '<style>body{max-width:1200px;margin:2em auto;font:16px/1.6 sans-serif}pre{white-space:pre-wrap;overflow-wrap:anywhere}'
            'article{border-top:1px solid #bbb;padding:1em}details{margin:1em 0}</style>',
            '<h1>High/Low 各 100 条：首次完整答案后停止</h1><p>按原始训练组保留。答案检查以数据集短答案及例外审阅为依据，'
            '不代表全部推导重新证明。不同 boxed 可能是分问、多个解或示例，见修改记录。</p>']
    for group in ('high', 'low'):
        html.append(f'<h2>{group} · 100 条</h2>')
        for row, original, audit in zip(rows, originals, audits):
            if original['group'] != group:
                continue
            esc = lambda v: escape(str(v))
            html.extend([f'<article id="row-{row["row_index"]}"><h3>row {row["row_index"]}</h3>',
                         f'<p>原文 {audit["original_characters"]} 字符 → 修改后 {audit["edited_characters"]} 字符；'
                         f'原 boxed {len(audit["original_boxes"])} 个；检查方式 {audit["answer_check"]}</p>',
                         '<h4>题目</h4><pre>' + esc(row['question']) + '</pre>',
                         '<p>数据集短答案：' + esc(row['answer']) + '</p>',
                         '<p>特别处理：' + esc(json.dumps(audit['review'], ensure_ascii=False)) + '</p>',
                         '<details><summary>原始完整回答</summary><pre>' + esc(original['raw_record']['response']) + '</pre></details>',
                         '<details><summary>修改后完整回答</summary><pre>' + esc(row['response']) + '</pre></details></article>'])
    (out / 'report.html').write_text('\n'.join(html) + '</html>\n', encoding='utf-8')
    summary = {'groups': {g: {'samples': 100,
                   'original_characters': sum(a['original_characters'] for a in audits if a['group'] == g),
                   'edited_characters': sum(a['edited_characters'] for a in audits if a['group'] == g)} for g in ('high', 'low')},
               'differing_box_rows': [a['row_index'] for a in audits if a['differing_box_contents']],
               'multiple_final_box_rows': [a['row_index'] for a in audits if len(a['retained_boxes']) > 1],
               'stop_sentence': STOP, 'token_lengths': 'Not recomputed: no tokenizer/model loaded locally'}
    write_json(out / 'summary.json', summary)
    (out / 'README.md').write_text(
        '# High/Low 各 100 条：首次完整答案后停止\n\n'
        '这两组严格使用历史 high/low 各 100 条行号，不是重新按似然排序。\n\n'
        '- [High 100 条 JSONL](high/train.jsonl)\n- [Low 100 条 JSONL](low/train.jsonl)\n'
        '- [原文与修改版阅读报告](report.html)\n- [逐条修改及原文字符位置](edits.jsonl)\n'
        '- [例外审阅记录](review_decisions.json)\n- [完整原始记录](originals.jsonl)\n\n'
        '每条只有一个 `<think>...</think>` 和一个 `**Final Answer**`。统一在思考段末尾添加：\n\n'
        f'> {STOP}\n\n'
        '默认保留首次有效 boxed 所在的完整结论句（包括单位、句号和数学闭合符号），'
        '把思考中的最终结论移到 `</think>` 后，删除后续复查、格式争论和重复解答。'
        '仅在思考后才有 boxed 的 8 条，以及特殊格式/多答案样本，使用逐条审阅的边界。'
        '15 条 boxed 内容不一致的样本均有专门记录；空盒引用不算答案。\n\n'
        '三条多分问题仍保留多个 boxed：high row 9801、12433，low row 17413。'
        '它们各只有一个 Final Answer，三个框分别回答三个问题，不是重复作答。'
        '多个解的方程组、三个连续数合为一盒；骑士题保留两个角色；积分保留 +C。\n\n'
        '正确性检查以数据集短答案为参考，对表示方式不同的答案单独审阅，部分代数/算术例外做了精确核算。'
        '不是重新证明 200 条推导全部正确，也没有统一重写首次作答之前的探索和验算。'
        '原题的翻译残留、含糊或背景数值问题保留，并在相关审阅中注明。\n\n'
        'JSONL 包含 question、messages、answer、修改后的 response、新 sample_id 和原 sample_id。'
        '问题/提示词/短答案保持原样；旧 response_length 和 advantage 移到 curation.original_metrics，'
        '避免当作修改后的长度或分数。修改后高/低标签只表示原历史组，不能当作新似然排名。\n\n'
        '未加载 tokenizer、模型或运行 GPU，也未下载新数据。这里只保存修改后的文本，'
        '训练前须在 VM 用原 tokenizer 重新编码、计算长度并验证监督范围；不是可直接替换旧 run 的恢复数据。\n\n'
        '仓库根目录校验：`python -B dataset/stop_after_answer.py --validate-only`。'
        '重新生成需使用新的 `--out`，程序拒绝覆盖已有版本。\n', encoding='utf-8')
    (out / 'code').mkdir()
    shutil.copy2(Path(__file__), out / 'code/stop_after_answer.py')
    write_json(out / 'manifest.json', {'format_version': 'first-answer-100x2-v1',
               'source_sha256': source['source_sha256'], 'source_revision': source['source_revision'],
               'actual_training_lists': source['actual_training_lists'], 'stop_sentence': STOP,
               'script_sha256': file_hash(Path(__file__)),
               'files': {p.relative_to(out).as_posix(): file_hash(p) for p in sorted(out.rglob('*')) if p.is_file()}})
    return summary


def validate_bundle(out=OUTPUT):
    out = Path(out)
    manifest = read_json(out / 'manifest.json')
    files = {p.relative_to(out).as_posix(): file_hash(p) for p in out.rglob('*')
             if p.is_file() and p != out / 'manifest.json'}
    if files != manifest['files']:
        raise ValueError('Edited dataset files changed or are missing')
    originals = {r['row_index']: r for r in iter_jsonl(out / 'originals.jsonl')}
    seen = set()
    for group in ('high', 'low'):
        rows = list(iter_jsonl(out / group / 'train.jsonl'))
        if [r['row_index'] for r in rows] != manifest['actual_training_lists'][group] or len(rows) != 100:
            raise ValueError('Historical group membership/order changed')
        for row in rows:
            validate_response(row['response'])
            old = originals[row['row_index']]
            parent = adapt_sft(old['raw_record'], row['row_index'])
            if old['group'] != group or row['curation']['historical_group'] != group:
                raise ValueError('Historical group differs from original')
            for key in ('question', 'question_id', 'messages', 'answer'):
                if row[key] != parent[key]:
                    raise ValueError(f'Changed original {key}')
            if (row['sample_id'] != digest([row['question_id'], row['response']])
                    or row['sample_id'] == parent['sample_id'] or row['sample_id'] in seen
                    or row['curation']['original_sample_id'] != parent['sample_id']
                    or digest(row['response'].encode()) != row['curation']['edited_response_sha256']
                    or digest(parent['response'].encode()) != row['curation']['original_response_sha256']):
                raise ValueError('Sample identity/provenance mismatch')
            seen.add(row['sample_id'])
    return {'high': 100, 'low': 100, 'validated': len(seen)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUTPUT)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    if not args.validate_only:
        print(json.dumps(build(args.out), ensure_ascii=False, indent=2))
    print(json.dumps(validate_bundle(args.out), ensure_ascii=False))
    print(f'Reading report: {args.out / "report.html"}')


if __name__ == '__main__':
    main()
