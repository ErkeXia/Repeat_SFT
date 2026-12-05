"""CPU helpers for action-occurrence embeddings, normalized means and Ward cuts."""
from collections import Counter, defaultdict
import csv
from html import escape
import io
import json
from pathlib import Path
import re

import numpy as np
from recipe.common import write_json, write_jsonl


def canonical_action(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('open_action must be a nonempty string')
    return ' '.join(text.split()).casefold()


def read_steps(source, expected_questions=250):
    """One input file only, to avoid counting both a summary and per-question exports."""
    source = Path(source)
    if source.is_dir():
        source = source / 'extracted_250.jsonl'
    text = source.read_text(encoding='utf-8-sig')
    records = json.loads(text) if source.suffix.lower() == '.json' else [json.loads(s) for s in text.splitlines() if s.strip()]
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list):
        raise ValueError('Expected a JSON array, a question object, or JSONL records')
    result, seen, questions, nested_questions = [], set(), set(), set()
    for record_number, record in enumerate(records, 1):
        qid = record.get('question_id') or record.get('id')
        if not isinstance(qid, str) or not qid.strip():
            raise ValueError(f'Record {record_number}: missing question_id/id')
        nested = 'steps' in record
        steps = record['steps'] if nested else [record]
        if not isinstance(steps, list) or not steps:
            raise ValueError(f'{qid}: steps must be a nonempty list')
        if nested and qid in nested_questions:
            raise ValueError(f'Duplicate question record: {qid}')
        if nested:
            nested_questions.add(qid)
        questions.add(qid)
        for position, step in enumerate(steps, 1):
            step_id = step.get('step_id', position if nested else None)
            if not isinstance(step_id, (int, str)) or isinstance(step_id, bool) or not str(step_id).strip():
                raise ValueError(f'{qid}: missing/invalid step_id')
            key = (qid, str(step_id))
            if key in seen:
                raise ValueError(f'Duplicate question/step identity: {key}')
            seen.add(key)
            action = canonical_action(step.get('open_action'))
            desc = step.get('desc')
            if not isinstance(desc, str) or not desc.strip():
                raise ValueError(f'{key}: desc must be a nonempty string')
            result.append({'step_index': len(result), 'question_id': qid, 'step_id': step_id,
                           'row_index': record.get('row_index'), 'record_number': record_number,
                           'open_action': step['open_action'], 'normalized_action': action, 'desc': desc,
                           'embedding_text': f'Action: {step["open_action"]}\nDescription: {desc}'})
    if expected_questions is not None and len(questions) != expected_questions:
        raise ValueError(f'Expected {expected_questions} questions, found {len(questions)}; wait for extraction to finish')
    if not result:
        raise ValueError('No steps')
    return source, result


def unit_vectors(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError('Expected a finite vector matrix')
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError('Zero/near-zero vector cannot be L2 normalized')
    return values / norms


def aggregate_actions(steps, embeddings):
    embeddings = unit_vectors(embeddings)
    if len(embeddings) != len(steps):
        raise ValueError('Step/vector alignment mismatch')
    grouped = defaultdict(list)
    for i, step in enumerate(steps):
        grouped[step['normalized_action']].append(i)
    actions, means = [], []
    for action_index, name in enumerate(sorted(grouped)):
        indices = grouped[name]
        center = unit_vectors(embeddings[indices].mean(axis=0, keepdims=True))[0]
        means.append(center)
        similarities = embeddings[indices] @ center
        ranked = sorted(zip(indices, similarities), key=lambda pair: (-float(pair[1]), pair[0]))
        representatives, seen = [], set()
        for i, similarity in ranked:
            desc_key = ' '.join(steps[i]['desc'].split())
            if desc_key in seen:
                continue
            seen.add(desc_key)
            representatives.append({**steps[i], 'cosine_to_action_mean': float(similarity)})
            if len(representatives) == 2:
                break
        actions.append({'action_index': action_index, 'action': name, 'frequency': len(indices),
                        'raw_name_counts': dict(sorted(Counter(steps[i]['open_action'] for i in indices).items())),
                        'step_indices': indices, 'representative_descriptions': representatives})
    return actions, np.asarray(means, dtype=np.float64)


def ward_cuts(actions, vectors, counts):
    from scipy.cluster.hierarchy import linkage, cut_tree
    if len(actions) != len(vectors) or len(actions) < max(counts) or min(counts) < 2:
        raise ValueError('Not enough distinct actions for requested cluster counts')
    vectors = np.asarray(vectors, dtype=np.float64)
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6):
        raise ValueError('Ward input must be the L2-normalized action mean vectors')
    # Observations, NOT cosine distances. Each distinct action is one unweighted leaf.
    tree = linkage(vectors, method='ward', metric='euclidean', optimal_ordering=False)
    cuts = cut_tree(tree, n_clusters=counts)
    reports = {}
    for column, k in enumerate(counts):
        groups = defaultdict(list)
        for action, label in zip(actions, cuts[:, column]):
            groups[int(label)].append(action)
        if len(groups) != k:
            raise ValueError(f'Expected exactly {k} clusters, obtained {len(groups)}')
        clusters = [{'tree_cut_label': label, 'step_frequency': sum(a['frequency'] for a in members),
                     'action_count': len(members),
                     'actions': sorted(members, key=lambda a: (-a['frequency'], a['action']))}
                    for label, members in groups.items()]
        clusters.sort(key=lambda c: (-c['step_frequency'], min(a['action'] for a in c['actions'])))
        for rank, cluster in enumerate(clusters, 1):
            cluster['frequency_rank'] = rank
            cluster['cluster_id'] = f'k{k}-c{rank:02d}'
        reports[k] = clusters
    return tree, reports


def export_reports(out, actions, tree, reports, summary):
    out.mkdir(exist_ok=True, parents=True)
    write_json(out / 'summary.json', summary)
    write_json(out / 'ward_tree.json', {'leaf_actions': [a['action'] for a in actions], 'linkage': tree.tolist(),
               'method': 'ward', 'metric': 'euclidean', 'leaf_weight': 'one per distinct action'})
    links = []
    for k, clusters in reports.items():
        folder = out / f'k{k:02d}'; folder.mkdir(exist_ok=True)
        write_json(folder / 'clusters.json', {'n_clusters': k, 'clusters': clusters})
        table, markdown = [], [f'# Ward 动作聚类：{k} 簇', '', '按簇内步骤总频次降序排列。', '']
        html = ['<!doctype html><meta charset="utf-8"><title>动作聚类</title>',
                '<style>body{max-width:1200px;margin:30px auto;font:16px/1.6 sans-serif}table{border-collapse:collapse;width:100%}td,th{border:1px solid #bbb;padding:8px;text-align:left}td{vertical-align:top}small{color:#555}</style>',
                f'<h1>Ward 动作聚类：{k} 簇</h1><p>每个独立动作名一个向量；簇按总步骤频次降序排列。'
                '代表描述取距离该动作均值向量最近的至多两条不同原始描述。</p>']
        for c in clusters:
            heading = f'{c["cluster_id"]} · {c["step_frequency"]} 步 · {c["action_count"]} 个动作名'
            html.append(f'<h2>{heading}</h2><table><tr><th>动作名</th><th>频次</th><th>代表描述与来源</th></tr>')
            markdown.extend([f'## {heading}', ''])
            for a in c['actions']:
                reps = a['representative_descriptions']
                table.append({'cluster_id': c['cluster_id'], 'cluster_step_frequency': c['step_frequency'],
                              'action': a['action'], 'action_frequency': a['frequency'],
                              'description_1': reps[0]['desc'], 'description_2': reps[1]['desc'] if len(reps) > 1 else ''})
                descriptions = ''.join(f'<p>{escape(r["desc"])}<br><small>row={r["row_index"]}; '
                    f'question_id={escape(r["question_id"])}; step_id={escape(str(r["step_id"]))}</small></p>' for r in reps)
                html.append(f'<tr><td>{escape(a["action"])}</td><td>{a["frequency"]}</td><td>{descriptions}</td></tr>')
                markdown.extend([f'- **{a["action"]}**：{a["frequency"]} 次', *[f'  - {r["desc"]}' for r in reps]])
            html.append('</table>'); markdown.append('')
        buffer = io.StringIO(newline='')
        writer = csv.DictWriter(buffer, fieldnames=list(table[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(table)
        (folder / 'actions.csv').write_text(buffer.getvalue(), encoding='utf-8')
        (folder / 'report.md').write_text('\n'.join(markdown), encoding='utf-8')
        (folder / 'report.html').write_text('\n'.join(html), encoding='utf-8')
        links.append(f'<li><a href="k{k:02d}/report.html">{k} 个候选簇</a></li>')
    (out / 'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>动作聚类候选方案</h1>'
        f'<p>{summary["questions"]} 题 · {summary["steps"]} 步 · {len(actions)} 个独立动作名</p>'
        '<p>各方案使用同一棵 Ward 树；频次为步骤出现次数，不是题目数。未自动合并同义动作名。</p>'
        '<ul>' + ''.join(links) + '</ul><p><a href="ward_tree.json">完整聚类树与叶节点顺序</a></p>', encoding='utf-8')
