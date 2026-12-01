#!/usr/bin/env python3
"""Validate and summarize completed slot-6 real-stream evaluations."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import yaml


def read_result(path, expected_count, metrics, checkpoint=None):
    payload = json.loads(path.read_text())
    if len(payload['records']) != expected_count:
        raise ValueError(f'{path}: expected {expected_count} records')
    result = payload['results']
    for key in metrics:
        if not isinstance(result.get(key), (int, float)) or not math.isfinite(result[key]):
            raise ValueError(f'{path}: invalid {key}')
    config = yaml.safe_load((path.parent/'config.yaml').read_text())
    if config['args']['real'] is not True or config['model']['dino_backbone']['slot'] != 6:
        raise ValueError(f'{path}: not a real-stream slot-6 result')
    if checkpoint and config['model']['dino_codec']['checkpoint_path'] != str(checkpoint):
        raise ValueError(f'{path}: checkpoint path differs from audit')
    return {key: result[key] for key in metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[2])))
    parser.add_argument('--output-root', type=Path)
    parser.add_argument('--points', type=int, nargs='+', default=[120, 144, 192, 240])
    args = parser.parse_args()
    project = args.project_root.resolve()
    output = args.output_root or project/'logs/pqfcv2/stage2_slot6_20k/eval_completed'
    specs = {
        'ade': ('ade20k-val__dinov3-vitl16-slot6__PQFCv2-stage2__semseg', 2000, ['bpfp', 'bpp', 'semseg_mIoU']),
        'nyu': ('nyuv2-val__dinov3-vitl16-slot6__PQFCv2-stage2__depth', 654, ['bpfp', 'bpp', 'depth_rmse', 'depth_abs_rel', 'depth_a1']),
        'det': ('coco-val1k__dinov3-vitl16-slot6__PQFCv2-stage2__det', 1000, ['bpfp', 'bpp', 'det_AP', 'det_AP50', 'det_AP75']),
    }
    records = {}
    for n in args.points:
        root = output/f'N{n}'
        audit = json.loads((root/'checkpoint_audit.json').read_text())
        checkpoint = Path(audit['checkpoint'])
        if audit['n'] != n or audit['epochs_completed'] != 8 or audit['roundtrip_max_abs_difference'] != 0:
            raise ValueError(f'N={n}: checkpoint audit failed')
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != audit['checkpoint_sha256']:
            raise ValueError(f'N={n}: checkpoint changed after audit')
        tasks = {task: read_result(root/name/'result.json', count, fields, checkpoint)
                 for task, (name, count, fields) in specs.items()}
        gpu_path = root/'gpu_roundtrip_audit.json'
        gpu = json.loads(gpu_path.read_text()) if gpu_path.exists() else None
        if gpu and (gpu['samples'] != 50 or gpu['repeat_changed_labels'] or gpu['rans_changed_labels'] or
                    gpu['independent_forward_changed_samples'] or gpu['max_recon_diff_same_labels'] != 0 or
                    gpu['max_independent_forward_diff'] != 0):
            raise ValueError(f'N={n}: GPU codec audit failed')
        val_path = root/'val_postln_by_token.json'
        val = json.loads(val_path.read_text()) if val_path.exists() else None
        if val and (val['samples'] != 50 or not math.isclose(val['postln_all_mse'], audit['postln_all_mse'], rel_tol=1e-3, abs_tol=1e-6)):
            raise ValueError(f'N={n}: recomputed validation MSE differs from training history')
        warnings = []
        if tasks['det']['det_AP'] < 0.05:
            warnings.append('COCO AP 低于 0.05，检测精度严重下降。')
        if audit['val_loss_reduction_fraction'] < 0.05:
            warnings.append('最佳验证总损失相对第一轮下降不足 5%。')
        if audit.get('independent_forward_max_abs_difference', 0) != 0:
            warnings.append('CPU 独立前向与编码赋值存在差异；需要结合 GPU 实际赋值复核。')
        cpu_path = root/'cpu_assignment_diagnosis.json'
        cpu = json.loads(cpu_path.read_text()) if cpu_path.exists() else None
        if cpu and cpu.get('original_independent_forward_vs_compress_max_abs_difference', 0) != 0:
            warnings.append('CPU 曾出现一次独立赋值差异；原因未确定，GPU 50 样本复核见独立审计。')
        parity_path = root/'parity_audit.json'
        parity = json.loads(parity_path.read_text()) if parity_path.exists() else None
        records[str(n)] = {'audit': audit, 'gpu_codec_audit': gpu, 'validation_by_token': val, 'cpu_assignment_diagnosis': cpu,
                           'tasks': tasks, 'warnings': warnings, 'parity': parity}
    baseline_root = project/'logs/pqfcv2'
    baseline_names = {
        'ade': 'downstream_slot6/ade20k-val__dinov3-vitl16-slot6__PQFCv2-K256e32-l10-lr1e-3__semseg/result.json',
        'nyu': 'downstream_slot6/nyuv2-val__dinov3-vitl16-slot6__PQFCv2-K256e32-l10-lr1e-3__depth/result.json',
        'det': 'det_slot6/coco-val1k__dinov3-vitl16-slot6__PQFCv2-K256e32-l10-lr1e-3__det/result.json',
    }
    baseline = {task: read_result(baseline_root/baseline_names[task], specs[task][1], specs[task][2]) for task in specs}
    out = {'points': args.points, 'stage1_deployed_postln_all_mse': 0.002274363996222125,
           'stage1_tasks': baseline, 'records': records}
    (output/'summary_highN.json').write_text(json.dumps(out, indent=2)+'\n')
    has_patch = all(records[str(n)]['validation_by_token'] for n in args.points)
    val_header = '| N | 最佳 epoch | 验证 post-LN 全 token MSE |'
    if has_patch: val_header += ' 验证 post-LN patch MSE |'
    val_header += ' 总损失较首轮下降 |'
    lines = ['# PQFCv2 DINOv3 blk05 Stage 2', '',
             '全部任务均使用全量数据和真实码流；AP 与 AP50 分列。', '',
             'Stage 1 部署口径全 token post-LN MSE：0.002274。', '',
             val_header, '|---:|---:|---:|' + ('---:|' if has_patch else '') + '---:|']
    for n in args.points:
        a = records[str(n)]['audit']
        line = f"| {n} | {a['best_epoch']} | {a['postln_all_mse']:.6f} |"
        if has_patch: line += f" {records[str(n)]['validation_by_token']['postln_patch_mse']:.6f} |"
        lines.append(line + f" {a['val_loss_reduction_fraction']:.1%} |")
    if all(records[str(n)]['gpu_codec_audit'] for n in args.points):
        lines += ['', '四组均通过 50 张验证特征的 GPU 重复赋值及 rANS 码流往返检查。']
    for task, title in [('ade','ADE20K val2k'), ('nyu','NYU test654'), ('det','COCO val1k')]:
        keys = specs[task][2]
        lines += ['', f'## {title}', '', '| N | ' + ' | '.join(keys) + ' |', '|---:|' + '---:|'*len(keys)]
        lines.append('| Stage 1 | ' + ' | '.join(f'{baseline[task][k]:.4f}' for k in keys) + ' |')
        for n in args.points:
            m = records[str(n)]['tasks'][task]
            lines.append(f'| {n} | ' + ' | '.join(f'{m[k]:.4f}' for k in keys) + ' |')
    warnings = [(n, warning) for n in args.points for warning in records[str(n)]['warnings']]
    if warnings:
        lines += ['', '## 需关注', '']
        lines.extend(f'- N={n}: {warning}' for n, warning in warnings)
    parity = [(n, records[str(n)]['parity']) for n in args.points if records[str(n)]['parity']]
    if parity:
        lines += ['', '## 低 AP 复核', '']
        lines.extend(f'- N={n}: 50 张图真实码流与普通前向的检测指标一致：{result["detection_metrics_equal"]}。'
                     for n, result in parity)
    (output/'summary_highN.md').write_text('\n'.join(lines)+'\n')
    print(f'Wrote {output/"summary_highN.json"} and {output/"summary_highN.md"}', flush=True)


if __name__ == '__main__': main()
