"""CV84X6 文本回归：逐 token 比对自动调度和所有同宽连续窗口。"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

# 固定 Qwen3.5 的输入 token，不依赖分词器和外部分词配置。
PROMPT = [248045, 846, 198, 14202, 513, 488, 30, 248046,
          198, 248045, 74455, 198, 248068, 271, 248069, 271]


def generate(model_path, mask, limit):
    import chat
    import numpy as np

    ids = np.array(PROMPT, np.int32)
    model = chat.Qwen3_5()
    if mask:
        model.init(0, model_path, core_mask=mask)
    else:
        model.init(0, model_path)
    try:
        model.forward_embed(ids)
        tokens = [model.forward_first(np.tile(np.arange(len(ids), dtype=np.int32), 3))]
        while len(tokens) < limit and tokens[-1] != 248046 and model.history_length < model.SEQLEN:
            pos = np.full(3, model.history_length - 1, np.int32)
            tokens.append(model.forward_next(pos))
        if len(set(tokens)) < 2 or any(t < 0 or t >= 248320 for t in tokens):
            raise RuntimeError(f'无效的生成序列: {tokens}')
        print('TOKENS', json.dumps(tokens), flush=True)
    finally:
        model.deinit()


def run(model_path, mask, limit):
    # 每个配置都从全新进程开始，避免复用上一次的缓存或运行时状态。
    cmd = [sys.executable, str(Path(__file__).resolve()), model_path,
           '--worker', str(mask), '--tokens', str(limit)]
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, timeout=180)
    for line in result.stdout.splitlines():
        if line.startswith('TOKENS '):
            tokens = json.loads(line[7:])
            print(f'mask={mask:#x} count={len(tokens)} first={tokens[:8]}', flush=True)
            return tokens
    raise RuntimeError(f'未收到掩码 {mask:#x} 的推理结果')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model')
    parser.add_argument('--width', type=int, choices=(1, 2, 3, 4), default=2,
                        help='模型最宽网络使用的核数，默认 2')
    # 已知的 prefill position 覆盖在短问题的第 21 个 ID 才表现出来。
    parser.add_argument('--tokens', type=int, default=32, help='最多生成的 ID 数（含首 ID）')
    parser.add_argument('--reference', type=Path,
                        help='独立保序参考 JSON，首条用例必须为相同的 16 token 短问题')
    parser.add_argument('--worker', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.tokens < 2:
        parser.error('--tokens 至少为 2')
    if args.worker is not None:
        generate(args.model, args.worker, args.tokens)
    else:
        golden = None
        if args.reference:
            case = json.loads(args.reference.read_text(encoding='utf-8'))[0]
            if case['prompt'] != PROMPT or not case['ids']:
                parser.error('参考输入不匹配或输出为空')
            golden = case['ids'][:args.tokens]
        masks = [0] + [((1 << args.width) - 1) << start for start in range(5 - args.width)]
        for mask in masks:
            got = run(args.model, mask, args.tokens)
            if golden is None:
                golden = got
            elif got != golden:
                k = next((i for i, (x, y) in enumerate(zip(got, golden)) if x != y),
                         min(len(got), len(golden)))
                raise RuntimeError(f'掩码 {mask:#x} 第 {k+1} 个 ID 不同：'
                                   f'实际 {got[k:k+1]}，期望 {golden[k:k+1]}')
        print('PASS')
