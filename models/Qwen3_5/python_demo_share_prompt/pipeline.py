# ==============================================================================
# Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================

import argparse
import time
from pathlib import Path


def encode(tokenizer, text, *, question):
    message = [{'role': 'user', 'content': text}]
    rendered = tokenizer.apply_chat_template(message, tokenize=False,
                                             add_generation_prompt=question,
                                             enable_thinking=False)
    return tokenizer(rendered, add_special_tokens=False).input_ids


def stream_answer(model, tokenizer, tokens):
    start = time.perf_counter()
    token = model.forward_first(tokens)
    first = time.perf_counter()
    pending = []
    answer = ''
    decoded = 0
    print('Answer: ', end='', flush=True)
    while token != tokenizer.eos_token_id:
        pending.append(token)
        word = tokenizer.decode(pending, skip_special_tokens=True)
        if '\ufffd' not in word:
            answer += word
            if model.check_stop(answer):
                break
            print(word, end='', flush=True)
            pending.clear()
        if model.token_length >= model.SEQLEN:
            break
        token = model.forward_next()
        decoded += 1
    elapsed = time.perf_counter() - first
    print(f'\nFTL: {first - start:.3f} s')
    if decoded and elapsed:
        print(f'TPS: {decoded / elapsed:.3f} token/s')


def main(args):
    import chat
    from transformers import AutoTokenizer

    prompt = args.prompt.read_text(encoding='utf-8')
    if not prompt.strip():
        raise ValueError('The shared prompt file is empty')
    tokenizer = AutoTokenizer.from_pretrained(args.config_path)
    prefix = encode(tokenizer, prompt, question=False)
    model = chat.Qwen()
    model.init(args.devid, args.model_path, args.config_path, args.do_sample, args.rep_window)
    try:
        if len(prefix) > model.input_limit():
            raise ValueError(f'Shared prompt has {len(prefix)} tokens; limit: {model.input_limit()}')
        model.forward_prompt(prefix)
        print(f'Shared prompt: {len(prefix)} tokens. Each question is independent. /exit to quit.')
        while True:
            try:
                question = input('\nQuestion: ').strip()
            except EOFError:
                break
            if question in ('/exit', '/q', '/quit'):
                break
            if not question or question in ('/clear', '/c', '/new'):
                continue
            tokens = encode(tokenizer, question, question=True)
            if not tokens or len(tokens) > model.input_limit():
                print(f'Invalid question length: {len(tokens)} tokens; limit: {model.input_limit()}')
                continue
            stream_answer(model, tokenizer, tokens)
    finally:
        model.deinit()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Qwen3.5 shared prompt (text only)')
    parser.add_argument('-m', '--model_path', required=True)
    parser.add_argument('-c', '--config_path', default='../config')
    parser.add_argument('-d', '--devid', type=int, default=0)
    parser.add_argument('--prompt', required=True, type=Path, help='UTF-8 shared prompt file')
    parser.add_argument('--do_sample', action='store_true')
    parser.add_argument('-w', '--rep_window', type=int, default=64)
    main(parser.parse_args())
