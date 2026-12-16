#!/usr/bin/env python3
# ==============================================================================
# Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================

"""Chat with Qwen3-4B on two CV84X6 chips.

The bmodel is compiled with `llm_convert.py ... --num_device 2`: every
transformer layer runs on both chips and they add their partial results over
the chip-to-chip link. chat.cpp drives the two devices; this file handles the
tokenizer and the chat loop.

    python3 pipeline.py -m <bmodel> -c <tokenizer files> [-d 0,1] [-p "你好"]

The decoding is greedy (the model outputs the most likely token directly).
"""

import argparse
import time

import chat
from transformers import AutoTokenizer


class Qwen3():

    def __init__(self, args):
        # the two devices that hold the model, for example "0,1"
        self.devices = [int(d) for d in args.devid.split(",")]

        print("Load " + args.config_path + " ...")
        self.tokenizer = AutoTokenizer.from_pretrained(args.config_path, trust_remote_code=True)
        self.tokenizer.decode([0])  # warm up
        self.EOS = self.tokenizer.eos_token_id
        self.enable_thinking = args.enable_thinking
        self.max_new_tokens = args.max_new_tokens

        self.model = chat.Qwen()
        load_start = time.time()
        self.model.init(self.devices, args.model_path)
        print("\nLoad Time: {:.3f} s".format(time.time() - load_start))

    def __del__(self):
        self.model.deinit()

    def encode_tokens(self, question):
        text = self.tokenizer.apply_chat_template([{
            "role": "user",
            "content": question
        }],
                                                  tokenize=False,
                                                  add_generation_prompt=True,
                                                  enable_thinking=self.enable_thinking)
        return self.tokenizer(text).input_ids

    def run_once(self, question):
        """Answers one question, prints the answer and the speed."""
        tokens = self.encode_tokens(question)
        # one slot of the sequence is needed for the first answer token
        if len(tokens) >= self.model.SEQLEN:
            print("The question is {} tokens long; the limit is {}.".format(
                len(tokens), self.model.SEQLEN - 1))
            return
        print("\nAnswer: ", end="", flush=True)

        self.model.reset_profile()
        start = time.time()
        token = self.model.forward_first(tokens)
        prefill_time = time.time() - start
        prefill_profile = self.model.get_profile()
        self.model.reset_profile()

        # a word can be several tokens; it is printed once it is complete
        pending = []
        answer = []
        start = time.time()
        while token is not None and token != self.EOS and \
              self.model.history_length < self.model.SEQLEN:
            pending.append(token)
            word = self.tokenizer.decode(pending, skip_special_tokens=True)
            if "�" in word:
                token = self.model.forward_next()
                continue
            answer.extend(pending)
            pending = []
            print(word, end="", flush=True)
            if self.max_new_tokens and len(answer) >= self.max_new_tokens:
                break
            token = self.model.forward_next()
        decode_time = time.time() - start
        # the last token may be the end-of-text token, which is not printed
        generated = len(answer) + len(pending)
        steps = generated - 1  # tokens produced by the decode steps
        print()

        # flushed line by line: on a board whose driver corrupts host memory at
        # the first cascade launch the process can die at exit, after this
        print("FTL: {:.3f} s (prefill: {} tokens of the question in {} positions)".format(
            prefill_time, len(tokens), self.model.MAX_INPUT_LENGTH),
              flush=True)
        # print("Prefill time per stage:")
        # for name, ms in sorted(prefill_profile.items(), key=lambda kv: -kv[1]):
        #     print("  {:<24s} {:7.3f} ms".format(name, ms / 1e3), flush=True)
        if steps > 0:
            print("TPS: {:.2f} tokens/s ({} tokens in {:.3f} s)".format(
                steps / decode_time, steps, decode_time),
                  flush=True)
            # print("Decode time per token:")
            # for name, ms in sorted(self.model.get_profile().items(), key=lambda kv: -kv[1]):
            #     print("  {:<24s} {:7.3f} ms".format(name, ms / 1e3 / steps))

    def chat(self):
        """Starts an interactive session; every question starts a new chat."""
        print("""\n=================================================================
1. If you want to quit, please enter one of [/q, /quit, /exit]
=================================================================""")
        while True:
            question = input("\nQuestion: ")
            if question in ["/exit", "/q", "/quit"]:
                break
            self.run_once(question)


def main(args):
    model = Qwen3(args)
    if args.prompt is not None:
        model.run_once(args.prompt)
    else:
        model.chat()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # yapf: disable
    parser.add_argument('-m', '--model_path', type=str, required=True, help='path to the bmodel file')
    parser.add_argument('-c', '--config_path', type=str, default="../config", help='path to the tokenizer files')
    parser.add_argument('-d', '--devid', type=str, default='0,1', help='the two devices that hold the model')
    parser.add_argument('--enable_thinking', action='store_true', help="if set, the model thinks before it answers")
    parser.add_argument('--max_new_tokens', type=int, default=0, help='stop after this many answer tokens; 0 = no limit')
    parser.add_argument('-p', '--prompt', type=str, default=None,
                        help='If set, answer this one question and exit.')
    # yapf: enable
    args = parser.parse_args()
    main(args)
