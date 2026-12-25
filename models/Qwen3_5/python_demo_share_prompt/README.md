# Qwen3.5 shared prompt

Use a single-device `--use_history_kv` bmodel and its matching tokenizer.
Both dynamic and [static multi-stage](../README.md#static-multi-stage-prefill)
prefill are supported. This directory builds independently.

```sh
cmake -S . -B build -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)"
cmake --build build && cp build/chat*.so .
python3 pipeline.py -m /path/to/model.bmodel -c /path/to/config --prompt test.txt
```

As in Qwen3, `--prompt` names a UTF-8 text file. The demo processes it once
without generating an answer. Ask a question, then a different one, then repeat
the first. In greedy mode the first and third answers should match. `/clear`
keeps the prompt; `/exit` quits. Prompt and question lengths include template
tokens and must leave room for generation. With static prefill, the prompt and
each question must individually fit the largest stage. Only dynamic models split long inputs.
For image and video inputs use the [C++ demo](../cpp_demo_share_prompt/).
