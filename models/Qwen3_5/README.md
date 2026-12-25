# Qwen3_5

This project demonstrates deploying the multimodal large model [Qwen3.5](https://www.modelscope.cn/collections/Qwen/Qwen35) on BM1684X/BM1688. The model is converted into a bmodel using the [TPU-MLIR](https://github.com/sophgo/tpu-mlir) compiler and deployed to a PCIE environment or an SoC environment.

This model can be used for image or video recognition, and demos are provided in both python and cpp versions.

This document covers how to compile the bmodel and how to run the bmodel in BM1684X/BM1688 environments. The bmodel compilation step can be skipped by downloading directly from the following links:

``` shell
# =============== 1684x =====================
python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.5-2b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_dynamic_20260415_111517.bmodel
python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.5-4b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_dynamic_20260416_144422.bmodel
python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.5-9b-int4-autoround_w4bf16_seq2048_bm1684x_1dev_dynamic_20260416_150658.bmodel

# Supports 8K and historical context
python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.5-2b-int4-autoround_w4bf16_seq8192_bm1684x_1dev_history_dynamic_20260729_163715.bmodel

# =============== 1688 ======================
python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.5-2b-int4-autoround_w4bf16_seq2048_bm1688_2core_dynamic_20260415_212627.bmodel
python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.5-4b-int4-autoround_w4bf16_seq2048_bm1688_2core_dynamic_20260416_145112.bmodel

# Supports 8K and historical context
python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.5-2b-int4-autoround_w4bf16_seq8192_bm1688_2core_history_dynamic_20260728_111707.bmodel

# =============== cv84x6 ======================
python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.6-35b-a3b-int4-autoround_w4bf16_seq2048_cv84x6_4core_dynamic_20261027_164817.bmodel
```


## Compile the LLM model

This section describes how to compile the LLM into a bmodel.

#### 1. Download `Qwen3.5-2B` from ModelScope

(The file is large and will take a long time. Please download an AWQ or GPTQ quantized version, or quantize it yourself.)

``` shell
# Download the 2B model
git clone https://huggingface.co/Intel/Qwen3.5-2B-int4-AutoRound
```

#### 2. Download docker and start the container

``` shell
docker pull sophgo/tpuc_dev:latest

# myname1234 is just an example, you can set your own name
docker run --privileged --name myname1234 -v $PWD:/workspace -it sophgo/tpuc_dev:latest
```
The following assumes that the environment is in the docker `/workspace` directory.

#### 2. Download the `TPU-MLIR` code and compile it

(You can also directly download and extract a prebuilt release package.)

``` shell
cd /workspace
git clone git@github.com:sophgo/tpu-mlir.git
cd tpu-mlir
source ./envsetup.sh  # activate environment variables
./build.sh # compile mlir
```

#### 3. Compile the model to generate the bmodel

``` shell
# If you get transformers/torch version issues, run pip3 install transformers torchvision -U
# Here max_input_length specifies the maximum input length; if not specified, it defaults to the length specified by -s
llm_convert.py -m /workspace/Qwen3.5/Qwen3.5-2B-int4-AutoRound --max_input_length 1024  -s 2048  -c bm1684x --out_dir qwen3.5  --max_pixels 768,768
```
After compilation, `qwen3.5-2b-xxx.bmodel` and `config` are generated in the specified directory `qwen3.5`.

## Compile and run the program (python)

* Environment preparation
> (This must be done before running python_demo.)
``` shell
# If it is not python3.10, refer to "FAQ" to configure the environment
pip3 install torchvision transformers qwen_vl_utils
```

Compile the library files to generate the `chat.cpython*.so` file, then copy it to the `pipeline.py` directory.

``` shell
cd python_demo
mkdir build
cd build && cmake .. && make && cp *cpython* .. && cd ..

# run demo
python3 pipeline.py -m xxxx.bmodel -c config
```
model is the actual model storage path; config_path is the configuration file path.

The running result is as follows:

![](../../assets/qwen3.5.png)

## Compile and run the program (cpp)

``` shell
cd cpp_demo
mkdir build
cd build && cmake .. && make && cp pipeline .. && cd ..

# run demo
./pipeline -m xxx.bmodel -c config
```

### 多芯片与 CV84X6 选核

- bm1684x、bm1688 不传 `--core_mask`（或设为 `0`）时保持 AUTO，并设置
  `BM_RUNTIME_SHARE_MEM` 共享 neuron 工作区，行为与修改前一致。
- cv84x6 可通过 `--core_mask` 指定连续核窗口，例如双核模型传 `0x3`、`0x6`、`0xc`，
  分别表示 `(0,1)`、`(1,2)`、`(2,3)`；不传时由驱动自动分配。
- 非零 `--core_mask` 仅支持 cv84x6；其他芯片传入非零掩码会明确报错，不会静默回退。
- `python_demo` 与 `cpp_demo` 的 CMake 都会优先包含仓库的 `support/include`，
  因此旧版 SDK 头文件没有 `BM_RUNTIME_NEURON_MEM_IN_LOAD_BMODEL` 时也能编译。

CV84X6 上，普通和共享提示词示例的 Prefill 都使用实例私有的 position 和可选 mask。
每个分块只上传一次，避免 CDMA 与上一层 LA 争写共享工作区；同一分块的所有 FA
只读这份输入。分块之间复用前等待，不在每层等待。仍需保持一个实例单线程顺序调用，
不得并发改写 KV。复制示例源码时请带上上一级的 `prefill_inputs.hpp`，普通示例还需
`core_dispatch.hpp`。共享提示词示例维持上游接口，不提供选核选项。

普通 Python 示例可用 `python3 test_core_mask.py MODEL --width 2` 比较 AUTO 和所有
连续双核窗口。默认检查 32 个 ID，覆盖已知的第 21 个 ID 首差。若有独立保序参考，
追加 `--reference verified_ids.json --tokens 188`，参考格式为 `[{"prompt": [...],
"ids": [...]}]`（首条为 `who are you?` 的相同 16 个输入 ID）。不同
模型或不同输入不应共用参考，仅比较窗口一致性不能证明推理正确。

无需设备的输入缓冲回归（在仓库根目录执行）：

```bash
g++ -std=c++17 -Isupport/include models/Qwen3_5/tests/test_prefill_inputs.cpp -o /tmp/test_prefill_inputs
/tmp/test_prefill_inputs
```

## Advanced usage

### 1. Support for historical context

By default, the model does not support historical context; the `--use_history_kv` parameter is required;
specify the maximum length processed per prefill with `--chunk_length`; if not specified, it defaults to 1/4 of seq_length. When the actual input exceeds it, multiple prefill runs are performed;
the history KV length is fixed at seq_length.

As follows:
``` shell
# If you get transformers/torch version issues, run pip3 install transformers torchvision -U
llm_convert.py -m /workspace/Qwen3.5/Qwen3.5-4B-int4-AutoRound -s 8192 -c bm1684x --out_dir qwen3.5_kv --use_history_kv --chunk_length 1024
```
Both cpp_demo and python_demo support it. Type clear to clear the history.
As follows:
```
./pipeline -m qwen3.5_xxxx.bmodel -c config --prompt "@story.txt what is it talking about ?"
```

A `@<path>` token ending in `.txt` or `.md` is replaced inline with the file's
contents; any other `@<path>` attaches an image or video.

#### Static multi-stage prefill

Both `python_demo` and `cpp_demo` automatically select prefill stages based on the input length.

``` shell
llm_convert.py -m /workspace/Qwen3.5/Qwen3.5-2B-int4-AutoRound -s 2048 -c bm1688 \
  --input_length_list 512+256+128+64 --use_history_kv --chunk_length 512 \
  --llm_only --out_dir qwen3.5_static_kv
```

1) `--input_length_list`: join positive lengths with `+`, at least 64 tokens apart.
   Do not combine with `--dynamic` or `--max_input_length`. Use batch 1, one device and no MTP.
2) With `--use_history_kv`, the largest stage sets `--chunk_length` and must not exceed half of `-s`.
   Omit both `--use_history_kv` and `--chunk_length` for ordinary static prefill.

#### Shared prompt

With `--use_history_kv`, the [Python](python_demo_share_prompt/) and
[C++](cpp_demo_share_prompt/) demos prefill a common prompt once and restore
its KV cache, convolution and recurrent states before each independent question.
Both support the static stages above and dynamic history models. Python takes
`--prompt FILE`; C++ accepts `--prompt "@file.txt"` or inline text.
Shared mode uses the largest static stage that fits the remaining tokens.
Below the smallest stage, it processes real tokens one at a time without
sampling, so padding cannot change the linear-attention states. A smaller
minimum stage reduces this tail cost.

### 2. LLM-only mode (skip the vision tower)

For text-only workloads you can compile the bmodel without the vision tower
(ViT) to save device memory and reduce the bmodel size. Add `--llm_only` to
the compile command (note: `--max_pixels` is no longer required in this mode):

``` shell
llm_convert.py -m /workspace/Qwen3.5/Qwen3.5-2B-int4-AutoRound -s 2048 \
  -c bm1684x --out_dir qwen3.5_llm_only --llm_only
```

The resulting bmodel contains no `vit` network. Both demos detect this at load
time and print `LLM-only bmodel loaded (no vit)`; image/video input is disabled.
If a prompt still contains an `@<path>` image/video attachment, the demo prints
a warning ("This model is LLM-only (no vit); image/video input is not supported.
Falling back to plain-text inference.") and runs the text portion of the prompt
as usual, instead of aborting.

### 3. Multi-resolution ViT

Supports multi-resolution ViT to improve vision latency across image sizes. Usage:

``` shell
llm_convert.py -m /workspace/Qwen3.5/Qwen3.5-2B-int4-AutoRound -s 2048 \
  --max_input_length 1024 --max_pixels 768,768+384,384 \
  --quantize w4bf16 -c bm1684x --out_dir qwen3.5_2b_multi
```

`--max_pixels`: multiple resolutions joined by `+`. Recommend 2x reduction each step; the
largest preferably within `768,768`. Both `python_demo` and `cpp_demo` select the stage
automatically. Use `--max_input_length` for a single text prefill length or
`--input_length_list` for static text stages, not both.

### 4. Multi-image batched VQA with ViT output caching

A common scenario is to run multiple VQA turns over the **same group of images**
(or the same video) with different text questions. Re-running the vision tower
(ViT) every turn is wasteful, since the ViT output for an image depends only on
the image content and is byte-deterministic on the TPU.

Both demos now accept **multiple image `@<path>` attachments** in a single prompt
and **cache the ViT output embeddings per image**, keyed by a content hash of the
image pixels plus its `grid_thw`. On a later turn that re-uses the same image(s),
the ViT `net_launch` is skipped entirely and the cached embeddings are copied
straight into the activation buffer — so the `Vision` timing on the second turn
drops to near zero while the answers stay identical. A single video per turn is
cached the same way, but as one whole-video entry.

```
# python demo
Question: @a.jpg @b.jpg Describe these two images.
# ... later, a different question over the same images:
Question: @a.jpg @b.jpg What is the difference between them?
# ... or the same video again:
Question: @clip.mp4 Summarize this video.
```

Notes:
- The cache is keyed by media **content**, not by file path, so it is safe across
  `/clear` (which clears chat history but keeps the ViT cache). Use `/clear_vit`
  to drop the cached ViT tensors and reclaim device memory.
- At most one video is supported per turn; mixing images and videos (or attaching
  more than one video) is rejected. Any number of images is supported.
- A video is cached **as a whole**: one entry holds the concatenated ViT outputs
  of all its temporal patches, so re-asking about the same video skips every
  per-patch ViT launch. The video cache is separate from the image cache, so a
  large video never evicts cached images. `python_demo` uses SHA-256 for the
  key, `cpp_demo` a 64-bit FNV-1a hash; both are scoped to their own process.
- The image cache holds up to 64 images and the video cache up to 4 videos
  (FIFO eviction each). Set `model.vit_cache_cap = 0` /
  `model.vit_video_cache_cap = 0` to disable either at runtime.

### 5. MTP speculative decoding (Qwen3.5 MTP checkpoints)

Qwen3.5 checkpoints that ship the MTP (multi-token prediction / NextN) draft
head — e.g. the `Qwen3.5-4B-MTP-GGUF` release, or any HF checkpoint with
`mtp_num_hidden_layers >= 1` and `mtp.*` weights — can be compiled with
`--mtp`.

```shell
# GGUF (Q4_0) with the MTP head; -q selects the activation/weight mode
llm_convert.py -m /workspace/Qwen3.5-4B-MTP-GGUF/Qwen3.5-4B-Q4_0.gguf \
    --mmproj /workspace/Qwen3.5-4B-MTP-GGUF/mmproj-F16.gguf \
    -q w4bf16 -s 2048 --max_input_length 1024 -c bm1684x \
    --mtp --mtp_draft_len 1 --mtp_vocab_size 32768 --out_dir qwen3.5_mtp
```

- `--mtp_draft_len N` proposes N draft tokens per step (default 1, i.e. two
  tokens verified per launch). Larger N raises the per-step cost of the verify
  nets; keep it at 1–2 unless the acceptance rate is very high.
- `--mtp_vocab_size V` truncates the draft head's vocabulary to the first V
  token ids (Qwen vocabularies put the common tokens first); 0 reuses the full
  `lm_head`. Drafts outside the truncated vocab are simply rejected, so output
  quality is unaffected — only the acceptance rate changes.
- limitations: greedy decoding only (`--do_sample` is rejected), no
  `--use_history_kv`, no LoRA, batch 1, single device.

### 6. LoRA adapter support

The bmodel can be compiled with LoRA support and then have a PEFT adapter
loaded at **runtime**, without recompiling. The adapter itself is never given
to the compiler — compilation only reserves zero-initialized LoRA placeholders
for each eligible linear layer, and the runtime writes the adapter weights into
those placeholders.

**Compile** with `--lora_max_rank R` (the maximum LoRA rank the bmodel will
accept; must be `>=` the adapter's rank). Qwen3.5 is a hybrid linear+full
attention model whose linear-attention op has no static codegen path, so
`--dynamic` is also required:

``` shell
llm_convert.py -m /workspace/Qwen3.5/Qwen3.5-0.8B \
  -s 2048 --max_input_length 1024 -q w4bf16 --lora_max_rank 16 \
  -c bm1684x --dynamic --out_dir qwen3.5_lora
```

**Run** with `-l/--lora <adapter_dir>`, where `<adapter_dir>` is a PEFT adapter
directory (a `adapter_config.json` + `adapter_model.safetensors` pair):

``` shell
python3 pipeline.py -m qwen3.5_lora_xxx.bmodel -c config -l /path/to/adapter_dir
```

Inside the interactive session, `/lora_clear` zeroes the adapter weights
(back to base-model behavior) and `/lora_load` reloads the adapter given to
`-l`.

Notes:
- Adapter weights are matched to bmodel layers by path suffix, so both the base
  `model.layers.*` naming and the VL `model.language_model.layers.*` naming used
  by Qwen3.5 checkpoints are accepted — no need to rename the adapter.
- The adapter's rank must not exceed the compile-time `--lora_max_rank`. Lower
  ranks are fine.
- LoRA is skipped for the linear-attention `in_proj_a` layer, which carries a
  bias that the compiler's LoRA path does not support; standard PEFT adapters do
  not target this layer, so this does not affect typical adapters.
- There is **no runtime performance overhead**: FTL/TPS are the same whether or
  not an adapter is loaded (the LoRA matmuls run alongside the base weights).
- Only the `python_demo` implements LoRA loading; `cpp_demo` does not.


## OvisOCR2 (GGUF)

[OvisOCR2](https://www.modelscope.cn/models/Abiray/OvisOCR2-GGUF) is a compact 0.8B end-to-end model for page-level document parsing, built on Qwen3.5-0.8B. It parses full document pages directly into clean Markdown (including LaTeX formulas, HTML tables, and layout components). This section covers deploying the GGUF version on BM1684X/BM1688.

#### 1. Download pre-compiled bmodel

``` shell
# =============== 1684x =====================
python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/ovisocr2-q8_0.gguf_w8bf16_seq2048_bm1684x_1dev_dynamic_20260728_110315.bmodel

# =============== 1688 ======================
python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/ovisocr2-q8_0.gguf_w8bf16_seq2048_bm1688_2core_dynamic_20260728_110556.bmodel
```

#### 2. Download GGUF weights from ModelScope

``` shell
pip install modelscope
modelscope download --model Abiray/OvisOCR2-GGUF OvisOCR2-Q8_0.gguf --local_dir ./
modelscope download --model Abiray/OvisOCR2-GGUF mmproj-BF16.gguf --local_dir ./
```

#### 3. Compile bmodel from GGUF

``` shell
cd /workspace/tpu-mlir && source ./envsetup.sh

# BM1688
llm_convert.py -m OvisOCR2-Q8_0.gguf --mmproj mmproj-BF16.gguf \
  -q w8bf16 -c bm1688 -s 2048 --max_input_length 1024 -o ovisocr2/
```

#### 4. Run inference

Use the same `python_demo` as Qwen3.5. Build and run:

``` shell
cd python_demo && mkdir build && cd build && cmake .. && make && cp *cpython* .. && cd ..
python3 pipeline.py -m ovisocr2_xxx.bmodel -c ../config
```

## FAQ

#### How to configure a python3.10 environment on SoC?

The installation process is as follows:

``` shell
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install python3.10 python3.10-dev
```

Python virtual environment configuration:

``` shell
cd /data
# Create a virtual environment (without pip)
python3.10 -m venv --without-pip myenv

# Enter the virtual environment
source myenv/bin/activate

# Install pip manually
curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py
python get-pip.py
rm get-pip.py

# Install dependency libraries
pip3 install torchvision pillow  transformers qwen_vl_utils -U

```

#### How many tokens does one image occupy?

Formula: $ tokens = height × width ÷ 32 ÷ 32 $
For example, a 768x768 image occupies 576 tokens.

#### How many tokens does a video occupy?

In this example, the video size defaults to 1/4 of the image size. For example, in the 768x768 case, the size 384x384 is used, which means every two frames (`temporal_patch_size`) occupy 144 tokens.

The default is 1 frame per second.

A 20-second video takes 20 frames, for a total of $ 144 × 20 ÷ 2 = 1440 $ tokens.

#### How to quantize the model?

You can use HuggingFace official quantization tools:

* [AutoAWQ](https://huggingface.co/docs/transformers/main/en/quantization/awq)

* [AutoGPTQ](https://huggingface.co/docs/transformers/main/en/quantization/gptq)

You can also find pre-quantized models online, for example:

* https://huggingface.co/Intel/Qwen3.5-2B-int4-AutoRound

* https://huggingface.co/Intel/Qwen3.5-4B-int4-AutoRound

* https://huggingface.co/Intel/Qwen3.5-9B-int4-AutoRound

* https://huggingface.co/Intel/Qwen3.5-35B-A3B-int4-AutoRound
