# MiniCPM5

This project deploys [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (MoE) and [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) (dense) on CV84X6/BM1684X. Each model is converted into a bmodel via the [TPU-MLIR](https://github.com/sophgo/tpu-mlir) compiler, and deployed to a PCIE environment or a SoC environment with a Python demo.

This document covers how to compile the bmodels and how to run them in the CV84X6/BM1684X environment.

## MiniCPM5-15B-A2.5B (MoE)

### Model

| Item | Value |
|------|-------|
| Total / active parameters | 15B / 2.5B |
| Layers | 28 (layer 0 is a dense FFN, layers 1~27 are MoE) |
| Hidden size | 2048 |
| Routed experts | 160, top-16 per token, intermediate size 512 |
| Shared expert | 1, intermediate size 512 |
| Attention | 32 Q heads / 2 KV heads, head dim 128, gated |
| Vocabulary | 130560 |

### Compile the LLM Model

This section describes how to compile the model into a bmodel.

#### 1. Download the Model

> Note: the official int4 checkpoint is published under the name `MiniCPM5-15B-A2.5B-GPTQ`, but its weights are actually in **AWQ** format: `config.json` has `"quant_method": "awq"` (4-bit, group size 128) and the tensors are `qweight / scales / qzeros`. The `GPTQ` in the directory name is historical only — no conversion is needed. `--quantize auto` detects AWQ and compiles it as **w4f16**, so just pass the checkpoint directory as downloaded.

``` shell
git lfs install
git clone https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GPTQ
# make sure the safetensors are fully downloaded (git lfs pull), not LFS pointer stubs
```

#### 2. Download docker and Start the Container

``` shell
docker pull sophgo/tpuc_dev:latest

# myname1234 is just an example, you can set your own name
docker run --privileged --name myname1234 -v $PWD:/workspace -it sophgo/tpuc_dev:latest
```
The following assumes that the environment is in the `/workspace` directory of docker.

#### 3. Download the `TPU-MLIR` Code and Compile It

``` shell
cd /workspace
git clone git@github.com:sophgo/tpu-mlir.git
cd tpu-mlir
source ./envsetup.sh  # activate the environment variables
./build.sh # compile mlir
```

#### 4. Compile the Model to Generate the bmodel

Static compilation. The bmodel always processes `-s` positions, so the first-token latency does not depend on the actual input length:

``` shell
llm_convert.py -m /workspace/MiniCPM5-15B-A2.5B-GPTQ -s 512 --quantize auto -c cv84x6 --num_core 4 -o minicpm5_15b
```

Dynamic compilation. The prefill blocks then take the input length as a dynamic dimension (`[max:1, max:512, max:2048]`) instead of a fixed 512:

``` shell
llm_convert.py -m /workspace/MiniCPM5-15B-A2.5B-GPTQ -s 512 --quantize auto -c cv84x6 --num_core 4 --dynamic -o minicpm5_15b_dyn
```

After compilation, `minicpm5-xxx.bmodel` and `config` are generated in the specified directory.

#### GGUF input

A GGUF checkpoint can be deployed as well. The GGUF weights are first dequantized and re-quantized to int4 (group size 128) into an AWQ-format checkpoint, then compiled with the same command above (`--quantize auto`). The helper script `gguf_to_awq.py` (in this directory) uses the official AWQ checkpoint as a template for tensor names, shapes and types and needs the `gguf` Python package (`pip install gguf`):

``` shell
python3 gguf_to_awq.py <model.gguf> <official AWQ model dir> <converted model dir>
llm_convert.py -m <converted model dir> -s 512 --quantize auto -c cv84x6 --num_core 4 --dynamic -o minicpm5_15b_gguf_dyn
```

Note that GGUF support here is a **double quantization** (the GGUF weights are int4/int6, then round-to-nearest int4 is applied again), so accuracy is lower than the official AWQ int4 checkpoint, see the accuracy table below.

### Compile and Run the Program

Please copy the program to the PCIE environment or SoC environment before compiling. Then copy `minicpm5-xxx.bmodel` and `config` over.

#### python demo

Compile the library files to generate the `chat.cpython*.so` file, and copy this file to the directory containing `pipeline.py`

``` shell
cd python_demo
mkdir build
cd build && cmake .. && make && cp *cpython* .. && cd ..
```

* python demo

``` shell
python3 pipeline.py -m minicpm5_xxx.bmodel -c config
```
model is the actual model storage path; config is the configuration file path. Use the `config` directory produced by the same compile.

### Performance

MiniCPM5-15B-A2.5B (AWQ int4, w4f16) measured on CV84X6 (4 cores).

| Platform | Cores | Precision | Seq length | Mode | FTL (s) | TPS (tokens/s) | Device memory (MB) |
|----------|-------|-----------|------------|------|--------:|---------------:|-------------------:|
| CV84X6 (SoC) | 4 | w4f16 | 512 | static | 1.78 ~ 1.83 | 39 ~ 40 | 15415 |
| CV84X6 (SoC) | 4 | w4f16 | 512 | dynamic | 0.53 ~ 0.69 | 40 | 8237 |
| CV84X6 (SoC) | 4 | w4f16 | 2048 | dynamic | 0.65 (median 0.61) | 41.3 | 8300 |

Notes:
- **FTL** = first-token latency (prompt processing + first decode); **TPS** = steady-state decode tokens/s.
- Static: FTL was measured with prompts of 23, 29, 59 and 67 tokens and stays within the range above, because the static bmodel processes all 512 positions regardless of the prompt length.
- Dynamic (seq 512): the prefill blocks process only the actual prompt length, so FTL scales with the prompt (median 0.58 s over 2200 questions with prompt lengths 72 ~ 288 tokens). The same bmodel also uses about half the device memory because prefill and decode share the weights.
- Dynamic (seq 2048): measured over all 29461 questions of the full dataset below (prompts up to 997 tokens): FTL mean 0.653 s / median 0.607 s / p90 0.776 s, TPS mean 41.25, device memory 8300 MB, model load 5.6 s, no mbox timeouts. Static seq 2048 is much slower on first-token latency (FTL ~5.2 s, every block computes all 2048 positions): on the first 1150 CEVAL questions it got 76.87 % with FTL 5.23 s / TPS 41.6.
- Loading the model takes about 60 s (static) / 27 s (dynamic, seq 512) / 5.6 s (dynamic, seq 2048). The combined (single-file) bmodel of the dynamic build is 8.63 GB (seq 512) / 8.65 GB (seq 2048); the static combined file is 16.13 GB.

### Accuracy

0-shot accuracy on public datasets, greedy decoding, same prompt set. Two suites are reported: seq length 512 with a sampled subset (500 questions each for CEVAL/CMMLU/MMLU/ARC, 200 for GSM8K), and seq length 2048 with the full datasets (29461 questions in total).

#### seq 512 (sampled: 2200 questions)

| Dataset | AWQ int4 static | AWQ int4 dynamic | GGUF (Q4_K_M → int4) dynamic |
|---------|---------------:|-----------------:|-----------------------------:|
| CEVAL | 77.4 % | 77.8 % | 71.0 % |
| CMMLU | 80.0 % | 80.2 % | 72.8 % |
| MMLU | 76.4 % | 76.6 % | 69.8 % |
| ARC | 91.2 % | 91.4 % | 85.2 % |
| GSM8K | 27.5 % | 28.0 % | 12.0 % |

#### seq 2048 (full datasets: 29461 questions)

| Dataset | Questions | AWQ int4 dynamic | Host W4F16 reference (llama.cpp, CPU) |
|---------|----------:|-----------------:|--------------------------------------:|
| CEVAL | 1346 | 76.60 % (1031) | 76.97 % (1036) |
| ARC-Challenge | 1172 | 88.82 % (1041) | 89.25 % (1046) |
| CMMLU | 11582 | 79.38 % (9194) | 79.42 % (9198) |
| MMLU | 14042 | 76.66 % (10765) | 76.76 % (10778) |
| GSM8K | 1319 | 26.16 % (345) | — |
| Four-choice total | 28142 | **78.29 %** (22031) | **78.38 %** (22058) |

Notes:
- Static and dynamic bmodels of the AWQ checkpoint give the same accuracy at seq 512 (the two outputs are identical on 2017 of 2200 questions; the rest differ only in the tail of the generated text). At seq 2048 the static bmodel was only evaluated on the first 1150 CEVAL questions (76.87 %, same questions dynamic 76.43 %, identical outputs 1100/1150).
- GGUF is a double quantization as described above; its 4~7 point drop is expected.
- The host W4F16 reference uses the same weights dequantized from AWQ int4 to f16 (no bf16 intermediate) and the same question cards and greedy rule. Board vs host differs by +0.10 points in total, and 95.7 % of the questions (26924 / 28142) produce the identical token sequence; most of the rest are borderline questions where the two sides pick different answer letters.
- GSM8K at seq 512 is limited by the 512-token window: most questions need more than 400 generated tokens and are cut off before the final answer. At seq 2048, 726 of 1319 questions (55 %) still hit the window and are truncated; among the 593 questions that finish normally, 315 are correct (53.1 %).

## MiniCPM5-2B

This section describes how to compile MiniCPM5-2B and run it.

### Compile the LLM Model

#### 1. Download MiniCPM5-2B from HuggingFace

(Relatively large; will take a long time)

``` shell
git lfs install
git clone git@hf.co:openbmb/MiniCPM5-2B
# make sure the safetensors are fully downloaded (git lfs pull), not LFS pointer stubs
```

#### 2. Download docker and start the container

``` shell
docker pull sophgo/tpuc_dev:latest

# myname1234 is just an example, you can set your own name
docker run --privileged --name myname1234 -v $PWD:/workspace -it sophgo/tpuc_dev:latest
```
The following assumes that the environment is in the `/workspace` directory of the docker container.

#### 3. Download the `TPU-MLIR` code and compile it

(You can also directly download and extract the pre-compiled release package)

``` shell
cd /workspace
git clone git@github.com:sophgo/tpu-mlir.git
cd tpu-mlir
source ./envsetup.sh  # activate the environment variables
./build.sh # compile mlir
```

#### 4. Compile the model to generate the bmodel

``` shell
# If you are prompted about a transformers version issue, run pip3 install transformers -U
llm_convert.py -m /workspace/MiniCPM5-2B -s 512 --quantize bf16 -c bm1684x --out_dir minicpm5_2b
```

After compilation, `minicpm5-xxx.bmodel` and `config` are generated in the specified directory `minicpm5_2b`.

In addition, if the specified seqlen is relatively long, such as 8K, you can specify `--dynamic` compilation; the first-token latency will then vary with the actual length, as follows:
``` shell
llm_convert.py -m /workspace/MiniCPM5-2B -s 8192 --quantize bf16 -c bm1684x --dynamic --out_dir minicpm5_2b
```

## Compile and Run the Program

Please copy the program to the PCIE environment or SoC environment before compiling. Then copy `minicpm5-xxx.bmodel` and `config` over.

#### python demo

Compile the library files to generate the `chat.cpython*.so` file, and copy this file to the directory containing `pipeline.py`

``` shell
cd python_demo
mkdir build
cd build && cmake .. && make && cp *cpython* .. && cd ..
```

* python demo

``` shell
python3 pipeline.py -m minicpm5_xxx.bmodel -c config
```
model is the actual model storage path; config is the configuration file path
