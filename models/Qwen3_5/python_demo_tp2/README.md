# Qwen3.5 dual-chip

This project deploys the large model [Qwen3.5-4B-int4-AutoRound](https://huggingface.co/Qwen/Qwen3.5-4B-int4-AutoRound) on two CV84X6 chips. The model is converted to a bmodel using the [TPU-MLIR](https://github.com/sophgo/tpu-mlir) compiler with tensor parallelism (`--num_device 2`) and deployed with Python code on the two chips.

This document covers how to compile the bmodel and how to run it on two CV84X6 chips. The LLM compilation step can be skipped by downloading directly from the following links:

``` shell
pip3 install dfss
# cv84x6 512, 2 devices, llm only
python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3.5-4b-int4-autoround_w4bf16_seq512_cv84x6_4core_llm_only_static_20261221_162605.bmodel
```

## Compile the LLM model

This section describes how to compile an LLM into a dual-chip bmodel.

#### 1. Download `Qwen3.5-4B-int4-AutoRound` from HuggingFace

(Quite large; will take a long time)

``` shell
# Download the model
git lfs install
git clone git@hf.co:Qwen/Qwen3.5-4B-int4-AutoRound
```

#### 2. Download docker and start the container

``` shell
docker pull sophgo/tpuc_dev:latest

# myname1234 is just an example, you can set your own name
docker run --privileged --name myname1234 -v $PWD:/workspace -it sophgo/tpuc_dev:latest
```
The following assumes all work is done in the `/workspace` directory inside docker.

#### 3. Download the `TPU-MLIR` code and build it

(You can also directly download the pre-built release package and extract it)

``` shell
cd /workspace
git clone git@github.com:sophgo/tpu-mlir.git
cd tpu-mlir
source ./envsetup.sh  # activate the environment variables
./build.sh # build mlir
```

#### 4. Compile the model to generate the bmodel

``` shell
llm_convert.py -m /workspace/Qwen3.5-4B-int4-AutoRound -s 512 -c cv84x6 --llm_only --num_device 2 --out_dir qwen3.5_tp2
```
`--num_device 2` enables dual-chip tensor parallelism. Every transformer layer is split over the two chips by attention heads, and `lm_head` is split over the vocabulary. The linear-attention layers of Qwen3.5 keep their conv state and recurrent state on the chip that holds their heads. After compilation, `qwen3.5-xxx.bmodel` and `config` are generated in the specified directory `qwen3.5_tp2`.

The prefill nets are static: the prompt is padded to 512 positions with token 0, as in the single-device demo.

The demo in this folder runs text only and greedy decoding. Compile with `--llm_only` and without `--do_sample`; do not add `--dynamic`.

## Build and run the program

Please copy the program to the dual-chip CV84X6 environment before compiling. Then copy `qwen3.5-xxx.bmodel` and `config` there as well.

#### python demo

Build the library files to generate the `chat.cpython*.so` file, and copy that file to the directory of `pipeline.py`

``` shell
cd python_demo_tp2
mkdir build
cd build && cmake .. && make && cp *cpython* .. && cd ..
```
* python demo

By default, a tensor-parallel cascade net waits until both chips finish. Set `BMRT_CASCADE_ASYNC=1` so the launch returns without waiting, matching single-chip demos:

``` shell
export BMRT_CASCADE_ASYNC=1
python3 pipeline.py -m qwen3.5_xxx.bmodel -c ../config -d 0,1
```
model is the actual storage path of the bmodel; config is the configuration file generated when compiling the model; `-d/--devid` specifies the two devices that hold the model (default `0,1`).
* deep thinking is off by default; pass `--enable_thinking` to let the model think before it answers
* Programmatic (non-interactive) mode: specify a one-shot question with `-p/--prompt`; the program runs one inference and exits.

``` shell
export BMRT_CASCADE_ASYNC=1
python3 pipeline.py -m qwen3.5_xxx.bmodel -c ../config -d 0,1 -p "你好，请简单介绍一下你自己。"
```

The `chat` module and `tp2_test` need the runtime with the per-device mmap choice (`bmlib` built after 2026-12-17); with an older runtime the second chip is not initialised.

A standalone C++ test without Python is also built (`tp2_test`); it takes a bmodel and a file of token ids:

``` shell
export BMRT_CASCADE_ASYNC=1
./build/tp2_test qwen3.5_xxx.bmodel tokens.txt
```
