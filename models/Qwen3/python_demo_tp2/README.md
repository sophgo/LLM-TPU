# Qwen3 dual-chip

This project deploys the large model [Qwen3](https://huggingface.co/Qwen/Qwen3-4B-AWQ) on two CV84X6 chips. The model is converted to a bmodel using the [TPU-MLIR](https://github.com/sophgo/tpu-mlir) compiler with tensor parallelism (`--num_device 2`) and deployed with Python code on the two chips.

This document covers how to compile the bmodel and how to run it on two CV84X6 chips. The LLM compilation step can be skipped by downloading directly from the following links:

``` shell
pip3 install dfss
# cv84x6 512, 2 devices
python3 -m dfss --url=open@sophgo.com:/ext_model_information/LLM/LLM-TPU/qwen3-4b-awq_w4f16_seq512_cv84x6_4core_static_2_devices_20261215_204532.bmodel
```

## Compile the LLM model

This section describes how to compile an LLM into a dual-chip bmodel.

#### 1. Download `Qwen3-4B-AWQ` from HuggingFace

(Quite large; will take a long time)

``` shell
# Download the model
git lfs install
git clone git@hf.co:Qwen/Qwen3-4B-AWQ
```

#### 2. Download docker and start the container

``` shell
docker pull sophgo/tpuc_dev:latest

# myname1234 is just an example, you can set your own name
docker run --privileged --name myname1234 -v $PWD:/workspace -it sophgo/tpuc_dev:latest
```
The following assumes all work is done in the `/workspace` directory inside docker.

#### 2. Download the `TPU-MLIR` code and build it

(You can also directly download the pre-built release package and extract it)

``` shell
cd /workspace
git clone git@github.com:sophgo/tpu-mlir.git
cd tpu-mlir
source ./envsetup.sh  # activate the environment variables
./build.sh # build mlir
```

#### 3. Compile the model to generate the bmodel

``` shell
# If prompted about a transformers version issue, run: pip3 install transformers -U
llm_convert.py -m /workspace/Qwen3-4B-AWQ -s 512 --quantize w4f16 -c cv84x6 --num_device 2 --out_dir qwen3_tp2
```
`--num_device 2` enables dual-chip tensor parallelism. After compilation, `qwen3-xxx.bmodel` and `config` are generated in the specified directory `qwen3_tp2`.

The demo in this folder runs greedy decoding only. Do not compile with `--do_sample`.

## Build and run the program

Please copy the program to the dual-chip CV84X6 environment before compiling. Then copy `qwen3-xxx.bmodel` and `config` there as well.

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
python3 pipeline.py -m qwen_xxx.bmodel -c ../config -d 0,1
```
model is the actual storage path of the bmodel; config is the configuration file generated when compiling the model; `-d/--devid` specifies the two devices that hold the model (default `0,1`).
* deep thinking is off by default; pass `--enable_thinking` to let the model think before it answers
* Programmatic (non-interactive) mode: specify a one-shot question with `-p/--prompt`; the program runs one inference and exits.

``` shell
export BMRT_CASCADE_ASYNC=1
python3 pipeline.py -m qwen_xxx.bmodel -c ../config -d 0,1 -p "你好，请简单介绍一下你自己。"
```

A standalone C++ test without Python is also built (`tp2_test`); it takes a bmodel and a file of token ids:

``` shell
export BMRT_CASCADE_ASYNC=1
./build/tp2_test qwen_xxx.bmodel tokens.txt
```
