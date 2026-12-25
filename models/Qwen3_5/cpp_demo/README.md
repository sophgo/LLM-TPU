## Compilation method (without the bundled sophon-opencv)

``` shell
# Install opencv dependencies
sudo apt update
sudo apt install libopencv-dev

# Compile
mkdir build && cd build 
cmake .. && make
```


## Compilation method (with the bundled /opt/sophon/sophon-opencv-latest)

You need to modify this line in CMakeLists.txt as follows:
```cmake
set(SOPHON_OPENCV TRUE)
```

Then compile
``` shell
mkdir build && cd build 
cmake .. && make
```

## Run
./pipeline -m bmodel_path -c config

### CV84X6 选核

不传 `--core_mask` 或设为 `0` 时由驱动自动分配。双核模型可传 `0x3`、`0x6`、`0xc`，
分别表示 `(0,1)`、`(1,2)`、`(2,3)`。单核子网络和辅助内存操作使用窗口首核。
窗口不能小于模型所需核数；指定核需使用支持核组的 bmrt、bmlib 和驱动。

```sh
./pipeline -m model.bmodel -c config --core_mask 0x6 -p '只回答数字：1+1 等于几？'
```

C++ 的 `Qwen3_5::init` 最后一个可选参数为 `core_mask`。Python 绑定对应
`model.init(0, 'model.bmodel', core_mask=0x6)`，Python 命令行也支持 `--core_mask`。
编译两个示例时都需保留上一级目录的 `core_dispatch.hpp` 和 `prefill_inputs.hpp`。不要同时加载两份不同的 bmlib。

### 多芯片兼容

- bm1684x、bm1688 不传 `--core_mask`（或设为 `0`）时保持 AUTO，并设置
  `BM_RUNTIME_SHARE_MEM` 共享 neuron 工作区，行为与修改前一致。
- 非零 `--core_mask` 只支持 cv84x6；其他芯片传入非零掩码会明确报错，不会静默回退。
- 两个示例的 CMake 都会优先包含仓库的 `support/include`，因此旧版 SDK 头文件
  没有 `BM_RUNTIME_NEURON_MEM_IN_LOAD_BMODEL` 时也能编译。
