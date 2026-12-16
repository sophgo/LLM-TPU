//===----------------------------------------------------------------------===//
//
// Qwen3 dual-chip tensor-parallel demo (CV84X6, TP = 2).
//
// The bmodel is compiled with `llm_convert.py ... --num_device 2`. Each
// transformer layer is one cascade net (`block_i` for prefill, `block_cache_i`
// for decode) made of two per-device sub nets that exchange partial sums over
// the chip-to-chip link. The embedding and the decode embedding stay on the
// first device. `lm_head` is a cascade net as well (the Qwen3 tensor-parallel
// converter splits it over the devices): each device computes the logits of
// its share of the vocabulary and one all-reduce adds them.
//
// This file is the runtime of the demo. `pipeline.py` drives it through
// pybind11. tp2_test.cpp includes this file and is built with -DTP2_NO_PYBIND
// to run the same code from a plain C++ program.
//
// The runtime needs libfirmware_core.so next to libbmlib.so (in tpu_module):
// bm_memcpy_d2d_byte and bm_memset_device_ext run a firmware kernel from it.
// init() checks the copy once, because without that file it does nothing and
// does not report an error.
//
// Environment variables:
//   TP2_DUMP_DIR=<dir>  write the hidden states of every layer to <dir>
//                       (float16) for an offline comparison
//   TP2_TRACE=1         print the time of every step to stderr
//
//===----------------------------------------------------------------------===//

#include "bmruntime_interface.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#ifndef TP2_NO_PYBIND
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#endif

using Clock = std::chrono::steady_clock;

static double usSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

// Indexes of the tensors of one layer, inside the io lists of its cascade nets.
struct LayerIo {
  const bm_net_info_t *prefill = nullptr;
  const bm_net_info_t *decode = nullptr;
  std::vector<std::array<int, 3>> prefillIn;   // [device] input_states, position_ids, attention_mask
  std::vector<std::array<int, 3>> prefillOut;  // [device] output_states, k_cache, v_cache
  std::vector<std::array<int, 5>> decodeIn;    // [device] input_states, position_ids, attention_mask, history_k, history_v
  std::vector<std::array<int, 3>> decodeOut;   // [device] output_states, k_cache, v_cache
};

class Qwen {
public:
  void init(const std::vector<int> &devid, std::string model_path);
  void deinit();
  int forward_first(std::vector<int> &tokens);
  int forward_next();
  // Sets the k/v cache of every layer to zero. The engines never read a
  // position that holds no token (the mask hides it) and every prefill
  // rewrites the whole cache, so the demo does not need to call this.
  void clear_kv();
  std::map<std::string, double> get_profile() const { return profile; }
  void reset_profile() { profile.clear(); }

  int token_length = 0;
  int history_length = 0;
  int SEQLEN = 0;
  int MAX_INPUT_LENGTH = 0;
  int NUM_LAYERS = 0;
  bool lmhead_with_topk = false;
  std::string copy_mode; // how hidden states reach the second device
  std::vector<int> visited_tokens;
  std::string generation_mode = "greedy";

private:
  void init_by_names();
  void alloc_buffers();
  void prepare_inputs();
  void net_launch(const bm_net_info_t *net);
  // One layer. src[d] holds the hidden states that device d reads: both
  // devices must hold the same states.
  void launch_prefill(int layer, const bm_device_mem_t *src, int outBuf);
  void launch_decode(int layer, const bm_device_mem_t *src, int outBuf, size_t kvOffset);
  void copy_d2d(int devid, const bm_device_mem_t &dst, size_t dstOffset,
                const bm_device_mem_t &src, size_t srcOffset, size_t size);
  void copy_to_second(const bm_device_mem_t &src, const bm_device_mem_t &dst, size_t size);
  // Sends the output of the embedding nets to both devices. The first device
  // reads the output where it is, so only the second device gets a copy.
  void handoff(const bm_device_mem_t &embeddingOutput, int hiddenBuf, bool prefill);
  int lm_head(const bm_device_mem_t *hidden, size_t offset);
  int io_index(const bm_net_info_t *net, bool isInput, const char *name, int devid);
  void dump(const char *tag, int layer);
  std::string dump_dir;
  bm_tensor_t tensor(const bm_device_mem_t &mem, bm_data_type_t dtype, const bm_shape_t &shape) {
    bm_tensor_t t;
    bmrt_tensor_with_device(&t, mem, dtype, shape);
    return t;
  }
  static bm_device_mem_t view(const bm_device_mem_t &mem, size_t offset, size_t size) {
    return bm_mem_from_device(bm_mem_get_device_addr(mem) + offset, size);
  }
  void addProfile(const char *name, Clock::time_point t0) { profile[name] += usSince(t0); }

  struct DevBuffers {
    bm_device_mem_t posPrefill, maskPrefill;  // position ids / mask of the prefill
    bm_device_mem_t hiddenPrefill[2];         // hidden states passed between prefill layers
    bm_device_mem_t posDecode, maskDecode;    // position id / mask of one decode step
    bm_device_mem_t hiddenDecode[2];          // hidden states passed between decode layers
  };

  std::vector<int> device_ids;
  std::vector<bm_handle_t> handles;
  void *p_bmrt = nullptr;
  const bm_net_info_t *net_embed = nullptr;
  const bm_net_info_t *net_embed_cache = nullptr;
  const bm_net_info_t *net_lm = nullptr;
  bool lm_split = false;                // lm_head runs on both devices
  std::vector<int> lmIn, lmOut;         // [device] index of the lm_head tensors
  std::vector<bm_device_mem_t> tokenBuf; // [device] token id written by lm_head
  std::vector<LayerIo> layers;
  std::vector<DevBuffers> dev;
  std::vector<std::vector<bm_device_mem_t>> past_key;  // [layer][device]
  std::vector<std::vector<bm_device_mem_t>> past_value;
  bool use_c2c = false;             // chip-to-chip copy or through the host
  std::vector<uint8_t> staging;     // host memory for copies through the host
  uint16_t mask_value = 0xF0E2;
  size_t hidden_bytes = 0;         // hidden states of one token
  size_t hidden_prefill_bytes = 0; // hidden states of the whole prefill
  size_t kv_token_bytes = 0;       // k (or v) of one token
  size_t kv_bytes = 0;             // k (or v) of SEQLEN tokens
  std::map<std::string, double> profile; // microseconds per stage
};

// Prints the time of one step to stderr when TP2_TRACE is set.
class Trace {
public:
  explicit Trace(const char *name) : name(name), t0(Clock::now()), on(getenv("TP2_TRACE") != nullptr) {}
  ~Trace() {
    if (on)
      std::cerr << "[trace] " << name << " " << usSince(t0) / 1e3 << " ms" << std::endl;
  }

private:
  const char *name;
  Clock::time_point t0;
  bool on;
};

void Qwen::init(const std::vector<int> &devid, std::string model_path) {
  if (devid.size() != 2) {
    std::cerr << "This demo runs a tensor-parallel model on 2 devices, got "
              << devid.size() << std::endl;
    throw std::runtime_error("expected 2 devices");
  }
  device_ids = devid;
  std::cout << "Device [ ";
  for (auto d : devid)
    std::cout << d << " ";
  std::cout << "] loading ...." << std::endl;
  for (auto d : devid) {
    bm_handle_t h;
    bm_status_t status = bm_dev_request(&h, d);
    if (status != BM_SUCCESS) {
      std::cerr << "bm_dev_request(" << d << ") failed: " << status << std::endl;
      throw std::runtime_error("bm_dev_request failed");
    }
    handles.push_back(h);
  }

  p_bmrt = bmrt_create_ex(handles.data(), handles.size());
  if (!p_bmrt)
    throw std::runtime_error("bmrt_create_ex failed");
  bmrt_set_flags(p_bmrt, BM_RUNTIME_SHARE_MEM);
  std::cout << "Model [" << model_path << "] loading .... " << std::flush;
  auto t0 = Clock::now();
  if (!bmrt_load_bmodel(p_bmrt, model_path.c_str())) {
    std::cout << "failed" << std::endl;
    throw std::runtime_error("bmrt_load_bmodel failed");
  }
  std::cout << "Done! (" << usSince(t0) / 1e6 << " s)" << std::endl;

  init_by_names();
  alloc_buffers();
  prepare_inputs();
  const char *dump_dir_env = getenv("TP2_DUMP_DIR");
  if (dump_dir_env)
    dump_dir = dump_dir_env;
}

void Qwen::init_by_names() {
  auto is_exist = [](const char *name, const char **names, int num) {
    for (int i = 0; i < num; i++) {
      if (strcmp(name, names[i]) == 0) {
        return true;
      }
    }
    return false;
  };
  net_embed = bmrt_get_network_info(p_bmrt, "embedding");
  net_embed_cache = bmrt_get_network_info(p_bmrt, "embedding_cache");
  net_lm = bmrt_get_network_info(p_bmrt, "lm_head");
  if (!net_embed || !net_embed_cache || !net_lm)
    throw std::runtime_error("the bmodel has no embedding / embedding_cache / lm_head net");
  // A lm_head whose vocabulary is split over the devices (the default of the
  // Qwen3 tensor-parallel converter) is a cascade net: every device reads its
  // own copy of the hidden states and holds its share of the weight.
  // (a net of one device also carries this array, with the same device in it)
  lm_split = false;
  if (net_lm->input_loc_devices)
    for (int i = 0; i < net_lm->input_num; i++)
      lm_split |= net_lm->input_loc_devices[i] != net_lm->input_loc_devices[0];
  if (lm_split) {
    for (auto devid : device_ids) {
      lmIn.push_back(io_index(net_lm, true, "hidden_states", devid));
      lmOut.push_back(io_index(net_lm, false, "token_id", devid));
    }
    for (auto v : lmIn)
      if (v < 0)
        throw std::runtime_error("lm_head: the hidden_states input of a device is missing");
    for (auto v : lmOut)
      if (v < 0)
        throw std::runtime_error("lm_head: the token_id output of a device is missing");
  }
  const char **net_names = nullptr;
  auto num_nets = bmrt_get_network_number(p_bmrt);
  bmrt_get_network_names(p_bmrt, &net_names);
  layers.clear();
  for (int i = 0;; i++) {
    auto block_name = "block_" + std::to_string(i);
    auto cache_name = "block_cache_" + std::to_string(i);
    if (!is_exist(block_name.c_str(), net_names, num_nets) ||
        !is_exist(cache_name.c_str(), net_names, num_nets))
      break;
    LayerIo io;
    io.prefill = bmrt_get_network_info(p_bmrt, block_name.c_str());
    io.decode = bmrt_get_network_info(p_bmrt, cache_name.c_str());
    if (!io.prefill || !io.decode || io.prefill->stage_num != 1 || io.decode->stage_num != 1 ||
        io.prefill->is_dynamic || io.decode->is_dynamic)
      throw std::runtime_error("this demo expects static nets with one stage");
    // A cascade net lists every tensor once per device.
    for (auto devid : device_ids) {
      std::array<int, 3> pin{io_index(io.prefill, true, "input_states", devid),
                             io_index(io.prefill, true, "position_ids", devid),
                             io_index(io.prefill, true, "attention_mask", devid)};
      std::array<int, 3> pout{io_index(io.prefill, false, "output_states", devid),
                              io_index(io.prefill, false, "k_cache", devid),
                              io_index(io.prefill, false, "v_cache", devid)};
      std::array<int, 5> din{io_index(io.decode, true, "input_states", devid),
                             io_index(io.decode, true, "position_ids", devid),
                             io_index(io.decode, true, "attention_mask", devid),
                             io_index(io.decode, true, "history_k", devid),
                             io_index(io.decode, true, "history_v", devid)};
      std::array<int, 3> dout{io_index(io.decode, false, "output_states", devid),
                              io_index(io.decode, false, "k_cache", devid),
                              io_index(io.decode, false, "v_cache", devid)};
      for (auto v : pin)
        if (v < 0)
          throw std::runtime_error(block_name + ": a prefill input tensor is missing");
      for (auto v : pout)
        if (v < 0)
          throw std::runtime_error(block_name + ": a prefill output tensor is missing");
      for (auto v : din)
        if (v < 0)
          throw std::runtime_error(cache_name + ": a decode input tensor is missing");
      for (auto v : dout)
        if (v < 0)
          throw std::runtime_error(cache_name + ": a decode output tensor is missing");
      io.prefillIn.push_back(pin);
      io.prefillOut.push_back(pout);
      io.decodeIn.push_back(din);
      io.decodeOut.push_back(dout);
    }
    layers.push_back(io);
  }
  free(net_names);
  NUM_LAYERS = (int)layers.size();
  if (NUM_LAYERS == 0)
    throw std::runtime_error("the bmodel has no block_0 / block_cache_0 net");
  lmhead_with_topk = net_lm->stages[0].output_shapes[0].dims[1] == 1;
  if (!lmhead_with_topk)
    throw std::runtime_error("this demo expects lm_head to output the token id (top-k fused)");
  MAX_INPUT_LENGTH = net_embed->stages[0].input_shapes[0].dims[1];
  SEQLEN = layers[0].decode->stages[0].input_shapes[layers[0].decodeIn[0][3]].dims[1];
  if (net_embed->output_dtypes[0] == BM_FLOAT16) {
    mask_value = 0xF0E2; // float16
  } else if (net_embed->output_dtypes[0] == BM_BFLOAT16) {
    mask_value = 0xC61C; // bfloat16
  } else {
    throw std::runtime_error("the hidden states must be float16 or bfloat16");
  }
  printf("Num Layers: %d, prefill length: %d, max sequence length: %d\n", NUM_LAYERS,
         MAX_INPUT_LENGTH, SEQLEN);
  printf("lm_head: %s\n", lm_split ? "vocabulary split over the two devices" : "on the first device");
}

int Qwen::io_index(const bm_net_info_t *net, bool isInput, const char *name, int devid) {
  int num = isInput ? net->input_num : net->output_num;
  const char **names = isInput ? net->input_names : net->output_names;
  const int *devs = isInput ? net->input_loc_devices : net->output_loc_devices;
  // The outputs of a tensor-parallel layer carry the device as a suffix
  // (output_states.dev0), so a name matches itself and its suffixes.
  size_t len = strlen(name);
  for (int i = 0; i < num; i++) {
    bool same = !strncmp(names[i], name, len) && (names[i][len] == 0 || names[i][len] == '.');
    if (same && devs[i] == devid)
      return i;
  }
  return -1;
}

void Qwen::alloc_buffers() {
  auto &l0 = layers[0];
  const bm_shape_t &hidden_shape = l0.decode->stages[0].input_shapes[l0.decodeIn[0][0]];
  const bm_shape_t &kv_shape = l0.decode->stages[0].input_shapes[l0.decodeIn[0][3]];
  const bm_shape_t &kv_token_shape = l0.decode->stages[0].output_shapes[l0.decodeOut[0][1]];
  hidden_bytes = 2 * hidden_shape.dims[0] * hidden_shape.dims[1] * hidden_shape.dims[2];
  hidden_prefill_bytes = hidden_bytes * MAX_INPUT_LENGTH;
  kv_token_bytes = 2 * kv_token_shape.dims[0] * kv_token_shape.dims[1] *
                   kv_token_shape.dims[2] * kv_token_shape.dims[3];
  kv_bytes = kv_token_bytes * kv_shape.dims[1];
  dev.resize(handles.size());
  past_key.resize(NUM_LAYERS);
  past_value.resize(NUM_LAYERS);
  auto alloc = [this](int d, bm_device_mem_t &mem, size_t size) {
    if (bm_malloc_device_byte(handles[d], &mem, size) != BM_SUCCESS) {
      std::cerr << "bm_malloc_device_byte(" << size << ") failed on device " << device_ids[d]
                << std::endl;
      throw std::runtime_error("out of device memory");
    }
  };
  for (size_t d = 0; d < handles.size(); d++) {
    alloc(d, dev[d].posPrefill, MAX_INPUT_LENGTH * sizeof(int32_t));
    alloc(d, dev[d].maskPrefill, MAX_INPUT_LENGTH * MAX_INPUT_LENGTH * sizeof(uint16_t));
    alloc(d, dev[d].hiddenPrefill[0], hidden_prefill_bytes);
    alloc(d, dev[d].hiddenPrefill[1], hidden_prefill_bytes);
    alloc(d, dev[d].posDecode, sizeof(int32_t));
    alloc(d, dev[d].maskDecode, (SEQLEN + 1) * sizeof(uint16_t));
    alloc(d, dev[d].hiddenDecode[0], hidden_bytes);
    alloc(d, dev[d].hiddenDecode[1], hidden_bytes);
    for (int i = 0; i < NUM_LAYERS; i++) {
      past_key[i].resize(handles.size());
      past_value[i].resize(handles.size());
      alloc(d, past_key[i][d], kv_bytes);
      alloc(d, past_value[i][d], kv_bytes);
    }
  }
  if (lm_split) {
    tokenBuf.resize(handles.size());
    for (size_t d = 0; d < handles.size(); d++)
      alloc(d, tokenBuf[d], 64);
  }
}

// Fills what is the same for every prompt, and checks the two kinds of copy.
void Qwen::prepare_inputs() {
  visited_tokens.resize(SEQLEN, 0);

  // The prefill always runs MAX_INPUT_LENGTH tokens; padding is handled by the
  // mask, so position ids and mask are the same for every prompt.
  std::vector<int32_t> pos(MAX_INPUT_LENGTH);
  for (int i = 0; i < MAX_INPUT_LENGTH; i++)
    pos[i] = i;
  std::vector<uint16_t> mask(MAX_INPUT_LENGTH * MAX_INPUT_LENGTH, mask_value);
  for (int i = 0; i < MAX_INPUT_LENGTH; i++)
    for (int j = 0; j <= i; j++)
      mask[i * MAX_INPUT_LENGTH + j] = 0;
  for (size_t d = 0; d < handles.size(); d++) {
    bm_memcpy_s2d(handles[d], dev[d].posPrefill, pos.data());
    bm_memcpy_s2d(handles[d], dev[d].maskPrefill, mask.data());
  }

  // bm_memcpy_d2d_byte only works when the firmware module is installed, and
  // does nothing otherwise, so a known pattern is copied once.
  std::vector<uint16_t> pattern(hidden_bytes / 2), check(hidden_bytes / 2);
  for (size_t i = 0; i < pattern.size(); i++)
    pattern[i] = (uint16_t)(0x211 + i);
  int zero = 0;
  bm_memcpy_s2d_partial(handles[0], dev[0].hiddenDecode[0], pattern.data(), hidden_bytes);
  bm_memset_device_ext(handles[0], &zero, 1, dev[0].hiddenDecode[1]);
  bm_thread_sync(handles[0]);
  copy_d2d(0, dev[0].hiddenDecode[1], 0, dev[0].hiddenDecode[0], 0, hidden_bytes);
  bm_memcpy_d2s_partial(handles[0], check.data(), dev[0].hiddenDecode[1], hidden_bytes);
  if (check != pattern)
    throw std::runtime_error("bm_memcpy_d2d_byte copied nothing on device " +
                             std::to_string(device_ids[0]) +
                             ": install libfirmware_core.so next to libbmlib.so "
                             "(lib/tpu_module/libfirmware_core.so)");

  // The second device gets its hidden states with the chip-to-chip copy when
  // that works and moves the right bytes, otherwise through the host.
  staging.resize(hidden_prefill_bytes);
  use_c2c = false;
  copy_mode = "host";
  bm_memset_device_ext(handles[1], &zero, 1, dev[1].hiddenDecode[0]);
  bm_thread_sync(handles[1]);
  bm_device_mem_t src = view(dev[0].hiddenDecode[0], 0, hidden_bytes);
  bm_device_mem_t dst = view(dev[1].hiddenDecode[0], 0, hidden_bytes);
  std::fill(check.begin(), check.end(), 0);
  if (bm_memcpy_c2c(handles[0], handles[1], src, dst, false) == BM_SUCCESS) {
    bm_thread_sync(handles[1]);
    bm_memcpy_d2s_partial(handles[1], check.data(), dst, hidden_bytes);
    use_c2c = check == pattern;
  }
  if (use_c2c)
    copy_mode = "c2c";
  std::cout << "Hidden states to the second device: "
            << (use_c2c ? "chip-to-chip copy" : "through the host") << std::endl;

  // A fresh buffer may hold anything, even a float16 NaN, so the cache is
  // zeroed once here. Every prefill rewrites all of it afterwards.
  clear_kv();
}

void Qwen::deinit() {
  for (size_t d = 0; d < handles.size(); d++) {
    auto &b = dev[d];
    bm_free_device(handles[d], b.posPrefill);
    bm_free_device(handles[d], b.maskPrefill);
    bm_free_device(handles[d], b.hiddenPrefill[0]);
    bm_free_device(handles[d], b.hiddenPrefill[1]);
    bm_free_device(handles[d], b.posDecode);
    bm_free_device(handles[d], b.maskDecode);
    bm_free_device(handles[d], b.hiddenDecode[0]);
    bm_free_device(handles[d], b.hiddenDecode[1]);
    for (int i = 0; i < NUM_LAYERS; i++) {
      bm_free_device(handles[d], past_key[i][d]);
      bm_free_device(handles[d], past_value[i][d]);
    }
    if (lm_split)
      bm_free_device(handles[d], tokenBuf[d]);
  }
  if (p_bmrt)
    bmrt_destroy(p_bmrt);
  for (auto h : handles)
    bm_dev_free(h);
  handles.clear();
  p_bmrt = nullptr;
}

// bm_memcpy_d2d_byte starts a firmware kernel and returns before the kernel
// ends, so the device is synchronized before anything reads the destination.
void Qwen::copy_d2d(int devid, const bm_device_mem_t &dst, size_t dstOffset,
                    const bm_device_mem_t &src, size_t srcOffset, size_t size) {
  if (bm_memcpy_d2d_byte(handles[devid], dst, dstOffset, src, srcOffset, size) != BM_SUCCESS)
    throw std::runtime_error("bm_memcpy_d2d_byte failed on device " +
                             std::to_string(device_ids[devid]));
  bm_thread_sync(handles[devid]);
}

void Qwen::copy_to_second(const bm_device_mem_t &src, const bm_device_mem_t &dst, size_t size) {
  bm_status_t ret = BM_SUCCESS;
  if (use_c2c) {
    ret = bm_memcpy_c2c(handles[0], handles[1], view(src, 0, size), view(dst, 0, size), false);
    bm_thread_sync(handles[1]);
  } else {
    if (staging.size() < size)
      staging.resize(size);
    ret = bm_memcpy_d2s_partial(handles[0], staging.data(), src, size);
    if (ret == BM_SUCCESS)
      ret = bm_memcpy_s2d_partial(handles[1], dst, staging.data(), size);
  }
  if (ret != BM_SUCCESS)
    throw std::runtime_error("copy to the second device failed");
}

// Launch a net that runs on the first device only, on the memory of the net.
void Qwen::net_launch(const bm_net_info_t *net) {
  std::vector<bm_tensor_t> in(net->input_num), out(net->output_num);
  for (int i = 0; i < net->input_num; i++)
    in[i] = tensor(net->stages[0].input_mems[i], (bm_data_type_t)net->input_dtypes[i],
                   net->stages[0].input_shapes[i]);
  for (int i = 0; i < net->output_num; i++)
    out[i] = tensor(net->stages[0].output_mems[i], (bm_data_type_t)net->output_dtypes[i],
                    net->stages[0].output_shapes[i]);
  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in.data(), in.size(), out.data(),
                                   out.size(), true, false);
  if (!ret)
    throw std::runtime_error(std::string("launch failed: ") + net->name);
}

// One prefill layer: every device gets the same hidden states and writes its
// own part of the k/v cache and the (identical) reduced hidden states.
void Qwen::launch_prefill(int layer, const bm_device_mem_t *src, int outBuf) {
  auto &io = layers[layer];
  auto net = io.prefill;
  std::vector<bm_tensor_t> in(net->input_num), out(net->output_num);
  for (size_t d = 0; d < handles.size(); d++) {
    auto &idx = io.prefillIn[d];
    in[idx[0]] = tensor(src[d], (bm_data_type_t)net->input_dtypes[idx[0]],
                        net->stages[0].input_shapes[idx[0]]);
    in[idx[1]] = tensor(dev[d].posPrefill, (bm_data_type_t)net->input_dtypes[idx[1]],
                        net->stages[0].input_shapes[idx[1]]);
    in[idx[2]] = tensor(dev[d].maskPrefill, (bm_data_type_t)net->input_dtypes[idx[2]],
                        net->stages[0].input_shapes[idx[2]]);
    auto &odx = io.prefillOut[d];
    out[odx[0]] =
        tensor(dev[d].hiddenPrefill[outBuf], (bm_data_type_t)net->output_dtypes[odx[0]],
               net->stages[0].output_shapes[odx[0]]);
    out[odx[1]] = tensor(past_key[layer][d], (bm_data_type_t)net->output_dtypes[odx[1]],
                         net->stages[0].output_shapes[odx[1]]);
    out[odx[2]] = tensor(past_value[layer][d], (bm_data_type_t)net->output_dtypes[odx[2]],
                         net->stages[0].output_shapes[odx[2]]);
  }
  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in.data(), in.size(), out.data(),
                                   out.size(), true, false);
  if (!ret)
    throw std::runtime_error(std::string("launch failed: ") + net->name);
}

// One decode layer. The new k/v of the token go into the cache of the layer at
// kvOffset; the engines read the cache directly, so nothing is copied.
void Qwen::launch_decode(int layer, const bm_device_mem_t *src, int outBuf, size_t kvOffset) {
  auto &io = layers[layer];
  auto net = io.decode;
  std::vector<bm_tensor_t> in(net->input_num), out(net->output_num);
  for (size_t d = 0; d < handles.size(); d++) {
    auto &idx = io.decodeIn[d];
    in[idx[0]] = tensor(src[d], (bm_data_type_t)net->input_dtypes[idx[0]],
                        net->stages[0].input_shapes[idx[0]]);
    in[idx[1]] = tensor(dev[d].posDecode, (bm_data_type_t)net->input_dtypes[idx[1]],
                        net->stages[0].input_shapes[idx[1]]);
    in[idx[2]] = tensor(dev[d].maskDecode, (bm_data_type_t)net->input_dtypes[idx[2]],
                        net->stages[0].input_shapes[idx[2]]);
    in[idx[3]] = tensor(past_key[layer][d], (bm_data_type_t)net->input_dtypes[idx[3]],
                        net->stages[0].input_shapes[idx[3]]);
    in[idx[4]] = tensor(past_value[layer][d], (bm_data_type_t)net->input_dtypes[idx[4]],
                        net->stages[0].input_shapes[idx[4]]);
    auto &odx = io.decodeOut[d];
    out[odx[0]] =
        tensor(dev[d].hiddenDecode[outBuf], (bm_data_type_t)net->output_dtypes[odx[0]],
               net->stages[0].output_shapes[odx[0]]);
    out[odx[1]] = tensor(view(past_key[layer][d], kvOffset, kv_token_bytes),
                         (bm_data_type_t)net->output_dtypes[odx[1]],
                         net->stages[0].output_shapes[odx[1]]);
    out[odx[2]] = tensor(view(past_value[layer][d], kvOffset, kv_token_bytes),
                         (bm_data_type_t)net->output_dtypes[odx[2]],
                         net->stages[0].output_shapes[odx[2]]);
  }
  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in.data(), in.size(), out.data(),
                                   out.size(), true, false);
  if (!ret)
    throw std::runtime_error(std::string("launch failed: ") + net->name);
}

// With TP2_DUMP_DIR set, the hidden states of every layer are written to that
// directory (float16, [1, tokens, hidden]) for an offline comparison.
void Qwen::dump(const char *tag, int layer) {
  size_t tokens = !strcmp(tag, "prefill") ? (size_t)MAX_INPUT_LENGTH : 1;
  if (layer < 0) {
    // also the output of the embedding net itself
    std::vector<uint16_t> host(hidden_prefill_bytes / 2);
    bm_memcpy_d2s_partial(handles[0], host.data(), net_embed->stages[0].output_mems[0],
                          hidden_prefill_bytes);
    std::string path = dump_dir + "/prefill_embedding_net_output.bin";
    FILE *f = fopen(path.c_str(), "wb");
    if (f) {
      fwrite(host.data(), 1, hidden_prefill_bytes, f);
      fclose(f);
    }
  }
  size_t bytes = tokens * hidden_bytes;
  std::vector<uint16_t> host(bytes / 2);
  for (size_t d = 0; d < handles.size(); d++) {
    const bm_device_mem_t &mem =
        !strcmp(tag, "prefill") ? dev[d].hiddenPrefill[(layer + 1) % 2] : dev[d].hiddenDecode[(layer + 1) % 2];
    bm_memcpy_d2s_partial(handles[d], host.data(), mem, bytes);
    std::string step = strcmp(tag, "prefill") ? "_t" + std::to_string(token_length) : "";
    std::string path = dump_dir + "/" + tag + step + "_layer" + std::to_string(layer) + "_dev" +
                       std::to_string(device_ids[d]) + ".bin";
    FILE *f = fopen(path.c_str(), "wb");
    if (f) {
      fwrite(host.data(), 1, bytes, f);
      fclose(f);
    }
    // stderr is unbuffered, so the last line tells where a hanging run stopped
    std::cerr << "[dump] " << path << std::endl;
  }
}

// lm_head turns the hidden states of one token into the next token. hidden[d]
// is where device d holds those states (all devices hold the same states).
int Qwen::lm_head(const bm_device_mem_t *hidden, size_t offset) {
  auto t0 = Clock::now();
  int token = -1;
  if (lm_split) {
    std::vector<bm_tensor_t> in(net_lm->input_num), out(net_lm->output_num);
    for (size_t d = 0; d < handles.size(); d++) {
      in[lmIn[d]] = tensor(view(hidden[d], offset, hidden_bytes),
                           (bm_data_type_t)net_lm->input_dtypes[lmIn[d]],
                           net_lm->stages[0].input_shapes[lmIn[d]]);
      out[lmOut[d]] = tensor(tokenBuf[d], (bm_data_type_t)net_lm->output_dtypes[lmOut[d]],
                             net_lm->stages[0].output_shapes[lmOut[d]]);
    }
    auto ret = bmrt_launch_tensor_ex(p_bmrt, net_lm->name, in.data(), in.size(), out.data(),
                                     out.size(), true, false);
    if (!ret)
      throw std::runtime_error("launch failed: lm_head");
    bm_memcpy_d2s_partial(handles[0], &token, tokenBuf[0], sizeof(token));
  } else {
    copy_d2d(0, net_lm->stages[0].input_mems[0], 0, hidden[0], offset, hidden_bytes);
    net_launch(net_lm);
    bm_thread_sync(handles[0]);
    // exactly the token: the output memory of the net is larger than 4 bytes
    bm_memcpy_d2s_partial(handles[0], &token, net_lm->stages[0].output_mems[0], sizeof(token));
  }
  addProfile("lm_head", t0);
  return token;
}

void Qwen::handoff(const bm_device_mem_t &embeddingOutput, int hiddenBuf, bool prefill) {
  auto t0 = Clock::now();
  size_t bytes = prefill ? hidden_prefill_bytes : hidden_bytes;
  copy_to_second(embeddingOutput,
                 prefill ? dev[1].hiddenPrefill[hiddenBuf] : dev[1].hiddenDecode[hiddenBuf], bytes);
  addProfile(prefill ? "prefill_move_hidden" : "decode_move_hidden", t0);
}

int Qwen::forward_first(std::vector<int> &tokens) {
  // One slot of the sequence is needed for the token that the prefill produces.
  if (tokens.empty() || (int)tokens.size() >= SEQLEN) {
    std::cerr << "the prompt has " << tokens.size() << " tokens; this model takes 1 to "
              << SEQLEN - 1 << std::endl;
    throw std::runtime_error("prompt length not supported");
  }
  std::fill(visited_tokens.begin(), visited_tokens.end(), 0);
  std::copy(tokens.begin(), tokens.end(), visited_tokens.data());
  token_length = tokens.size();

  // embedding, on the first device
  auto t0 = Clock::now();
  auto &emb_in = net_embed->stages[0].input_mems[0];
  int zero = 0;
  bm_memset_device_ext(handles[0], &zero, 1, emb_in);
  bm_memcpy_s2d_partial(handles[0], emb_in, tokens.data(), token_length * sizeof(int));
  net_launch(net_embed);
  bm_thread_sync(handles[0]);
  addProfile("prefill_embedding", t0);

  // The first layer reads the output of the embedding where it is.
  const bm_device_mem_t &emb_out = net_embed->stages[0].output_mems[0];
  handoff(emb_out, 0, true);
  if (!dump_dir.empty())
    dump("prefill", -1); // the output of the embedding, before the first layer

  t0 = Clock::now();
  for (int i = 0; i < NUM_LAYERS; i++) {
    bm_device_mem_t src[2] = {i == 0 ? emb_out : dev[0].hiddenPrefill[i % 2],
                              dev[1].hiddenPrefill[i % 2]};
    Trace step("prefill layer");
    launch_prefill(i, src, (i + 1) % 2);
    if (!dump_dir.empty())
      dump("prefill", i);
  }
  addProfile("prefill_layers", t0);

  bm_device_mem_t last[2] = {dev[0].hiddenPrefill[NUM_LAYERS % 2],
                             dev[1].hiddenPrefill[NUM_LAYERS % 2]};
  int token = lm_head(last, (token_length - 1) * hidden_bytes);
  visited_tokens[token_length] = token;
  token_length += 1;
  history_length = token_length;
  return token;
}

int Qwen::forward_next() {
  int cur_token = visited_tokens[token_length - 1];
  // positions from history_length - 1 on hold no token yet
  std::vector<uint16_t> mask(SEQLEN + 1, 0);
  for (int i = history_length - 1; i < SEQLEN; i++)
    mask[i] = mask_value;
  int32_t position_id = history_length - 1;

  auto t0 = Clock::now();
  {
    Trace step("decode inputs");
    for (size_t d = 0; d < handles.size(); d++) {
      bm_memcpy_s2d(handles[d], dev[d].posDecode, &position_id);
      bm_memcpy_s2d(handles[d], dev[d].maskDecode, mask.data());
    }
  }
  bm_memcpy_s2d(handles[0], net_embed_cache->stages[0].input_mems[0], &cur_token);
  net_launch(net_embed_cache);
  bm_thread_sync(handles[0]);
  addProfile("decode_embedding", t0);

  const bm_device_mem_t &emb_out = net_embed_cache->stages[0].output_mems[0];
  handoff(emb_out, 0, false);

  // the k/v of this token go to the end of the cache
  size_t kv_offset = (token_length - 1) * kv_token_bytes;
  t0 = Clock::now();
  for (int i = 0; i < NUM_LAYERS; i++) {
    bm_device_mem_t src[2] = {i == 0 ? emb_out : dev[0].hiddenDecode[i % 2],
                              dev[1].hiddenDecode[i % 2]};
    Trace step("decode layer");
    launch_decode(i, src, (i + 1) % 2, kv_offset);
    if (!dump_dir.empty())
      dump("decode", i);
  }
  addProfile("decode_layers", t0);

  bm_device_mem_t last[2] = {dev[0].hiddenDecode[NUM_LAYERS % 2], dev[1].hiddenDecode[NUM_LAYERS % 2]};
  int token = lm_head(last, 0);
  visited_tokens[token_length] = token;
  token_length += 1;
  history_length += 1;
  return token;
}

void Qwen::clear_kv() {
  int value = 0;
  for (size_t d = 0; d < handles.size(); d++) {
    for (int i = 0; i < NUM_LAYERS; i++) {
      bm_memset_device_ext(handles[d], &value, 1, past_key[i][d]);
      bm_memset_device_ext(handles[d], &value, 1, past_value[i][d]);
    }
    bm_thread_sync(handles[d]);
  }
}

#ifndef TP2_NO_PYBIND
PYBIND11_MODULE(chat, m) {
  pybind11::class_<Qwen>(m, "Qwen")
      .def(pybind11::init<>())
      .def("init", &Qwen::init)
      .def("forward_first", &Qwen::forward_first)
      .def("forward_next", &Qwen::forward_next)
      .def("clear_kv", &Qwen::clear_kv)
      .def("deinit", &Qwen::deinit)
      .def("get_profile", &Qwen::get_profile)
      .def("reset_profile", &Qwen::reset_profile)
      .def_readonly("SEQLEN", &Qwen::SEQLEN)
      .def_readonly("MAX_INPUT_LENGTH", &Qwen::MAX_INPUT_LENGTH)
      .def_readonly("NUM_LAYERS", &Qwen::NUM_LAYERS)
      .def_readonly("token_length", &Qwen::token_length)
      .def_readonly("history_length", &Qwen::history_length)
      .def_readonly("lmhead_with_topk", &Qwen::lmhead_with_topk)
      .def_readonly("copy_mode", &Qwen::copy_mode)
      .def_readwrite("generation_mode", &Qwen::generation_mode);
}
#endif
