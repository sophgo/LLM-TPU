//===----------------------------------------------------------------------===//
//
// Qwen3.5 dual-chip tensor-parallel demo (CV84X6, TP = 2), text only.
//
// The bmodel is compiled with `llm_convert.py ... --num_device 2 --llm_only`.
// Each transformer layer is one cascade net (`block_i` for the
// prefill, `block_cache_i` for the decode) made of two per-device sub nets that
// add their partial results over the chip-to-chip link. The layer types of
// Qwen3.5 are both split by attention heads:
//
//   full attention   every device holds its heads and keeps its two k/v heads
//                    in its k/v cache
//   linear attention every device holds its heads, its own conv state (a buffer
//                    of the demo) and its own recurrent state (the memory of the
//                    net, which the net updates in place)
//
// The embedding and the decode embedding stay on the first device. `lm_head` is
// a cascade net as well: each device scores its share of the vocabulary and one
// all-reduce adds them. The prefill nets are static: a prompt is processed in
// MAX_INPUT_LENGTH positions and the positions after the prompt hold token 0,
// as in the single-device demo.
//
// This file is the runtime of the demo. `pipeline.py` drives it through
// pybind11. tp2_test.cpp includes this file and is built with -DTP2_NO_PYBIND
// to run the same code from a plain C++ program.
//
// The runtime needs libfirmware_core.so next to libbmlib.so (in tpu_module):
// bm_memcpy_d2d_byte and bm_memset_device_ext run a firmware kernel from it.
// init() checks the copy on every device once, because without that file it
// does nothing and does not report an error.
//
//===----------------------------------------------------------------------===//

#include "bmruntime_interface.h"
#include <algorithm>
#include <array>
#include <chrono>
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

static size_t numel(const bm_shape_t &shape) {
  size_t n = 1;
  for (int i = 0; i < shape.num_dims; i++)
    n *= shape.dims[i];
  return n;
}

// Indexes of the tensors of one layer inside the io lists of its cascade nets.
// A cascade net lists every tensor once per device.
struct LayerIo {
  const bm_net_info_t *prefill = nullptr;
  const bm_net_info_t *decode = nullptr;
  bool full_attention = false;
  // full attention: input_states, position_ids, -
  // linear attention: input_states, recurrent_states
  std::vector<std::array<int, 3>> prefillIn; // [device]
  // full attention: output_states, k_cache, v_cache
  // linear attention: output_states, conv_states, -
  std::vector<std::array<int, 3>> prefillOut; // [device]
  // full attention: input_states, position_ids, attention_mask, history_k, history_v
  // linear attention: input_states, conv_state, recurrent_state, -, -
  std::vector<std::array<int, 5>> decodeIn; // [device]
  // full attention: output_states, k_cache, v_cache
  // linear attention: output_states, conv_state, -
  std::vector<std::array<int, 3>> decodeOut; // [device]
};

class Qwen3_5 {
public:
  void init(const std::vector<int> &devid, std::string model_path);
  void deinit();
  int forward_first(std::vector<int> &tokens);
  int forward_next();
  std::map<std::string, double> get_profile() const { return profile; }
  void reset_profile() { profile.clear(); }

  int history_length = 0; // tokens of the chat, the first answer token included
  int SEQLEN = 0;
  int MAX_INPUT_LENGTH = 0;
  int NUM_LAYERS = 0;
  std::vector<int> visited_tokens;

private:
  void init_by_names();
  void alloc_buffers();
  void prepare_inputs();
  void net_launch(const bm_net_info_t *net);
  // One prefill layer. src[d] holds the hidden states that device d reads:
  // both devices must hold the same states.
  void launch_prefill(int layer, const bm_device_mem_t *src, int outBuf);
  // One decode layer. The new k/v of the token go into the cache of the layer at
  // kvOffset; the engines read the cache directly, so nothing is copied.
  void launch_decode(int layer, const bm_device_mem_t *src, int outBuf, size_t kvOffset);
  void copy_d2d(int devid, const bm_device_mem_t &dst, size_t dstOffset,
                const bm_device_mem_t &src, size_t srcOffset, size_t size);
  // Copies hidden states from the first device to the second through the host.
  void copy_to_second(const bm_device_mem_t &src, const bm_device_mem_t &dst, size_t size);
  // Sends the output of the embedding nets to both devices. The first device
  // reads the output where it is, so only the second device gets a copy.
  void handoff(const bm_device_mem_t &embeddingOutput, int hiddenBuf, bool prefill);
  int lm_head(const bm_device_mem_t *hidden, size_t offset);
  int io_index(const bm_net_info_t *net, bool isInput, const char *name, int devid);
  bm_tensor_t tensor(const bm_device_mem_t &mem, bm_data_type_t dtype, const bm_shape_t &shape) {
    bm_tensor_t t;
    bmrt_tensor_with_device(&t, mem, dtype, shape);
    return t;
  }
  static bm_device_mem_t view(const bm_device_mem_t &mem, size_t offset, size_t size) {
    return bm_mem_from_device(bm_mem_get_device_addr(mem) + offset, size);
  }
  // The recurrent state of a linear-attention layer lives in the memory that
  // the runtime gave the net for this input: the net updates it there. A buffer
  // of the demo is not updated, because the net writes the new state to the
  // address it was compiled with.
  const bm_device_mem_t &prefill_state(int layer, size_t d) const {
    const LayerIo &io = layers[layer];
    return io.prefill->stages[0].input_mems[io.prefillIn[d][1]];
  }
  const bm_device_mem_t &decode_state(int layer, size_t d) const {
    const LayerIo &io = layers[layer];
    return io.decode->stages[0].input_mems[io.decodeIn[d][2]];
  }
  void addProfile(const char *name, Clock::time_point t0) { profile[name] += usSince(t0); }

  struct DevBuffers {
    bm_device_mem_t posPrefill, posDecode; // position ids of the prefill / of one decode step
    bm_device_mem_t maskDecode;            // attention mask of one decode step
    bm_device_mem_t hiddenPrefill[2];      // hidden states passed between prefill layers
    bm_device_mem_t hiddenDecode[2];       // hidden states passed between decode layers
  };

  std::vector<int> device_ids;
  std::vector<bm_handle_t> handles;
  void *p_bmrt = nullptr;
  const bm_net_info_t *net_embed = nullptr;
  const bm_net_info_t *net_embed_cache = nullptr;
  const bm_net_info_t *net_lm = nullptr;
  std::vector<int> lmIn, lmOut;           // [device] index of the lm_head tensors
  std::vector<bm_device_mem_t> tokenBuf;  // [device] token id written by lm_head
  std::vector<LayerIo> layers;
  std::vector<DevBuffers> dev;
  std::vector<std::vector<bm_device_mem_t>> past_key;   // [layer][device], full attention
  std::vector<std::vector<bm_device_mem_t>> past_value; // [layer][device], full attention
  // k and v of all prefill positions, [layer][device][k, v]; only the positions of
  // the prompt are copied into the caches
  std::vector<std::vector<std::array<bm_device_mem_t, 2>>> prefill_kv;
  // conv state of one token, [layer][device]: the output of a net is the input
  // of the next step
  std::vector<std::vector<bm_device_mem_t>> conv_state;
  std::vector<uint8_t> staging;     // host memory for copies through the host
  uint16_t mask_value = 0xF0E2;
  size_t hidden_bytes = 0;         // hidden states of one token
  size_t hidden_prefill_bytes = 0; // hidden states of the whole prefill
  size_t kv_token_bytes = 0;       // k (or v) of one token
  size_t kv_bytes = 0;             // k (or v) of SEQLEN tokens
  size_t recurrent_bytes = 0;      // recurrent state of one linear-attention layer
  std::map<std::string, double> profile; // microseconds per stage
};

void Qwen3_5::init(const std::vector<int> &devid, std::string model_path) {
  if (devid.size() != 2) {
    std::cerr << "This demo runs a tensor-parallel model on 2 devices, got " << devid.size()
              << std::endl;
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
}

void Qwen3_5::init_by_names() {
  auto is_exist = [](const std::string &name, const char **names, int num) {
    for (int i = 0; i < num; i++) {
      if (name == names[i]) {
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
  // lm_head scores the vocabulary on both devices: it is a cascade net in
  // which every device reads its own copy of the hidden states.
  bool on_both = false;
  if (net_lm->input_loc_devices)
    for (int i = 0; i < net_lm->input_num; i++)
      on_both |= net_lm->input_loc_devices[i] != net_lm->input_loc_devices[0];
  if (!on_both)
    throw std::runtime_error("lm_head must be compiled for both devices (--num_device 2)");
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
  const char **net_names = nullptr;
  auto num_nets = bmrt_get_network_number(p_bmrt);
  bmrt_get_network_names(p_bmrt, &net_names);
  layers.clear();
  for (int i = 0;; i++) {
    auto block_name = "block_" + std::to_string(i);
    auto cache_name = "block_cache_" + std::to_string(i);
    if (!is_exist(block_name, net_names, num_nets) || !is_exist(cache_name, net_names, num_nets))
      break;
    LayerIo io;
    io.prefill = bmrt_get_network_info(p_bmrt, block_name.c_str());
    io.decode = bmrt_get_network_info(p_bmrt, cache_name.c_str());
    if (!io.prefill || !io.decode || io.prefill->stage_num != 1 || io.decode->stage_num != 1 ||
        io.prefill->is_dynamic || io.decode->is_dynamic)
      throw std::runtime_error("this demo expects static nets with one stage");
    // A full-attention layer takes position ids in its prefill; a linear-attention
    // layer takes the recurrent state instead.
    io.full_attention = io_index(io.prefill, true, "position_ids", device_ids[0]) >= 0;
    const int outNum = io.full_attention ? 3 : 2;
    const int decodeInNum = io.full_attention ? 5 : 3;
    const int decodeOutNum = io.full_attention ? 3 : 2;
    for (auto devid : device_ids) {
      std::array<int, 3> pin{-1, -1, -1};
      std::array<int, 3> pout{-1, -1, -1};
      std::array<int, 5> din{-1, -1, -1, -1, -1};
      std::array<int, 3> dout{-1, -1, -1};
      pin[0] = io_index(io.prefill, true, "input_states", devid);
      pout[0] = io_index(io.prefill, false, "output_states", devid);
      dout[0] = io_index(io.decode, false, "output_states", devid);
      din[0] = io_index(io.decode, true, "input_states", devid);
      if (io.full_attention) {
        pin[1] = io_index(io.prefill, true, "position_ids", devid);
        pout[1] = io_index(io.prefill, false, "k_cache", devid);
        pout[2] = io_index(io.prefill, false, "v_cache", devid);
        din[1] = io_index(io.decode, true, "position_ids", devid);
        din[2] = io_index(io.decode, true, "attention_mask", devid);
        din[3] = io_index(io.decode, true, "history_k", devid);
        din[4] = io_index(io.decode, true, "history_v", devid);
        dout[1] = io_index(io.decode, false, "k_cache", devid);
        dout[2] = io_index(io.decode, false, "v_cache", devid);
      } else {
        pin[1] = io_index(io.prefill, true, "recurrent_states", devid);
        pout[1] = io_index(io.prefill, false, "conv_states", devid);
        din[1] = io_index(io.decode, true, "conv_state", devid);
        din[2] = io_index(io.decode, true, "recurrent_state", devid);
        // the new conv state is the output next to output_states
        for (int k = 0; k < io.decode->output_num; k++)
          if (k != dout[0] && io.decode->output_loc_devices[k] == devid)
            dout[1] = k;
      }
      for (int k = 0; k < 2; k++)
        if (pin[k] < 0)
          throw std::runtime_error(block_name + ": a prefill input tensor is missing");
      for (int k = 0; k < outNum; k++)
        if (pout[k] < 0)
          throw std::runtime_error(block_name + ": a prefill output tensor is missing");
      for (int k = 0; k < decodeInNum; k++)
        if (din[k] < 0)
          throw std::runtime_error(cache_name + ": a decode input tensor is missing");
      for (int k = 0; k < decodeOutNum; k++)
        if (dout[k] < 0)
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
  // SEQLEN is the length of the k/v cache; the linear-attention layers keep a
  // state of fixed size and do not depend on it
  int fa_layer = -1;
  for (int i = 0; i < NUM_LAYERS; i++)
    if (layers[i].full_attention) {
      fa_layer = i;
      break;
    }
  if (fa_layer < 0)
    throw std::runtime_error("the bmodel has no full-attention layer");
  if (net_lm->stages[0].output_shapes[0].dims[1] != 1)
    throw std::runtime_error("this demo expects lm_head to output the token id (top-k fused)");
  MAX_INPUT_LENGTH = net_embed->stages[0].input_shapes[0].dims[1];
  SEQLEN = layers[fa_layer].decode->stages[0].input_shapes[layers[fa_layer].decodeIn[0][3]].dims[1];
  if (net_embed->output_dtypes[0] == BM_FLOAT16) {
    mask_value = 0xF0E2; // float16
  } else if (net_embed->output_dtypes[0] == BM_BFLOAT16) {
    mask_value = 0xC61C; // bfloat16
  } else {
    throw std::runtime_error("the hidden states must be float16 or bfloat16");
  }
  int full_attn_layers = 0;
  for (auto &io : layers)
    full_attn_layers += io.full_attention;
  printf("Num Layers: %d (%d full attention, %d linear attention), prefill length: %d, "
         "max sequence length: %d\n",
         NUM_LAYERS, full_attn_layers, NUM_LAYERS - full_attn_layers, MAX_INPUT_LENGTH, SEQLEN);
}

int Qwen3_5::io_index(const bm_net_info_t *net, bool isInput, const char *name, int devid) {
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

void Qwen3_5::alloc_buffers() {
  auto &l0 = layers[0];
  auto byte_size = [](const bm_net_info_t *net, bool isInput, int idx) {
    bm_data_type_t dtype =
        (bm_data_type_t)(isInput ? net->input_dtypes[idx] : net->output_dtypes[idx]);
    if (dtype != BM_FLOAT16 && dtype != BM_BFLOAT16)
      throw std::runtime_error("this demo expects float16 or bfloat16 activations");
    return numel(isInput ? net->stages[0].input_shapes[idx] : net->stages[0].output_shapes[idx]) * 2;
  };
  int fa_layer = 0;
  while (!layers[fa_layer].full_attention)
    fa_layer++;
  const bm_net_info_t *fa_decode = layers[fa_layer].decode;
  hidden_bytes = byte_size(l0.decode, true, l0.decodeIn[0][0]);
  hidden_prefill_bytes = hidden_bytes * MAX_INPUT_LENGTH;
  kv_token_bytes = byte_size(fa_decode, false, layers[fa_layer].decodeOut[0][1]);
  kv_bytes = kv_token_bytes * SEQLEN;
  int la_layer = 0;
  while (layers[la_layer].full_attention)
    la_layer++;
  recurrent_bytes = byte_size(layers[la_layer].prefill, true, layers[la_layer].prefillIn[0][1]);
  dev.resize(handles.size());
  past_key.resize(NUM_LAYERS);
  past_value.resize(NUM_LAYERS);
  prefill_kv.resize(NUM_LAYERS);
  conv_state.resize(NUM_LAYERS);
  auto alloc = [this](int d, bm_device_mem_t &mem, size_t size) {
    if (bm_malloc_device_byte(handles[d], &mem, size) != BM_SUCCESS) {
      std::cerr << "bm_malloc_device_byte(" << size << ") failed on device " << device_ids[d]
                << std::endl;
      throw std::runtime_error("out of device memory");
    }
  };
  for (size_t d = 0; d < handles.size(); d++) {
    alloc(d, dev[d].posPrefill, 3 * MAX_INPUT_LENGTH * sizeof(int32_t));
    alloc(d, dev[d].posDecode, 3 * sizeof(int32_t));
    alloc(d, dev[d].maskDecode, (SEQLEN + 1) * sizeof(uint16_t));
    alloc(d, dev[d].hiddenPrefill[0], hidden_prefill_bytes);
    alloc(d, dev[d].hiddenPrefill[1], hidden_prefill_bytes);
    alloc(d, dev[d].hiddenDecode[0], hidden_bytes);
    alloc(d, dev[d].hiddenDecode[1], hidden_bytes);
  }
  for (int i = 0; i < NUM_LAYERS; i++) {
    past_key[i].assign(handles.size(), bm_device_mem_t());
    past_value[i].assign(handles.size(), bm_device_mem_t());
    prefill_kv[i].resize(handles.size());
    conv_state[i].assign(handles.size(), bm_device_mem_t());
    for (size_t d = 0; d < handles.size(); d++) {
      if (layers[i].full_attention) {
        alloc(d, past_key[i][d], kv_bytes);
        alloc(d, past_value[i][d], kv_bytes);
        alloc(d, prefill_kv[i][d][0], byte_size(layers[i].prefill, false, layers[i].prefillOut[d][1]));
        alloc(d, prefill_kv[i][d][1], byte_size(layers[i].prefill, false, layers[i].prefillOut[d][2]));
      } else {
        alloc(d, conv_state[i][d], byte_size(layers[i].prefill, false, layers[i].prefillOut[d][1]));
      }
    }
  }
  tokenBuf.resize(handles.size());
  for (size_t d = 0; d < handles.size(); d++)
    alloc(d, tokenBuf[d], 64);
}

// Allocates the host buffer of the copies to the second device and checks
// that bm_memcpy_d2d_byte works on every device.
void Qwen3_5::prepare_inputs() {
  visited_tokens.resize(SEQLEN, 0);

  // bm_memcpy_d2d_byte only works when the firmware module is installed, and
  // does nothing otherwise, so a known pattern is copied once on every device.
  std::vector<uint16_t> pattern(hidden_bytes / 2), check(hidden_bytes / 2);
  for (size_t i = 0; i < pattern.size(); i++)
    pattern[i] = (uint16_t)(0x211 + i);
  int zero = 0;
  for (size_t d = 0; d < handles.size(); d++) {
    bm_memcpy_s2d_partial(handles[d], dev[d].hiddenDecode[0], pattern.data(), hidden_bytes);
    bm_memset_device_ext(handles[d], &zero, 1, dev[d].hiddenDecode[1]);
    bm_thread_sync(handles[d]);
    copy_d2d(d, dev[d].hiddenDecode[1], 0, dev[d].hiddenDecode[0], 0, hidden_bytes);
    bm_memcpy_d2s_partial(handles[d], check.data(), dev[d].hiddenDecode[1], hidden_bytes);
    if (check != pattern)
      throw std::runtime_error("bm_memcpy_d2d_byte copied nothing on device " +
                               std::to_string(device_ids[d]) +
                               ": install libfirmware_core.so next to libbmlib.so "
                               "(lib/tpu_module/libfirmware_core.so)");
  }

  // The second device gets its hidden states through the host: the copies
  // between the chips do not work on a board with a PCIe chip.
  staging.resize(hidden_prefill_bytes);
}

void Qwen3_5::deinit() {
  for (size_t d = 0; d < handles.size(); d++) {
    auto &b = dev[d];
    bm_free_device(handles[d], b.posPrefill);
    bm_free_device(handles[d], b.posDecode);
    bm_free_device(handles[d], b.maskDecode);
    bm_free_device(handles[d], b.hiddenPrefill[0]);
    bm_free_device(handles[d], b.hiddenPrefill[1]);
    bm_free_device(handles[d], b.hiddenDecode[0]);
    bm_free_device(handles[d], b.hiddenDecode[1]);
    for (int i = 0; i < NUM_LAYERS; i++) {
      if (layers[i].full_attention) {
        bm_free_device(handles[d], past_key[i][d]);
        bm_free_device(handles[d], past_value[i][d]);
        bm_free_device(handles[d], prefill_kv[i][d][0]);
        bm_free_device(handles[d], prefill_kv[i][d][1]);
      } else {
        bm_free_device(handles[d], conv_state[i][d]);
      }
    }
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
void Qwen3_5::copy_d2d(int devid, const bm_device_mem_t &dst, size_t dstOffset,
                       const bm_device_mem_t &src, size_t srcOffset, size_t size) {
  if (bm_memcpy_d2d_byte(handles[devid], dst, dstOffset, src, srcOffset, size) != BM_SUCCESS)
    throw std::runtime_error("bm_memcpy_d2d_byte failed on device " +
                             std::to_string(device_ids[devid]));
  bm_thread_sync(handles[devid]);
}

void Qwen3_5::copy_to_second(const bm_device_mem_t &src, const bm_device_mem_t &dst, size_t size) {
  bm_status_t ret = bm_memcpy_d2s_partial(handles[0], staging.data(), src, size);
  if (ret == BM_SUCCESS)
    ret = bm_memcpy_s2d_partial(handles[1], dst, staging.data(), size);
  if (ret != BM_SUCCESS)
    throw std::runtime_error("copy of the hidden states to the second device failed");
}

// Launch a net that runs on the first device only, on the memory of the net.
void Qwen3_5::net_launch(const bm_net_info_t *net) {
  std::vector<bm_tensor_t> in(net->input_num), out(net->output_num);
  for (int i = 0; i < net->input_num; i++)
    in[i] = tensor(net->stages[0].input_mems[i], (bm_data_type_t)net->input_dtypes[i],
                   net->stages[0].input_shapes[i]);
  for (int i = 0; i < net->output_num; i++)
    out[i] = tensor(net->stages[0].output_mems[i], (bm_data_type_t)net->output_dtypes[i],
                    net->stages[0].output_shapes[i]);
  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in.data(), in.size(), out.data(), out.size(),
                                   true, false);
  if (!ret)
    throw std::runtime_error(std::string("launch failed: ") + net->name);
}

// One prefill layer: every device gets the same hidden states and writes its
// own part of the k/v cache, or of the conv and recurrent state, and the
// (identical) reduced hidden states.
void Qwen3_5::launch_prefill(int layer, const bm_device_mem_t *src, int outBuf) {
  auto &io = layers[layer];
  auto net = io.prefill;
  std::vector<bm_tensor_t> in(net->input_num), out(net->output_num);
  for (size_t d = 0; d < handles.size(); d++) {
    auto &idx = io.prefillIn[d];
    in[idx[0]] = tensor(src[d], (bm_data_type_t)net->input_dtypes[idx[0]],
                        net->stages[0].input_shapes[idx[0]]);
    const bm_device_mem_t &state =
        io.full_attention ? dev[d].posPrefill : prefill_state(layer, d);
    in[idx[1]] = tensor(state, (bm_data_type_t)net->input_dtypes[idx[1]],
                        net->stages[0].input_shapes[idx[1]]);
    auto &odx = io.prefillOut[d];
    out[odx[0]] = tensor(dev[d].hiddenPrefill[outBuf], (bm_data_type_t)net->output_dtypes[odx[0]],
                         net->stages[0].output_shapes[odx[0]]);
    if (io.full_attention) {
      out[odx[1]] = tensor(prefill_kv[layer][d][0], (bm_data_type_t)net->output_dtypes[odx[1]],
                           net->stages[0].output_shapes[odx[1]]);
      out[odx[2]] = tensor(prefill_kv[layer][d][1], (bm_data_type_t)net->output_dtypes[odx[2]],
                           net->stages[0].output_shapes[odx[2]]);
    } else {
      // the new conv state
      out[odx[1]] = tensor(conv_state[layer][d], (bm_data_type_t)net->output_dtypes[odx[1]],
                           net->stages[0].output_shapes[odx[1]]);
    }
  }
  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in.data(), in.size(), out.data(), out.size(),
                                   true, false);
  if (!ret)
    throw std::runtime_error(std::string("launch failed: ") + net->name);
}

// One decode layer. The new k/v of the token go into the cache of the layer at
// kvOffset; the engines read the cache directly, so nothing is copied. In a
// linear-attention layer the conv state is the output of the net written over
// its own input, and the net updates the recurrent state in place.
void Qwen3_5::launch_decode(int layer, const bm_device_mem_t *src, int outBuf, size_t kvOffset) {
  auto &io = layers[layer];
  auto net = io.decode;
  std::vector<bm_tensor_t> in(net->input_num), out(net->output_num);
  for (size_t d = 0; d < handles.size(); d++) {
    auto &idx = io.decodeIn[d];
    auto make = [&](bool isInput, int i, const bm_device_mem_t &mem) {
      bm_tensor_t t;
      bmrt_tensor_with_device(&t, mem, (bm_data_type_t)(isInput ? net->input_dtypes[i]
                                                                : net->output_dtypes[i]),
                              isInput ? net->stages[0].input_shapes[i]
                                      : net->stages[0].output_shapes[i]);
      return t;
    };
    in[idx[0]] = make(true, idx[0], src[d]);
    out[io.decodeOut[d][0]] = make(false, io.decodeOut[d][0], dev[d].hiddenDecode[outBuf]);
    if (io.full_attention) {
      in[idx[1]] = make(true, idx[1], dev[d].posDecode);
      in[idx[2]] = make(true, idx[2], dev[d].maskDecode);
      in[idx[3]] = make(true, idx[3], past_key[layer][d]);
      in[idx[4]] = make(true, idx[4], past_value[layer][d]);
      out[io.decodeOut[d][1]] =
          make(false, io.decodeOut[d][1], view(past_key[layer][d], kvOffset, kv_token_bytes));
      out[io.decodeOut[d][2]] =
          make(false, io.decodeOut[d][2], view(past_value[layer][d], kvOffset, kv_token_bytes));
    } else {
      in[idx[1]] = make(true, idx[1], conv_state[layer][d]);
      in[idx[2]] = make(true, idx[2], decode_state(layer, d));
      out[io.decodeOut[d][1]] = make(false, io.decodeOut[d][1], conv_state[layer][d]);
    }
  }
  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in.data(), in.size(), out.data(), out.size(),
                                   true, false);
  if (!ret)
    throw std::runtime_error(std::string("launch failed: ") + net->name);
}

// lm_head turns the hidden states of one token into the next token. hidden[d]
// is where device d holds those states (all devices hold the same states).
int Qwen3_5::lm_head(const bm_device_mem_t *hidden, size_t offset) {
  auto t0 = Clock::now();
  // After the all-reduce both devices hold the same logits and return the same
  // token; the result of the first device is read.
  std::vector<bm_tensor_t> in(net_lm->input_num), out(net_lm->output_num);
  for (size_t d = 0; d < handles.size(); d++) {
    in[lmIn[d]] = tensor(view(hidden[d], offset, hidden_bytes),
                         (bm_data_type_t)net_lm->input_dtypes[lmIn[d]],
                         net_lm->stages[0].input_shapes[lmIn[d]]);
    out[lmOut[d]] = tensor(tokenBuf[d], (bm_data_type_t)net_lm->output_dtypes[lmOut[d]],
                           net_lm->stages[0].output_shapes[lmOut[d]]);
  }
  auto ret = bmrt_launch_tensor_ex(p_bmrt, net_lm->name, in.data(), in.size(), out.data(), out.size(),
                                   true, false);
  if (!ret)
    throw std::runtime_error("launch failed: lm_head");
  int token = -1;
  bm_memcpy_d2s_partial(handles[0], &token, tokenBuf[0], sizeof(token));
  addProfile("lm_head", t0);
  return token;
}

void Qwen3_5::handoff(const bm_device_mem_t &embeddingOutput, int hiddenBuf, bool prefill) {
  auto t0 = Clock::now();
  size_t bytes = prefill ? hidden_prefill_bytes : hidden_bytes;
  copy_to_second(embeddingOutput,
                 prefill ? dev[1].hiddenPrefill[hiddenBuf] : dev[1].hiddenDecode[hiddenBuf], bytes);
  addProfile(prefill ? "prefill_move_hidden" : "decode_move_hidden", t0);
}

int Qwen3_5::forward_first(std::vector<int> &tokens) {
  int count = (int)tokens.size();
  // One slot of the sequence is needed for the token that the prefill produces.
  if (count < 1 || count > MAX_INPUT_LENGTH || count >= SEQLEN) {
    std::cerr << "the prompt has " << count << " tokens; this model takes 1 to "
              << std::min(MAX_INPUT_LENGTH, SEQLEN - 1) << std::endl;
    throw std::runtime_error("prompt length not supported");
  }
  std::fill(visited_tokens.begin(), visited_tokens.end(), 0);
  std::copy(tokens.begin(), tokens.end(), visited_tokens.data());

  // embedding, on the first device
  auto t0 = Clock::now();
  auto &emb_in = net_embed->stages[0].input_mems[0];
  int zero = 0;
  bm_memset_device_ext(handles[0], &zero, 1, emb_in);
  bm_memcpy_s2d_partial(handles[0], emb_in, tokens.data(), count * sizeof(int));
  net_launch(net_embed);
  bm_thread_sync(handles[0]);
  addProfile("prefill_embedding", t0);

  const bm_device_mem_t &emb_out = net_embed->stages[0].output_mems[0];
  // The first layer does not read the output of the embedding net where it is:
  // the runtime lets nets share their memory, so the first layer could overwrite
  // it while it runs. The embedding goes to the buffers of the layers instead.
  copy_d2d(0, dev[0].hiddenPrefill[0], 0, emb_out, 0, hidden_prefill_bytes);
  handoff(emb_out, 0, true);
  // position ids: the rows t, h and w of the text position 0 .. count-1
  std::vector<int32_t> pos(3 * MAX_INPUT_LENGTH, 0);
  for (int row = 0; row < 3; row++)
    for (int i = 0; i < count; i++)
      pos[row * MAX_INPUT_LENGTH + i] = i;
  for (size_t d = 0; d < handles.size(); d++)
    bm_memcpy_s2d(handles[d], dev[d].posPrefill, pos.data());

  t0 = Clock::now();
  for (int i = 0; i < NUM_LAYERS; i++) {
    bm_device_mem_t src[2] = {dev[0].hiddenPrefill[i % 2], dev[1].hiddenPrefill[i % 2]};
    // every chat starts from a zero recurrent state; the memory is cleared here
    // because other nets may have used it since the previous chat
    for (size_t d = 0; d < handles.size(); d++) {
      if (!layers[i].full_attention)
        bm_memset_device_ext(handles[d], &zero, 1, prefill_state(i, d));
      bm_thread_sync(handles[d]);
    }
    launch_prefill(i, src, (i + 1) % 2);
    if (!layers[i].full_attention) {
      // the recurrent state of the prompt goes to the memory of the decode net
      size_t bytes = recurrent_bytes;
      for (size_t d = 0; d < handles.size(); d++)
        copy_d2d(d, decode_state(i, d), 0, prefill_state(i, d), 0, bytes);
    }
  }
  addProfile("prefill_layers", t0);

  // Only the k/v of the prompt go into the caches. The k/v of the padded
  // positions are large and would not be suppressed by the attention mask of
  // the decode steps; the rest of the caches stays zero.
  t0 = Clock::now();
  for (size_t d = 0; d < handles.size(); d++)
    bm_thread_sync(handles[d]);
  for (int i = 0; i < NUM_LAYERS; i++) {
    if (!layers[i].full_attention)
      continue;
    for (size_t d = 0; d < handles.size(); d++) {
      int zero = 0;
      bm_memset_device_ext(handles[d], &zero, 1, past_key[i][d]);
      bm_memset_device_ext(handles[d], &zero, 1, past_value[i][d]);
      copy_d2d(d, past_key[i][d], 0, prefill_kv[i][d][0], 0, count * kv_token_bytes);
      copy_d2d(d, past_value[i][d], 0, prefill_kv[i][d][1], 0, count * kv_token_bytes);
    }
  }
  addProfile("prefill_fill_caches", t0);
  bm_device_mem_t last[2] = {dev[0].hiddenPrefill[NUM_LAYERS % 2],
                             dev[1].hiddenPrefill[NUM_LAYERS % 2]};
  int token = lm_head(last, (count - 1) * hidden_bytes);
  visited_tokens[count] = token;
  history_length = count + 1;
  return token;
}

int Qwen3_5::forward_next() {
  int cur_token = visited_tokens[history_length - 1];
  // positions from history_length - 1 on hold no token yet
  std::vector<uint16_t> mask(SEQLEN + 1, 0);
  for (int i = history_length - 1; i < SEQLEN; i++)
    mask[i] = mask_value;
  int32_t position_id[3] = {history_length - 1, history_length - 1, history_length - 1};

  auto t0 = Clock::now();
  for (size_t d = 0; d < handles.size(); d++) {
    bm_memcpy_s2d(handles[d], dev[d].posDecode, position_id);
    bm_memcpy_s2d(handles[d], dev[d].maskDecode, mask.data());
  }
  bm_memcpy_s2d(handles[0], net_embed_cache->stages[0].input_mems[0], &cur_token);
  net_launch(net_embed_cache);
  bm_thread_sync(handles[0]);
  addProfile("decode_embedding", t0);

  const bm_device_mem_t &emb_out = net_embed_cache->stages[0].output_mems[0];
  copy_d2d(0, dev[0].hiddenDecode[0], 0, emb_out, 0, hidden_bytes); // see forward_first
  handoff(emb_out, 0, false);

  // the k/v of this token go to the end of the cache
  size_t kv_offset = (history_length - 1) * kv_token_bytes;
  t0 = Clock::now();
  for (int i = 0; i < NUM_LAYERS; i++) {
    bm_device_mem_t src[2] = {dev[0].hiddenDecode[i % 2], dev[1].hiddenDecode[i % 2]};
    launch_decode(i, src, (i + 1) % 2, kv_offset);
  }
  addProfile("decode_layers", t0);
  bm_device_mem_t last[2] = {dev[0].hiddenDecode[NUM_LAYERS % 2],
                             dev[1].hiddenDecode[NUM_LAYERS % 2]};
  int token = lm_head(last, 0);
  visited_tokens[history_length] = token;
  history_length += 1;
  return token;
}

#ifndef TP2_NO_PYBIND
PYBIND11_MODULE(chat, m) {
  pybind11::class_<Qwen3_5>(m, "Qwen3_5")
      .def(pybind11::init<>())
      .def("init", &Qwen3_5::init)
      .def("forward_first", &Qwen3_5::forward_first)
      .def("forward_next", &Qwen3_5::forward_next)
      .def("deinit", &Qwen3_5::deinit)
      .def("get_profile", &Qwen3_5::get_profile)
      .def("reset_profile", &Qwen3_5::reset_profile)
      .def_readonly("SEQLEN", &Qwen3_5::SEQLEN)
      .def_readonly("MAX_INPUT_LENGTH", &Qwen3_5::MAX_INPUT_LENGTH)
      .def_readonly("history_length", &Qwen3_5::history_length);
}
#endif
