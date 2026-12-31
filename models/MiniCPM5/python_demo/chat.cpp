//===----------------------------------------------------------------------===//
//
// Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "bmruntime_interface.h"
#include "memory.h"
#include <algorithm>
#include <assert.h>
#include <chrono>
#include <cstdlib>
#include <getopt.h>
#include <inttypes.h>
#include <iostream>
#include <numeric>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <random>
#include <filesystem>
#include <stdio.h>
#include <vector>

static void print_devmem_info(bm_handle_t &bm_handle) {
  bm_dev_stat_t stat;
  auto ret = bm_get_stat(bm_handle, &stat);
  if (ret != BM_SUCCESS) {
    std::cerr << "Failed to get device status" << std::endl;
    return;
  }
  std::cout << "DevMem: " << stat.mem_used << "/" << stat.mem_total << " MB"
            << std::endl;
}

//===------------------------------------------------------------===//
// Empty Func
//===------------------------------------------------------------===//
void empty(bm_handle_t &bm_handle, bm_device_mem_t &mem) {
  int value = 0;
  auto ret = bm_memset_device_ext(bm_handle, &value, 1, mem);
  assert(BM_SUCCESS == ret);
}

void empty_net(bm_handle_t &bm_handle, const bm_net_info_t *net,
               int stage_idx = 0) {
  int value = 0;
  for (int i = 0; i < net->input_num; i++) {
    bm_memset_device_ext(bm_handle, &value, 1,
                         net->stages[stage_idx].input_mems[i]);
  }
  for (int i = 0; i < net->output_num; i++) {
    bm_memset_device_ext(bm_handle, &value, 1,
                         net->stages[stage_idx].output_mems[i]);
  }
}

class MiniCPM5 {
public:
  void init(const std::vector<int> &devid, std::string model_path);
  void deinit();
  int forward_first(std::vector<int> &tokens);
  int forward_next();
  void clear_kv();
  std::vector<int> generate(std::vector<int> &history_tokens, int EOS);

  std::mt19937 sgen;
  MiniCPM5() : sgen(std::random_device()()){};

private:
  int forward_first_with_kv(std::vector<int> &tokens);
  void net_launch(const bm_net_info_t *net, int stage_idx = 0);
  void net_launch_dyn(const bm_net_info_t *net, int real_len,
                      int stage_idx = 0);
  void net_launch_kv_dyn(const bm_net_info_t *net, int real_len, int kv_len);
  void net_launch_decode(int block_idx, int kv_offset,
                         bm_device_mem_t &input_mem, const int *position_id,
                         std::vector<uint16_t> &attention_mask);
  inline void d2d(bm_device_mem_t &dst, bm_device_mem_t &src, int offset = 0,
                  int size = 0);
  void init_by_names();
  int greedy_search(bm_device_mem_t &logits_mem);
  int penalty_sample(bm_device_mem_t &logits_mem);

public:
  int hidden_bytes;
  int kv_bytes;
  int token_length;
  int SEQLEN;
  int MAX_INPUT_LENGTH;
  int PREFILL_LEN;   // sequence length of the prefill block (block_0 input)
  int MASK_LEN;      // prefill attention mask side length
  int PREFILL_KV_LENGTH;
  int NUM_LAYERS;
  bool lmhead_with_topk;
  bool is_dynamic;
  bool prefill_mask;
  std::vector<int> visited_tokens;
  bool support_history;
  int history_length;
  uint16_t mask_value;
  bool is_same_addr;

  // generation
  std::string generation_mode;
  float penalty;
  float temperature;
  int top_k;
  float top_p;
  int repetition_window; // sliding window for repetition penalty

private:
  std::vector<bm_handle_t> handles;
  bm_handle_t bm_handle;
  void *p_bmrt;
  std::vector<const bm_net_info_t *> net_blocks;
  std::vector<const bm_net_info_t *> net_blocks_cache;
  std::vector<const bm_net_info_t *> net_blocks_kv;
  const bm_net_info_t *net_embed;
  const bm_net_info_t *net_embed_cache;
  // Host-side token embedding (EMBED_BIN=<raw f16 [vocab,hidden] file>).
  // The embedding net's 540MB IO lands on the NPU base address and poisons the
  // next launch on cv84x6, so the lookup is done on the CPU instead.
  bool host_embed = false;
  int embed_dim = 0;
  std::vector<uint16_t> embed_table;
  std::vector<uint16_t> embed_buf;
  const bm_net_info_t *net_lm, *net_greedy_head, *net_sample_head;
  bm_device_mem_t dev_buffer;
  std::vector<bm_device_mem_t> past_key;
  std::vector<bm_device_mem_t> past_value;
};

void MiniCPM5::d2d(bm_device_mem_t &dst, bm_device_mem_t &src, int offset,
               int size) {
  if (!size)
    size = bm_mem_get_device_size(src);
  bm_memcpy_d2d_byte(bm_handle, dst, offset, src, 0, size);
}

void MiniCPM5::init_by_names() {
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
  const char *emb_bin = getenv("EMBED_BIN");
  if (emb_bin && !net_embed) {
    FILE *fp = fopen(emb_bin, "rb");
    if (!fp) {
      std::cerr << "cannot open EMBED_BIN " << emb_bin << std::endl;
      throw std::runtime_error("EMBED_BIN open failed");
    }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    embed_table.resize(sz / 2);
    if (fread(embed_table.data(), 2, embed_table.size(), fp) != embed_table.size()) {
      std::cerr << "short read on EMBED_BIN" << std::endl;
      throw std::runtime_error("EMBED_BIN read failed");
    }
    fclose(fp);
    host_embed = true;
    printf("host embedding: %ld f16 values from %s\n", (long)embed_table.size(), emb_bin);
  }
  const char **net_names = nullptr;
  auto num_nets = bmrt_get_network_number(p_bmrt);
  bmrt_get_network_names(p_bmrt, &net_names);
  net_greedy_head = nullptr;
  // embedding_cache is optional: the 1-token gather over a 130k x 2048 table
  // hangs on cv84x6, so the decode token uses the prefill embedding net with a
  // one-token padded buffer instead (see forward_next).
  // with host-side embedding there is no embedding net in the bmodel:
  // nets = NUM_LAYERS prefill blocks + NUM_LAYERS cache blocks + lm_head
  auto num_blocks = host_embed ? (num_nets - 1 - (net_embed_cache ? 1 : 0))
                               : (num_nets - 2 - (net_embed_cache ? 1 : 0));
  if (is_exist("greedy_head", net_names, num_nets)) {
    net_greedy_head = bmrt_get_network_info(p_bmrt, "greedy_head");
    num_blocks--; // greedy_head is not a block
  }
  net_sample_head = nullptr;
  if (is_exist("sample_head", net_names, num_nets)) {
    net_sample_head = bmrt_get_network_info(p_bmrt, "sample_head");
    num_blocks--; // sample_head is not a block
  }

  lmhead_with_topk = net_lm->stages[0].output_shapes[0].dims[1] == 1;

  NUM_LAYERS = num_blocks / 2; // 2 nets for each block, one for cache
  // net blocks
  for (int i = 0; i < num_blocks / 2; i++) {
    auto block_name = "block_" + std::to_string(i);
    auto cache_name = "block_cache_" + std::to_string(i);
    if ((!is_exist(block_name.c_str(), net_names, num_nets)) ||
        (!is_exist(cache_name.c_str(), net_names, num_nets))) {
      NUM_LAYERS = i;
      printf("Warning: Only %d blocks found, expected %d blocks.\n", NUM_LAYERS,
             num_blocks / 2);
      break;
    }
    net_blocks.emplace_back(bmrt_get_network_info(p_bmrt, block_name.c_str()));
    net_blocks_cache.emplace_back(
        bmrt_get_network_info(p_bmrt, cache_name.c_str()));
    auto kv_name = "block_kv_" + std::to_string(i);
    if (is_exist(kv_name.c_str(), net_names, num_nets)) {
      net_blocks_kv.emplace_back(bmrt_get_network_info(p_bmrt, kv_name.c_str()));
    }
  }
  free(net_names);
  const bm_net_info_t *dtype_net = net_embed_cache ? net_embed_cache
                                   : (net_embed ? net_embed : net_blocks[0]);
  if (dtype_net->output_dtypes[0] == BM_FLOAT16) {
    mask_value = 0xF0E2; // float16
  } else if (dtype_net->output_dtypes[0] == BM_BFLOAT16) {
    mask_value = 0xC61C; // -9984 by bfloat16
  } else {
    std::cerr << "\nError: Invalid attention dtype\n";
    std::cerr << "Supported dtype are 'BM_FLOAT16' or 'BM_BFLOAT16'\n";
    throw std::runtime_error("Invalid attention dtype");
  }
  MAX_INPUT_LENGTH = net_embed ? net_embed->stages[0].input_shapes[0].dims[1] : 0;
  // The prefill blocks fix their own sequence length; use it for the position
  // buffer and the mask so a model whose embedding was converted with another
  // sequence length still works.
  PREFILL_LEN = net_blocks[0]->stages[0].input_shapes[0].dims[1];
  if (!MAX_INPUT_LENGTH) MAX_INPUT_LENGTH = PREFILL_LEN;
  embed_dim = net_blocks[0]->stages[0].input_shapes[0].dims[2];
  if (host_embed && embed_table.size() % embed_dim != 0) {
    std::cerr << "EMBED_BIN size is not a multiple of hidden " << embed_dim << std::endl;
    throw std::runtime_error("EMBED_BIN shape mismatch");
  }
  MASK_LEN = prefill_mask ? net_blocks[0]->stages[0].input_shapes[2].dims[3]
                          : PREFILL_LEN;
  SEQLEN = net_blocks_cache[0]->stages[0].input_shapes[3].dims[1];
  support_history = !net_blocks_kv.empty(); // with kv cache
  history_length = 0;
  printf("Num Layers:%d\n", NUM_LAYERS);
  if (support_history) {
    PREFILL_KV_LENGTH = net_blocks_kv[0]->stages[0].input_shapes[3].dims[1];
    printf("History by kv: True\n");
  }
}

void MiniCPM5::init(const std::vector<int> &devices, std::string model_path) {

  // request bm_handle
  std::cout << "Device [ ";
  for (auto d : devices) {
    std::cout << d << " ";
  }
  std::cout << "] loading ....\n";
  for (auto d : devices) {
    bm_handle_t h;
    bm_status_t status = bm_dev_request(&h, d);
    assert(BM_SUCCESS == status);
    handles.push_back(h);
  }
  bm_handle = handles[0];

  // create bmruntime
#ifdef SOC_TARGET
  p_bmrt = bmrt_create(handles[0]);
#else
  p_bmrt = bmrt_create_ex(handles.data(), handles.size());
#endif
  assert(NULL != p_bmrt);
  // BM_RUNTIME_SHARE_MEM forces core_mask=1 inside tpu-runtime, which turns a
  // 4-core launch into a single-core dispatch while the MoE expert kernel still
  // syncs 4 cores -> the second block launch deadlocks (wait api timeout).
  if (!getenv("CHAT_SHARE_MEM")) {
    // keep default (no share)
  } else {
    bmrt_set_flags(p_bmrt, BM_RUNTIME_SHARE_MEM);
  }
  // load bmodel: accept a combined .bmodel file or a directory that holds
  // one bmodel per net (embedding/, block_0/, block_cache_0/, ...). Older
  // libsophon (<= 0.4.15) only accepts files, so a directory is expanded here.
  std::cout << "Model [" << model_path.c_str() << "] loading .... ";
  bool ret = true;
  if (std::filesystem::is_directory(model_path)) {
    std::vector<std::string> files;
    for (auto &e : std::filesystem::recursive_directory_iterator(model_path)) {
      if (e.is_regular_file() && e.path().extension() == ".bmodel")
        files.push_back(e.path().string());
    }
    std::sort(files.begin(), files.end());
    for (auto &f : files) {
      if (!bmrt_load_bmodel(p_bmrt, f.c_str())) {
        std::cerr << "failed to load " << f << std::endl;
        ret = false;
        break;
      }
    }
  } else {
    ret = bmrt_load_bmodel(p_bmrt, model_path.c_str());
  }
  assert(true == ret);
  std::cout << "Done!" << std::endl;
  print_devmem_info(handles[0]);

  init_by_names();

  // resize
  visited_tokens.resize(SEQLEN);

  hidden_bytes =
      bm_mem_get_device_size(net_blocks_cache[0]->stages[0].output_mems[0]);
  kv_bytes =
      bm_mem_get_device_size(net_blocks_cache[0]->stages[0].output_mems[1]);

  auto buffer_size = net_embed
                         ? bm_mem_get_device_size(net_embed->stages[0].output_mems[0])
                         : (size_t)PREFILL_LEN * embed_dim * 2;
  bm_malloc_device_byte(bm_handle, &dev_buffer, buffer_size);

  // kv cache
  past_key.resize(NUM_LAYERS);
  past_value.resize(NUM_LAYERS);
  is_dynamic = net_blocks[0]->is_dynamic;
  prefill_mask = net_blocks[0]->input_num > 2; // with prefill attention mask
  for (int i = 0; i < NUM_LAYERS; i++) {
    past_key[i] = net_blocks_cache[i]->stages[0].input_mems[3];
    past_value[i] = net_blocks_cache[i]->stages[0].input_mems[4];
    empty(bm_handle, past_key[i]);
    empty(bm_handle, past_value[i]);
  }

  // same addr
  is_same_addr = false;
  auto &same_addr_net = support_history ? net_blocks_kv[0] : net_blocks[0];
  if (same_addr_net->stages[0].input_mems[0].u.device.device_addr ==
      same_addr_net->stages[0].output_mems[0].u.device.device_addr) {
    is_same_addr = true;
  }
}

void MiniCPM5::deinit() {
  bm_free_device(bm_handle, dev_buffer);
  bmrt_destroy(p_bmrt);
  for (auto h : handles) {
    bm_dev_free(h);
  }
}

void MiniCPM5::net_launch(const bm_net_info_t *net, int stage_idx) {
  std::vector<bm_tensor_t> in_tensors(net->input_num);
  std::vector<bm_tensor_t> out_tensors(net->output_num);

  for (int i = 0; i < net->input_num; i++) {
    bmrt_tensor_with_device(
        &in_tensors[i], net->stages[stage_idx].input_mems[i],
        net->input_dtypes[i], net->stages[stage_idx].input_shapes[i]);
  }
  for (int i = 0; i < net->output_num; i++) {
    bmrt_tensor_with_device(
        &out_tensors[i], net->stages[stage_idx].output_mems[i],
        net->output_dtypes[i], net->stages[stage_idx].output_shapes[i]);
  }
  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in_tensors.data(),
                                   net->input_num, out_tensors.data(),
                                   net->output_num, true, false);
  assert(ret);
  // bm_thread_sync(bm_handle);
}

void MiniCPM5::net_launch_dyn(const bm_net_info_t *net, int real_len,
                          int stage_idx) {
  std::vector<bm_tensor_t> in_tensors(net->input_num);
  std::vector<bm_tensor_t> out_tensors(net->output_num);

  for (int i = 0; i < net->input_num; i++) {
    bmrt_tensor_with_device(
        &in_tensors[i], net->stages[stage_idx].input_mems[i],
        net->input_dtypes[i], net->stages[stage_idx].input_shapes[i]);
  }
  for (int i = 0; i < net->output_num; i++) {
    bmrt_tensor_with_device(
        &out_tensors[i], net->stages[stage_idx].output_mems[i],
        net->output_dtypes[i], net->stages[stage_idx].output_shapes[i]);
  }

  in_tensors[0].shape.dims[1] = real_len;
  in_tensors[1].shape.dims[1] = real_len;
  if (prefill_mask) {
    in_tensors[2].shape.dims[2] = real_len;
    in_tensors[2].shape.dims[3] = real_len;
  }

  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in_tensors.data(),
                                   net->input_num, out_tensors.data(),
                                   net->output_num, true, false);
  assert(ret);
  // bm_thread_sync(bm_handle);
}

void MiniCPM5::net_launch_kv_dyn(const bm_net_info_t *net, int real_len,
                             int kv_len) {
  std::vector<bm_tensor_t> in_tensors(net->input_num);
  std::vector<bm_tensor_t> out_tensors(net->output_num);

  for (int i = 0; i < net->input_num; i++) {
    bmrt_tensor_with_device(
        &in_tensors[i], net->stages[0].input_mems[i], net->input_dtypes[i],
        net->stages[0].input_shapes[i]);
  }
  for (int i = 0; i < net->output_num; i++) {
    bmrt_tensor_with_device(
        &out_tensors[i], net->stages[0].output_mems[i], net->output_dtypes[i],
        net->stages[0].output_shapes[i]);
  }

  // block_kv_ inputs: [hidden, position_ids, history_k, history_v]; the
  // causal mask over history + chunk is baked into the net (--dynamic)
  in_tensors[0].shape.dims[1] = real_len;
  in_tensors[1].shape.dims[1] = real_len;
  in_tensors[2].shape.dims[1] = kv_len;
  in_tensors[3].shape.dims[1] = kv_len;

  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in_tensors.data(),
                                   net->input_num, out_tensors.data(),
                                   net->output_num, true, false);
  assert(ret);
  // bm_thread_sync(bm_handle);
}

void MiniCPM5::net_launch_decode(int idx, int kv_offset, bm_device_mem_t &input_mem,
                             const int *position_id,
                             std::vector<uint16_t> &attention_mask) {
  auto &net = net_blocks_cache[idx];
  std::vector<bm_tensor_t> in_tensors(5);
  std::vector<bm_tensor_t> out_tensors(3);
  // auto &in0_mem = net_blocks_cache[idx]->stages[0].input_mems[0];
  auto &in1_mem = net_blocks_cache[idx]->stages[0].input_mems[1];
  auto &in2_mem = net_blocks_cache[idx]->stages[0].input_mems[2];
  auto &in3_mem = net_blocks_cache[idx]->stages[0].input_mems[3];
  auto &in4_mem = net_blocks_cache[idx]->stages[0].input_mems[4];
  auto &out0_mem = net_blocks_cache[idx]->stages[0].output_mems[0];
  // ===== prepare input tensors =====
  bmrt_tensor_with_device(&in_tensors[0], input_mem, net->input_dtypes[0],
                          net->stages[0].input_shapes[0]);
  if (idx == 0) {
    bm_memcpy_s2d(bm_handle, in1_mem, (void *)position_id);
    bm_memcpy_s2d(bm_handle, in2_mem, (void *)attention_mask.data());
    bmrt_tensor_with_device(&in_tensors[1], in1_mem, net->input_dtypes[1],
                            net->stages[0].input_shapes[1]);
    bmrt_tensor_with_device(&in_tensors[2], in2_mem, net->input_dtypes[2],
                            net->stages[0].input_shapes[2]);
  } else {
    bmrt_tensor_with_device(
        &in_tensors[1], net_blocks_cache[0]->stages[0].input_mems[1],
        net->input_dtypes[1], net->stages[0].input_shapes[1]);
    bmrt_tensor_with_device(
        &in_tensors[2], net_blocks_cache[0]->stages[0].input_mems[2],
        net->input_dtypes[2], net->stages[0].input_shapes[2]);
  }
  bmrt_tensor_with_device(&in_tensors[3], in3_mem, net->input_dtypes[3],
                          net->stages[0].input_shapes[3]);
  bmrt_tensor_with_device(&in_tensors[4], in4_mem, net->input_dtypes[4],
                          net->stages[0].input_shapes[4]);
  // ===== prepare output tensors =====
  bmrt_tensor_with_device(&out_tensors[0], out0_mem, net->output_dtypes[0],
                          net->stages[0].output_shapes[0]);
  auto k_mem = bm_mem_from_device(
      past_key[idx].u.device.device_addr + kv_offset, kv_bytes);
  auto v_mem = bm_mem_from_device(
      past_value[idx].u.device.device_addr + kv_offset, kv_bytes);
  bmrt_tensor_with_device(&out_tensors[1], k_mem, net->output_dtypes[1],
                          net->stages[0].output_shapes[1]);
  bmrt_tensor_with_device(&out_tensors[2], v_mem, net->output_dtypes[2],
                          net->stages[0].output_shapes[2]);
  // ===== launch =====
  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in_tensors.data(),
                                   in_tensors.size(), out_tensors.data(),
                                   out_tensors.size(), true, false);
  assert(ret);
}

int MiniCPM5::greedy_search(bm_device_mem_t &logits_mem) {
  auto &in_mem = net_greedy_head->stages[0].input_mems[0];
  auto &out_mem = net_greedy_head->stages[0].output_mems[0];
  d2d(in_mem, logits_mem, 0, bm_mem_get_device_size(logits_mem));
  net_launch(net_greedy_head);
  int token = 0;
  bm_memcpy_d2s(bm_handle, (void *)&token, out_mem);
  return token;
}

int MiniCPM5::penalty_sample(bm_device_mem_t &logits_mem) {
  auto &in0_mem = net_sample_head->stages[0].input_mems[0];
  auto &in1_mem = net_sample_head->stages[0].input_mems[1];
  auto &in2_mem = net_sample_head->stages[0].input_mems[2];
  auto &in3_mem = net_sample_head->stages[0].input_mems[3];
  auto &in4_mem = net_sample_head->stages[0].input_mems[4];
  auto &in5_mem = net_sample_head->stages[0].input_mems[5];
  auto &out0_mem = net_sample_head->stages[0].output_mems[0];
  auto &out1_mem = net_sample_head->stages[0].output_mems[1];

  // repeat_penalty + top_p + top_k + temperature
  // Only the most recent `repetition_window` tokens are fed to the sample
  // head so that repetition penalty is applied within a sliding window,
  // avoiding over-penalization on long contexts. A non-positive window
  // keeps the original behavior of penalizing the full context.
  int penalty_len = token_length;
  const int *penalty_ptr = visited_tokens.data();
  if (repetition_window > 0 && token_length > repetition_window) {
    penalty_len = repetition_window;
    penalty_ptr = visited_tokens.data() + (token_length - repetition_window);
  }
  bm_memcpy_s2d_partial(bm_handle, in1_mem, (void *)penalty_ptr,
                        penalty_len * sizeof(int));
  net_sample_head->stages[0].input_shapes[1].dims[1] = penalty_len;
  bm_memcpy_s2d(bm_handle, in2_mem, (void *)&penalty);
  bm_memcpy_s2d(bm_handle, in3_mem, (void *)&temperature);
  bm_memcpy_s2d(bm_handle, in4_mem, (void *)&top_k);
  bm_memcpy_s2d(bm_handle, in5_mem, (void *)&top_p);

  // inference
  d2d(in0_mem, logits_mem, 0, bm_mem_get_device_size(logits_mem));
  net_launch(net_sample_head);

  // get logit & token
  int candidate_num = top_k;
  std::vector<float> probs(candidate_num);
  bm_memcpy_d2s_partial_offset(bm_handle, probs.data(), out0_mem,
                               top_k * sizeof(float), 0);
  std::vector<int> tokens(candidate_num);
  bm_memcpy_d2s_partial_offset(bm_handle, tokens.data(), out1_mem,
                               top_k * sizeof(float), 0);

  // sample
  std::discrete_distribution<> dist(probs.begin(), probs.end());
  return tokens[dist(sgen)];
}

int MiniCPM5::forward_first(std::vector<int> &tokens) {
  if (support_history) {
    return forward_first_with_kv(tokens);
  }
  std::vector<int> position_id(PREFILL_LEN, 0);
  std::vector<uint16_t> attention_mask;
  if (prefill_mask) {
    attention_mask.resize((size_t)MASK_LEN * MASK_LEN, mask_value);
  }
  std::fill(visited_tokens.begin(), visited_tokens.end(), 0);
  std::copy(tokens.begin(), tokens.end(), visited_tokens.data());

  token_length = tokens.size();

  for (int i = 0; i < token_length; i++) {
    position_id[i] = i;
  }
  if (prefill_mask) {
    if (is_dynamic) {
      for (int i = 0; i < token_length; i++) {
        for (int j = 0; j <= i; j++) {
          attention_mask[i * token_length + j] = 0;
        }
      }
    } else {
      for (int i = 0; i < token_length; i++) {
        for (int j = 0; j <= i; j++) {
          attention_mask[i * MASK_LEN + j] = 0;
        }
      }
    }
  }

  // forward embeding
  bm_device_mem_t out_mem;
  bool emb_inplace = false;
  if (host_embed) {
    // CPU gather: table[token] -> block_0's input buffer (pad the tail with 0)
    embed_buf.assign((size_t)PREFILL_LEN * embed_dim, 0);
    size_t vocab = embed_table.size() / embed_dim;
    for (int i = 0; i < token_length; i++) {
      int t = tokens[i];
      if (t < 0 || (size_t)t >= vocab) {
        std::cerr << "token " << t << " out of vocabulary " << vocab << std::endl;
        throw std::runtime_error("token out of range");
      }
      memcpy(&embed_buf[(size_t)i * embed_dim],
             &embed_table[(size_t)t * embed_dim], (size_t)embed_dim * 2);
    }
    out_mem = net_blocks[0]->stages[0].input_mems[0];
    bm_memcpy_s2d(bm_handle, out_mem, embed_buf.data());
    emb_inplace = true;
  } else {
    auto in_mem = net_embed->stages[0].input_mems[0];
    out_mem = net_embed->stages[0].output_mems[0];
    empty(bm_handle, in_mem);
    bm_memcpy_s2d_partial(bm_handle, in_mem, (void *)tokens.data(),
                          token_length * sizeof(int));
    net_launch(net_embed);
    d2d(dev_buffer, out_mem, 0, bm_mem_get_device_size(out_mem));
    out_mem = dev_buffer;
  }

  // forward blocks
  // With host-side embedding block_0's input buffer already holds the token
  // embeddings; zeroing it here would feed an all-zero prompt to layer 0.
  if (!emb_inplace) {
    empty_net(bm_handle, net_blocks[0]);
  }
  for (int idx = 0; idx < NUM_LAYERS; idx++) {
    auto &in0_mem = net_blocks[idx]->stages[0].input_mems[0];
    auto &in1_mem = net_blocks[idx]->stages[0].input_mems[1];
    auto &in2_mem = net_blocks[idx]->stages[0].input_mems[2];
    if (!is_same_addr || idx == 0) {
      // in-place compute (host embedding already wrote block_0's input)
      if (!(emb_inplace && idx == 0)) {
        d2d(in0_mem, out_mem, 0, token_length * hidden_bytes);
      }
    }
    // every block is a separate bmodel with its own position/mask buffers
    bm_memcpy_s2d(bm_handle, in1_mem, (void *)position_id.data());
    if (prefill_mask) {
      bm_memcpy_s2d(bm_handle, in2_mem, (void *)attention_mask.data());
    }
    if (is_dynamic) {
      net_launch_dyn(net_blocks[idx], token_length);
    } else {
      net_launch(net_blocks[idx]);
    }
    out_mem = net_blocks[idx]->stages[0].output_mems[0];
    d2d(past_key[idx], net_blocks[idx]->stages[0].output_mems[1], 0,
        token_length * kv_bytes);
    d2d(past_value[idx], net_blocks[idx]->stages[0].output_mems[2], 0,
        token_length * kv_bytes);
  }

  // forward lmhead
  auto &lm_in_mem = net_lm->stages[0].input_mems[0];
  auto &lm_out_mem = net_lm->stages[0].output_mems[0];
  bm_memcpy_d2d_byte(bm_handle, lm_in_mem, 0, out_mem,
                     (token_length - 1) * hidden_bytes, hidden_bytes);
  net_launch(net_lm);

  int token = 0;
  if (lmhead_with_topk) {
    bm_memcpy_d2s(bm_handle, (void *)&token, lm_out_mem);
  } else if (generation_mode == "greedy") {
    token = greedy_search(lm_out_mem);
  } else if (generation_mode == "sample") {
    token = penalty_sample(lm_out_mem);
  }

  visited_tokens[token_length] = token;
  token_length += 1;
  history_length = token_length;
  return token;
}

int MiniCPM5::forward_first_with_kv(std::vector<int> &inputs) {
  std::vector<int> position_id(PREFILL_LEN, 0);
  std::copy(inputs.begin(), inputs.end(), visited_tokens.data());
  auto old_length = history_length;
  token_length = inputs.size();
  history_length += token_length;
  assert(history_length < SEQLEN);
  assert(old_length <= PREFILL_KV_LENGTH);
  for (int i = 0; i < token_length; i++) {
    position_id[i] = i + old_length;
  }
  // forward embeding
  auto in_mem = net_embed->stages[0].input_mems[0];
  auto out_mem = net_embed->stages[0].output_mems[0];
  empty(bm_handle, in_mem);
  bm_memcpy_s2d_partial(bm_handle, in_mem, (void *)inputs.data(),
                        token_length * sizeof(int));
  net_launch(net_embed);
  d2d(dev_buffer, out_mem, 0, bm_mem_get_device_size(out_mem));
  out_mem = dev_buffer;

  // forward blocks
  empty_net(bm_handle, net_blocks_kv[0]);
  for (int idx = 0; idx < NUM_LAYERS; idx++) {
    // with history, prefill goes through block_kv_ (history K/V inputs at
    // index 2/3, mask baked into the net); the first turn uses the fresh
    // block_ which has no history inputs
    auto &net = old_length > 0 ? net_blocks_kv[idx] : net_blocks[idx];
    auto &in0_mem = net->stages[0].input_mems[0];
    auto &in1_mem = net->stages[0].input_mems[1];

    if (!is_same_addr || idx == 0) {
      d2d(in0_mem, out_mem);
    }
    bm_memcpy_s2d(bm_handle, in1_mem, (void *)position_id.data());
    if (old_length > 0) {
      auto &in2_mem = net->stages[0].input_mems[2];
      auto &in3_mem = net->stages[0].input_mems[3];
      bm_memcpy_d2d_byte(bm_handle, in2_mem, 0, past_key[idx], 0,
                         kv_bytes * old_length);
      bm_memcpy_d2d_byte(bm_handle, in3_mem, 0, past_value[idx], 0,
                         kv_bytes * old_length);
      net_launch_kv_dyn(net, token_length, old_length);
    } else {
      net_launch_dyn(net, token_length);
    }
    out_mem = net->stages[0].output_mems[0];
    auto &out1_mem = net->stages[0].output_mems[1];
    auto &out2_mem = net->stages[0].output_mems[2];
    bm_memcpy_d2d_byte(bm_handle, past_key[idx], old_length * kv_bytes,
                       out1_mem, 0, kv_bytes * token_length);
    bm_memcpy_d2d_byte(bm_handle, past_value[idx], old_length * kv_bytes,
                       out2_mem, 0, kv_bytes * token_length);
  }

  // forward lmhead
  auto &lm_in_mem = net_lm->stages[0].input_mems[0];
  auto &lm_out_mem = net_lm->stages[0].output_mems[0];
  bm_memcpy_d2d_byte(bm_handle, lm_in_mem, 0, out_mem,
                     (token_length - 1) * hidden_bytes, hidden_bytes);
  net_launch(net_lm);
  int token = 0;
  if (!net_greedy_head && !net_sample_head) {
    bm_memcpy_d2s(bm_handle, (void *)&token, lm_out_mem);
  } else if (generation_mode == "greedy") {
    token = greedy_search(lm_out_mem);
  } else if (generation_mode == "sample") {
    token = penalty_sample(lm_out_mem);
  }
  visited_tokens[token_length] = token;
  token_length++;
  history_length++;
  return token;
}

int MiniCPM5::forward_next() {
  int cur_token = visited_tokens[token_length - 1];

  std::vector<uint16_t> attention_mask(SEQLEN + 1, 0);
  for (int i = history_length - 1; i < SEQLEN; i++) {
    attention_mask[i] = mask_value;
  }
  int32_t position_id = history_length - 1;
  // embedding
  bm_device_mem_t out_mem;
  if (host_embed) {
    out_mem = net_blocks_cache[0]->stages[0].input_mems[0];
    bm_memcpy_s2d(bm_handle, out_mem, &embed_table[(size_t)cur_token * embed_dim]);
  } else if (net_embed_cache) {
    auto in_mem = net_embed_cache->stages[0].input_mems[0];
    out_mem = net_embed_cache->stages[0].output_mems[0];
    bm_memcpy_s2d(bm_handle, in_mem, (void *)&cur_token);
    net_launch(net_embed_cache);
  } else {
    // one-token padded buffer; row 0 of the output is the token embedding
    static std::vector<int> emb_tokens;
    if (emb_tokens.empty()) emb_tokens.assign(MAX_INPUT_LENGTH, 0);
    emb_tokens[0] = cur_token;
    auto in_mem = net_embed->stages[0].input_mems[0];
    out_mem = net_embed->stages[0].output_mems[0];
    bm_memcpy_s2d(bm_handle, in_mem, (void *)emb_tokens.data());
    net_launch(net_embed);
  }

  // blocks
  int token_offset = (token_length - 1) * kv_bytes;
  for (int idx = 0; idx < NUM_LAYERS; idx++) {
    net_launch_decode(idx, token_offset, out_mem, &position_id, attention_mask);
    out_mem = net_blocks_cache[idx]->stages[0].output_mems[0];
  }

  // forward lmhead
  auto &lm_in_mem = net_lm->stages[0].input_mems[0];
  auto &lm_out_mem = net_lm->stages[0].output_mems[0];
  d2d(lm_in_mem, out_mem);
  net_launch(net_lm);

  int token = 0;
  if (lmhead_with_topk) {
    bm_memcpy_d2s(bm_handle, (void *)&token, lm_out_mem);
  } else if (generation_mode == "greedy") {
    token = greedy_search(lm_out_mem);
  } else if (generation_mode == "sample") {
    token = penalty_sample(lm_out_mem);
  }

  visited_tokens[token_length] = token;
  token_length++;
  history_length++;
  return token;
}

void MiniCPM5::clear_kv() {
  if (!support_history) {
    return;
  }
  for (int i = 0; i < NUM_LAYERS; i++) {
    empty(bm_handle, past_key[i]);
    empty(bm_handle, past_value[i]);
  }
  history_length = 0;
}

PYBIND11_MODULE(chat, m) {
  pybind11::class_<MiniCPM5>(m, "MiniCPM5")
      .def(pybind11::init<>())
      .def("init", &MiniCPM5::init)
      .def("forward_first", &MiniCPM5::forward_first)
      .def("forward_next", &MiniCPM5::forward_next)
      .def("clear_kv", &MiniCPM5::clear_kv)
      .def("deinit", &MiniCPM5::deinit)
      .def_readonly("SEQLEN", &MiniCPM5::SEQLEN) // read SEQLEN in pipeline.py
      .def_readonly("MAX_INPUT_LENGTH", &MiniCPM5::MAX_INPUT_LENGTH)
      .def_readonly("token_length", &MiniCPM5::token_length)
      .def_readonly("history_length", &MiniCPM5::history_length)
      .def_readonly("support_history", &MiniCPM5::support_history)
      .def_readwrite("generation_mode", &MiniCPM5::generation_mode)
      .def_readwrite("penalty", &MiniCPM5::penalty)
      .def_readwrite("temperature", &MiniCPM5::temperature)
      .def_readwrite("top_k", &MiniCPM5::top_k)
      .def_readwrite("top_p", &MiniCPM5::top_p)
      .def_readwrite("repetition_window", &MiniCPM5::repetition_window);
}
