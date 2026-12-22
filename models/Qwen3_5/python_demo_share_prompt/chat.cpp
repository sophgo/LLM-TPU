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
#include <random>
#include <stdio.h>
#include <string>
#include <vector>

typedef std::vector<int> ArrayInt;
typedef std::vector<float> ArrayFloat;
typedef std::vector<std::vector<int>> ArrayInt2D;
typedef std::vector<std::vector<float>> ArrayFloat2D;

class Qwen3_5 {
public:
  void init(int devid, std::string model_path, std::string config_path = "",
            bool do_sample = false, int repetition_window = 64);
  void deinit();
  void forward_prompt(const ArrayInt &position_ids);
  void restore_share_prompt();
  int prompt_length() const { return prefix_length; }
  int input_limit() const;
  void forward_embed(ArrayInt const &tokens);
  int forward_first(ArrayInt const &position_ids);
  int forward_next(ArrayInt const &position_ids);
  bool check_stop(const std::string &text);
  void clear_history();

  std::mt19937 sgen;
  Qwen3_5() : sgen(std::random_device()()) {};

private:
  void net_launch(const bm_net_info_t *net,
                  const std::vector<bm_tensor_t> &in_tensors,
                  std::vector<bm_tensor_t> &out_tensors);
  void net_launch_decode(int block_idx, int kv_offset,
                         bm_device_mem_t &input_mem, const int *position_id,
                         std::vector<uint16_t> &attention_mask,
                         int stage_idx = 0);
  inline void d2d(bm_device_mem_t &dst, bm_device_mem_t &src, int offset = 0,
                  int size = 0);
  void init_by_names();
  int select_decode_stage();
  bm_device_mem_t decode_hidden(bm_device_mem_t hidden, const int *position_ids);
  bm_device_mem_t static_prefill(const int *position_ids);
  bm_device_mem_t dynamic_prefill_with_kv(ArrayInt const &position_ids);
  int generate(bm_device_mem_t &logits_mem);
  int greedy_search(bm_device_mem_t &logits_mem);
  int penalty_sample(bm_device_mem_t &logits_mem);
  void init_tensors(const bm_net_info_t *net,
                    std::vector<bm_tensor_t> &in_tensors,
                    std::vector<bm_tensor_t> &out_tensors, int stage = 0);
  inline bool is_FA(int layer_idx) {
    return (layer_idx + 1) % FA_INTERVAL == 0;
  }

public:
  int token_length;
  int history_length;
  int SEQLEN;
  int MAX_INPUT_LENGTH;
  int PREFILL_KV_LENGTH;
  int HIDDEN_SIZE;
  int KV_BYTES; // kv bytes for one token
  int NUM_LAYERS;
  bool lmhead_with_topk;
  bool has_vit = false;
  bool support_history = false;
  bool prefill_mask = false;
  bool is_dynamic = false;
  uint16_t mask_value;
  std::vector<int> visited_tokens;
  const int FA_INTERVAL = 4; // full attention interval
  bool do_sample = false;
  // generation
  std::vector<std::string> stop_strings;
  float penalty;
  float temperature;
  int top_k;
  float top_p;
  int repetition_window; // sliding window for repetition penalty

private:
  bm_handle_t bm_handle;
  void *p_bmrt;
  std::vector<const bm_net_info_t *> net_blocks;
  std::vector<const bm_net_info_t *> net_blocks_kv;
  std::vector<const bm_net_info_t *> net_blocks_cache;
  std::vector<int> decode_stage_len;
  const bm_net_info_t *net_embed;
  const bm_net_info_t *net_embed_cache;
  const bm_net_info_t *net_lm;
  const bm_net_info_t *net_greedy_head, *net_sample_head;
  bm_device_mem_t dev_buffer;
  std::vector<bm_device_mem_t> past_key;   // conv state or past key
  std::vector<bm_device_mem_t> past_value; // recurrent state or past value
  struct Snapshot {
    bm_device_mem_t live;
    bm_device_mem_t saved;
    size_t bytes;
  };
  int prefix_length = 0;
  std::vector<Snapshot> snapshot;
  void release_snapshot();
};

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
#include <iterator>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>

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
               int stage = 0) {
  for (int i = 0; i < net->input_num; i++) {
    empty(bm_handle, net->stages[stage].input_mems[i]);
  }
  for (int i = 0; i < net->output_num; i++) {
    empty(bm_handle, net->stages[stage].output_mems[i]);
  }
}

//===------------------------------------------------------------===//
// Generation Config
//===------------------------------------------------------------===//
struct GenerationConfig {
  float repetition_penalty = 1.0;
  float temperature = 1.0;
  int top_k = 50;
  float top_p = 1.0;
  std::vector<std::string> stop_strings;
  static GenerationConfig from_json(const std::string &path) {
    GenerationConfig config;
    std::ifstream in(path);
    if (!in.is_open()) {
      throw std::runtime_error("'" + path +
                               "' not found. '--do_sample' requires "
                               "generation_config.json to provide sampling "
                               "parameters.");
    }
    std::string data((std::istreambuf_iterator<char>(in)), {});
    auto j = py::module_::import("json").attr("loads")(data).cast<py::dict>();
    if (j.contains("repetition_penalty"))
      config.repetition_penalty = j["repetition_penalty"].cast<float>();
    if (j.contains("temperature"))
      config.temperature = j["temperature"].cast<float>();
    if (j.contains("top_k"))
      config.top_k = j["top_k"].cast<int>();
    if (j.contains("top_p"))
      config.top_p = j["top_p"].cast<float>();
    if (j.contains("stop_strings") && !j["stop_strings"].is_none())
      config.stop_strings = j["stop_strings"].cast<std::vector<std::string>>();
    return config;
  }
};

//===------------------------------------------------------------===//
// Qwen3_5
//===------------------------------------------------------------===//
void Qwen3_5::init_tensors(const bm_net_info_t *net,
                           std::vector<bm_tensor_t> &in_tensors,
                           std::vector<bm_tensor_t> &out_tensors, int stage) {
  in_tensors.resize(net->input_num);
  out_tensors.resize(net->output_num);
  for (int i = 0; i < net->input_num; i++) {
    bmrt_tensor_with_device(&in_tensors[i], net->stages[stage].input_mems[i],
                            net->input_dtypes[i],
                            net->stages[stage].input_shapes[i]);
  }

  for (int i = 0; i < net->output_num; i++) {
    bmrt_tensor_with_device(&out_tensors[i], net->stages[stage].output_mems[i],
                            net->output_dtypes[i],
                            net->stages[stage].output_shapes[i]);
  }
}

static bool ends_with(const std::string &str, const std::string &suffix) {
  if (str.size() < suffix.size())
    return false;
  return std::equal(suffix.rbegin(), suffix.rend(), str.rbegin());
}

bool Qwen3_5::check_stop(const std::string &text) {
  for (const auto &stop_str : stop_strings) {
    if (ends_with(text, stop_str)) {
      return true;
    }
  }
  return false;
}

void Qwen3_5::net_launch(const bm_net_info_t *net,
                         const std::vector<bm_tensor_t> &in_tensors,
                         std::vector<bm_tensor_t> &out_tensors) {
  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in_tensors.data(),
                                   net->input_num, out_tensors.data(),
                                   net->output_num, true, false);
  assert(ret);
}

void Qwen3_5::net_launch_decode(int idx, int kv_offset,
                                bm_device_mem_t &input_mem, const int *pos_id,
                                std::vector<uint16_t> &attention_mask,
                                int stage_idx) {
  auto &net = net_blocks_cache[idx];
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  init_tensors(net, in_tensors, out_tensors, stage_idx);

  // ===== prepare input tensors =====
  in_tensors[0].device_mem = input_mem;
  bm_memcpy_s2d(bm_handle, in_tensors[1].device_mem, (void *)pos_id);
  bm_memcpy_s2d(bm_handle, in_tensors[2].device_mem,
                (void *)attention_mask.data());
  const size_t bytes =
      static_cast<size_t>(in_tensors[3].shape.dims[1]) * KV_BYTES;
  in_tensors[3].device_mem =
      bm_mem_from_device(past_key[idx].u.device.device_addr, bytes);
  in_tensors[4].device_mem =
      bm_mem_from_device(past_value[idx].u.device.device_addr, bytes);
  out_tensors[1].device_mem = bm_mem_from_device(
      past_key[idx].u.device.device_addr + kv_offset, KV_BYTES);
  out_tensors[2].device_mem = bm_mem_from_device(
      past_value[idx].u.device.device_addr + kv_offset, KV_BYTES);

  // ===== launch =====
  net_launch(net, in_tensors, out_tensors);
}

void Qwen3_5::d2d(bm_device_mem_t &dst, bm_device_mem_t &src, int offset,
                  int size) {
  if (!size) {
    size = bm_mem_get_device_size(src);
  }
  bm_memcpy_d2d_byte(bm_handle, dst, offset, src, 0, size);
}

void Qwen3_5::clear_history() {
  if (!support_history) {
    return;
  }
  for (int i = 0; i < NUM_LAYERS; i++) {
    empty(bm_handle, past_key[i]);
    empty(bm_handle, past_value[i]);
  }
  history_length = 0;
}

void Qwen3_5::init_by_names() {
  auto is_exist = [](const char *name, const char **names, int num) {
    for (int i = 0; i < num; i++) {
      if (strcmp(name, names[i]) == 0) {
        return true;
      }
    }
    return false;
  };
  const char **net_names = nullptr;
  auto num_nets = bmrt_get_network_number(p_bmrt);
  bmrt_get_network_names(p_bmrt, &net_names);
  net_embed = bmrt_get_network_info(p_bmrt, "embedding");
  net_embed_cache = bmrt_get_network_info(p_bmrt, "embedding_cache");
  net_lm = bmrt_get_network_info(p_bmrt, "lm_head");
  has_vit = is_exist("vit", net_names, num_nets);
  net_greedy_head = nullptr;
  // embed, lm_head, embedding_cache, and optionally vit
  auto num_extra_nets = has_vit ? 4 : 3;
  auto num_blocks = num_nets - num_extra_nets;
  if (is_exist("greedy_head", net_names, num_nets)) {
    net_greedy_head = bmrt_get_network_info(p_bmrt, "greedy_head");
    num_blocks--; // greedy_head is not a block
  }
  net_sample_head = nullptr;
  if (is_exist("sample_head", net_names, num_nets)) {
    net_sample_head = bmrt_get_network_info(p_bmrt, "sample_head");
    num_blocks--; // sample_head is not a block
  }
  std::string kv_name = "block_kv_" + std::to_string(FA_INTERVAL - 1);
  if (is_exist(kv_name.c_str(), net_names, num_nets)) {
    support_history = true;
  } else {
    support_history = false;
  }
  // 2 nets for each block, one for cache
  if (support_history) {
    NUM_LAYERS = num_blocks / (2 + 1.0 / FA_INTERVAL);
  } else {
    NUM_LAYERS = num_blocks / 2;
  }

  // net blocks
  for (int i = 0; i < NUM_LAYERS; i++) {
    // net_blocks always holds the fresh prefill net (block_); the history
    // variant (block_kv_) is collected into net_blocks_kv below.
    std::string block_name = "block_" + std::to_string(i);
    auto cache_name = "block_cache_" + std::to_string(i);
    if ((!is_exist(block_name.c_str(), net_names, num_nets)) ||
        (!is_exist(cache_name.c_str(), net_names, num_nets))) {
      NUM_LAYERS = i;
      printf("Warning: Only %d blocks found, total %d blocks.\n", NUM_LAYERS,
             num_blocks);
      break;
    }
    net_blocks.emplace_back(bmrt_get_network_info(p_bmrt, block_name.c_str()));
    auto cache_net = bmrt_get_network_info(p_bmrt, cache_name.c_str());
    net_blocks_cache.emplace_back(cache_net);
    if (is_FA(i)) {
      auto decode_stage_num = cache_net->stage_num;
      if (decode_stage_len.empty()) {
        for (int j = 0; j < decode_stage_num; j++) {
          decode_stage_len.push_back(
              cache_net->stages[j].input_shapes[3].dims[1]);
        }
      } else {
        assert(decode_stage_num == (int)decode_stage_len.size());
        for (int j = 0; j < decode_stage_num; j++) {
          assert(cache_net->stages[j].input_shapes[3].dims[1] ==
                 decode_stage_len[j]);
        }
      }
    }
    if (support_history) {
      auto kv_name = "block_kv_" + std::to_string(i);
      if (is_FA(i)) {
        net_blocks_kv.emplace_back(
            bmrt_get_network_info(p_bmrt, kv_name.c_str()));
      } else {
        net_blocks_kv.emplace_back(nullptr);
      }
    }
  }
  free(net_names);
  if (net_embed_cache->output_dtypes[0] == BM_FLOAT16) {
    mask_value = 0xF0E2; // float16
  } else if (net_embed_cache->output_dtypes[0] == BM_BFLOAT16) {
    mask_value = 0xC61C; // -9984 by bfloat16
  } else {
    std::cerr << "\nError: Invalid attention dtype\n";
    std::cerr << "Supported dtype are 'BM_FLOAT16' or 'BM_BFLOAT16'\n";
    throw std::runtime_error("Invalid attention dtype");
  }
  prefill_mask = net_blocks[FA_INTERVAL - 1]->input_num == 3;
  is_dynamic = net_blocks[0]->is_dynamic;
  history_length = 0;
  lmhead_with_topk = net_lm->stages[0].output_shapes[0].dims[1] == 1;
  MAX_INPUT_LENGTH = net_embed->stages[0].input_shapes[0].dims[1];
  HIDDEN_SIZE = net_lm->stages[0].input_shapes[0].dims[1];
  SEQLEN = net_blocks_cache[FA_INTERVAL - 1]->stages[0].input_shapes[3].dims[1];
  KV_BYTES = bm_mem_get_device_size(
      net_blocks_cache[FA_INTERVAL - 1]->stages[0].output_mems[1]);

  printf("Num Layers:%d\n", NUM_LAYERS);
  PREFILL_KV_LENGTH = 0;
  if (support_history) {
    PREFILL_KV_LENGTH =
        net_blocks_kv[FA_INTERVAL - 1]->stages[0].input_shapes[3].dims[1];
    printf("History Support: True\n");
  } else {
    printf("History Support: False\n");
  }
}

void Qwen3_5::init(int dev_id, std::string model_path, std::string config_path,
                   bool do_sample_, int repetition_window_) {

  // request bm_handle
  std::cout << "Device [ " << dev_id << " ] loading .....\n";
  bm_status_t status = bm_dev_request(&bm_handle, dev_id);
  assert(BM_SUCCESS == status);

  // create bmruntime
  p_bmrt = bmrt_create(bm_handle);
  assert(NULL != p_bmrt);
  bmrt_set_flags(p_bmrt, BM_RUNTIME_SHARE_MEM);
  // load bmodel by file
  printf("Model[%s] loading ....\n", model_path.c_str());
  bool ret = bmrt_load_bmodel(p_bmrt, model_path.c_str());
  assert(true == ret);
  bm_thread_sync(bm_handle);
  printf("Done!\n");
  print_devmem_info(bm_handle);

  init_by_names();

  visited_tokens.resize(SEQLEN);

  // kv cache
  past_key.resize(NUM_LAYERS);
  past_value.resize(NUM_LAYERS);
  for (int i = 0; i < NUM_LAYERS; i++) {
    if (is_FA(i)) {
      // only init kv cache for layers with kv
      past_key[i] = net_blocks_cache[i]->stages[0].input_mems[3];
      past_value[i] = net_blocks_cache[i]->stages[0].input_mems[4];
    } else {
      // reuse key as conv state
      past_key[i] = net_blocks_cache[i]->stages[0].input_mems[1];
      // reuse value as recurrent state
      past_value[i] = net_blocks_cache[i]->stages[0].input_mems[2];
    }
    empty(bm_handle, past_key[i]);
    empty(bm_handle, past_value[i]);
  }

  if (!support_history) {
    auto buffer_size =
        bm_mem_get_device_size(net_embed->stages[0].output_mems[0]);
    status = bm_malloc_device_byte(bm_handle, &dev_buffer, buffer_size);
    assert(BM_SUCCESS == status);
  } else {
    // Static embedding also writes the padded rows of the last chunk.
    size_t rows = SEQLEN;
    if (!is_dynamic) {
      rows = (rows + MAX_INPUT_LENGTH - 1) / MAX_INPUT_LENGTH * MAX_INPUT_LENGTH;
    }
    auto buffer_size = rows * HIDDEN_SIZE * sizeof(uint16_t);
    status = bm_malloc_device_byte(bm_handle, &dev_buffer, buffer_size);
    assert(BM_SUCCESS == status);
  }
  do_sample = do_sample_;
  repetition_window = repetition_window_;
  if (do_sample) {
    if (!net_sample_head) {
      do_sample = false;
      std::cerr
          << "\nWarning: Sample head not found in the model. You need compile "
             "bmodel with --do_sample. Using greedy mode instead!\n";
    } else {
      std::string generation_path = config_path + "/generation_config.json";
      std::cout << "Generation Config [" << generation_path.c_str()
                << "] loading .... ";
      auto gen_config = GenerationConfig::from_json(generation_path);
      penalty = gen_config.repetition_penalty;
      temperature = gen_config.temperature;
      top_k = gen_config.top_k;
      top_p = gen_config.top_p;
      if (!gen_config.stop_strings.empty()) {
        stop_strings = gen_config.stop_strings;
      }
      bm_memcpy_s2d(bm_handle, net_sample_head->stages[0].input_mems[2],
                    (void *)&penalty);
      bm_memcpy_s2d(bm_handle, net_sample_head->stages[0].input_mems[3],
                    (void *)&temperature);
      bm_memcpy_s2d(bm_handle, net_sample_head->stages[0].input_mems[4],
                    (void *)&top_k);
      bm_memcpy_s2d(bm_handle, net_sample_head->stages[0].input_mems[5],
                    (void *)&top_p);
      std::cout << "Done!" << std::endl;
    }
  }
}

void Qwen3_5::deinit() {
  release_snapshot();
  bm_free_device(bm_handle, dev_buffer);
  bmrt_destroy(p_bmrt);
  bm_dev_free(bm_handle);
}

int Qwen3_5::greedy_search(bm_device_mem_t &logits_mem) {
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  init_tensors(net_greedy_head, in_tensors, out_tensors);
  in_tensors[0].device_mem = logits_mem;
  net_launch(net_greedy_head, in_tensors, out_tensors);
  int token = 0;
  bm_memcpy_d2s(bm_handle, (void *)&token, out_tensors[0].device_mem);
  return token;
}

void Qwen3_5::forward_embed(ArrayInt const &tokens) {
  token_length = tokens.size();
  assert(token_length < SEQLEN);

  std::fill(visited_tokens.begin(), visited_tokens.end(), 0);
  std::copy(tokens.begin(), tokens.end(), visited_tokens.data());
  if (!support_history) {
    assert(token_length <= MAX_INPUT_LENGTH);
  }
  // empty(bm_handle, dev_buffer);
  for (int i = 0; i < token_length; i += MAX_INPUT_LENGTH) {
    std::vector<bm_tensor_t> in_tensors;
    std::vector<bm_tensor_t> out_tensors;
    init_tensors(net_embed, in_tensors, out_tensors);
    int real_len = std::min(MAX_INPUT_LENGTH, token_length - i);
    if (real_len != MAX_INPUT_LENGTH) {
      empty(bm_handle, in_tensors[0].device_mem);
    }
    bm_memcpy_s2d_partial(bm_handle, in_tensors[0].device_mem,
                          (void *)(visited_tokens.data() + i),
                          real_len * sizeof(int));
    net_launch(net_embed, in_tensors, out_tensors);
    const int offset = i * HIDDEN_SIZE * sizeof(uint16_t);
    const int rows = is_dynamic ? real_len : MAX_INPUT_LENGTH;
    d2d(dev_buffer, out_tensors[0].device_mem, offset,
        rows * HIDDEN_SIZE * sizeof(uint16_t));
  }
}

int Qwen3_5::generate(bm_device_mem_t &logits_mem) {
  int token = 0;
  if (lmhead_with_topk) {
    bm_memcpy_d2s_partial(bm_handle, (void *)&token, logits_mem, sizeof(int));
  } else if (do_sample) {
    token = penalty_sample(logits_mem);
  } else {
    token = greedy_search(logits_mem);
  }
  return token;
}

int Qwen3_5::penalty_sample(bm_device_mem_t &logits_mem) {
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  init_tensors(net_sample_head, in_tensors, out_tensors);
  in_tensors[0].device_mem = logits_mem;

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
  bm_memcpy_s2d_partial(bm_handle, in_tensors[1].device_mem,
                        (void *)penalty_ptr, penalty_len * sizeof(int));
  in_tensors[1].shape.dims[1] = penalty_len;

  // inference
  net_launch(net_sample_head, in_tensors, out_tensors);

  // get logit & token
  int candidate_num = top_k;
  std::vector<float> probs(candidate_num);
  bm_memcpy_d2s_partial_offset(bm_handle, probs.data(),
                               out_tensors[0].device_mem, top_k * sizeof(float),
                               0);
  std::vector<int> tokens(candidate_num);
  bm_memcpy_d2s_partial_offset(bm_handle, tokens.data(),
                               out_tensors[1].device_mem, top_k * sizeof(float),
                               0);

  // sample
  std::discrete_distribution<> dist(probs.begin(), probs.end());
  return tokens[dist(sgen)];
}

// The pending token is included in history_length but not in the cache.
bm_device_mem_t Qwen3_5::decode_hidden(bm_device_mem_t hidden,
                                       const int *position_ids) {
  const int stage = select_decode_stage();
  const int capacity = decode_stage_len.at(stage);
  const int cached = history_length - 1;
  if (cached < 0 || cached >= capacity) {
    throw std::runtime_error("Invalid decode cache offset");
  }
  std::vector<uint16_t> mask(capacity + 1, 0);
  std::fill(mask.begin() + cached, mask.begin() + capacity, mask_value);
  std::vector<bm_tensor_t> inputs, outputs;
  for (int i = 0; i < NUM_LAYERS; ++i) {
    auto *net = net_blocks_cache[i];
    if (is_FA(i)) {
      net_launch_decode(i, cached * KV_BYTES, hidden, position_ids, mask,
                        stage);
      hidden = net->stages[stage].output_mems[0];
    } else {
      init_tensors(net, inputs, outputs);
      inputs[0].device_mem = hidden;
      net_launch(net, inputs, outputs);
      hidden = outputs[0].device_mem;
      if (outputs.size() > 1 && outputs[1].device_mem.u.device.device_addr !=
                                    past_key[i].u.device.device_addr) {
        d2d(past_key[i], outputs[1].device_mem);
      }
    }
  }
  return hidden;
}

bm_device_mem_t Qwen3_5::static_prefill(const int *position_ids) {
  const int cached = support_history ? std::max(0, history_length - 1) : 0;
  if (token_length <= 0 || token_length >= SEQLEN - cached) {
    throw std::runtime_error("Invalid static prefill length");
  }
  const size_t row_bytes = HIDDEN_SIZE * sizeof(uint16_t);
  auto *first = net_blocks.front();
  std::vector<bm_tensor_t> inputs, outputs;
  int count = 0;
  for (int start = 0; start < token_length; start += count) {
    count = std::min(token_length - start, MAX_INPUT_LENGTH);
    const int past = cached + start;
    int len = 0;
    for (int s = 0; s < first->stage_num; ++s) {
      const int n = first->stages[s].input_shapes[0].dims[1];
      if (n <= count && n > len) {
        len = n;
      }
    }
    if (!len) {
      // LA has no padding mask. Consume the short tail without sampling.
      bm_device_mem_t hidden{};
      history_length = past + 1;
      for (int t = start; t < token_length; ++t) {
        const int ids[] = {position_ids[t], position_ids[token_length + t],
                           position_ids[2 * token_length + t]};
        auto row = bm_mem_from_device(dev_buffer.u.device.device_addr + t * row_bytes,
                                      row_bytes);
        if (bm_thread_sync(bm_handle) != BM_SUCCESS) {
          throw std::runtime_error("Failed to synchronize static prefill tail");
        }
        hidden = decode_hidden(row, ids);
        ++history_length;
      }
      return hidden;
    }
    count = len;
    if (len > MAX_INPUT_LENGTH) {
      throw std::runtime_error("No static prefill stage covers the input");
    }
    std::vector<int> pos(3 * len, 0);
    for (int r = 0; r < 3; ++r) {
      std::copy_n(position_ids + r * token_length + start, count,
                  pos.data() + r * len);
    }
    const int capacity = past ? SEQLEN : 0;
    const size_t width = capacity + len;
    std::vector<uint16_t> mask(len * width, mask_value);
    for (int r = 0; r < count; ++r) {
      auto row = mask.data() + r * width;
      std::fill_n(row, past, 0);
      std::fill(row + capacity, row + capacity + r + 1, 0);
    }
    for (int i = 0; i < NUM_LAYERS; ++i) {
      const bool fa = is_FA(i);
      auto *net = fa && past ? net_blocks_kv[i] : net_blocks[i];
      if (!net || (!fa && net->input_num != (support_history ? 3 : 2))) {
        throw std::runtime_error(
            "Missing or incompatible static prefill block");
      }
      // Stage order is local to the network, not a cross-network ABI.
      int s = 0;
      while (s < net->stage_num &&
             net->stages[s].input_shapes[0].dims[1] != len) {
        ++s;
      }
      if (s == net->stage_num) {
        throw std::runtime_error("Missing matching static prefill stage");
      }
      init_tensors(net, inputs, outputs, s);
      auto &input = inputs[0].device_mem;
      // Finish the previous layer's cache copies before reusing shared stage memory.
      if (bm_thread_sync(bm_handle) != BM_SUCCESS) {
        throw std::runtime_error("Failed to synchronize static prefill inputs");
      }
      bm_memcpy_d2d_byte(bm_handle, input, 0, dev_buffer,
                         (i == 0 ? start : 0) * row_bytes, len * row_bytes);
      outputs[0].device_mem = dev_buffer;
      if (fa) {
        if (net->input_num != (past ? 5 : 3) ||
            inputs[2].shape.dims[3] != static_cast<int>(width) ||
            (past && inputs[3].shape.dims[1] != capacity)) {
          throw std::runtime_error("Invalid static FA mask or history shape");
        }
        bm_memcpy_s2d_partial(bm_handle, inputs[1].device_mem, pos.data(),
                              pos.size() * sizeof(int));
        bm_memcpy_s2d_partial(bm_handle, inputs[2].device_mem, mask.data(),
                              mask.size() * sizeof(uint16_t));
        if (past) {
          inputs[3].device_mem = past_key[i];
          inputs[4].device_mem = past_value[i];
        }
      } else if (past) {
        d2d(inputs[1].device_mem, past_value[i]);
        d2d(inputs[2].device_mem, past_key[i]);
      } else {
        empty(bm_handle, inputs[1].device_mem);
        if (support_history) {
          empty(bm_handle, inputs[2].device_mem);
        }
      }
      net_launch(net, inputs, outputs);
      if (fa) {
        bm_memcpy_d2d_byte(bm_handle, past_key[i], past * KV_BYTES,
                           outputs[1].device_mem, 0, count * KV_BYTES);
        bm_memcpy_d2d_byte(bm_handle, past_value[i], past * KV_BYTES,
                           outputs[2].device_mem, 0, count * KV_BYTES);
      } else {
        d2d(past_key[i], outputs[1].device_mem);
        d2d(past_value[i], inputs[1].device_mem);
      }
    }
  }
  history_length = cached + token_length + 1;
  return bm_mem_from_device(dev_buffer.u.device.device_addr + (count - 1) * row_bytes,
                            row_bytes);
}

int Qwen3_5::forward_first(ArrayInt const &position_ids) {
  if (!support_history || (int)position_ids.size() != token_length * 3) {
    throw std::runtime_error("Expected history support and three position rows");
  }
  auto hidden = is_dynamic ? dynamic_prefill_with_kv(position_ids)
                           : static_prefill(position_ids.data());
  std::vector<bm_tensor_t> inputs, outputs;
  init_tensors(net_lm, inputs, outputs);
  inputs[0].device_mem = hidden;
  if (is_dynamic) {
    outputs[0].device_mem = dev_buffer;
  }
  net_launch(net_lm, inputs, outputs);
  int token = generate(outputs[0].device_mem);
  visited_tokens[token_length++] = token;
  return token;
}

bm_device_mem_t Qwen3_5::dynamic_prefill_with_kv(ArrayInt const &position_ids) {
  int old_kvlen = std::max(0, history_length - 1);
  assert(old_kvlen + token_length < SEQLEN);
  assert(prefill_mask == false);
  assert((int)position_ids.size() == 3 * token_length);
  ArrayInt pos_ids(3 * MAX_INPUT_LENGTH, 0);

  auto out_mem = dev_buffer;
  empty_net(bm_handle, net_blocks[0]);
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  int k_idx = prefill_mask ? 3 : 2;
  int last_cur_len = 0; // cur_len of the last chunk, for lmhead offset
  for (int t = 0; t < token_length;) {
    const int remaining = token_length - t;
    // Balance the last two chunks to avoid a single-row dynamic prefill.
    const int cur_len = remaining == MAX_INPUT_LENGTH + 1
                            ? (remaining + 1) / 2
                            : std::min(MAX_INPUT_LENGTH, remaining);
    last_cur_len = cur_len;
    // copy position ids with offset
    for (int i = 0; i < 3; i++) {
      std::copy(position_ids.data() + i * token_length + t,
                position_ids.data() + i * token_length + t + cur_len,
                pos_ids.data() + i * cur_len);
    }

    assert(old_kvlen <= PREFILL_KV_LENGTH);
    for (int idx = 0; idx < NUM_LAYERS; idx++) {
      auto fa = is_FA(idx);
      auto &net = (old_kvlen > 0 && fa) ? net_blocks_kv[idx] : net_blocks[idx];
      init_tensors(net, in_tensors, out_tensors);
      out_tensors[0].device_mem = out_mem;

      // Finish cache transfers before overwriting shared prefill buffers.
      if (bm_thread_sync(bm_handle) != BM_SUCCESS) {
        throw std::runtime_error("Failed to synchronize history prefill inputs");
      }
      if (idx == 0) {
        // for the first block, we need to copy input from dev_buffer to
        // in_tensors[0] with offset
        bm_memcpy_d2d_byte(bm_handle, in_tensors[0].device_mem, 0, dev_buffer,
                           t * HIDDEN_SIZE * sizeof(uint16_t),
                           cur_len * HIDDEN_SIZE * sizeof(uint16_t));
      } else {
        d2d(in_tensors[0].device_mem, out_mem, 0,
            cur_len * HIDDEN_SIZE * sizeof(uint16_t));
      }
      if (fa) {
        bm_memcpy_s2d_partial(bm_handle, in_tensors[1].device_mem,
                              (void *)(pos_ids.data()),
                              cur_len * 3 * sizeof(int));
        in_tensors[0].shape.dims[1] = cur_len;
        in_tensors[1].shape.dims[1] = cur_len;
        // copy old kv to new kv with offset
        if (old_kvlen > 0) {
          d2d(in_tensors[k_idx].device_mem, past_key[idx], 0,
              KV_BYTES * old_kvlen);
          d2d(in_tensors[k_idx + 1].device_mem, past_value[idx], 0,
              KV_BYTES * old_kvlen);
          in_tensors[k_idx].shape.dims[1] = old_kvlen;
          in_tensors[k_idx + 1].shape.dims[1] = old_kvlen;
        } else {
          // do nothing
        }
      } else {
        if (old_kvlen > 0) {
          d2d(in_tensors[1].device_mem, past_value[idx]);
          d2d(in_tensors[2].device_mem, past_key[idx]);
        } else {
          empty(bm_handle, in_tensors[1].device_mem); // recurrent state
          empty(bm_handle, in_tensors[2].device_mem); // conv state
        }
        in_tensors[0].shape.dims[1] = cur_len;
      }

      net_launch(net, in_tensors, out_tensors);
      if (fa) {
        size_t offset = old_kvlen * KV_BYTES;
        bm_memcpy_d2d_byte(bm_handle, past_key[idx], offset,
                           net->stages[0].output_mems[1], 0,
                           KV_BYTES * cur_len);
        bm_memcpy_d2d_byte(bm_handle, past_value[idx], offset,
                           net->stages[0].output_mems[2], 0,
                           KV_BYTES * cur_len);
      } else {
        // reuse key as conv state
        d2d(past_key[idx], net->stages[0].output_mems[1]);
        // reuse value as recurrent state
        d2d(past_value[idx], net->stages[0].input_mems[1]);
      }
    }
    old_kvlen += cur_len;
    t += cur_len;
  }
  // forward lmhead
  // the last chunk writes its block output to dev_buffer[0..last_cur_len),
  // so the last token's hidden state is at (last_cur_len - 1) * bytes,
  // not (token_length - 1) * bytes (which is stale/garbage when chunked).
  int bytes = HIDDEN_SIZE * sizeof(uint16_t);
  history_length = old_kvlen + 1;
  return bm_mem_from_device(
      out_mem.u.device.device_addr + (last_cur_len - 1) * bytes, bytes);
}

int Qwen3_5::select_decode_stage() {
  if (decode_stage_len.empty()) {
    return 0;
  }
  int stage_idx = 0;
  for (auto &len : decode_stage_len) {
    if (history_length > len) {
      break;
    }
    stage_idx++;
  }
  if (stage_idx > 0) {
    stage_idx--;
  }
  return stage_idx;
}

int Qwen3_5::forward_next(ArrayInt const &position_ids) {
  assert(position_ids.size() == 3);
  const int *p_ids = position_ids.data();
  // embedding
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  init_tensors(net_embed_cache, in_tensors, out_tensors);
  int token = visited_tokens[token_length - 1];
  bm_memcpy_s2d(bm_handle, in_tensors[0].device_mem, (void *)&token);
  net_launch(net_embed_cache, in_tensors, out_tensors);
  auto out_mem = decode_hidden(out_tensors[0].device_mem, p_ids);

  // forward lmhead
  init_tensors(net_lm, in_tensors, out_tensors);
  in_tensors[0].device_mem = out_mem;
  out_tensors[0].device_mem = dev_buffer;
  net_launch(net_lm, in_tensors, out_tensors);

  token = generate(dev_buffer);
  visited_tokens[token_length] = token;
  token_length++;
  history_length++;
  return token;
}

int Qwen3_5::input_limit() const {
  // Reserve a question token when saving the prompt and a generated token always.
  if (!prefix_length) {
    return std::min(SEQLEN - 2, PREFILL_KV_LENGTH);
  }
  return SEQLEN - prefix_length - 1;
}

void Qwen3_5::forward_prompt(const ArrayInt &position_ids) {
  if (!support_history || prefix_length || token_length <= 0 ||
      token_length > input_limit() || position_ids.size() != 3 * size_t(token_length)) {
    throw std::invalid_argument("Invalid shared prompt or missing history KV");
  }
  history_length = 0;
  if (is_dynamic) {
    dynamic_prefill_with_kv(position_ids);
  } else {
    static_prefill(position_ids.data());
  }
  if (bm_thread_sync(bm_handle) != BM_SUCCESS) {
    throw std::runtime_error("Shared prompt prefill failed");
  }
  snapshot.reserve(2 * NUM_LAYERS);
  try {
    for (int i = 0; i < NUM_LAYERS; ++i) {
      // FA only needs the valid prefix. LA updates both states in place.
      for (auto live : {past_key[i], past_value[i]}) {
        const size_t capacity = bm_mem_get_device_size(live);
        const size_t bytes = is_FA(i) ? size_t(token_length) * KV_BYTES : capacity;
        bm_device_mem_t saved;
        if (!bytes || bytes > capacity ||
            bm_malloc_device_byte(bm_handle, &saved, bytes) != BM_SUCCESS) {
          throw std::runtime_error("Cannot allocate shared prompt snapshot");
        }
        snapshot.push_back({live, saved, bytes});
        if (bm_memcpy_d2d_byte(bm_handle, saved, 0, live, 0, bytes) != BM_SUCCESS) {
          throw std::runtime_error("Cannot save shared prompt snapshot");
        }
      }
    }
    if (bm_thread_sync(bm_handle) != BM_SUCCESS) {
      throw std::runtime_error("Shared prompt snapshot failed");
    }
  } catch (...) {
    release_snapshot();
    throw;
  }
  prefix_length = token_length;
  history_length = prefix_length;
}

void Qwen3_5::restore_share_prompt() {
  if (!prefix_length || bm_thread_sync(bm_handle) != BM_SUCCESS) {
    throw std::runtime_error("Shared prompt is not ready");
  }
  for (auto &entry : snapshot) {
    if (bm_memcpy_d2d_byte(bm_handle, entry.live, 0, entry.saved, 0,
                           entry.bytes) != BM_SUCCESS) {
      throw std::runtime_error("Cannot restore shared prompt snapshot");
    }
  }
  // The ordinary prefill path subtracts one pending token from history_length.
  history_length = prefix_length + 1;
}

void Qwen3_5::release_snapshot() {
  for (auto &entry : snapshot) {
    bm_free_device(bm_handle, entry.saved);
  }
  snapshot.clear();
  prefix_length = 0;
}

static ArrayInt positions(int start, int count) {
  ArrayInt ids(3 * count);
  for (int i = 0; i < 3; ++i) {
    std::iota(ids.begin() + i * count, ids.begin() + (i + 1) * count, start);
  }
  return ids;
}

PYBIND11_MODULE(chat, m) {
  py::class_<Qwen3_5>(m, "Qwen")
      .def(py::init<>())
      .def("init", &Qwen3_5::init)
      .def("deinit", &Qwen3_5::deinit)
      .def("forward_prompt", [](Qwen3_5 &model, const ArrayInt &tokens) {
        if (!model.support_history) {
          throw py::value_error("The bmodel must support --use_history_kv");
        }
        if (model.prompt_length() || tokens.empty() ||
            int(tokens.size()) > model.input_limit()) {
          throw py::value_error("Invalid or oversized shared prompt");
        }
        model.forward_embed(tokens);
        model.forward_prompt(positions(0, model.token_length));
      })
      .def("forward_first", [](Qwen3_5 &model, const ArrayInt &tokens) {
        if (tokens.empty() || int(tokens.size()) > model.input_limit()) {
          throw py::value_error("Question does not fit the shared context");
        }
        model.restore_share_prompt();
        model.forward_embed(tokens);
        return model.forward_first(positions(model.prompt_length(), model.token_length));
      })
      .def("forward_next", [](Qwen3_5 &model) {
        if (!model.prompt_length() || model.history_length <= model.prompt_length() ||
            model.history_length >= model.SEQLEN) {
          throw py::value_error("No pending token or context is full");
        }
        return model.forward_next(ArrayInt(3, model.history_length - 1));
      })
      .def("check_stop", &Qwen3_5::check_stop)
      .def_readonly("SEQLEN", &Qwen3_5::SEQLEN)
      .def_readonly("token_length", &Qwen3_5::history_length);
}
