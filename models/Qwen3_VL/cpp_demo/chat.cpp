//===----------------------------------------------------------------------===//
//
// Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
//
// TPU-MLIR is licensed under the 2-Clause BSD License except for the
// third-party components.
//
//===----------------------------------------------------------------------===//

#include "chat.hpp"
#include "json.hpp"
#include <fstream>
#include <iostream>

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
  std::vector<int> eos_token_id;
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
    nlohmann::json j;
    in >> j;
    if (j.contains("eos_token_id")) {
      auto &eos = j["eos_token_id"];
      if (eos.is_array())
        config.eos_token_id = eos.get<std::vector<int>>();
      else if (eos.is_number_integer())
        config.eos_token_id = {eos.get<int>()};
    }
    if (j.contains("repetition_penalty"))
      config.repetition_penalty = j["repetition_penalty"].get<float>();
    if (j.contains("temperature"))
      config.temperature = j["temperature"].get<float>();
    if (j.contains("top_k"))
      config.top_k = j["top_k"].get<int>();
    if (j.contains("top_p"))
      config.top_p = j["top_p"].get<float>();
    if (j.contains("stop_strings"))
      config.stop_strings = j["stop_strings"].get<std::vector<std::string>>();
    return config;
  }
};

//===------------------------------------------------------------===//
// Qwen3_VL
//===------------------------------------------------------------===//
void Qwen3_VL::init_tensors(const bm_net_info_t *net,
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

bool Qwen3_VL::check_stop(const std::string &text) {
  for (const auto &stop_str : stop_strings) {
    if (ends_with(text, stop_str)) {
      return true;
    }
  }
  return false;
}

void Qwen3_VL::net_launch(const bm_net_info_t *net,
                          const std::vector<bm_tensor_t> &in_tensors,
                          std::vector<bm_tensor_t> &out_tensors) {
  auto ret = bmrt_launch_tensor_ex(p_bmrt, net->name, in_tensors.data(),
                                   net->input_num, out_tensors.data(),
                                   net->output_num, true, false);
  assert(ret);
}

void Qwen3_VL::net_launch_decode(int idx, int kv_offset,
                                 bm_device_mem_t &input_mem, const int *pos_id,
                                 std::vector<uint16_t> &attention_mask,
                                 int stage_idx) {
  auto &net = net_blocks_cache[idx];
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  init_tensors(net, in_tensors, out_tensors, stage_idx);

  // ===== prepare input tensors =====
  in_tensors[0].device_mem = input_mem;
  if (idx == 0) {
    bm_memcpy_s2d(bm_handle, in_tensors[1].device_mem, (void *)pos_id);
    bm_memcpy_s2d(bm_handle, in_tensors[2].device_mem,
                  (void *)attention_mask.data());
  } else {
    // position_ids and attention_mask are identical across layers, so reuse the
    // mem filled by layer 0 of the same stage
    in_tensors[1].device_mem =
        net_blocks_cache[0]->stages[stage_idx].input_mems[1];
    in_tensors[2].device_mem =
        net_blocks_cache[0]->stages[stage_idx].input_mems[2];
  }
  out_tensors[1].device_mem = bm_mem_from_device(
      past_key[idx].u.device.device_addr + kv_offset, KV_BYTES);
  out_tensors[2].device_mem = bm_mem_from_device(
      past_value[idx].u.device.device_addr + kv_offset, KV_BYTES);

  // ===== launch =====
  net_launch(net, in_tensors, out_tensors);
}

void Qwen3_VL::d2d(bm_device_mem_t &dst, bm_device_mem_t &src, int offset,
                   int size) {
  if (!size) {
    size = bm_mem_get_device_size(src);
  }
  bm_memcpy_d2d_byte(bm_handle, dst, offset, src, 0, size);
}

void Qwen3_VL::clear_history() {
  if (!support_history) {
    return;
  }
  for (int i = 0; i < NUM_LAYERS; i++) {
    empty(bm_handle, past_key[i]);
    empty(bm_handle, past_value[i]);
  }
  history_length = 0;
}

void Qwen3_VL::init_by_names() {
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
  net_vit = bmrt_get_network_info(p_bmrt, "vit");
  net_lm = bmrt_get_network_info(p_bmrt, "lm_head");
  net_add = bmrt_get_network_info(p_bmrt, "add");
  const char **net_names = nullptr;
  auto num_nets = bmrt_get_network_number(p_bmrt);
  bmrt_get_network_names(p_bmrt, &net_names);
  net_greedy_head = nullptr;
  // 4 nets are embed, lm_head, embedding_cache, vit
  auto num_blocks = num_nets - 4;
  if (is_exist("greedy_head", net_names, num_nets)) {
    net_greedy_head = bmrt_get_network_info(p_bmrt, "greedy_head");
    num_blocks--; // greedy_head is not a block
  }
  net_sample_head = nullptr;
  if (is_exist("sample_head", net_names, num_nets)) {
    net_sample_head = bmrt_get_network_info(p_bmrt, "sample_head");
    num_blocks--; // sample_head is not a block
  }
  std::string kv_name = "block_kv_0";
  if (is_exist(kv_name.c_str(), net_names, num_nets)) {
    support_history = true;
  } else {
    support_history = false;
  }
  // 2 nets for each block (block_, block_cache_), plus 1 (block_kv_) when
  // history kv is supported
  if (support_history) {
    NUM_LAYERS = num_blocks / 3;
  } else {
    NUM_LAYERS = num_blocks / 2;
  }

  // net blocks
  for (int i = 0; i < NUM_LAYERS; i++) {
    auto block_name = "block_" + std::to_string(i);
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
    // collect per-stage KV length from block_cache input[3]; stages are sorted
    // descending by KV length, so stage 0 is the largest (SEQLEN)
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
    if (support_history) {
      auto kv_name = "block_kv_" + std::to_string(i);
      net_blocks_kv.emplace_back(
          bmrt_get_network_info(p_bmrt, kv_name.c_str()));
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
  is_dynamic = net_blocks[0]->is_dynamic;
  prefill_mask = net_blocks[0]->input_num > 2; // with prefill attention mask
  vit_dynamic = net_vit->is_dynamic;
  history_length = 0;
  lmhead_with_topk = net_lm->stages[0].output_shapes[0].dims[1] == 1;
  MAX_INPUT_LENGTH = net_embed->stages[0].input_shapes[0].dims[1];
  HIDDEN_SIZE = net_lm->stages[0].input_shapes[0].dims[1];
  SEQLEN = net_blocks_cache[0]->stages[0].input_shapes[3].dims[1];
  MAX_PATCHES = net_vit->stages[0].input_shapes[0].dims[0];
  MAX_PIXELS = MAX_PATCHES * 16 * 16;
  VIT_DIMS = net_vit->stages[0].input_shapes[0].dims[1];
  KV_BYTES =
      bm_mem_get_device_size(net_blocks_cache[0]->stages[0].output_mems[1]);
  for (int i = 0; i < net_vit->stage_num; i++) {
    vit_patch_list.push_back(net_vit->stages[i].input_shapes[0].dims[0]);
  }
  if (net_blocks[0]->stage_num > 1) {
    for (int i = 0; i < net_blocks[0]->stage_num; i++) {
      input_length_list.push_back(
          net_blocks[0]->stages[i].input_shapes[0].dims[1]);
    }
  } else {
    input_length_list.push_back(MAX_INPUT_LENGTH);
  }
  printf("Num Layers:%d\n", NUM_LAYERS);
  printf("Max Pixels: %d*%d*%d\n", MAX_PATCHES / 4, 32, 32);
  PREFILL_KV_LENGTH = 0;
  if (support_history) {
    PREFILL_KV_LENGTH = net_blocks_kv[0]->stages[0].input_shapes[3].dims[1];
    printf("History Support: True\n");
  } else {
    printf("History Support: False\n");
  }
}

void Qwen3_VL::init(int dev_id, std::string model_path, std::string config_path,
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
    past_key[i] = net_blocks_cache[i]->stages[0].input_mems[3];
    past_value[i] = net_blocks_cache[i]->stages[0].input_mems[4];
    empty(bm_handle, past_key[i]);
    empty(bm_handle, past_value[i]);
  }
  uint32_t buffer_size = 0;
  if (!support_history) {
    buffer_size = bm_mem_get_device_size(net_embed->stages[0].output_mems[0]);
  } else {
    // for history, we need a big buffer to store long input
    buffer_size = SEQLEN * HIDDEN_SIZE * sizeof(uint16_t);
  }
  status = bm_malloc_device_byte(bm_handle, &dev_buffer, buffer_size);
  assert(BM_SUCCESS == status);
  num_deepstack = net_vit->output_num - 1;
  // assert(num_deepstack > 0);
  for (int i = 0; i < num_deepstack; i++) {
    bm_device_mem_t mem;
    status = bm_malloc_device_byte(bm_handle, &mem, buffer_size);
    assert(BM_SUCCESS == status);
    deepstack_buffers.push_back(mem);
  }
  vit_run = false;
  do_sample = do_sample_;
  repetition_window = repetition_window_;
  if (do_sample) {
    if (!net_sample_head) {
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

void Qwen3_VL::deinit() {
  for (int i = 0; i < num_deepstack; i++) {
    bm_free_device(bm_handle, deepstack_buffers[i]);
  }
  bm_free_device(bm_handle, dev_buffer);
  bmrt_destroy(p_bmrt);
  bm_dev_free(bm_handle);
}

int Qwen3_VL::greedy_search(bm_device_mem_t &logits_mem) {
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  init_tensors(net_greedy_head, in_tensors, out_tensors);
  in_tensors[0].device_mem = logits_mem;
  net_launch(net_greedy_head, in_tensors, out_tensors);
  int token = 0;
  bm_memcpy_d2s(bm_handle, (void *)&token, out_tensors[0].device_mem);
  return token;
}

void Qwen3_VL::forward_embed(ArrayInt const &tokens) {
  token_length = tokens.size();
  assert(token_length < SEQLEN);

  std::fill(visited_tokens.begin(), visited_tokens.end(), 0);
  std::copy(tokens.begin(), tokens.end(), visited_tokens.data());
  if (!support_history) {
    assert(token_length <= MAX_INPUT_LENGTH);
  }
  empty(bm_handle, dev_buffer);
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
    int offset = i * HIDDEN_SIZE * sizeof(uint16_t);
    d2d(dev_buffer, out_tensors[0].device_mem, offset,
        real_len * HIDDEN_SIZE * sizeof(uint16_t));
  }
  for (auto &mem : deepstack_buffers) {
    empty(bm_handle, mem);
  }
}

void Qwen3_VL::forward_vit(const float *pixel_values,
                           ArrayInt const &position_ids,
                           ArrayInt const &pos_idx,
                           ArrayFloat const &pos_weight,
                           ArrayInt const &grid_thw, int vit_offset) {
  const int *p_thw = grid_thw.data();
  int t = p_thw[0];
  int h = p_thw[1];
  int w = p_thw[2];
  int hw = t * h * w;
  int num_pixels = hw * VIT_DIMS;
  assert((int)position_ids.size() == (hw * 2));
  assert((int)pos_idx.size() == 4 * hw);
  assert((int)pos_weight.size() == 4 * hw);
  auto p_position_ids = position_ids.data();
  auto p_pos_idx = pos_idx.data();
  auto p_pos_weight = pos_weight.data();
  int stage = 0;
  for (stage = 0; stage < net_vit->stage_num; stage++) {
    if (hw > vit_patch_list[stage]) {
      break;
    }
  }
  stage = std::max(0, stage - 1);
  assert(hw <= vit_patch_list[0]);
  const int patches = vit_patch_list[stage];
  empty_net(bm_handle, net_vit, stage);
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  init_tensors(net_vit, in_tensors, out_tensors, stage);
  bm_memcpy_s2d_partial(bm_handle, in_tensors[0].device_mem,
                        (void *)pixel_values, num_pixels * sizeof(float));
  bm_memcpy_s2d_partial(bm_handle, in_tensors[1].device_mem,
                        (void *)p_position_ids,
                        position_ids.size() * sizeof(int));
  bm_memcpy_s2d_partial(bm_handle, in_tensors[2].device_mem, (void *)p_pos_idx,
                        pos_idx.size() * sizeof(int));
  bm_memcpy_s2d_partial(bm_handle, in_tensors[3].device_mem,
                        (void *)p_pos_weight,
                        pos_weight.size() * sizeof(float));
  if (vit_dynamic) {
    in_tensors[0].shape.dims[0] = hw;
    in_tensors[1].shape.dims[0] = hw;
    in_tensors[2].shape.dims[0] = hw;
    in_tensors[3].shape.dims[0] = hw;
  } else {
    std::vector<float> attention_mask(patches * patches, -10000.0f);
    for (int i = 0; i < hw; i++) {
      auto row_begin = attention_mask.begin() + i * patches;
      std::fill(row_begin, row_begin + hw, 0.0f);
    }
    bm_memcpy_s2d(bm_handle, in_tensors[4].device_mem,
                  (void *)attention_mask.data());
  }

  net_launch(net_vit, in_tensors, out_tensors);

  // concatenante texting embedding and image embedding
  int dst_offset = vit_offset * HIDDEN_SIZE * sizeof(uint16_t);
  int vit_size = hw / 4 * HIDDEN_SIZE * sizeof(uint16_t);
  bm_memcpy_d2d_byte(bm_handle, dev_buffer, dst_offset,
                     out_tensors[0].device_mem, 0, vit_size);
  for (int i = 0; i < num_deepstack; i++) {
    bm_memcpy_d2d_byte(bm_handle, deepstack_buffers[i], dst_offset,
                       out_tensors[i + 1].device_mem, 0, vit_size);
  }
  vit_run = true;
}

int Qwen3_VL::generate(bm_device_mem_t &logits_mem) {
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

int Qwen3_VL::penalty_sample(bm_device_mem_t &logits_mem) {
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

int Qwen3_VL::forward_first(ArrayInt const &position_ids) {
  if (support_history) {
    return forward_first_with_kv(position_ids);
  }
  const int *p_ids = position_ids.data();
  std::vector<int> position_ids_pad;
  std::vector<uint16_t> attention_mask;
  int stage = 0;
  int length = MAX_INPUT_LENGTH;
  if (!is_dynamic) {
    for (stage = 0; stage < net_blocks[0]->stage_num; stage++) {
      if (token_length > input_length_list[stage]) {
        break;
      }
    }
    stage = std::max(0, stage - 1);
    length = input_length_list[stage];
  }
  if (prefill_mask) {
    if (is_dynamic) {
      attention_mask.assign(token_length * token_length, mask_value);
      for (int i = 0; i < token_length; i++) {
        for (int j = 0; j <= i; j++) {
          attention_mask[i * token_length + j] = 0;
        }
      }
    } else {
      attention_mask.assign(length * length, mask_value);
      for (int i = 0; i < token_length; i++) {
        for (int j = 0; j <= i; j++) {
          attention_mask[i * length + j] = 0;
        }
      }
    }
  }
  if (is_dynamic) {
    position_ids_pad.assign(3 * token_length, 0);
    assert((int)position_ids.size() == token_length * 3);
    std::copy(p_ids, p_ids + token_length * 3, position_ids_pad.begin());
  } else {
    position_ids_pad.assign(3 * length, 0);
    int ori_length = position_ids.size() / 3;
    for (int i = 0; i < 3; i++) {
      int ori_offset = i * ori_length;
      int dst_offset = i * length;
      std::copy(p_ids + ori_offset, p_ids + ori_offset + ori_length,
                position_ids_pad.begin() + dst_offset);
    }
  }

  auto out_mem = dev_buffer;
  empty_net(bm_handle, net_blocks[0], stage);
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  for (int idx = 0; idx < NUM_LAYERS; idx++) {
    init_tensors(net_blocks[idx], in_tensors, out_tensors, stage);
    if (is_dynamic) {
      d2d(in_tensors[0].device_mem, out_mem);
      if (idx == 0) {
        // only first time need copy
        bm_memcpy_s2d_partial(bm_handle, in_tensors[1].device_mem,
                              (void *)position_ids_pad.data(),
                              token_length * 3 * sizeof(int));
        if (prefill_mask) {
          bm_memcpy_s2d_partial(bm_handle, in_tensors[2].device_mem,
                                (void *)attention_mask.data(),
                                token_length * token_length * sizeof(uint16_t));
        }
      }
      in_tensors[0].shape.dims[1] = token_length;
      in_tensors[1].shape.dims[1] = token_length;
      if (prefill_mask) {
        in_tensors[2].shape.dims[2] = token_length;
        in_tensors[2].shape.dims[3] = token_length;
      }
    } else {
      in_tensors[0].device_mem = out_mem;
      if (idx == 0) {
        // only first time need copy
        bm_memcpy_s2d(bm_handle, in_tensors[1].device_mem,
                      (void *)position_ids_pad.data());
        if (prefill_mask) {
          bm_memcpy_s2d(bm_handle, in_tensors[2].device_mem,
                        (void *)attention_mask.data());
        }
      }
    }
    net_launch(net_blocks[idx], in_tensors, out_tensors);
    out_mem = net_blocks[idx]->stages[stage].output_mems[0];
    if (vit_run && (idx < num_deepstack)) {
      init_tensors(net_add, in_tensors, out_tensors);
      if (stage == 0) {
        in_tensors[0].device_mem = out_mem;
      } else {
        d2d(in_tensors[0].device_mem, out_mem);
      }
      in_tensors[1].device_mem = deepstack_buffers[idx];
      net_launch(net_add, in_tensors, out_tensors);
      out_mem = net_add->stages[0].output_mems[0];
    }
    bm_memcpy_d2d_byte(bm_handle, past_key[idx], 0,
                       net_blocks[idx]->stages[stage].output_mems[1], 0,
                       KV_BYTES * token_length);
    bm_memcpy_d2d_byte(bm_handle, past_value[idx], 0,
                       net_blocks[idx]->stages[stage].output_mems[2], 0,
                       KV_BYTES * token_length);
  }
  vit_run = false;

  // forward lmhead
  int bytes = HIDDEN_SIZE * sizeof(uint16_t);
  init_tensors(net_lm, in_tensors, out_tensors);
  in_tensors[0].device_mem = bm_mem_from_device(
      out_mem.u.device.device_addr + (token_length - 1) * bytes, bytes);
  out_tensors[0].device_mem = dev_buffer;
  net_launch(net_lm, in_tensors, out_tensors);
  auto token = generate(dev_buffer);
  visited_tokens[token_length] = token;
  token_length++;
  history_length = token_length;
  return token;
}

int Qwen3_VL::forward_first_with_kv(ArrayInt const &position_ids) {
  assert(history_length + token_length < SEQLEN);
  assert(prefill_mask == false);
  assert((int)position_ids.size() == 3 * token_length);
  ArrayInt pos_ids(3 * MAX_INPUT_LENGTH, 0);

  auto out_mem = dev_buffer;
  empty_net(bm_handle, net_blocks[0]);
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  const int k_idx = 2; // history k/v input index (mask is baked into the net)
  int old_kvlen = (history_length > 0) ? (history_length - 1) : 0;
  int last_cur_len = 0; // cur_len of the last chunk, for lmhead offset
  for (int t = 0; t < token_length; t += MAX_INPUT_LENGTH) {
    auto old_length = history_length;
    int cur_len = std::min(MAX_INPUT_LENGTH, token_length - t);
    last_cur_len = cur_len;
    history_length += cur_len;
    // copy position ids with offset
    for (int i = 0; i < 3; i++) {
      std::copy(position_ids.data() + i * token_length + t,
                position_ids.data() + i * token_length + t + cur_len,
                pos_ids.data() + i * cur_len);
    }

    assert(old_length <= PREFILL_KV_LENGTH);
    for (int idx = 0; idx < NUM_LAYERS; idx++) {
      auto &net = old_kvlen > 0 ? net_blocks_kv[idx] : net_blocks[idx];
      init_tensors(net, in_tensors, out_tensors);
      out_tensors[0].device_mem = out_mem;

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
      }

      net_launch(net, in_tensors, out_tensors);
      if (vit_run && (idx < num_deepstack)) {
        // hidden += deepstack features of the current chunk: net_add reads
        // out_mem plus the deepstack chunk of the current chunk, and the
        // sum is copied back into out_mem.
        init_tensors(net_add, in_tensors, out_tensors);
        in_tensors[0].device_mem = out_mem;
        out_tensors[0].device_mem = out_mem;
        bm_memcpy_d2d_byte(bm_handle, in_tensors[1].device_mem, 0,
                           deepstack_buffers[idx],
                           t * HIDDEN_SIZE * sizeof(uint16_t),
                           cur_len * HIDDEN_SIZE * sizeof(uint16_t));
        net_launch(net_add, in_tensors, out_tensors);
      }
      size_t offset = old_kvlen * KV_BYTES;
      bm_memcpy_d2d_byte(bm_handle, past_key[idx], offset,
                         net->stages[0].output_mems[1], 0, KV_BYTES * cur_len);
      bm_memcpy_d2d_byte(bm_handle, past_value[idx], offset,
                         net->stages[0].output_mems[2], 0, KV_BYTES * cur_len);
    }
    old_kvlen += cur_len;
  }
  vit_run = false;
  // forward lmhead
  // the last chunk writes its block output to dev_buffer[0..last_cur_len),
  // so the last token's hidden state is at (last_cur_len - 1) * bytes,
  // not (token_length - 1) * bytes (which is stale/garbage when chunked).
  int bytes = HIDDEN_SIZE * sizeof(uint16_t);
  init_tensors(net_lm, in_tensors, out_tensors);
  in_tensors[0].device_mem = bm_mem_from_device(
      out_mem.u.device.device_addr + (last_cur_len - 1) * bytes, bytes);
  out_tensors[0].device_mem = dev_buffer;
  net_launch(net_lm, in_tensors, out_tensors);
  int token = generate(dev_buffer);
  visited_tokens[token_length] = token;
  token_length++;
  history_length++;
  return token;
}

int Qwen3_VL::select_decode_stage() {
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

int Qwen3_VL::forward_next(ArrayInt const &position_ids) {
  int stage = select_decode_stage();
  int real_len = decode_stage_len.empty() ? SEQLEN : decode_stage_len[stage];

  std::vector<uint16_t> attention_mask(real_len + 1, 0);
  for (int i = history_length - 1; i < real_len; i++) {
    attention_mask[i] = mask_value;
  }
  assert(position_ids.size() == 3);
  const int *p_ids = position_ids.data();
  // embedding
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  init_tensors(net_embed_cache, in_tensors, out_tensors);
  int token = visited_tokens[token_length - 1];
  bm_memcpy_s2d(bm_handle, in_tensors[0].device_mem, (void *)&token);
  net_launch(net_embed_cache, in_tensors, out_tensors);
  auto out_mem = out_tensors[0].device_mem;

  // blocks
  int bytes =
      bm_mem_get_device_size(net_blocks_cache[0]->stages[0].output_mems[1]);
  int token_offset = (history_length - 1) * bytes;
  for (int idx = 0; idx < NUM_LAYERS; idx++) {
    net_launch_decode(idx, token_offset, out_mem, p_ids, attention_mask, stage);
    out_mem = net_blocks_cache[idx]->stages[stage].output_mems[0];
  }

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
