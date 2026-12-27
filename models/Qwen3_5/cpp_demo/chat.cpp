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
  if (has_vit) {
    net_vit = bmrt_get_network_info(p_bmrt, "vit");
  } else {
    net_vit = nullptr;
  }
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
  // fused decode net presence (resolved before free(net_names) below)
  bool has_fused = is_exist("block_cache_fused", net_names, num_nets);
  if (has_fused) {
    // In fused mode block_cache_i nets are absent: block_cache_fused is the
    // ONLY cache net, so after removing it the remaining block nets are one
    // per layer (prefill only) -- no division by 2.
    num_blocks--;
    NUM_LAYERS = num_blocks;
  } else if (support_history) {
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
    bool has_cache = is_exist(cache_name.c_str(), net_names, num_nets);
    if ((!is_exist(block_name.c_str(), net_names, num_nets)) ||
        (!has_cache && !has_fused)) {
      NUM_LAYERS = i;
      printf("Warning: Only %d blocks found, total %d blocks.\n", NUM_LAYERS,
             num_blocks);
      break;
    }
    net_blocks.emplace_back(bmrt_get_network_info(p_bmrt, block_name.c_str()));
    const bm_net_info_t *cache_net = nullptr;
    if (has_cache) {
      cache_net = bmrt_get_network_info(p_bmrt, cache_name.c_str());
    }
    net_blocks_cache.emplace_back(cache_net);
    if (is_FA(i) && has_cache) {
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
  // ===== fused decode net (block_cache_fused), optional =====
  // One launch per decode token through ALL layers (see
  // Qwen3_5Converter.gen_fused_decode_mlir for the io layout contract):
  //   in : 0 hidden, 1 position_ids, 2 attention_mask,
  //        per linear layer (conv_state_i, recurrent_state_i),
  //        per FA layer (history_k_i, history_v_i)
  //   out: 0 hidden, per linear layer conv concat (same_addr pinned to the
  //        conv_state input), per FA layer (k_cache_i, v_cache_i)
  // Must run before free(net_names).
  use_fused_decode = is_exist("block_cache_fused", net_names, num_nets);
  free(net_names);
  if (use_fused_decode) {
    net_cache_fused = bmrt_get_network_info(p_bmrt, "block_cache_fused");
    // resolve state-input indices by name (names carry the layer index)
    auto find_idx = [](char const **names, int num, const char *prefix) {
      std::string p(prefix);
      std::vector<int> idx;
      for (int i = 0; i < num; i++) {
        if (strncmp(names[i], p.c_str(), p.size()) == 0) {
          idx.push_back(i);
        }
      }
      // sort by the numeric suffix after the prefix
      std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return atoi(names[a] + p.size()) < atoi(names[b] + p.size());
      });
      return idx;
    };
    fused_linear_conv_in =
        find_idx(net_cache_fused->input_names, net_cache_fused->input_num,
                 "conv_state_");
    fused_linear_rec_in =
        find_idx(net_cache_fused->input_names, net_cache_fused->input_num,
                 "recurrent_state_");
    fused_fa_hk_in = find_idx(net_cache_fused->input_names,
                              net_cache_fused->input_num, "history_k_");
    fused_fa_hv_in = find_idx(net_cache_fused->input_names,
                              net_cache_fused->input_num, "history_v_");
    // FA new-K/V output indices are POSITIONAL (their names carry model
    // paths, not the layer index): out layout = hidden, convs (per linear
    // layer, in layer order), then (k, v) per FA layer in layer order.
    // Mirrors Qwen3_5Converter.gen_fused_decode_mlir exactly.
    int num_linear = 0, num_fa = 0;
    for (int i = 0; i < NUM_LAYERS; i++) {
      if (is_FA(i)) {
        num_fa++;
      } else {
        num_linear++;
      }
    }
    fused_fa_k_out.clear();
    fused_fa_v_out.clear();
    for (int f = 0; f < num_fa; f++) {
      int base = 1 + num_linear + 2 * f;
      fused_fa_k_out.push_back(base);
      fused_fa_v_out.push_back(base + 1);
    }
    assert((int)fused_linear_conv_in.size() == num_linear);
    assert((int)fused_fa_hk_in.size() == num_fa);
    printf("Fused Decode: True (%d linear states, %d FA kv pairs)\n",
           (int)fused_linear_conv_in.size(), (int)fused_fa_k_out.size());
  }
  if (net_embed_cache->output_dtypes[0] == BM_FLOAT16) {
    mask_value = 0xF0E2; // float16
  } else if (net_embed_cache->output_dtypes[0] == BM_BFLOAT16) {
    mask_value = 0xC61C; // -9984 by bfloat16
  } else {
    std::cerr << "\nError: Invalid attention dtype\n";
    std::cerr << "Supported dtype are 'BM_FLOAT16' or 'BM_BFLOAT16'\n";
    throw std::runtime_error("Invalid attention dtype");
  }
  prefill_mask =
      net_blocks[FA_INTERVAL - 1]->input_num == (support_history ? 5 : 3);
  is_dynamic = net_blocks[0]->is_dynamic;
  history_length = 0;
  lmhead_with_topk = net_lm->stages[0].output_shapes[0].dims[1] == 1;
  MAX_INPUT_LENGTH = net_embed->stages[0].input_shapes[0].dims[1];
  HIDDEN_SIZE = net_lm->stages[0].input_shapes[0].dims[1];
  if (use_fused_decode) {
    // fused net: SEQLEN from the first FA history_k input shape,
    // KV_BYTES from the first FA new_k output mem
    SEQLEN = net_cache_fused->stages[0]
                 .input_shapes[fused_fa_hk_in[0]]
                 .dims[1];
  } else {
    SEQLEN = net_blocks_cache[FA_INTERVAL - 1]->stages[0].input_shapes[3].dims[1];
  }
  if (has_vit) {
    MAX_PATCHES = net_vit->stages[0].input_shapes[0].dims[0];
    MAX_PIXELS = MAX_PATCHES * 16 * 16;
    VIT_DIMS = net_vit->stages[0].input_shapes[0].dims[1];
    vit_dynamic = net_vit->is_dynamic;
    if (!vit_dynamic) {
      // static multi-res: one stage per --max_pixels entry, sorted desc
      for (int i = 0; i < net_vit->stage_num; i++) {
        vit_patch_list.push_back(net_vit->stages[i].input_shapes[0].dims[0]);
      }
    }
  } else {
    MAX_PATCHES = 0;
    MAX_PIXELS = 0;
    VIT_DIMS = 0;
  }
  if (use_fused_decode) {
    KV_BYTES = bm_mem_get_device_size(
        net_cache_fused->stages[0].output_mems[fused_fa_k_out[0]]);
  } else {
    KV_BYTES = bm_mem_get_device_size(
        net_blocks_cache[FA_INTERVAL - 1]->stages[0].output_mems[1]);
  }

  printf("Num Layers:%d\n", NUM_LAYERS);
  if (has_vit) {
    printf("Max Pixels: %d*%d*%d\n", MAX_PATCHES / 4, 32, 32);
  } else {
    printf("ViT: disabled (LLM-only bmodel)\n");
  }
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
  if (use_fused_decode) {
    // Fused single-net decode: alias every state onto the fused net's
    // io_alone input mems (layout indices were resolved in init_by_names).
    // FA layer order within fused_fa_hk_in: layer 3, 7, 11, ... (is_FA(i)).
    int fa_pos = 0;
    int lin_pos = 0;
    for (int i = 0; i < NUM_LAYERS; i++) {
      if (is_FA(i)) {
        assert(fa_pos < (int)fused_fa_hk_in.size());
        past_key[i] =
            net_cache_fused->stages[0].input_mems[fused_fa_hk_in[fa_pos]];
        past_value[i] =
            net_cache_fused->stages[0].input_mems[fused_fa_hv_in[fa_pos]];
        fa_pos++;
      } else {
        assert(lin_pos < (int)fused_linear_conv_in.size());
        // reuse key as conv state, value as recurrent state
        past_key[i] =
            net_cache_fused->stages[0].input_mems[fused_linear_conv_in[lin_pos]];
        past_value[i] =
            net_cache_fused->stages[0].input_mems[fused_linear_rec_in[lin_pos]];
        lin_pos++;
      }
      empty(bm_handle, past_key[i]);
      empty(bm_handle, past_value[i]);
    }
  } else {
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
  }

  if (!support_history) {
    auto buffer_size =
        bm_mem_get_device_size(net_embed->stages[0].output_mems[0]);
    status = bm_malloc_device_byte(bm_handle, &dev_buffer, buffer_size);
    assert(BM_SUCCESS == status);
  } else {
    // for history, we need a big buffer to store long input
    auto buffer_size = SEQLEN * HIDDEN_SIZE * sizeof(uint16_t);
    status = bm_malloc_device_byte(bm_handle, &dev_buffer, buffer_size);
    assert(BM_SUCCESS == status);
  }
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

void Qwen3_5::clear_vit_cache() {
  for (auto &kv : vit_cache) {
    bm_free_device(bm_handle, kv.second.mem);
  }
  vit_cache.clear();
  vit_cache_order.clear();
  for (auto &kv : vit_video_cache) {
    bm_free_device(bm_handle, kv.second.mem);
  }
  vit_video_cache.clear();
  vit_video_cache_order.clear();
}

void Qwen3_5::deinit() {
  clear_vit_cache();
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
    int offset = i * HIDDEN_SIZE * sizeof(uint16_t);
    if (is_dynamic) {
      // dynamic net only computes real_len rows; copy what was produced
      d2d(dev_buffer, out_tensors[0].device_mem, offset,
          real_len * HIDDEN_SIZE * sizeof(uint16_t));
    } else {
      // static net computes the full padded length; copy the whole output so
      // the padding rows (embedding of token 0) flow into the blocks like the
      // compiler's static reference
      d2d(dev_buffer, out_tensors[0].device_mem, offset,
          bm_mem_get_device_size(out_tensors[0].device_mem));
    }
  }
}

void Qwen3_5::forward_vit(const float *pixel_values,
                          ArrayInt const &position_ids, ArrayInt const &pos_idx,
                          ArrayFloat const &pos_weight,
                          ArrayInt const &grid_thw, int vit_offset,
                          const std::string &cache_key) {
  if (!has_vit) {
    throw std::runtime_error(
        "forward_vit: bmodel has no vit network (LLM-only mode)");
  }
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

  // concatenate text embedding and image embedding
  int dst_offset = vit_offset * HIDDEN_SIZE * sizeof(uint16_t);
  int vit_size = hw / 4 * HIDDEN_SIZE * sizeof(uint16_t);

  // ===== cache HIT: skip ViT net_launch, just place cached embeddings =====
  if (!cache_key.empty()) {
    auto it = vit_cache.find(cache_key);
    if (it != vit_cache.end()) {
      // The key encodes grid_thw, so the cached entry's token count must match
      // hw/4; assert to catch any stale/corrupted entry loudly.
      assert(it->second.num_tokens == hw / 4);
      bm_memcpy_d2d_byte(bm_handle, dev_buffer, dst_offset, it->second.mem, 0,
                        it->second.num_tokens * HIDDEN_SIZE * sizeof(uint16_t));
      return;
    }
  }

  // ===== cache MISS: run the ViT net as usual =====
  int stage = 0;
  if (!vit_dynamic) {
    for (stage = 0; stage < net_vit->stage_num; stage++) {
      if (hw > vit_patch_list[stage]) {
        break;
      }
    }
    stage = std::max(0, stage - 1);
    assert(hw <= vit_patch_list[0]);
  }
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
    const int patches = vit_patch_list[stage];
    std::vector<float> attention_mask(patches * patches, -10000.0f);
    for (int i = 0; i < hw; i++) {
      auto row_begin = attention_mask.begin() + i * patches;
      std::fill(row_begin, row_begin + hw, 0.0f);
    }
    bm_memcpy_s2d(bm_handle, in_tensors[4].device_mem,
                  (void *)attention_mask.data());
  }
  net_launch(net_vit, in_tensors, out_tensors);

  // place the freshly computed image embeddings into dev_buffer (as before)
  bm_memcpy_d2d_byte(bm_handle, dev_buffer, dst_offset,
                     out_tensors[0].device_mem, 0, vit_size);

  // ===== store the result into the ViT cache for future reuse =====
  if (!cache_key.empty() && vit_cache_cap > 0) {
    // defensive: if a stale entry under this key exists, free it first
    auto it = vit_cache.find(cache_key);
    if (it != vit_cache.end()) {
      bm_free_device(bm_handle, it->second.mem);
      vit_cache_order.remove(cache_key);
      vit_cache.erase(it);
    } else if ((int)vit_cache.size() >= vit_cache_cap) {
      // FIFO eviction of the oldest entry
      std::string oldest = vit_cache_order.front();
      bm_free_device(bm_handle, vit_cache[oldest].mem);
      vit_cache.erase(oldest);
      vit_cache_order.pop_front();
    }
    VitCacheEntry entry;
    auto ret = bm_malloc_device_byte(bm_handle, &entry.mem, vit_size);
    assert(BM_SUCCESS == ret);
    bm_memcpy_d2d_byte(bm_handle, entry.mem, 0, out_tensors[0].device_mem, 0,
                       vit_size);
    entry.num_tokens = hw / 4;
    vit_cache[cache_key] = entry;
    vit_cache_order.push_back(cache_key);
  }
}

// Whole-video variant of forward_vit: one cache entry per video. Each temporal
// patch is an independent {1,h,w} block (exactly like a single image call), so
// on a miss the ViT runs once per patch as before and each patch's output is
// snapshotted into a single concatenated entry; on a hit every per-patch
// net_launch is skipped and the cached bytes are replayed segment by segment.
void Qwen3_5::forward_vit_video(const float *pixel_values,
                                ArrayInt const &position_ids,
                                ArrayInt const &pos_idx,
                                ArrayFloat const &pos_weight,
                                ArrayInt const &grid_thw,
                                ArrayInt const &vit_offsets,
                                const std::string &cache_key) {
  if (!has_vit) {
    throw std::runtime_error(
        "forward_vit_video: bmodel has no vit network (LLM-only mode)");
  }
  const int *p_thw = grid_thw.data();
  assert(p_thw[0] == 1); // each video segment is a single-frame {1,h,w} grid
  int h = p_thw[1];
  int w = p_thw[2];
  int hw = h * w;
  int num_frames = (int)vit_offsets.size();
  int num_pixels = hw * VIT_DIMS;
  assert((int)position_ids.size() == (hw * 2));
  assert((int)pos_idx.size() == (hw * 4));
  assert((int)pos_weight.size() == (hw * 4));
  auto p_position_ids = position_ids.data();
  auto p_pos_idx = pos_idx.data();
  auto p_pos_weight = pos_weight.data();
  const int *p_vit_offsets = vit_offsets.data();

  int frame_size = hw / 4 * HIDDEN_SIZE * sizeof(uint16_t);
  size_t total_size = (size_t)frame_size * num_frames;

  // ===== cache HIT: skip every per-patch net_launch, replay cached bytes =====
  if (!cache_key.empty()) {
    auto it = vit_video_cache.find(cache_key);
    if (it != vit_video_cache.end()) {
      // The key encodes {h, w, t}, so the entry must hold exactly this many
      // frames/tokens; assert to catch any stale/corrupted entry loudly.
      assert(it->second.num_frames == num_frames);
      assert(it->second.frame_tokens == hw / 4);
      for (int i = 0; i < num_frames; ++i) {
        int dst_offset = p_vit_offsets[i] * HIDDEN_SIZE * sizeof(uint16_t);
        bm_memcpy_d2d_byte(bm_handle, dev_buffer, dst_offset, it->second.mem,
                           (size_t)i * frame_size, frame_size);
      }
      return;
    }
  }

  // ===== cache MISS: run the ViT once per patch (as before). The entry is
  // allocated up front so each patch's output can be snapshotted right after
  // its launch — the net's output device mem is reused by the next patch.
  // =====
  bool store = !cache_key.empty() && vit_video_cache_cap > 0;
  bm_device_mem_t entry_mem;
  if (store) {
    // defensive: if a stale entry under this key exists, free it first
    auto it = vit_video_cache.find(cache_key);
    if (it != vit_video_cache.end()) {
      bm_free_device(bm_handle, it->second.mem);
      vit_video_cache_order.remove(cache_key);
      vit_video_cache.erase(it);
    } else if ((int)vit_video_cache.size() >= vit_video_cache_cap) {
      // FIFO eviction of the oldest entry
      std::string oldest = vit_video_cache_order.front();
      bm_free_device(bm_handle, vit_video_cache[oldest].mem);
      vit_video_cache.erase(oldest);
      vit_video_cache_order.pop_front();
    }
    auto ret = bm_malloc_device_byte(bm_handle, &entry_mem, total_size);
    if (ret != BM_SUCCESS) {
      // the whole-video snapshot is the largest cache allocation; if it
      // fails, run this video uncached instead of crashing
      store = false;
    }
  }
  for (int i = 0; i < num_frames; ++i) {
    int stage = 0;
    if (!vit_dynamic) {
      for (stage = 0; stage < net_vit->stage_num; stage++) {
        if (hw > vit_patch_list[stage]) {
          break;
        }
      }
      stage = std::max(0, stage - 1);
      assert(hw <= vit_patch_list[0]);
    }
    empty_net(bm_handle, net_vit, stage);
    std::vector<bm_tensor_t> in_tensors;
    std::vector<bm_tensor_t> out_tensors;
    init_tensors(net_vit, in_tensors, out_tensors, stage);
    bm_memcpy_s2d_partial(bm_handle, in_tensors[0].device_mem,
                          (void *)(pixel_values + (size_t)i * num_pixels),
                          num_pixels * sizeof(float));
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
      const int patches = vit_patch_list[stage];
      std::vector<float> attention_mask(patches * patches, -10000.0f);
      for (int i = 0; i < hw; i++) {
        auto row_begin = attention_mask.begin() + i * patches;
        std::fill(row_begin, row_begin + hw, 0.0f);
      }
      bm_memcpy_s2d(bm_handle, in_tensors[4].device_mem,
                    (void *)attention_mask.data());
    }
    net_launch(net_vit, in_tensors, out_tensors);

    int dst_offset = p_vit_offsets[i] * HIDDEN_SIZE * sizeof(uint16_t);
    // place the freshly computed patch embeddings into dev_buffer (as before)
    bm_memcpy_d2d_byte(bm_handle, dev_buffer, dst_offset,
                       out_tensors[0].device_mem, 0, frame_size);
    if (store) {
      bm_memcpy_d2d_byte(bm_handle, entry_mem, (size_t)i * frame_size,
                         out_tensors[0].device_mem, 0, frame_size);
    }
  }
  if (store) {
    VideoCacheEntry entry;
    entry.mem = entry_mem;
    entry.num_frames = num_frames;
    entry.frame_tokens = hw / 4;
    vit_video_cache[cache_key] = entry;
    vit_video_cache_order.push_back(cache_key);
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

int Qwen3_5::forward_first(ArrayInt const &position_ids) {
  if (support_history) {
    return forward_first_with_kv(position_ids);
  }
  std::vector<uint16_t> attention_mask;
  if (prefill_mask) {
    if (is_dynamic) {
      attention_mask.resize(token_length * token_length, mask_value);
      for (int i = 0; i < token_length; i++) {
        for (int j = 0; j <= i; j++) {
          attention_mask[i * token_length + j] = 0;
        }
      }
    } else {
      // static net always runs at MAX_INPUT_LENGTH; pad rows/cols stay masked
      attention_mask.resize(MAX_INPUT_LENGTH * MAX_INPUT_LENGTH, mask_value);
      for (int i = 0; i < token_length; i++) {
        for (int j = 0; j <= i; j++) {
          attention_mask[i * MAX_INPUT_LENGTH + j] = 0;
        }
      }
    }
  }
  assert((int)position_ids.size() == token_length * 3);
  // pad position ids up to MAX_INPUT_LENGTH (3 mrope rows for FA layers);
  // padding rows keep value 0
  ArrayInt pos_ids(MAX_INPUT_LENGTH * 3, 0);
  for (int i = 0; i < 3; i++) {
    std::copy(position_ids.data() + i * token_length,
              position_ids.data() + i * token_length + token_length,
              pos_ids.data() + i * MAX_INPUT_LENGTH);
  }

  auto out_mem = dev_buffer;
  empty_net(bm_handle, net_blocks[0]);
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  for (int idx = 0; idx < NUM_LAYERS; idx++) {
    init_tensors(net_blocks[idx], in_tensors, out_tensors);
    out_tensors[0].device_mem = out_mem;
    d2d(in_tensors[0].device_mem, out_mem, 0,
        is_dynamic ? token_length * HIDDEN_SIZE * sizeof(uint16_t)
                   : bm_mem_get_device_size(in_tensors[0].device_mem));
    if (is_FA(idx)) {
      bm_memcpy_s2d(bm_handle, in_tensors[1].device_mem, (void *)pos_ids.data());
      if (prefill_mask) {
        if (is_dynamic) {
          bm_memcpy_s2d_partial(bm_handle, in_tensors[2].device_mem,
                                (void *)attention_mask.data(),
                                token_length * token_length * sizeof(uint16_t));
        } else {
          bm_memcpy_s2d(bm_handle, in_tensors[2].device_mem,
                        (void *)attention_mask.data());
        }
      }
      if (is_dynamic) {
        in_tensors[0].shape.dims[1] = token_length;
        in_tensors[1].shape.dims[1] = token_length;
        if (prefill_mask) {
          in_tensors[2].shape.dims[2] = token_length;
          in_tensors[2].shape.dims[3] = token_length;
        }
      }
    } else {
      if (is_dynamic) {
        in_tensors[0].shape.dims[1] = token_length;
      }
      empty(bm_handle, in_tensors[1].device_mem); // recurrent state
    }

    net_launch(net_blocks[idx], in_tensors, out_tensors);
    if (is_FA(idx)) {
      bm_memcpy_d2d_byte(bm_handle, past_key[idx], 0,
                         net_blocks[idx]->stages[0].output_mems[1], 0,
                         KV_BYTES * token_length);
      bm_memcpy_d2d_byte(bm_handle, past_value[idx], 0,
                         net_blocks[idx]->stages[0].output_mems[2], 0,
                         KV_BYTES * token_length);
    } else {
      // reuse key as conv state
      d2d(past_key[idx], net_blocks[idx]->stages[0].output_mems[1]);
      // reuse value as recurrent state
      d2d(past_value[idx], net_blocks[idx]->stages[0].input_mems[1]);
    }
  }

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

int Qwen3_5::forward_first_with_kv(ArrayInt const &position_ids) {
  assert(history_length + token_length < SEQLEN);
  assert(prefill_mask == false);
  assert((int)position_ids.size() == 3 * token_length);
  ArrayInt pos_ids(3 * MAX_INPUT_LENGTH, 0);

  auto out_mem = dev_buffer;
  empty_net(bm_handle, net_blocks[0]);
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  int k_idx = prefill_mask ? 3 : 2;
  int old_kvlen = (history_length > 0) ? (history_length - 1) : 0;
  int last_cur_len = 0; // cur_len of the last chunk, for lmhead offset
  for (int t = 0; t < token_length; t += MAX_INPUT_LENGTH) {
    int cur_len = std::min(MAX_INPUT_LENGTH, token_length - t);
    last_cur_len = cur_len;
    // copy position ids with offset
    for (int i = 0; i < 3; i++) {
      std::copy(position_ids.data() + i * token_length + t,
                position_ids.data() + i * token_length + t + cur_len,
                pos_ids.data() + i * cur_len);
    }

    // assert(old_length <= PREFILL_KV_LENGTH);
    for (int idx = 0; idx < NUM_LAYERS; idx++) {
      auto fa = is_FA(idx);
      auto &net = (old_kvlen > 0 && fa) ? net_blocks_kv[idx] : net_blocks[idx];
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
  }
  history_length += token_length;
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
  if (use_fused_decode) {
    return forward_next_fused(position_ids);
  }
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
  int fa_bytes = bm_mem_get_device_size(
      net_blocks_cache[FA_INTERVAL - 1]->stages[0].output_mems[1]);
  int token_offset = (history_length - 1) * fa_bytes;
  for (int idx = 0; idx < NUM_LAYERS; idx++) {
    if (is_FA(idx)) {
      net_launch_decode(idx, token_offset, out_mem, p_ids, attention_mask,
                        stage);
      out_mem = net_blocks_cache[idx]->stages[stage].output_mems[0];
    } else {
      init_tensors(net_blocks_cache[idx], in_tensors, out_tensors);
      in_tensors[0].device_mem = out_mem;
      net_launch(net_blocks_cache[idx], in_tensors, out_tensors);
      out_mem = net_blocks_cache[idx]->stages[0].output_mems[0];
    }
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

// Fused single-net decode path: ONE launch for all NUM_LAYERS layers.
// IO layout mirrors Qwen3_5Converter.gen_fused_decode_mlir:
//   in : 0 hidden, 1 position_ids, 2 attention_mask,
//        per linear layer (conv_state_i, recurrent_state_i),
//        per FA layer (history_k_i, history_v_i)
//   out: 0 hidden, per linear layer conv concat (same_addr in-place),
//        per FA layer (k_cache_i, v_cache_i) -- redirected at launch to
//        past_key/past_value + token_offset, exactly like net_launch_decode.
// The conv/recurrent states are the net's own io_alone input mems (aliased
// by past_key/past_value), updated in place by ConcatSlice / the
// RecurrentGatedDeltaRule kernel: zero copies on the host side.
int Qwen3_5::forward_next_fused(ArrayInt const &position_ids) {
  int real_len = SEQLEN; // single stage
  std::vector<uint16_t> attention_mask(real_len + 1, 0);
  for (int i = history_length - 1; i < real_len; i++) {
    attention_mask[i] = mask_value;
  }
  assert(position_ids.size() == 3);
  const int *p_ids = position_ids.data();

  // embedding for the current token
  std::vector<bm_tensor_t> in_tensors;
  std::vector<bm_tensor_t> out_tensors;
  init_tensors(net_embed_cache, in_tensors, out_tensors);
  int token = visited_tokens[token_length - 1];
  bm_memcpy_s2d(bm_handle, in_tensors[0].device_mem, (void *)&token);
  net_launch(net_embed_cache, in_tensors, out_tensors);
  auto hidden_mem = out_tensors[0].device_mem;

  // ===== build fused net tensors =====
  init_tensors(net_cache_fused, in_tensors, out_tensors);
  // hidden / position_ids / attention_mask
  in_tensors[0].device_mem = hidden_mem;
  bm_memcpy_s2d(bm_handle, in_tensors[1].device_mem, (void *)p_ids);
  bm_memcpy_s2d(bm_handle, in_tensors[2].device_mem,
                (void *)attention_mask.data());
  // conv/recurrent/history state inputs keep their default device mems
  // (they ARE past_key/past_value, updated in place by the net)

  // redirect per-FA new K/V outputs into the kv cache at the current slot
  int token_offset = (history_length - 1) * KV_BYTES;
  int fa_pos = 0;
  for (int idx = 0; idx < NUM_LAYERS; idx++) {
    if (is_FA(idx)) {
      assert(fa_pos < (int)fused_fa_k_out.size());
      out_tensors[fused_fa_k_out[fa_pos]].device_mem = bm_mem_from_device(
          past_key[idx].u.device.device_addr + token_offset, KV_BYTES);
      out_tensors[fused_fa_v_out[fa_pos]].device_mem = bm_mem_from_device(
          past_value[idx].u.device.device_addr + token_offset, KV_BYTES);
      fa_pos++;
    }
  }

  // ===== ONE launch for all layers =====
  net_launch(net_cache_fused, in_tensors, out_tensors);

  // lmhead on the fused net's hidden output
  init_tensors(net_lm, in_tensors, out_tensors);
  in_tensors[0].device_mem = net_cache_fused->stages[0].output_mems[0];
  out_tensors[0].device_mem = dev_buffer;
  net_launch(net_lm, in_tensors, out_tensors);

  token = generate(dev_buffer);
  visited_tokens[token_length] = token;
  token_length++;
  history_length++;
  return token;
}
