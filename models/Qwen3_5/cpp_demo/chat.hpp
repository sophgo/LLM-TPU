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
#include <list>
#include <numeric>
#include <random>
#include <stdio.h>
#include <string>
#include <unordered_map>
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
  void forward_embed(ArrayInt const &tokens);
  void forward_vit(const float *pixel_values, ArrayInt const &position_ids,
                   ArrayInt const &pos_idx, ArrayFloat const &pos_weight,
                   ArrayInt const &grid_thw, int vit_offset,
                   const std::string &cache_key = "");
  void forward_vit_video(const float *pixel_values, ArrayInt const &position_ids,
                         ArrayInt const &pos_idx, ArrayFloat const &pos_weight,
                         ArrayInt const &grid_thw, ArrayInt const &vit_offsets,
                         const std::string &cache_key = "");
  int forward_first(ArrayInt const &position_ids);
  int forward_next(ArrayInt const &position_ids);
  bool check_stop(const std::string &text);
  void clear_history();
  void clear_vit_cache();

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
  // fused single-net decode path (block_cache_fused): one launch per token
  int forward_next_fused(ArrayInt const &position_ids);
  inline void d2d(bm_device_mem_t &dst, bm_device_mem_t &src, int offset = 0,
                  int size = 0);
  void init_by_names();
  int select_decode_stage();
  int forward_first_with_kv(ArrayInt const &position_ids);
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
  int VIT_DIMS;
  int MAX_PATCHES;
  int MAX_PIXELS;
  int max_pos;
  bool lmhead_with_topk;
  bool has_vit = false;
  bool support_history = false;
  bool prefill_mask = false;
  bool is_dynamic = false;
  uint16_t mask_value;
  std::vector<int> visited_tokens;
  const int FA_INTERVAL = 4; // full attention interval
  // fused decode net (block_cache_fused): when present, decode runs one
  // launch per token through all layers instead of per-layer launches.
  bool use_fused_decode = false;
  const bm_net_info_t *net_cache_fused = nullptr;
  // io index maps for the fused net, resolved in init_by_names
  std::vector<int> fused_linear_conv_in;   // linear layer idx -> conv_state input index
  std::vector<int> fused_linear_rec_in;    // linear layer idx -> recurrent_state input index
  std::vector<int> fused_fa_hk_in;         // FA layer idx -> history_k input index
  std::vector<int> fused_fa_hv_in;         // FA layer idx -> history_v input index
  std::vector<int> fused_fa_k_out;         // FA layer idx -> new_k output index
  std::vector<int> fused_fa_v_out;         // FA layer idx -> new_v output index
  struct VitCacheEntry { bm_device_mem_t mem; int num_tokens; };
  std::unordered_map<std::string, VitCacheEntry> vit_cache;
  std::list<std::string> vit_cache_order; // FIFO eviction order
  int vit_cache_cap = 64;
  struct VideoCacheEntry {
    bm_device_mem_t mem; // t * (hw/4) * HIDDEN_SIZE * 2 bytes
    int num_frames;      // t temporal patches this entry holds
    int frame_tokens;    // hw/4 tokens per frame
  };
  std::unordered_map<std::string, VideoCacheEntry> vit_video_cache;
  std::list<std::string> vit_video_cache_order; // FIFO eviction order
  int vit_video_cache_cap = 4;
  std::vector<int> vit_patch_list;
  bool vit_dynamic = true;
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
  const bm_net_info_t *net_vit;
  const bm_net_info_t *net_greedy_head, *net_sample_head;
  bm_device_mem_t dev_buffer;
  std::vector<bm_device_mem_t> past_key;   // conv state or past key
  std::vector<bm_device_mem_t> past_value; // recurrent state or past value
};
