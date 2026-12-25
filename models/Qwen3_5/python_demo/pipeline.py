# ==============================================================================
# Copyright (C) 2025 Sophgo Technologies Inc.  All rights reserved.
#
# TPU-MLIR is licensed under the 2-Clause BSD License except for the
# third-party components.
#
# ==============================================================================

import time
import argparse
import hashlib
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
import chat
import os
import sys
import torch
import numpy as np
import torch.nn.functional as F


class Qwen3_5():

    def __init__(self, args):
        # devid
        self.device = args.devid
        self.video_ratio = args.video_ratio

        # load model
        self.model = chat.Qwen3_5()
        self.model.init(self.device, args.model_path, getattr(args, 'core_mask', 0))

        # lora
        self.lora_path = getattr(args, 'lora', '') or ''
        if self.lora_path:
            if not os.path.exists(self.lora_path):
                raise FileNotFoundError(f"LoRA path {self.lora_path} does not exist!")
            print(f"Loading LoRA from {self.lora_path} ...")
            if not self.model.lora_load(self.lora_path):
                raise RuntimeError("Failed to load LoRA weights")
        self.processor = AutoProcessor.from_pretrained(args.config_path, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer
        self.ID_IM_END = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self.ID_IMAGE_PAD = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.ID_VIDEO_PAD = self.tokenizer.convert_tokens_to_ids("<|video_pad|>")
        self.ID_VISION_START = self.tokenizer.convert_tokens_to_ids('<|vision_start|>')
        self.spatial_merge_size = 2
        self.spatial_merge_unit = self.spatial_merge_size**2
        self.tokens_per_second = 2
        self.support_history = self.model.support_history
        self.support_mtp = self.model.support_mtp
        if self.support_mtp:
            print("MTP speculative decoding enabled (draft_len={}, verify_len={})".format(
                self.model.MTP_DRAFT_LEN, self.model.MTP_K))
        if not self.model.has_vit:
            print("LLM-only bmodel loaded (no vit). Image/video input is not supported.")
        # sampling defaults for penalty-sample decoding; only effective when
        # the bmodel ships a sample_head net (--do_sample compile)
        self.model.temperature = getattr(args, "temperature", 1.0)
        self.model.top_p = getattr(args, "top_p", 0.8)
        self.model.top_k = getattr(args, "top_k", 20)
        self.model.repeat_penalty = getattr(args, "repeat_penalty", 1.05)
        self.model.repetition_window = getattr(args, "repetition_window", 0)
        self.model.enable_sampling = getattr(args, "enable_sampling", False)
        # Filter out vocab-padding candidates: the converter pads lm_head
        # to config.vocab_size (e.g. 248320) while the real tokenizer covers
        # fewer ids (e.g. 248077); the padded rows hold constant/random
        # logits that must never be sampled.
        self.model.max_vocab_id = len(self.tokenizer) - 1
        # Write the sampling params into sample_head's persistent device
        # memory once; penalty_sample reads them from there on each call.
        if self.model.enable_sampling:
            self.model.set_sampling_params()
        print(f"sampling: enable={self.model.enable_sampling} "
              f"T={self.model.temperature} top_p={self.model.top_p} "
              f"top_k={self.model.top_k} rep={self.model.repeat_penalty} "
              f"max_vocab_id={self.model.max_vocab_id}")
        self.num_grid_per_side = 48
        self.max_posid = 0
        self.history_max_posid = 0
        self.total_pixels = (self.model.MAX_INPUT_LENGTH - 128) * 32 * 32

    def __del__(self):
        self.model.deinit()

    def text_message(self):
        # yapf: disable
        messages = [{
            "role": "user",
            "content": [{"type": "text", "text": self.input_str}],
        }]
        # yapf: enable
        return messages

    def image_message(self, paths):
        # yapf: disable
        content = [
            {"type": "image", "image": p,
             "min_pixels": 4 * 32 * 32,
             "max_pixels": self.model.MAX_PIXELS} for p in paths
        ]
        content.append({"type": "text", "text": self.input_str})
        messages = [{
            "role": "user",
            "content": content,
        }]
        # yapf: enable
        return messages

    def video_message(self, path):
        # yapf: disable
        messages = [{
            "role": "user",
            "content": [
                {"type": "video", "video": path, "fps": 1.0,
                 "min_pixels": 4 * 32 * 32,
                 "max_pixels": int(self.model.MAX_PIXELS * self.video_ratio),
                 "total_pixels": self.total_pixels},
                {"type": "text", "text": self.input_str},
            ],
        }]
        # yapf: enable
        return messages

    def get_media_type(self, file_path):
        image_exts = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
        video_exts = {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}
        _, ext = os.path.splitext(file_path)
        ext = ext.lower()
        if ext in image_exts:
            return "image"
        if ext in video_exts:
            return "video"
        raise RuntimeError(f"Unsupported media type: {ext}")

    def rot_pos(self, grid_thw):
        merge_size = self.spatial_merge_size
        total_tokens = int(torch.prod(grid_thw, dim=1).sum().item())
        pos_ids = torch.empty((total_tokens, 2), dtype=torch.int32)

        offset = 0
        for num_frames, height, width in grid_thw:
            merged_h, merged_w = height // merge_size, width // merge_size

            block_rows = torch.arange(merged_h)  # block row indices
            block_cols = torch.arange(merged_w)  # block col indices
            intra_row = torch.arange(merge_size)  # intra-block row offsets
            intra_col = torch.arange(merge_size)  # intra-block col offsets

            # Compute full-resolution positions
            row_idx = block_rows[:, None, None, None] * merge_size + intra_row[None, None, :, None]
            col_idx = block_cols[None, :, None, None] * merge_size + intra_col[None, None, None, :]

            row_idx = row_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
            col_idx = col_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)

            coords = torch.stack((row_idx, col_idx), dim=-1)

            if num_frames > 1:
                coords = coords.repeat(num_frames, 1)

            num_tokens = coords.shape[0]
            pos_ids[offset:offset + num_tokens] = coords
            offset += num_tokens

            # lookup rotary embeddings
        return pos_ids

    def fast_pos_embed_interpolate(self, grid_thw):
        t, h, w = grid_thw[0]
        idx_list = [[] for _ in range(4)]
        weight_list = [[] for _ in range(4)]
        h_idxs = torch.linspace(0, self.num_grid_per_side - 1, h)
        w_idxs = torch.linspace(0, self.num_grid_per_side - 1, w)

        h_idxs_floor = h_idxs.int()
        w_idxs_floor = w_idxs.int()
        h_idxs_ceil = (h_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)
        w_idxs_ceil = (w_idxs.int() + 1).clip(max=self.num_grid_per_side - 1)

        dh = h_idxs - h_idxs_floor
        dw = w_idxs - w_idxs_floor

        base_h = h_idxs_floor * self.num_grid_per_side
        base_h_ceil = h_idxs_ceil * self.num_grid_per_side

        indices = [
            (base_h[None].T + w_idxs_floor[None]).flatten(),
            (base_h[None].T + w_idxs_ceil[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
            (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
        ]

        weights = [
            ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
            ((1 - dh)[None].T * dw[None]).flatten(),
            (dh[None].T * (1 - dw)[None]).flatten(),
            (dh[None].T * dw[None]).flatten(),
        ]

        for i in range(4):
            idx_list[i].extend(indices[i].tolist())
            weight_list[i].extend(weights[i].tolist())

        idx_tensor = torch.tensor(idx_list, dtype=torch.int32)
        weight_tensor = torch.tensor(weight_list, dtype=torch.float32)
        msize = self.spatial_merge_size
        idx_tensor = idx_tensor.view(4, t, h // msize, msize, w // msize,
                                     msize).permute(1, 2, 4, 3, 5, 0).reshape(t * h * w, 4)
        weight_tensor = weight_tensor.view(4, t, h // msize, msize, w // msize,
                                           msize).permute(1, 2, 4, 3, 5, 0).reshape(t * h * w, 4)

        return idx_tensor, weight_tensor

    def vit_process_image(self, inputs):
        if not self.model.has_vit:
            raise RuntimeError("vit_process_image called but bmodel has no vit network")
        vit_token_list = torch.where(inputs.input_ids == self.ID_VISION_START)[1].tolist()
        pre_patches = 0
        for idx, vit_offset in enumerate(vit_token_list):
            grid_thw = inputs.image_grid_thw[idx].unsqueeze(0)
            num_patches = int(torch.prod(grid_thw))
            hidden_states = inputs.pixel_values[pre_patches:pre_patches + num_patches, :]
            position_ids = self.rot_pos(grid_thw)
            pos_ids, pos_weights = self.fast_pos_embed_interpolate(grid_thw.tolist())
            t, h, w = grid_thw.flatten().tolist()
            cache_key = hashlib.sha256(
                hidden_states.contiguous().numpy().tobytes()).hexdigest() + f"_{t}_{h}_{w}"
            self.model.forward_vit(hidden_states.numpy(), position_ids.numpy(), pos_ids.numpy(),
                                   pos_weights.numpy(), grid_thw.numpy(), vit_offset + 1,
                                   cache_key)
            pre_patches += num_patches

    def vit_process_video(self, inputs):
        if not self.model.has_vit:
            raise RuntimeError("vit_process_video called but bmodel has no vit network")
        vit_token_list = torch.where(inputs.input_ids == self.ID_VISION_START)[1].tolist()
        t, h, w = inputs.video_grid_thw.flatten().tolist()
        assert (t == len(vit_token_list))
        grid_thw = torch.tensor([[1, h, w]], dtype=torch.int32)
        position_ids = self.rot_pos(grid_thw)
        pos_ids, pos_weights = self.fast_pos_embed_interpolate(grid_thw.tolist())
        video_pixels = inputs.pixel_values_videos.contiguous().numpy()
        cache_key = (hashlib.sha256(video_pixels.tobytes()).hexdigest()
                     + f"_1_{h}_{w}_{t}")
        vit_offsets = (torch.tensor(vit_token_list, dtype=torch.int32) + 1).numpy()
        self.model.forward_vit_video(video_pixels, position_ids.numpy(),
                                     pos_ids.numpy(), pos_weights.numpy(),
                                     grid_thw.numpy(), vit_offsets, cache_key)

    def get_rope_index(self, input_ids: torch.LongTensor, grid_thw: torch.LongTensor,
                       pad_id: int) -> torch.Tensor:
        total_input_ids = input_ids
        position_ids = torch.ones(3, input_ids.shape[0], input_ids.shape[1])
        image_index = 0
        for i, input_ids in enumerate(total_input_ids):
            vision_start_indices = torch.argwhere(input_ids == self.ID_VISION_START).squeeze(1)
            image_nums = len(vision_start_indices)
            input_tokens = input_ids.tolist()
            llm_pos_ids_list: list = []
            st = 0
            remain_images = image_nums
            for _ in range(image_nums):
                if pad_id in input_tokens and remain_images > 0:
                    ed_image = input_tokens.index(pad_id, st)
                else:
                    ed_image = len(input_tokens) + 1
                if pad_id == self.ID_IMAGE_PAD:
                    t, h, w = (
                        grid_thw[image_index][0].item(),
                        grid_thw[image_index][1].item(),
                        grid_thw[image_index][2].item(),
                    )
                else:
                    t, h, w = 1, grid_thw[0][1].item(), grid_thw[0][2].item()
                image_index += 1
                remain_images -= 1
                ed = ed_image

                llm_grid_t, llm_grid_h, llm_grid_w = (
                    t,
                    h // self.spatial_merge_size,
                    w // self.spatial_merge_size,
                )
                text_len = ed - st

                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                # t_index is always 0 because llm_grid_t is always 1 (we use timestamps to encode the temporal information for videos)
                t_index = torch.arange(llm_grid_t).view(-1, 1).expand(-1, llm_grid_h *
                                                                      llm_grid_w).flatten()

                h_index = torch.arange(llm_grid_h).view(1, -1,
                                                        1).expand(llm_grid_t, -1,
                                                                  llm_grid_w).flatten()
                w_index = torch.arange(llm_grid_w).view(1, 1,
                                                        -1).expand(llm_grid_t, llm_grid_h,
                                                                   -1).flatten()
                llm_pos_ids_list.append(
                    torch.stack([t_index, h_index, w_index]) + text_len + st_idx)
                st = ed + llm_grid_t * llm_grid_h * llm_grid_w

            if st < len(input_tokens):
                st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                text_len = len(input_tokens) - st
                llm_pos_ids_list.append(torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            position_ids[..., i, :] = llm_positions
        return position_ids.to(torch.int32)

    def forward_prefill(self, position_ids):
        if self.model.history_length == 0 or not self.support_history:
            self.history_max_posid = 0
            return self.model.forward_first(position_ids)
        self.max_posid += self.history_max_posid
        position_ids = position_ids + self.history_max_posid
        return self.model.forward_first(position_ids)

    def process(self, messages, media_type):
        if media_type == "text":
            return self.processor.apply_chat_template(messages,
                                                      tokenize=True,
                                                      add_generation_prompt=True,
                                                      return_dict=True,
                                                      return_tensors="pt")
        text = self.processor.apply_chat_template(messages,
                                                  tokenize=False,
                                                  add_generation_prompt=True)
        images, videos, video_kwargs = process_vision_info(messages,
                                                           image_patch_size=16,
                                                           return_video_kwargs=True,
                                                           return_video_metadata=True)
        if videos is not None:
            videos, video_metadatas = zip(*videos)
            videos, video_metadatas = list(videos), list(video_metadatas)
        else:
            video_metadatas = None
        return self.processor(text=[text],
                              images=images,
                              videos=videos,
                              video_metadata=video_metadatas,
                              do_resize=False,
                              return_tensors="pt",
                              **video_kwargs)

    def run_once(self, input_str, media_paths=None):
        """
        Run a single inference turn programmatically.

        media_paths is a list of image/video @<path> attachments. Multiple
        images are supported (batched VQA): the ViT output for each image is
        cached by content hash, so repeated VQA over the same image group skips
        re-running the ViT. Returns the generated text, or None if the input
        could not be processed.
        """
        self.input_str = input_str
        media_paths = media_paths or []
        if len(media_paths) == 0:
            messages = self.text_message()
            media_type = "text"
        else:
            for p in media_paths:
                if not os.path.exists(p):
                    print("Can't find image or video: {}".format(p))
                    return None
            try:
                types = [self.get_media_type(p) for p in media_paths]
            except RuntimeError as e:
                print("{}".format(e))
                return None
            if not self.model.has_vit:
                print("Warning: This model is LLM-only (no vit); image/video "
                      "input is not supported. Falling back to plain-text "
                      "inference.")
                messages = self.text_message()
                media_type = "text"
            elif all(t == "image" for t in types):
                messages = self.image_message(media_paths)
                media_type = "image"
            elif len(media_paths) == 1 and types[0] == "video":
                messages = self.video_message(media_paths[0])
                media_type = "video"
            else:
                print("Unsupported media combination (only all-image groups or "
                      "a single video are supported): {}".format(media_paths))
                return None

        inputs = self.process(messages, media_type)
        token_len = inputs.input_ids.numel()
        max_input_tokens = self.model.SEQLEN - 1
        if not self.model.support_history:
            max_input_tokens = min(max_input_tokens, self.model.MAX_INPUT_LENGTH)
        if token_len > max_input_tokens:
            if media_type in ["image", "video"]:
                print("grid_thw:{}".format(inputs.image_grid_thw if media_type ==
                                           "image" else inputs.video_grid_thw))
            print(
                "Error: The maximum question length should be shorter than {} but we get {} instead."
                .format(max_input_tokens, token_len))
            return None
        if self.support_history:
            if (token_len + self.model.history_length > self.model.SEQLEN - 128) or \
            (self.model.history_length > self.model.PREFILL_KV_LENGTH):
                print("Warning: History is full and clear it to continue.")
                self.model.clear_history()
                self.history_max_posid = 0
        print("\nAnswer:")

        # Chat
        first_start = time.time()
        self.model.forward_embed(inputs.input_ids.numpy())
        vit_start = vit_end = 0
        if media_type == "image":
            vit_start = time.time()
            self.vit_process_image(inputs)
            vit_end = time.time()
            position_ids = self.get_rope_index(inputs.input_ids, inputs.image_grid_thw,
                                               self.ID_IMAGE_PAD)
            self.max_posid = int(position_ids.max())
            token = self.forward_prefill(position_ids.numpy())
        elif media_type == "video":
            vit_start = time.time()
            self.vit_process_video(inputs)
            vit_end = time.time()
            position_ids = self.get_rope_index(inputs.input_ids, inputs.video_grid_thw,
                                               self.ID_VIDEO_PAD)
            self.max_posid = int(position_ids.max())
            token = self.forward_prefill(position_ids.numpy())
        else:
            position_ids = 3 * [i for i in range(token_len)]
            self.max_posid = token_len - 1
            token = self.forward_prefill(np.array(position_ids, dtype=np.int32))
        first_end = time.time()
        tok_num = 0
        # Following tokens
        full_word_tokens = []
        text = ""
        pending = [token]
        mtp_steps0 = self.model.mtp_steps if self.support_mtp else 0
        mtp_draft0 = self.model.mtp_draft_total if self.support_mtp else 0
        mtp_accept0 = self.model.mtp_accept_total if self.support_mtp else 0
        while True:
            token = pending.pop(0)
            if token in [self.ID_IM_END] or self.model.history_length >= self.model.SEQLEN:
                break
            full_word_tokens.append(token)
            word = self.tokenizer.decode(full_word_tokens, skip_special_tokens=True)
            if "�" not in word:
                if len(full_word_tokens) == 1:
                    pre_word = word
                    word = self.tokenizer.decode([token, token],
                                                 skip_special_tokens=True)[len(pre_word):]
                text += word
                print(word, flush=True, end="")
                full_word_tokens = []
            if len(pending) > 0:
                continue
            self.max_posid += 1
            position_ids = np.array([self.max_posid, self.max_posid, self.max_posid],
                                    dtype=np.int32)
            if self.support_mtp:
                pending = list(self.model.forward_next_mtp(position_ids))
                self.max_posid += len(pending) - 1
            else:
                pending = [self.model.forward_next(position_ids)]
            tok_num += len(pending)
        # Static history stores only tokens actually processed, not the sampled EOS.
        self.history_max_posid = self.max_posid + (2 if self.model.is_dynamic else 1)
        next_end = time.time()
        first_duration = first_end - first_start
        next_duration = next_end - first_end
        tps = tok_num / next_duration if next_duration > 0 else 0.0
        print(f"\nFTL: {first_duration:.3f} s")
        print(f"TPS: {tps:.3f} tokens/s")
        if self.support_mtp:
            steps = self.model.mtp_steps - mtp_steps0
            drafts = self.model.mtp_draft_total - mtp_draft0
            accepts = self.model.mtp_accept_total - mtp_accept0
            rate = accepts / drafts if drafts > 0 else 0.0
            per_step = (steps + accepts) / steps if steps > 0 else 0.0
            print(f"MTP: {steps} steps, accept rate {rate:.3f} ({accepts}/{drafts}), "
                  f"{per_step:.2f} tokens/step")
        if media_type == "image":
            print(f"Vision({inputs.image_grid_thw.tolist()}): {vit_end - vit_start:.3f} s")
        elif media_type == "video":
            print(f"Vision({inputs.video_grid_thw.tolist()}): {vit_end - vit_start:.3f} s")
        if self.support_history:
            print(f"Total Tokens: {self.model.history_length}")
        return text

    def stream_once(self, input_str, media_paths=None):
        """
        Generator variant of run_once. Yields events as dicts:
          {"type": "token", "text": <accumulated assistant text so far>}
          {"type": "notice", "text": <user-facing notice, e.g. auto-clear>}
          {"type": "stats", "ftl": s, "tps": tok/s, "vision": s|None,
           "total_tokens": n, "seqlen": n, "text": <final full text>}
        """
        self.input_str = input_str
        media_paths = media_paths or []
        if len(media_paths) == 0:
            messages = self.text_message()
            media_type = "text"
        else:
            for p in media_paths:
                if not os.path.exists(p):
                    yield {"type": "notice",
                           "text": f"Can't find image or video: {p}"}
                    return
            try:
                types = [self.get_media_type(p) for p in media_paths]
            except RuntimeError as e:
                yield {"type": "notice", "text": f"{e}"}
                return
            if not self.model.has_vit:
                yield {"type": "notice",
                       "text": ("This model is LLM-only (no vit); "
                                "falling back to plain-text inference.")}
                messages = self.text_message()
                media_type = "text"
            elif all(t == "image" for t in types):
                messages = self.image_message(media_paths)
                media_type = "image"
            elif len(media_paths) == 1 and types[0] == "video":
                messages = self.video_message(media_paths[0])
                media_type = "video"
            else:
                yield {"type": "notice",
                       "text": ("Unsupported media combination (only "
                                "all-image groups or a single video).")}
                return

        inputs = self.process(messages, media_type)
        token_len = inputs.input_ids.numel()
        max_input_tokens = self.model.SEQLEN - 1
        if not self.model.support_history:
            max_input_tokens = min(max_input_tokens, self.model.MAX_INPUT_LENGTH)
        if token_len > max_input_tokens:
            yield {"type": "notice",
                   "text": (f"Input too long: {token_len} tokens > "
                            f"{max_input_tokens}.")}
            return

        if self.support_history:
            if (token_len + self.model.history_length > self.model.SEQLEN - 128) or \
               (self.model.history_length > self.model.PREFILL_KV_LENGTH):
                self.model.clear_history()
                self.history_max_posid = 0
                yield {"type": "notice",
                       "text": ("⚠️ History reached the SEQLEN limit and "
                                "was cleared automatically. Starting a "
                                "fresh turn.")}

        first_start = time.time()
        self.model.forward_embed(inputs.input_ids.numpy())
        vit_duration = 0.0
        if media_type == "image":
            vit_start = time.time()
            self.vit_process_image(inputs)
            vit_duration = time.time() - vit_start
            position_ids = self.get_rope_index(inputs.input_ids,
                                               inputs.image_grid_thw,
                                               self.ID_IMAGE_PAD)
            self.max_posid = int(position_ids.max())
            token = self.forward_prefill(position_ids.numpy())
        elif media_type == "video":
            vit_start = time.time()
            self.vit_process_video(inputs)
            vit_duration = time.time() - vit_start
            position_ids = self.get_rope_index(inputs.input_ids,
                                               inputs.video_grid_thw,
                                               self.ID_VIDEO_PAD)
            self.max_posid = int(position_ids.max())
            token = self.forward_prefill(position_ids.numpy())
        else:
            position_ids = 3 * [i for i in range(token_len)]
            self.max_posid = token_len - 1
            token = self.forward_prefill(np.array(position_ids,
                                                  dtype=np.int32))
        first_end = time.time()

        tok_num = 0
        full_word_tokens = []
        text = ""
        while token not in [self.ID_IM_END] and \
                self.model.history_length < self.model.SEQLEN:
            full_word_tokens.append(token)
            word = self.tokenizer.decode(full_word_tokens,
                                         skip_special_tokens=True)
            if "�" not in word:
                if len(full_word_tokens) == 1:
                    pre_word = word
                    word = self.tokenizer.decode(
                        [token, token],
                        skip_special_tokens=True)[len(pre_word):]
                text += word
                yield {"type": "token", "text": text}
                full_word_tokens = []
            self.max_posid += 1
            position_ids = np.array(
                [self.max_posid, self.max_posid, self.max_posid],
                dtype=np.int32)
            token = self.model.forward_next(position_ids)
            tok_num += 1
        self.history_max_posid = self.max_posid + (2 if self.model.is_dynamic else 1)
        next_end = time.time()

        ftl = first_end - first_start
        next_duration = next_end - first_end
        tps = tok_num / next_duration if next_duration > 0 else 0.0
        yield {"type": "stats", "ftl": ftl, "tps": tps,
               "vision": vit_duration if media_type in ("image", "video")
               else None,
               "total_tokens": self.model.history_length,
               "seqlen": self.model.SEQLEN,
               "text": text}

    def chat(self):
        """
        Start an interactive chat session.
        """
        # Instruct
        if self.model.has_vit:
            vision_hint = ("3. To ask about images or a video, include @<path> in your "
                           "question. Multiple @<path> images are supported for batched "
                           "VQA (ViT output is cached, so re-asking about the same image "
                           "group skips re-running the ViT).\n")
        else:
            vision_hint = ("3. Vision is disabled (LLM-only bmodel); image/video @<path> is not supported\n")
        print("""\n=================================================================
1. If you want to quit, please enter one of [/q, /quit, /exit]
2. To create a new chat session, please enter one of [/clear, /new]
   (note: /clear clears chat history but keeps the ViT image cache)
{vision_hint}4. To use the contents of a .txt or .md file as your question, include @<path>
5. To clear the ViT image cache, enter /clear_vit
=================================================================""".format(vision_hint=vision_hint))
        # Stop Chatting with "/exit" input
        while True:
            input_str = input("\nQuestion: ")
            # Quit
            if input_str in ["/exit", "/q", "/quit"]:
                break
            if input_str in ["/clear", "/new", "/c"]:
                print("New chat session created (ViT image cache retained).")
                self.model.clear_history()
                self.history_max_posid = 0
                continue
            if input_str == "/clear_vit":
                self.model.clear_vit_cache()
                print("ViT image cache cleared.")
                continue
            if input_str == "/lora_clear":
                self.model.lora_clear()
                continue
            if input_str == "/lora_load":
                if not self.lora_path:
                    print("No LoRA path provided (use -l/--lora).")
                else:
                    print(f"Loading LoRA from {self.lora_path} ...")
                    self.model.lora_load(self.lora_path)
                continue

            # Media files are attached with @path in the question
            input_str, media_paths = extract_media(input_str)
            self.run_once(input_str, media_paths)


def read_prompt_file(path):
    """Read a @-referenced .txt/.md file and return its contents."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()
    except OSError as e:
        print(f"Cannot open prompt file [ {path} ]: {e}")
        sys.exit(1)
    # Trim trailing newlines so the file behaves like a typed prompt.
    return content.rstrip('\r\n')


def extract_media(input_str):
    """Split @<path> attachments out of the input text.

    An @<path> ending in .txt or .md is read as prompt text and replaces the
    token inline; any other @<path> is treated as an image/video attachment.
    Multiple image @<path> attachments are returned as a list (batched VQA).
    """
    media_paths = []
    text_tokens = []
    for t in input_str.split():
        if t.startswith("@") and len(t) > 1:
            path = t[1:]
            if path.lower().endswith((".txt", ".md")):
                text_tokens.append(read_prompt_file(path))
            else:
                media_paths.append(path)
        else:
            text_tokens.append(t)
    input_str = " ".join(text_tokens)
    return input_str, media_paths


def main(args):
    model = Qwen3_5(args)
    if args.prompt is not None:
        # Programmatic (non-interactive) mode: run once and exit.
        prompt, media_paths = extract_media(args.prompt)
        model.run_once(prompt, media_paths)
    else:
        model.chat()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # yapf: disable
    parser.add_argument('-m', '--model_path', type=str, required=True,
                        help='path to the bmodel file')
    parser.add_argument('-c', '--config_path', type=str, default="../config",
                        help='path to the processor file')
    parser.add_argument('--video_ratio', type=float, default=0.25, help='Set video ratio, default is 0.25')
    parser.add_argument('-d', '--devid', type=int, default=0, help='device ID to use')
    parser.add_argument('--core_mask', type=lambda v: int(v, 0), default=0,
                        help='CV84X6 contiguous mask: 0=AUTO, 0x6=cores 1,2; '
                             'bm1684x/bm1688 must keep 0')
    parser.add_argument('-p', '--prompt', type=str, default=None,
                        help='If set, run programmatically (non-interactive): a single inference is performed using this prompt and then the program exits. Include @<path> to attach an image or video, or to read prompt text from a .txt/.md file.')
    parser.add_argument('--enable_sampling', action='store_true',
                        help='Enable penalty sampling (requires bmodel compiled with --do_sample)')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Sampling temperature, default 1.0')
    parser.add_argument('--top_p', type=float, default=0.8,
                        help='Sampling top_p, default 0.8')
    parser.add_argument('--top_k', type=int, default=20,
                        help='Sampling top_k, default 20')
    parser.add_argument('--repeat_penalty', type=float, default=1.05,
                        help='Repetition penalty, default 1.05 (1.0 disables)')
    parser.add_argument('--repetition_window', type=int, default=0,
                        help='Sliding window (in tokens) for repetition penalty; <= 0 penalizes the full context')
    parser.add_argument('-l', '--lora', type=str, default='',
                        help='Path to PEFT LoRA adapter directory (requires bmodel compiled with --lora_max_rank)')
    # yapf: enable
    args = parser.parse_args()
    main(args)
