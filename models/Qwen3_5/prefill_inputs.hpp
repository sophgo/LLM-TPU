#pragma once

#include "bmruntime_interface.h"
#include <climits>
#include <stdexcept>
#include <vector>

// CV84X6 orders launches and D2D on the submitting thread's mailbox, but
// host uploads use CDMA. Never upload into the previous LA's live workspace.
class QwenPrefillInputs {
public:
  void init(bm_handle_t handle) {
    unsigned chip = 0;
    if (bm_get_chipid(handle, &chip) != BM_SUCCESS)
      throw std::runtime_error("Cannot identify prefill device");
    handle_ = handle;
    cv84x6_ = chip == 0x1694;
  }

  // Full embedding chunks reuse the same input without a synchronous memset.
  void before_embedding(int start, int length, int capacity) const {
    if (cv84x6_ && start && length == capacity) wait();
  }

  // A request ends with token readback. Between chunks there is no readback,
  // so retire the previous readers before overwriting or growing the buffers.
  void begin_chunk(int start) {
    if (cv84x6_ && start) wait();
    uploaded_ = false;
  }

  // Preserve upstream stage reuse barriers on other architectures.
  void before_shared_stage() const {
    if (!cv84x6_) wait();
  }

  void bind(std::vector<bm_tensor_t> &inputs, const int *position, size_t count,
            const std::vector<uint16_t> &mask = {}) {
    if (count > UINT_MAX / sizeof(int) || mask.size() > UINT_MAX / sizeof(uint16_t))
      throw std::runtime_error("Prefill inputs exceed device memory API limits");
    const size_t pos_bytes = count * sizeof(int);
    const size_t mask_bytes = mask.size() * sizeof(uint16_t);
    auto &pos = inputs.at(1);
    if (!cv84x6_) {
      upload(pos.device_mem, position, pos_bytes);
      if (mask_bytes) upload(inputs.at(2).device_mem, mask.data(), mask_bytes);
      return;
    }
    if (pos.dtype != BM_INT32 || bmrt_tensor_bytesize(&pos) != pos_bytes ||
        (mask_bytes && (bmrt_tensor_bytesize(&inputs.at(2)) != mask_bytes ||
                        (inputs[2].dtype != BM_FLOAT16 && inputs[2].dtype != BM_BFLOAT16))))
      throw std::runtime_error("Invalid prefill position or mask shape/type");
    if (!uploaded_) {
      reserve(position_, pos_bytes);
      if (mask_bytes) reserve(mask_, mask_bytes);
      upload(position_, position, pos_bytes);
      if (mask_bytes) upload(mask_, mask.data(), mask_bytes);
      uploaded_ = true;
    }
    pos.device_mem = position_;
    if (mask_bytes) inputs[2].device_mem = mask_;
  }

  void release() {
    if (!position_.size && !mask_.size) return;
    // Also covers teardown after an interrupted prefill.
    if (bm_handle_sync(handle_) != BM_SUCCESS)
      throw std::runtime_error("Cannot release live prefill inputs");
    if (position_.size) bm_free_device(handle_, position_);
    if (mask_.size) bm_free_device(handle_, mask_);
    position_ = {};
    mask_ = {};
  }

private:
  void wait() const {
    if (bm_thread_sync(handle_) != BM_SUCCESS)
      throw std::runtime_error("Failed to synchronize prefill inputs");
  }

  void reserve(bm_device_mem_t &mem, size_t bytes) {
    if (mem.size >= bytes) return;
    bm_device_mem_t next{};
    if (bm_malloc_device_byte(handle_, &next, bytes) != BM_SUCCESS)
      throw std::runtime_error("Cannot allocate private prefill input");
    if (mem.size) bm_free_device(handle_, mem);
    mem = next;
  }

  void upload(bm_device_mem_t mem, const void *src, size_t bytes) const {
    if (!bytes || bytes > mem.size ||
        bm_memcpy_s2d_partial(handle_, mem, const_cast<void *>(src), bytes) != BM_SUCCESS)
      throw std::runtime_error("Cannot upload prefill input");
  }

  bm_handle_t handle_ = nullptr;
  bm_device_mem_t position_{}, mask_{};
  bool cv84x6_ = false;
  bool uploaded_ = false;
};
