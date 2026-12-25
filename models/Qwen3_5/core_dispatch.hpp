#pragma once

#include "bmruntime_interface.h"
#include <stdexcept>

// 旧 SDK 仍可使用默认路径；用户要求绑核时，缺少任一必要接口都不能静默回退。
extern "C" bool bmrt_set_core_mask(void *, uint32_t) __attribute__((weak));
extern "C" bm_status_t bm_memset_device_ext_to_core(
    bm_handle_t, void *, int, bm_device_mem_t, int) __attribute__((weak));
extern "C" bm_status_t bm_memcpy_d2d_byte_with_core(
    bm_handle_t, bm_device_mem_t, size_t, bm_device_mem_t, size_t, size_t, int)
    __attribute__((weak));
extern "C" bm_status_t bm_memcpy_d2d_byte_async_with_core(
    bm_handle_t, bm_device_mem_t, size_t, bm_device_mem_t, size_t, size_t, int)
    __attribute__((weak));

class QwenCoreDispatch {
 public:
  bool configure(void *rt, bm_handle_t handle, uint32_t mask) {
    unsigned chip = 0;
    if (!rt || bm_get_chipid(handle, &chip) != BM_SUCCESS) return false;
    handle_ = handle;
    first_core_ = -1;
    // CV84X6 的芯片 ID 为 0x1694；bm1684x、bm1688 以及缺少选核接口的旧 runtime
    // 都走兼容分支：不允许非零掩码，并继续使用 BM_RUNTIME_SHARE_MEM 共享 neuron 工作区。
    // cv84x6 走按核窗口或按线程的 neuron 分配，不能设置该标志，否则会退回单一共享块。
    if (chip != 0x1694 || !bmrt_set_core_mask) {
      if (mask) return false;
      bmrt_set_flags(rt, BM_RUNTIME_SHARE_MEM);
      return true;
    }
    if (mask && (!bm_memset_device_ext_to_core || !bm_memcpy_d2d_byte_with_core)) return false;
    if (!bmrt_set_core_mask(rt, mask)) return false;
    // Qwen 在首次推理前就会写入内置 I/O，须在加载模型时分配，但不能把所有掩码合并为 1。
    bmrt_set_flags(rt, BM_RUNTIME_NEURON_MEM_IN_LOAD_BMODEL);
    if (mask) first_core_ = __builtin_ctz(mask);
    return true;
  }

  // 直接调用 bmlib 的清零和 KV 拷贝不经过 bmrt；指定核时也必须限制在窗口内。
  void clear(bm_device_mem_t mem) {
    int zero = 0;
    auto status = first_core_ < 0 ? bm_memset_device_ext(handle_, &zero, 1, mem)
        : bm_memset_device_ext_to_core(handle_, &zero, 1, mem, first_core_);
    if (status != BM_SUCCESS) throw std::runtime_error("Device memset failed");
    pending_pin_copy_ = false; // PIN memset waits for the submitting thread.
  }

  void clear_net(const bm_net_info_t *net, int stage = 0) {
    for (int i = 0; i < net->input_num; ++i) clear(net->stages[stage].input_mems[i]);
    for (int i = 0; i < net->output_num; ++i) clear(net->stages[stage].output_mems[i]);
  }

  void copy(bm_device_mem_t dst, size_t dst_off, bm_device_mem_t src,
            size_t src_off, size_t bytes) {
    auto status = first_core_ < 0
        ? bm_memcpy_d2d_byte(handle_, dst, dst_off, src, src_off, bytes)
        : bm_memcpy_d2d_byte_with_core(handle_, dst, dst_off, src, src_off, bytes, first_core_);
    if (status != BM_SUCCESS) throw std::runtime_error("Device copy failed");
    pending_pin_copy_ = false; // The legacy PIN copy is synchronous.
  }

  // Only for persistent trunk tensors. Defer until the next same-thread PIN
  // memset/copy, never across a host upload, cache eviction or the output head.
  void prefill_copy(bm_device_mem_t dst, bm_device_mem_t src, size_t bytes,
                    bool defer) {
    if (defer && first_core_ >= 0 && bm_memcpy_d2d_byte_async_with_core) {
      auto status = bm_memcpy_d2d_byte_async_with_core(
          handle_, dst, 0, src, 0, bytes, first_core_);
      if (status == BM_SUCCESS) {
        pending_pin_copy_ = true;
        return;
      }
      // NOT_SUPPORTED guarantees no submission; never retry a failed launch.
      if (status != BM_NOT_SUPPORTED)
        throw std::runtime_error("Pinned prefill copy failed");
    }
    copy(dst, 0, src, 0, bytes);
  }

  // Normally a no-op. An interrupted batch may not have reached its fence.
  void drain_copies() {
    if (pending_pin_copy_ && bm_handle_sync(handle_) != BM_SUCCESS)
      throw std::runtime_error("Cannot reuse live pinned prefill buffers");
    pending_pin_copy_ = false;
  }

 private:
  bm_handle_t handle_ = nullptr;
  int first_core_ = -1;
  bool pending_pin_copy_ = false;
};
