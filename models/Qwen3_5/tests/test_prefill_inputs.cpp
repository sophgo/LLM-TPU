// Host-only regression: no device or SDK shared library required.
#include "../prefill_inputs.hpp"
#include <algorithm>
#include <cassert>
#include <map>

static unsigned chip = 0x1694;
static int waits, drains, uploads, allocations;
static bool fail_wait, fail_upload, fail_alloc;
static std::map<uint64_t, std::vector<unsigned char>> buffers;

extern "C" bm_status_t bm_get_chipid(bm_handle_t, unsigned *id) {
  *id = chip;
  return BM_SUCCESS;
}
extern "C" bm_status_t bm_thread_sync(bm_handle_t) {
  ++waits;
  return fail_wait ? BM_ERR_FAILURE : BM_SUCCESS;
}
extern "C" bm_status_t bm_handle_sync(bm_handle_t) {
  ++drains;
  return fail_wait ? BM_ERR_FAILURE : BM_SUCCESS;
}
extern "C" bm_status_t bm_malloc_device_byte(bm_handle_t, bm_device_mem_t *m, unsigned n) {
  if (fail_alloc) return BM_ERR_FAILURE;
  m->size = n;
  m->u.device.device_addr = ++allocations;
  buffers[allocations].resize(n);
  return BM_SUCCESS;
}
extern "C" void bm_free_device(bm_handle_t, bm_device_mem_t m) {
  assert(buffers.erase(m.u.device.device_addr) == 1);
}
extern "C" bm_status_t bm_memcpy_s2d_partial(bm_handle_t, bm_device_mem_t m,
                                              void *src, unsigned n) {
  if (fail_upload) return BM_ERR_FAILURE;
  ++uploads;
  auto &dst = buffers.at(m.u.device.device_addr);
  assert(dst.size() >= n);
  const auto *bytes = static_cast<unsigned char *>(src);
  std::copy_n(bytes, n, dst.begin());
  return BM_SUCCESS;
}
extern "C" size_t bmrt_tensor_bytesize(const bm_tensor_t *t) {
  size_t n = t->dtype == BM_INT32 ? 4 : 2;
  for (int i = 0; i < t->shape.num_dims; ++i) n *= t->shape.dims[i];
  return n;
}

template <class F> void must_fail(F f) {
  try { f(); } catch (const std::runtime_error &) { return; }
  assert(false);
}

int main() {
  QwenPrefillInputs a, b;
  a.init(nullptr);
  b.init(nullptr);
  int pos[12] = {7};
  std::vector<bm_tensor_t> stage(3);
  stage[1].dtype = BM_INT32;
  stage[1].shape = {2, {3, 4}};
  stage[2].dtype = BM_BFLOAT16;
  stage[2].shape = {4, {1, 1, 4, 4}};
  std::vector<uint16_t> mask(16, 0xc61c);
  a.begin_chunk(0);
  for (int layer = 0; layer < 24; ++layer) {
    a.before_shared_stage();
    if (layer % 4 != 3) continue;
    auto inputs = stage;
    a.bind(inputs, pos, 12, mask);
    assert(inputs[1].device_mem.u.device.device_addr == 1);
    assert(inputs[2].device_mem.u.device.device_addr == 2);
  }
  assert(waits == 0 && uploads == 2 && buffers.at(1).front() == 7);
  // Other instances must not clobber the first one's positions.
  auto inputs = stage;
  pos[0] = 9;
  b.begin_chunk(0);
  b.bind(inputs, pos, 12);
  assert(buffers.at(1).front() == 7 && buffers.at(3).front() == 9);
  b.release();
  // A history chunk grows the mask, not the position buffer.
  a.begin_chunk(4);
  inputs = stage;
  inputs[2].shape.dims[3] = 20;
  mask.resize(80);
  a.bind(inputs, pos, 12, mask);
  assert(waits == 1 && uploads == 5 && buffers.size() == 2);
  assert(buffers.at(1).front() == 9 && buffers.at(4).size() == 160);
  a.before_embedding(0, 4, 4);
  a.before_embedding(4, 4, 4);
  assert(waits == 2);
  fail_wait = true;
  must_fail([&] { a.begin_chunk(8); });
  must_fail([&] { a.release(); });
  assert(buffers.size() == 2);
  fail_wait = false;
  a.begin_chunk(8);
  must_fail([&] { a.bind(inputs, pos, 11); });
  fail_upload = true;
  must_fail([&] { a.bind(inputs, pos, 12); });
  fail_upload = false;
  a.release();
  assert(buffers.empty() && drains == 3);
  fail_alloc = true;
  must_fail([&] { a.bind(inputs, pos, 12); });
  fail_alloc = false;
  // On older chips upload to each stage's built-in buffer and retain waits.
  chip = 0x1688;
  a.init(nullptr);
  a.begin_chunk(0);
  bm_malloc_device_byte(nullptr, &stage[1].device_mem, sizeof(pos));
  const auto old_waits = waits;
  a.before_shared_stage();
  a.bind(stage, pos, 12);
  a.before_shared_stage();
  a.bind(stage, pos, 12);
  a.release();
  assert(waits == old_waits + 2 && uploads == 7 && buffers.size() == 1);
  bm_free_device(nullptr, stage[1].device_mem);
}
