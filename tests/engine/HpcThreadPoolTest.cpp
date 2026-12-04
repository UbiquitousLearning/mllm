// Copyright (c) MLLM Team.
// Licensed under the MIT License.

#include <algorithm>
#include <atomic>
#include <limits>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "mllm/engine/HpcThreadPool.hpp"

namespace {

void expectVisits(mllm::HpcThreadPool& pool, int slot, int start, int end, int step, const std::vector<int>& expected,
                  bool parallel) {
  std::vector<std::atomic_int> visits(expected.size());
  std::atomic_int unexpected = 0;
  std::atomic_bool used_worker = false;
  const auto caller = std::this_thread::get_id();
  pool.push(
      {.func = [&](int index) {
         if (std::this_thread::get_id() != caller) { used_worker = true; }
         const auto match = std::find(expected.begin(), expected.end(), index);
         if (match == expected.end()) {
           ++unexpected;
         } else {
           ++visits[match - expected.begin()];
         }
       },
       .start = start,
       .end = end,
       .step = step},
      slot);
  EXPECT_EQ(unexpected.load(), 0);
  EXPECT_EQ(used_worker.load(), parallel);
  for (size_t i = 0; i < expected.size(); ++i) { EXPECT_EQ(visits[i].load(), 1) << "index " << expected[i]; }
}

TEST(HpcThreadPoolTest, CoversHalfOpenRangesOnce) {
  mllm::HpcThreadPool pool(6);
  const int slot = pool.acquireTaskSlot();
  ASSERT_GE(slot, 0);
  pool.activate();

  expectVisits(pool, slot, 0, 0, 0, {}, false);
  expectVisits(pool, slot, 6, 2, 1, {}, false);
  expectVisits(pool, slot, 7, 8, 4, {7}, false);
  expectVisits(pool, slot, 3, 8, 4, {3, 7}, true);
  expectVisits(pool, slot, 3, 23, 4, {3, 7, 11, 15, 19}, true);
  expectVisits(pool, slot, -3, 24, 4, {-3, 1, 5, 9, 13, 17, 21}, true);
  constexpr int end = std::numeric_limits<int>::max();
  expectVisits(pool, slot, end - 3, end, 2, {end - 3, end - 1}, true);
  constexpr int start = std::numeric_limits<int>::min();
  expectVisits(pool, slot, start, end, end, {start, start + end, start + end + end}, true);

  pool.deactivate();
  pool.releaseTaskSlot(slot);
}

TEST(HpcThreadPoolTest, CoversSerialFallbacksOnce) {
  mllm::HpcThreadPool pool(6);
  const int slot = pool.acquireTaskSlot();
  ASSERT_GE(slot, 0);
  expectVisits(pool, slot, 3, 14, 4, {3, 7, 11}, false);
  pool.activate();
  expectVisits(pool, -1, 3, 14, 4, {3, 7, 11}, false);
  pool.deactivate();
  pool.releaseTaskSlot(slot);

  mllm::HpcThreadPool single_thread_pool(1);
  const int single_slot = single_thread_pool.acquireTaskSlot();
  ASSERT_GE(single_slot, 0);
  single_thread_pool.activate();
  expectVisits(single_thread_pool, single_slot, 3, 14, 4, {3, 7, 11}, false);
  single_thread_pool.deactivate();
  single_thread_pool.releaseTaskSlot(single_slot);
}

}  // namespace
