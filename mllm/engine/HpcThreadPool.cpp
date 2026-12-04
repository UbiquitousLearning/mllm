// Copyright (c) MLLM Team.
// Licensed under the MIT License.
#include "mllm/engine/HpcThreadPool.hpp"
#include "mllm/utils/Common.hpp"

namespace mllm {

void HpcThreadPool::push(HpcThreadPoolTask&& task, int task_slot_idx) {
  if (task.start >= task.end) { return; }
  MLLM_RT_ASSERT(task.step > 0);

  const auto second_start = static_cast<long long>(task.start) + task.step;
  if (second_start >= task.end || thread_cnt_ <= 1 || task_slot_idx < 0 || available_task_slots_ == 0) {
    for (long long start = task.start; start < task.end; start += task.step) { task.func(static_cast<int>(start)); }
    return;
  }

  splitTask(std::move(task), task_slot_idx);
}

void HpcThreadPool::activate() {
  {
    std::lock_guard<std::mutex> _l(queue_mutex_);
    available_task_slots_++;
    available_task_slots_old_++;
  }

  // Tell somebody we can work
  condition_.notify_all();
}

void HpcThreadPool::deactivate() {
  available_task_slots_--;
  available_task_slots_old_--;
}

void HpcThreadPool::idle() {
  std::lock_guard<std::mutex> _l(queue_mutex_);
  available_task_slots_old_ = available_task_slots_.load();
  available_task_slots_.store(0);
}

void HpcThreadPool::wakeup() {
  {
    std::lock_guard<std::mutex> _l(queue_mutex_);
    available_task_slots_.store(available_task_slots_old_);
  }
  condition_.notify_all();
}

int HpcThreadPool::acquireTaskSlot() {
  std::lock_guard<std::mutex> _l(queue_mutex_);
  for (int i = 0; i < kHpcThreadPoolTaskLimit; ++i) {
    if (task_available_[i]) {
      task_available_[i] = false;
      return i;
    }
  }
  return -1;
}

void HpcThreadPool::releaseTaskSlot(int task_slot_idx) {
  if (task_slot_idx < 0 || task_slot_idx >= kHpcThreadPoolTaskLimit) { return; }
  std::lock_guard<std::mutex> _l(queue_mutex_);
  task_available_[task_slot_idx] = true;
}

void HpcThreadPool::bindCpuCore(std::vector<int>& cpu_mask) {
  // TODO
}

void HpcThreadPool::showCpuTopology() {
  // TODO
}

void HpcThreadPool::__threadPoolDestroy() { available_task_slots_ = 0; }

void HpcThreadPool::splitTask(HpcThreadPoolTask&& task, int task_slot_idx) {
  // Include the last start below end even when the final tile is partial.
  const auto distance = static_cast<long long>(task.end) - task.start;
  const auto tiles_num = 1 + (distance - 1) / task.step;
  const int lanes = tiles_num < thread_cnt_ ? static_cast<int>(tiles_num) : thread_cnt_;
  // Assign tiles round-robin to the caller and available workers.
  tasks_[task_slot_idx].first = {
      .func =
          [task = std::move(task), tiles_num, lanes](int thread_idx) {
            for (long long tile = thread_idx; tile < tiles_num; tile += lanes) {
              task.func(static_cast<int>(task.start + tile * task.step));
            }
          },
      .start = 0,
      .end = lanes,
      .step = 1,
  };
  for (int i = 1; i < lanes; ++i) { *tasks_[task_slot_idx].second[i] = true; }

  // Explain why we start a 0 idx function.
  //
  // FIXME: The main thread is also used for compute or NOT ?
  tasks_[task_slot_idx].first.func(0);

  // Wait for all threads to complete
  bool complete = true;
  do {
    complete = true;
    for (int i = 1; i < lanes; ++i) {
      if (*tasks_[task_slot_idx].second[i]) {
        complete = false;
        break;
      }
    }
    std::this_thread::yield();
  } while (!complete);
}

HpcThreadPool::HpcThreadPool(int thread_cnt) {
  thread_cnt_ = thread_cnt;
  available_task_slots_ = 0;
  available_task_slots_old_ = 0;
  task_available_.resize(kHpcThreadPoolTaskLimit);
  tasks_.resize(kHpcThreadPoolTaskLimit);

  // Each task should hold some thread ok flag that mark this thread's work is done.
  for (int t = 0; t < kHpcThreadPoolTaskLimit; ++t) {
    task_available_[t] = true;
    for (int i = 0; i < thread_cnt_; ++i) { tasks_[t].second.emplace_back(new std::atomic_bool{false}); }
  }

  for (int i = 1; i < thread_cnt_; ++i) {
    int thread_idx = i;
    workers_.emplace_back([this, thread_idx]() {
      while (!stop_) {
        while (available_task_slots_ > 0) {
          for (int i = 0; i < kHpcThreadPoolTaskLimit; ++i) {
            if (*tasks_[i].second[thread_idx]) {
              tasks_[i].first.func(thread_idx);
              { *tasks_[i].second[thread_idx] = false; }
            }
          }
          std::this_thread::yield();
        }
        std::unique_lock<std::mutex> _l(queue_mutex_);
        condition_.wait(_l, [this] { return stop_ || available_task_slots_ > 0; });
      }
    });
  }
}

HpcThreadPool::~HpcThreadPool() {
  {
    std::lock_guard<std::mutex> _l(queue_mutex_);
    stop_ = true;
  }
  condition_.notify_all();
  for (auto& worker : workers_) { worker.join(); }
  for (auto& task : tasks_) {
    for (auto c : task.second) { delete c; }
  }
}

}  // namespace mllm
