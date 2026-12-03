// C++20 teaching implementation: bounded FIFO with a drain-on-close contract.
#include <atomic>
#include <cstdlib>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

static void require(bool condition) {
  if (!condition) throw std::runtime_error("bounded queue check failed");
}

template<class T> class BoundedQueue {
  static_assert(std::is_nothrow_move_constructible_v<T>,
                "pop's simple exception contract requires nothrow move");
  const std::size_t capacity_;
  std::deque<T> items_;
  bool closed_ = false;
  mutable std::mutex mutex_;
  std::condition_variable not_empty_, not_full_;
public:
  explicit BoundedQueue(std::size_t capacity): capacity_(capacity) {
    if (!capacity) throw std::invalid_argument("capacity must be positive");
  }
  BoundedQueue(const BoundedQueue&) = delete;
  BoundedQueue& operator=(const BoundedQueue&) = delete;

  bool push(T item) {
    std::unique_lock lock(mutex_);
    not_full_.wait(lock, [&] { return closed_ || items_.size() < capacity_; });
    if (closed_) return false;
    // An allocation failure propagates; no item was committed in that case.
    try {
      items_.push_back(std::move(item));
    } catch (...) {
      // The slot remains free. Pass the wake-up to another blocked producer.
      lock.unlock();
      not_full_.notify_one();
      throw;
    }
    lock.unlock();
    not_empty_.notify_one();
    return true;
  }
  std::optional<T> pop() {
    std::unique_lock lock(mutex_);
    not_empty_.wait(lock, [&] { return closed_ || !items_.empty(); });
    if (items_.empty()) return std::nullopt;
    T result = std::move(items_.front());
    items_.pop_front();
    lock.unlock();
    not_full_.notify_one();
    return std::optional<T>(std::move(result));
  }
  void close() {
    {
      std::lock_guard lock(mutex_);
      closed_ = true;
    }
    not_empty_.notify_all();
    not_full_.notify_all();
  }
};

int main() {
  // Existing items drain; closing is idempotent; later pushes fail.
  BoundedQueue<int> example(2);
  require(example.push(3)); require(example.push(5));
  example.close(); example.close();
  require(!example.push(7));
  require(example.pop() == 3); require(example.pop() == 5);
  require(!example.pop());
  bool invalid = false;
  try { BoundedQueue<int> bad(0); }
  catch (const std::invalid_argument&) { invalid = true; }
  require(invalid);

  // Multiple producers and consumers: exactly once within this process run.
  BoundedQueue<int> queue(7);
  constexpr int producers = 3, per_producer = 2000, total = producers*per_producer;
  std::vector<std::atomic<int>> seen(total);
  for (auto& count : seen) count.store(0);
  std::vector<std::thread> consumers, writers;
  for (int c = 0; c < 4; ++c) {
    consumers.emplace_back([&] {
      while (auto value = queue.pop()) {
        require(*value >= 0 && *value < total);
        seen[*value].fetch_add(1);
      }
    });
  }
  for (int p = 0; p < producers; ++p) {
    writers.emplace_back([&, p] {
      for (int i = 0; i < per_producer; ++i)
        require(queue.push(p*per_producer+i));
    });
  }
  for (auto& writer : writers) writer.join();
  queue.close();
  for (auto& consumer : consumers) consumer.join();
  for (const auto& count : seen) require(count.load() == 1);
  // Queue outlives every thread using it. This test does not assert lock-free progress.
  std::cout << "drain/close contract and 6000-item multi-producer/consumer check: pass\n";
}
