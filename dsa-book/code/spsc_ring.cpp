// C++20: fixed-storage, one producer, one consumer, retry-based readiness API.
#include <array>
#include <atomic>
#include <cstddef>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <thread>

template<std::size_t Slots> class SpscIntRing {
  static_assert(Slots >= 2);
  static_assert(std::atomic<std::size_t>::is_always_lock_free,
                "this example requires lock-free cursor atomics");
  std::array<int, Slots> cells_{};
  std::atomic<std::size_t> head_{0}, tail_{0};
public:
  // Exactly one thread may call this method.
  bool try_push(int value) noexcept {
    auto head = head_.load(std::memory_order_relaxed);
    auto next = (head + 1) % Slots;
    if (next == tail_.load(std::memory_order_acquire)) return false;
    cells_[head] = value;
    head_.store(next, std::memory_order_release);
    return true;
  }
  // Exactly one other thread may call this method.
  std::optional<int> try_pop() noexcept {
    auto tail = tail_.load(std::memory_order_relaxed);
    if (tail == head_.load(std::memory_order_acquire)) return std::nullopt;
    int value = cells_[tail];
    tail_.store((tail + 1) % Slots, std::memory_order_release);
    return value;
  }
};

static void require(bool value) {
  if (!value) throw std::runtime_error("SPSC ring check failed");
}

int main() {
  SpscIntRing<4> small;  // Three usable slots; one distinguishes full from empty.
  require(!small.try_pop());
  require(small.try_push(0)); require(small.try_push(1));
  require(small.try_push(2)); require(!small.try_push(3));
  require(small.try_pop() == 0); require(small.try_push(3));
  require(small.try_pop() == 1); require(small.try_pop() == 2);
  require(small.try_pop() == 3); require(!small.try_pop());

  SpscIntRing<8> queue;
  constexpr int count = 100000;
  std::thread producer([&] {
    for (int i = 0; i < count; ++i)
      while (!queue.try_push(i)) std::this_thread::yield();
  });
  std::thread consumer([&] {
    int expected = 0;
    while (expected < count) {
      if (auto value = queue.try_pop()) {
        require(*value == expected);
        ++expected;
      } else std::this_thread::yield();
    }
  });
  producer.join(); consumer.join();
  require(!queue.try_pop());
  std::cout << "SPSC publication, wraparound and 100000-item ordered stream: pass\n";
}
