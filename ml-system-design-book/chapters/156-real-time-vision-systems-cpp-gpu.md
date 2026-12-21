# Real-time vision systems: C++, GPUs, TensorRT and edge deployment

A model can finish inference in 12 milliseconds while its prediction describes a frame from half a second ago. A backlog formed between the camera and the model. The inference benchmark stayed fast because it measured only the time after a frame reached the accelerator.

This chapter follows a frame from exposure to a displayed image or controller update. It asks who owns the camera buffer at each step, when it is safe to reuse it, how much work fits on the CPU and GPU, and what the system should do when frames arrive faster than it can process them. Those questions lead to the camera interfaces, queues, C++ memory ordering, profiling and inference-engine design used in real-time vision. The Python examples model timing and numerical choices. The C++ laboratory tests buffer and queue behavior in compiled code.

```python
import math
import numpy as np
rng = np.random.default_rng(156)
```

## Latency budgets: glass to glass

**Glass-to-glass latency** is the interval from an event reaching the camera to its visible result on the display. For a controller, the useful endpoint is when the prediction becomes available to the controller. Pick that endpoint before collecting numbers. Time can elapse during exposure and sensor readout, transfer, preprocessing such as resize or colour conversion, inference, postprocessing such as detection filtering or tracking, and rendering or transmission after inference. Some stages also wait for a buffer or for earlier work. A frame's end-to-end age includes those waits.

**Throughput** counts completed frames per unit of time. Suppose preprocessing takes 5 ms, inference takes 16 ms and postprocessing takes 4 ms. If they run on separate resources and can overlap across frames, finishing one frame still takes $5+16+4=25$ ms without queueing. In a long run the slowest stage finishes a frame every 16 ms, which is at most 62.5 frames per second. If all three stages use one resource and serialize, the period grows to 25 ms and the ceiling falls to 40 frames per second. Parallel stages and shared resources change the throughput calculation, and waits can make latency larger than either ideal estimate.

The laboratory simulates a 30-frame-per-second camera feeding an inference stage that averages 40 ms per frame. An unbounded queue accumulates old frames because the input rate exceeds the processing rate. A four-frame queue that drops the oldest pending frame caps that backlog. A **latest-frame** policy keeps only the newest pending frame and sacrifices coverage for freshness. For an interactive preview that may be desirable. For recording or an algorithm that must observe each frame, measure the burst and make the downstream pipeline fast enough, or define which work can be done offline. Report the drop rate and the latency tail alongside the median.

```python
def simulate(policy, frame_ms=33.3, infer_ms=40.0, jitter_ms=5.0, frames=600, cap=4):
    queue, t_free, lat, dropped = [], 0.0, [], 0
    arrivals = np.arange(frames) * frame_ms
    i = 0
    while i < frames or queue:
        next_arrival = arrivals[i] if i < frames else math.inf
        if queue and t_free <= next_arrival:
            start = max(t_free, queue[0]) if policy != "latest" else max(t_free, queue[-1])
            cap_t = queue.pop(0) if policy != "latest" else queue.pop()
            if policy == "latest": dropped += len(queue); queue.clear()
            t_free = start + infer_ms + rng.normal(0, jitter_ms)
            lat.append(t_free - cap_t)
        else:
            if i >= frames: break
            if policy == "bounded" and len(queue) >= cap: queue.pop(0); dropped += 1
            queue.append(next_arrival); i += 1
    lat = np.array(lat)
    return np.median(lat), np.percentile(lat, 99), dropped, lat[-50:].mean()
for policy in ("unbounded", "bounded", "latest"):
    med, p99, dr, tail = simulate(policy)
    print("%-9s queue: median latency %6.0f ms, p99 %6.0f ms, latency at end %6.0f ms, frames dropped %d"
          % (policy, med, p99, tail, dr))
```

### Measuring latency end to end

Glass-to-glass latency cannot be measured from inside the software, because the software does not know when light reached the sensor or when the display emitted it. The standard method is physical: point the camera at a light source (an LED driven by a microcontroller, or a high-frame-rate timer shown on a screen), place a photodiode on the region of the output display where the LED's image appears, and measure the delay between the LED's switching and the photodiode's response on an oscilloscope or with the microcontroller's own timer. Repeating the measurement thousands of times gives the latency distribution, including its tail, and moving the LED's image across the display reveals the scan-out position effect (the bottom of a display is refreshed later than the top). For latency to a controller rather than a display, the microcontroller can timestamp both the LED switch and the arrival of the corresponding message.

Inside the system, **per-stage timestamps** attached to each frame decompose the total: the driver's capture timestamp, then a timestamp at the start and end of each stage, all in one monotonic clock (`CLOCK_MONOTONIC` on Linux). Across machines or devices the clocks must be synchronised, by the Precision Time Protocol (IEEE 1588) with hardware timestamping on the network interfaces, which reaches sub-microsecond agreement on a local network, or by sharing a hardware trigger. The physical measurement then validates the sum of the stage timings, and the difference between them is the latency the software cannot see: exposure, readout, transfer and display.

### Queueing theory for pipelines

Each stage with a queue in front of it is a queue in the sense of queueing theory, and two results explain most pipeline behaviour. The waiting time of frame $n+1$ in a single-server queue follows **Lindley's recursion**, $W_{n+1}=\max(0,W_n+S_n-A_{n+1})$, where $S_n$ is the service time of frame $n$ and $A_{n+1}$ the interval until the next arrival. With utilisation $\rho=E[S]/E[A]<1$ the queue is stable; at $\rho\ge1$ the waiting time grows without bound, which is the unbounded-queue failure above. **Kingman's approximation** for the mean waiting time of a general single-server queue,

```math
E[W]\approx\frac{\rho}{1-\rho}\cdot\frac{c_a^2+c_s^2}{2}\cdot E[S],
```

where $c_a$ and $c_s$ are the coefficients of variation of inter-arrival and service times, shows the two levers: the factor $\rho/(1-\rho)$, which explodes as utilisation approaches one, and the variability factor, which is why a camera's perfectly periodic arrivals ($c_a=0$) make a pipeline far better behaved than random arrivals at the same utilisation. The laboratory simulates the recursion. For Poisson arrivals and exponential service, where Kingman's formula is exact, the mean waits at utilisations 0.5, 0.8, 0.9 and 0.95 with a 10 ms service time are 10.0, 40.9, 95.8 and 203.2 ms against predicted 10, 40, 90 and 190; for a periodic camera with service-time jitter ($c_s^2=0.1$) they are 0.0, 0.9, 3.1 and 7.8 ms, below the approximation (0.5, 2.0, 4.5 and 9.5 ms), which is a heavy-traffic result and conservative at moderate load. The 99th percentiles show what averages hide: for the periodic camera at 95 percent utilisation the p99 wait is 42.3 ms, more than five times the mean. A real-time design therefore keeps the utilisation of every stage well below one, typically below 0.7 for stages with variable service time, and reduces variability (fixed input sizes, no allocation, pinned threads) as deliberately as it reduces mean time.

```python
def gg1(rho, ca2, cs2, n=200_000, seed=1561, service_ms=10.0):
    rq = np.random.default_rng(seed)
    def draws(mean, c2, size):
        if c2 == 0: return np.full(size, mean)
        k = 1 / c2; return rq.gamma(k, mean / k, size)                       # gamma with squared CV c2
    inter = draws(service_ms / rho, ca2, n); serv = draws(service_ms, cs2, n)
    w = np.zeros(n)
    for i in range(1, n): w[i] = max(0.0, w[i - 1] + serv[i - 1] - inter[i])  # Lindley recursion
    return w[n // 10:]
for ca2, cs2, label in ((0.0, 0.1, "periodic camera, jittery inference"), (1.0, 1.0, "Poisson arrivals, exponential service")):
    for rho in (0.5, 0.8, 0.9, 0.95):
        w = gg1(rho, ca2, cs2)
        king = rho / (1 - rho) * (ca2 + cs2) / 2 * 10.0
        print("%-38s rho %.2f: mean wait %6.1f ms (Kingman %6.1f), p99 %6.1f ms" % (label, rho, w.mean(), king, np.percentile(w, 99)))
```

## Cameras and sensors on Linux

Cameras reach a program through several interfaces. **V4L2** (Video4Linux2) is the Linux kernel's video capture interface for USB (UVC) and many embedded cameras: the application negotiates a format, allocates buffers (ideally memory-mapped or DMA buffers shared with the driver to avoid copies), queues them, and dequeues filled buffers with timestamps. Embedded platforms connect sensors over **MIPI CSI-2** to an image signal processor that performs debayering, noise reduction, white balance and auto-exposure; vendor frameworks (for example NVIDIA's Argus on Jetson) expose these. Industrial cameras follow **GenICam** with transport layers such as USB3 Vision and GigE Vision and vendor software development kits; they offer hardware triggering, precise exposure control and global shutters.

Three details cause most problems. **Timestamps**: use the capture timestamp provided by the driver (ideally at start of exposure), in a clock shared with other sensors, not the time the frame was received by the application. **Synchronisation**: multi-camera systems (stereo, multi-view capture for telepresence or motion capture) use hardware triggers so that all sensors expose simultaneously; software synchronisation leaves offsets of milliseconds. **Exposure and shutter**: long exposures blur motion; **rolling-shutter** sensors read rows sequentially over a readout time of tens of milliseconds, so a moving object is skewed. In the laboratory, with a 20 ms readout, an object moving at 200 pixels per second is skewed by 4 pixels from top to bottom of the frame, and at 2,000 pixels per second (fast motion close to the camera) by 40 pixels; global-shutter sensors or rolling-shutter-aware geometry are needed for fast motion (Chapter 155).

```python
rows, readout_ms = 1080, 20.0
for speed_px_s in (200, 2000):
    print("object moving %4d px/s: horizontal skew top-to-bottom %.1f px" % (speed_px_s, speed_px_s * readout_ms / 1000))
```

### The V4L2 buffer lifecycle and zero-copy paths

A V4L2 capture follows a fixed protocol that every camera engineer should be able to write from memory. The application opens the device, queries capabilities (`VIDIOC_QUERYCAP`), negotiates the pixel format and resolution (`VIDIOC_S_FMT`, for example NV12 or a Bayer format at 1920 by 1080), and requests a pool of buffers (`VIDIOC_REQBUFS`) in one of three memory modes: `MMAP`, where the driver allocates buffers and the application maps them; `USERPTR`, where the application supplies memory; and `DMABUF`, where buffers are file descriptors of the kernel's DMA-buffer framework that can be shared with other devices. Each buffer is then queued (`VIDIOC_QBUF`), streaming starts (`VIDIOC_STREAMON`), and the loop is: wait for a filled buffer with `poll`, dequeue it (`VIDIOC_DQBUF`, which returns its index, the number of bytes used, a sequence number and a timestamp), process it, and queue it again. A buffer is owned by the driver from QBUF to DQBUF and by the application from DQBUF to QBUF, so holding buffers too long starves the driver, which then drops frames (visible as gaps in the sequence numbers). The pool size is a latency decision: more buffers absorb processing jitter but let old frames accumulate, the same trade-off as the queues above.

**Zero copy** means that no CPU copies the pixels between capture and inference. With `DMABUF`, the capture buffer can be exported (`VIDIOC_EXPBUF`) and imported by the GPU or an encoder: on Jetson-class systems the camera, ISP, GPU and codecs share physical memory, and a DMA buffer can be wrapped as a GPU-accessible surface without copying; on a PC with a discrete GPU the frame must cross PCIe, and the best one can do is capture into pinned host memory and copy asynchronously. A copy of a 1080p NV12 frame is only 3 MB, but at 60 frames per second from four cameras it is 750 MB/s of memory traffic on a device whose memory bandwidth is shared by everything, and each copy adds latency and jitter.

**Timestamps** in V4L2 carry flags that say what they mean: `V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC` says the clock is the monotonic clock, and `V4L2_BUF_FLAG_TSTAMP_SRC_SOE` or `_EOF` says whether it marks the start of exposure or the end of frame readout. An end-of-frame timestamp is later than the middle of the exposure by half the exposure plus the readout time, 10 to 20 ms for many sensors, which must be subtracted before fusing with an IMU. **Image signal processors** convert the sensor's raw Bayer data through black-level subtraction, lens-shading correction, demosaicing, white balance, colour correction, denoising, tone mapping and gamma; each stage is tuned for human viewing, and a model trained on ISP output from one camera may see systematically different colours or noise from another, so the ISP configuration is part of the model's input distribution. **GenICam** cameras expose their features (exposure, gain, trigger source, pixel format, packet size) as named nodes described by an XML file, accessed through a standard API; GigE Vision cameras can synchronise their clocks by the Precision Time Protocol and timestamp frames in the shared clock.

### Media pipelines: GStreamer, codecs and WebRTC

When video must be recorded, streamed or displayed, the pipeline usually includes codecs and a framework. **GStreamer** builds pipelines from elements (sources, decoders, converters, inference elements, encoders, sinks) connected by pads that negotiate formats ("caps"), and passes buffers downstream with timestamps against a pipeline clock; its latency is the sum of each element's reported latency, queried through latency messages, and live sources make the pipeline drop late buffers rather than wait. NVIDIA's DeepStream adds inference, tracking and batching elements that keep buffers in GPU memory. **Hardware codecs** (NVENC and NVDEC on NVIDIA GPUs, the media engines of mobile and embedded chips) encode and decode with little GPU compute, but their latency depends on configuration. **B-frames** are predicted from a future frame, so the encoder must wait for that frame: each consecutive B-frame adds one frame interval of reordering delay, 33.3 ms for two B-frames at 60 frames per second and 50 ms for three, as the laboratory computes. Low-latency encoding therefore disables B-frames, disables lookahead (rate-control analysis of future frames), uses intra refresh instead of periodic I-frames (so that bitrate does not spike on keyframes and stall the network), and caps the frame size so that each frame fits the network's per-frame budget.

**WebRTC** carries real-time video over the internet on RTP, with congestion control that adapts the bitrate to the measured bandwidth, and a **jitter buffer** at the receiver that delays packets so that late ones can still be played in order. Its size trades latency against loss: a packet arriving after its playout time is useless. The laboratory models network delay as a 20 ms base, a gamma-distributed queueing component and one percent of packets delayed by bursts of 30 to 120 ms. With a 10 ms buffer, 29.5 percent of packets arrive too late; with 20 ms, 5.0 percent; with 40 ms, 1.05 percent; and with 80 ms, still 0.56 percent, because the bursts dominate the tail. Adaptive jitter buffers estimate this distribution online and size themselves to a target loss rate; error concealment and retransmission requests cover what remains. For telepresence the whole latency budget, capture to display across the network, is typically held to 100–150 ms, so every buffer must be accounted for.

```python
fps_ = 60
for bframes in (0, 2, 3):
    print("encoder with %d consecutive B-frames at %d fps: reorder delay %.1f ms (plus lookahead if enabled)" % (bframes, fps_, 1000 * bframes / fps_))
rjb = np.random.default_rng(1565)
delay = 20 + rjb.gamma(2.0, 4.0, 100_000) + (rjb.random(100_000) < 0.01) * rjb.uniform(30, 120, 100_000)   # network delay, ms
for buf in (10, 20, 40, 80):
    late = np.mean(delay - 20 > buf)
    print("jitter buffer %3d ms: late packets %.3f%%" % (buf, 100 * late))
```

### Real-time Linux

A real-time system needs bounded latency from an event (a frame interrupt, a timer) to the start of the code that handles it, and a general-purpose kernel does not provide it by default. **PREEMPT_RT**, developed out of tree since 2005, was merged into the mainline kernel in version 6.12 (September 2024) for x86, ARM64 and RISC-V; it makes almost all kernel code preemptible by converting spinlocks to sleeping locks with priority inheritance and running most interrupt handlers in threads, so that a high-priority task can preempt nearly anything. **Scheduling classes** decide what runs: `SCHED_OTHER` is the default fair scheduler; `SCHED_FIFO` and `SCHED_RR` are fixed-priority real-time classes with priorities 1 to 99 (a FIFO task runs until it blocks or a higher-priority task becomes ready); `SCHED_DEADLINE` schedules tasks by earliest deadline first with a reservation of runtime $Q$ every period $P$, and admits a new task only if total utilisation $\sum Q_i/P_i$ stays within bounds, which gives temporal isolation between tasks. By default the kernel throttles real-time tasks to 95 percent of each second (`sched_rt_runtime_us`), a safety net against a runaway FIFO task that also adds a 50 ms gap every second if a real-time task never blocks.

**Priority inversion** is the classic failure. A high-priority task blocks on a lock held by a low-priority task; a medium-priority task that needs no lock then preempts the low-priority task, and the high-priority task waits for the medium one, for an unbounded time. **Priority inheritance** raises the lock holder's priority to that of the highest waiter while it holds the lock (POSIX mutexes with `PTHREAD_PRIO_INHERIT`; all kernel locks under PREEMPT_RT). In the laboratory's schedule, a high-priority task arriving at $t=10$ needs a lock that a low-priority task holds for 10 units, while a medium-priority task computes for 200 units from $t=5$: without inheritance the high-priority task finishes at $t=215$, with inheritance at $t=20$. The Mars Pathfinder lander suffered exactly this in 1997, with a watchdog resetting the system, and was fixed by enabling inheritance on the mutex.

The other sources of unbounded latency are memory and the hardware. A **page fault** on first touch of memory costs microseconds to the kernel and is unpredictable, so real-time processes call `mlockall(MCL_CURRENT | MCL_FUTURE)` and touch their stacks and buffers before entering the real-time loop; the C++ laboratory below measures a first write to fresh memory as several times slower than a second. **CPU isolation** (`isolcpus`, `nohz_full` to stop the scheduler tick, and `rcu_nocbs`) removes other work from the cores reserved for real-time threads, and **interrupt affinity** (`/proc/irq/*/smp_affinity`) steers device interrupts to other cores, or to the same core as the thread that consumes them when cache locality matters more. Power management adds latency when a core wakes from a deep idle state, so latency-critical systems restrict idle states. The standard measurement is `cyclictest`, which records the delay between when a periodic timer should fire and when the thread actually runs, over hours under load; a worst case of tens of microseconds is typical of a tuned PREEMPT_RT system, and milliseconds of an untuned general-purpose one.

```python
def schedule(inherit, horizon=400):
    # tasks: H (prio 3) needs the lock at t=10 for 5 units; L (prio 1) holds it from t=0 for 10 units;
    # M (prio 2) is CPU-bound from t=5 for 200 units and does not use the lock.
    rem = {"L": 10, "M": 200, "H": 5}; arrive = {"L": 0, "M": 5, "H": 10}; prio = {"L": 1, "M": 2, "H": 3}
    holder = "L"; finish = {}
    for t in range(horizon):
        ready = [k for k in rem if arrive[k] <= t and rem[k] > 0]
        if not ready: continue
        def eff(k):
            p = prio[k]
            if inherit and k == holder and rem["H"] > 0 and arrive["H"] <= t: p = max(p, prio["H"])   # inherits H's priority
            return p
        runnable = [k for k in ready if not (k == "H" and holder == "L")]           # H blocks on the lock held by L
        k = max(runnable, key=eff); rem[k] -= 1
        if rem[k] == 0:
            finish[k] = t + 1
            if k == "L": holder = "H"
    return finish
for inh in (False, True):
    f = schedule(inh)
    print("priority inheritance %-5s: high-priority task finishes at t=%d (arrived t=10, needs 5 units)" % (inh, f["H"]))
```

## Writing fast, maintainable C++

Performance in C++ comes mostly from a few habits. **Memory layout**: process data in the order it is stored (row-major images row by row), keep hot data contiguous, prefer structures of arrays for vectorised loops, and align buffers. **Allocation**: never allocate in the per-frame loop; preallocate buffers and pools, and reuse them. **Algorithms**: reduce work before optimising code; a separable filter computes a $k\times k$ box blur in two one-dimensional passes, $2k$ reads per pixel instead of $k^2$. **Vectorisation**: write loops the compiler can vectorise (simple indexing, no aliasing, with `-O2` or `-O3` and the target architecture enabled), or use intrinsics or libraries (OpenCV, Halide, vendor libraries such as NVIDIA's NPP or VPI) for hot paths. **Concurrency**: separate stages into threads connected by queues; for one producer and one consumer, a lock-free ring buffer with acquire–release atomics avoids locks and priority inversion; pin threads and set real-time priorities where the operating system allows; avoid sharing cache lines between threads that write frequently (false sharing), which is why the ring buffer's indices are aligned to 64 bytes.

The C++ laboratory implements a single-producer single-consumer ring buffer with capacity eight. A camera thread offers 2,000 frames at about one per millisecond, a processing thread takes about three milliseconds per frame, and the camera drops frames when the queue is full rather than blocking. The run checks that every queued frame is consumed exactly once and in order, and ThreadSanitizer reports no data races. A separable 7 by 7 box blur on a 640 by 480 image matches the direct two-dimensional version to within $5\times10^{-7}$ and runs roughly twice as fast in the optimised build on the machine used (timings vary by machine and are printed, not asserted). This ring drops the newest frame when full; for minimum latency the consumer should instead skip to the newest available frame, as the Python simulation's latest-frame policy does.

```cpp
// Real-time building blocks: a single-producer single-consumer ring buffer between a camera
// thread and a slower processing thread, and a separable filter checked against the direct 2D version.
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <thread>
#include <vector>

// Lock-free SPSC queue: one thread pushes, one pops. Capacity is a power of two.
template <typename T, std::size_t N>
class SpscRing {
  static_assert((N & (N - 1)) == 0, "capacity must be a power of two");
  std::array<T, N> buf_{};
  alignas(64) std::atomic<std::size_t> head_{0};   // written by the consumer
  alignas(64) std::atomic<std::size_t> tail_{0};   // written by the producer
 public:
  bool push(const T& v) {
    const auto t = tail_.load(std::memory_order_relaxed);
    if (t - head_.load(std::memory_order_acquire) == N) return false;   // full: caller decides policy
    buf_[t & (N - 1)] = v;
    tail_.store(t + 1, std::memory_order_release);                     // publish after the write
    return true;
  }
  std::optional<T> pop() {
    const auto h = head_.load(std::memory_order_relaxed);
    if (h == tail_.load(std::memory_order_acquire)) return std::nullopt;
    T v = buf_[h & (N - 1)];
    head_.store(h + 1, std::memory_order_release);
    return v;
  }
};

struct Frame { std::uint64_t id; std::int64_t capture_ns; };

static std::int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Producer at ~1 kHz, slow consumer: with "drop when full" the queue never blocks the camera,
// and the consumer always receives frames in order.
void test_ring() {
  SpscRing<Frame, 8> q;
  std::atomic<bool> done{false};
  std::uint64_t produced = 0, dropped = 0, consumed = 0, last_id = 0;
  bool ordered = true;
  std::thread consumer([&] {
    for (;;) {
      auto f = q.pop();
      if (f) {
        if (consumed && f->id <= last_id) ordered = false;
        last_id = f->id; ++consumed;
        std::this_thread::sleep_for(std::chrono::microseconds(3000));   // slow processing
      } else if (done.load()) {
        break;
      }
    }
  });
  for (std::uint64_t i = 1; i <= 2000; ++i) {
    if (q.push(Frame{i, now_ns()})) ++produced; else ++dropped;
    std::this_thread::sleep_for(std::chrono::microseconds(1000));
  }
  done.store(true);
  consumer.join();
  assert(ordered);
  assert(produced == consumed);
  std::printf("ring: offered 2000, queued %llu, dropped %llu, consumed %llu in order\n",
              (unsigned long long)produced, (unsigned long long)dropped, (unsigned long long)consumed);
}

// Separable 7x7 box blur: two 1D passes give the same result as the direct 2D sum.
std::vector<float> blur_direct(const std::vector<float>& img, int w, int h, int r) {
  std::vector<float> out(img.size(), 0.f);
  const float norm = 1.f / float((2 * r + 1) * (2 * r + 1));
  for (int y = r; y < h - r; ++y)
    for (int x = r; x < w - r; ++x) {
      float s = 0.f;
      for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx) s += img[(y + dy) * w + (x + dx)];
      out[y * w + x] = s * norm;
    }
  return out;
}
std::vector<float> blur_separable(const std::vector<float>& img, int w, int h, int r) {
  std::vector<float> tmp(img.size(), 0.f), out(img.size(), 0.f);
  const float k = 1.f / float(2 * r + 1);
  for (int y = 0; y < h; ++y)                                  // horizontal pass, row-major friendly
    for (int x = r; x < w - r; ++x) {
      float s = 0.f;
      for (int dx = -r; dx <= r; ++dx) s += img[y * w + x + dx];
      tmp[y * w + x] = s * k;
    }
  for (int y = r; y < h - r; ++y)                              // vertical pass
    for (int x = r; x < w - r; ++x) {
      float s = 0.f;
      for (int dy = -r; dy <= r; ++dy) s += tmp[(y + dy) * w + x];
      out[y * w + x] = s * k;
    }
  return out;
}

void test_blur() {
  const int w = 640, h = 480, r = 3;
  std::vector<float> img(w * h);
  for (int i = 0; i < w * h; ++i) img[i] = float((i * 2654435761u) % 255) / 255.f;
  auto t0 = std::chrono::steady_clock::now();
  auto a = blur_direct(img, w, h, r);
  auto t1 = std::chrono::steady_clock::now();
  auto b = blur_separable(img, w, h, r);
  auto t2 = std::chrono::steady_clock::now();
  float max_diff = 0.f;
  for (int y = r; y < h - r; ++y)
    for (int x = r; x < w - r; ++x) max_diff = std::fmax(max_diff, std::fabs(a[y * w + x] - b[y * w + x]));
  assert(max_diff < 1e-5f);
  const double ms_direct = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double ms_sep = std::chrono::duration<double, std::milli>(t2 - t1).count();
  std::printf("blur 640x480, 7x7: direct %.2f ms, separable %.2f ms, max difference %.1e (49 vs 14 reads per pixel)\n",
              ms_direct, ms_sep, (double)max_diff);
}
```

**Maintainability** matters as much as speed because real-time code lives for years and runs on robots. Use RAII for every resource (buffers, file descriptors, GPU memory), explicit ownership (unique pointers, spans for non-owning views), `const` correctness, small functions with clear contracts, and assertions on invariants; avoid undefined behaviour (data races, out-of-bounds access, signed overflow), which optimising compilers exploit in surprising ways. Build with CMake, manage dependencies with a package manager (Conan or vcpkg) or a pinned system image, enable warnings as errors, and run sanitizers (AddressSanitizer, UndefinedBehaviorSanitizer, ThreadSanitizer) and static analysis (clang-tidy) in continuous integration. **Rust** offers memory and thread safety by construction (the borrow checker prevents data races at compile time through the `Send` and `Sync` traits) with C-like performance, and is increasingly used for new systems components; interoperability with C and C++ libraries goes through foreign-function interfaces.

### Modern C++ at interview depth

C++ interviews for systems roles probe a small set of ideas in depth. **Value categories**: every expression is an lvalue (it has an identity and can be named, like a variable), a prvalue (a pure temporary, like `f()` returning by value) or an xvalue (an expiring object, like `std::move(x)`, which is only a cast to an rvalue reference). Overload resolution uses them: a function taking `T&&` binds to rvalues, so passing `std::move(x)` selects a **move constructor** that steals `x`'s resources (pointer, size) and leaves `x` valid but unspecified. Since C++17, returning a prvalue initialises the destination directly (guaranteed copy elision), so `return T(...)` never copies or moves.

**Ownership and RAII**: every resource (heap memory, file descriptor, GPU allocation, lock) is owned by exactly one object whose destructor releases it, so resources are released on every path, including exceptions. The **rule of zero** says a class that only holds RAII members should declare none of the five special members (destructor, copy and move constructors and assignments); a class that manages a raw resource declares all five, or deletes copying, as the laboratory's `DeviceBuffer` does, making it move-only like `std::unique_ptr`. **`noexcept` on move operations matters for performance**: when `std::vector` grows it must keep the strong exception guarantee, so it moves elements into the new storage only if their move constructor cannot throw (`std::move_if_noexcept`) and copies them otherwise. The laboratory pushes 1,000 elements: with a move constructor not marked `noexcept`, the vector makes 1,023 copies and no moves over its reallocations; with `noexcept`, no copies and 1,023 moves. For elements holding image buffers that is the difference between copying megabytes and swapping pointers, and it is invisible in the source.

**Templates and compile-time computation** (`constexpr` functions, `if constexpr`, and C++20 concepts that constrain template parameters with readable errors) move work and checks to compile time; they cost compile time and code size, and errors in them used to be notoriously unreadable, which concepts address. **Undefined behaviour** is the part interviewers like most, because optimisers assume it never happens: signed integer overflow (so `x + 1 > x` may be folded to `true`), out-of-bounds access, use after free or after move-from of a non-standard type, data races on non-atomic variables, dereferencing null, violating strict aliasing (reading a `float` through an `int*`; use `std::memcpy` or `std::bit_cast`), and unsequenced modifications. Sanitizers detect most of these at run time (AddressSanitizer, UndefinedBehaviorSanitizer, ThreadSanitizer), which is why this book runs its C++ laboratories under ThreadSanitizer. The **ABI**, the binary interface (name mangling, class layout, calling conventions, the standard library's object layouts), is why mixing libraries built with different compilers or standard-library versions can crash, why changing a class's private members breaks binary compatibility of a shared library, and why stable plugin interfaces (including TensorRT's) are written as C-like interfaces or pure abstract classes.

```cpp
// ---- fence B: move semantics, noexcept and vector growth; a move-only RAII buffer ----
#include <utility>

struct Counted {
  static inline int copies = 0, moves = 0;
  std::vector<float> data;
  explicit Counted(std::size_t n = 16) : data(n) {}
  Counted(const Counted& o) : data(o.data) { ++copies; }
  Counted(Counted&& o) : data(std::move(o.data)) { ++moves; }            // NOT noexcept
  Counted& operator=(const Counted&) = default;
  Counted& operator=(Counted&&) = default;
};
struct CountedNx {
  static inline int copies = 0, moves = 0;
  std::vector<float> data;
  explicit CountedNx(std::size_t n = 16) : data(n) {}
  CountedNx(const CountedNx& o) : data(o.data) { ++copies; }
  CountedNx(CountedNx&& o) noexcept : data(std::move(o.data)) { ++moves; }
  CountedNx& operator=(const CountedNx&) = default;
  CountedNx& operator=(CountedNx&&) noexcept = default;
};

class DeviceBuffer {                                     // stands in for a GPU allocation: exactly one owner
  float* p_ = nullptr; std::size_t n_ = 0;
 public:
  static inline int live = 0;
  explicit DeviceBuffer(std::size_t n) : p_(new float[n]), n_(n) { ++live; }
  ~DeviceBuffer() { if (p_) { delete[] p_; --live; } }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& o) noexcept : p_(std::exchange(o.p_, nullptr)), n_(std::exchange(o.n_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) { if (p_) { delete[] p_; --live; } p_ = std::exchange(o.p_, nullptr); n_ = std::exchange(o.n_, 0); }
    return *this;
  }
  std::size_t size() const { return n_; }
};

void test_moves() {
  { std::vector<Counted> v; for (int i = 0; i < 1000; ++i) v.emplace_back(); }
  { std::vector<CountedNx> v; for (int i = 0; i < 1000; ++i) v.emplace_back(); }
  std::printf("vector growth, 1000 elements: move ctor not noexcept -> %d copies, %d moves; noexcept -> %d copies, %d moves\n",
              Counted::copies, Counted::moves, CountedNx::copies, CountedNx::moves);
  assert(CountedNx::copies == 0 && Counted::moves == 0);
  {
    std::vector<DeviceBuffer> pool;
    for (int i = 0; i < 8; ++i) pool.emplace_back(1 << 16);
    DeviceBuffer taken = std::move(pool.back()); pool.pop_back();
    assert(DeviceBuffer::live == 8 && taken.size() == (1u << 16));
  }
  assert(DeviceBuffer::live == 0);
  std::printf("move-only buffers: 8 allocated, ownership moved, all released at scope exit\n");
}
```

### The C++ memory model

Multithreaded C++ is specified by the memory model, not by what the hardware happens to do. Within one thread, operations are ordered by **sequenced-before**. Between threads, an atomic store with `memory_order_release` **synchronises with** an atomic load with `memory_order_acquire` that reads the value it stored; **happens-before** is the transitive closure of these two relations. The guarantee is: if a write happens-before a read of the same location, the read sees that write or a later one. A **data race**, two conflicting accesses to a non-atomic location (at least one a write) not ordered by happens-before, is undefined behaviour. `memory_order_relaxed` atomics are free of races on the atomic itself but create no ordering for other data; `memory_order_seq_cst`, the default, adds a single total order over all such operations that every thread agrees on, which is easier to reason about and costs a full fence on stores on x86 and barriers on ARM. Hardware differs: x86 reorders only a store with a later load (TSO), so acquire and release cost nothing there and bugs from missing ordering can stay hidden until the code runs on ARM, which reorders freely.

**Proof that the SPSC ring is correct.** Let the producer write element $e_k$ into slot $k \bmod N$ and then store `tail` $=k+1$ with release; let the consumer load `tail` with acquire, observe a value $t>k$, and then read slot $k$. The release store of $k+1$ (or of any later value, by the release sequence of later stores from the same thread) synchronises with the acquire load, and the write of $e_k$ is sequenced before that store, so the write happens-before the consumer's read: the consumer sees $e_k$ complete. Symmetrically, the consumer reads slot $k$ and then stores `head` $=k+1$ with release; the producer reuses slot $k$ only after loading `head` with acquire and seeing a value at least $k+1$, so the consumer's read happens-before the producer's overwrite. The full test `tail - head == N` never lets the producer overwrite an unread slot, because indices increase monotonically and unsigned subtraction is exact modulo $2^{64}$. Each index is written by only one thread, which is why the owner can load its own index with `relaxed`. The incorrect version below publishes with `relaxed`; on x86 it usually works, ThreadSanitizer reports a data race on the payload, and on ARM the consumer can read a partly written frame.

```cpp
// fragment: the publication bug that acquire/release prevents (not compiled)
buf_[t & (N - 1)] = v;
tail_.store(t + 1, std::memory_order_relaxed);   // BUG: no release, the consumer may see the index before the data
```

**Multi-producer, multi-consumer queues** cannot rely on a single writer per index. The bounded queue below, due to Dmitry Vyukov, gives every cell a sequence number. A producer with ticket `pos` may write a cell only when its sequence equals `pos`; it claims the ticket with a compare-and-swap on the enqueue counter, writes the value and releases the cell by storing `pos + 1`. A consumer with ticket `pos` may read only when the sequence equals `pos + 1`, claims its ticket, reads and stores `pos + N`, which is the ticket the producer will hold one lap later. The acquire load of the sequence before accessing the value and the release store after give the same happens-before argument as the SPSC ring, per cell; the compare-and-swap ensures that each ticket is claimed by exactly one thread. The laboratory runs four producers and four consumers through 80,000 items and checks, by count and by sum, that every item is consumed exactly once, under ThreadSanitizer.

**ABA and memory reclamation** are the hard part of lock-free structures that use pointers. In a lock-free stack, a thread reads the head `A`, prepares to replace it by `A->next`, and is preempted; another thread pops `A`, pops `B`, and pushes `A` back (reusing the memory); the first thread's compare-and-swap still sees `A` and succeeds, installing the freed `B` as the head. The bounded queue avoids ABA because sequence numbers increase without reuse within a lap. Pointer-based structures need either tagged pointers (a counter beside the pointer, updated by a double-width compare-and-swap) or safe reclamation: **hazard pointers**, where a thread publishes the pointer it is about to dereference and memory is freed only when no hazard pointer refers to it (adopted into the C++26 working draft as `std::hazard_pointer`, proposal P2530); **epoch-based reclamation**, where memory retired in an epoch is freed once every thread has passed through a later epoch; and **RCU**, read–copy–update, the Linux kernel's version, with an interface proposed for C++ (P2545). For most real-time pipelines the right answer is to avoid the problem: fixed pools of preallocated buffers passed by index through bounded queues, so nothing is freed while running.

```cpp
// ---- fence A: a bounded multi-producer multi-consumer queue (Vyukov's per-cell sequence design) ----
#include <memory>
#include <new>
#include <numeric>

template <typename T, std::size_t N>
class MpmcQueue {
  static_assert((N & (N - 1)) == 0, "capacity must be a power of two");
  struct Cell { std::atomic<std::size_t> seq; T value; };
  std::unique_ptr<Cell[]> cells_{new Cell[N]};
  alignas(64) std::atomic<std::size_t> enq_{0};
  alignas(64) std::atomic<std::size_t> deq_{0};
 public:
  MpmcQueue() { for (std::size_t i = 0; i < N; ++i) cells_[i].seq.store(i, std::memory_order_relaxed); }
  bool push(const T& v) {
    std::size_t pos = enq_.load(std::memory_order_relaxed);
    for (;;) {
      Cell& c = cells_[pos & (N - 1)];
      const std::size_t seq = c.seq.load(std::memory_order_acquire);
      const std::intptr_t diff = std::intptr_t(seq) - std::intptr_t(pos);
      if (diff == 0) {                                  // cell is free for ticket `pos`: claim the ticket
        if (enq_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
          c.value = v;
          c.seq.store(pos + 1, std::memory_order_release);   // publish: consumers wait for seq == pos + 1
          return true;
        }
      } else if (diff < 0) {
        return false;                                   // the cell still holds an unconsumed value: full
      } else {
        pos = enq_.load(std::memory_order_relaxed);     // another producer took this ticket
      }
    }
  }
  bool pop(T& out) {
    std::size_t pos = deq_.load(std::memory_order_relaxed);
    for (;;) {
      Cell& c = cells_[pos & (N - 1)];
      const std::size_t seq = c.seq.load(std::memory_order_acquire);
      const std::intptr_t diff = std::intptr_t(seq) - std::intptr_t(pos + 1);
      if (diff == 0) {
        if (deq_.compare_exchange_weak(pos, pos + 1, std::memory_order_relaxed)) {
          out = c.value;
          c.seq.store(pos + N, std::memory_order_release);   // free the cell for the producer one lap later
          return true;
        }
      } else if (diff < 0) {
        return false;                                   // empty
      } else {
        pos = deq_.load(std::memory_order_relaxed);
      }
    }
  }
};

void test_mpmc() {
  constexpr int P = 4, C = 4, PER = 20000;
  MpmcQueue<std::uint64_t, 64> q;
  std::atomic<int> producers_done{0};
  std::vector<std::uint64_t> sums(C, 0), counts(C, 0);
  std::vector<std::thread> threads;
  for (int p = 0; p < P; ++p)
    threads.emplace_back([&, p] {
      for (int i = 0; i < PER; ++i) {
        const std::uint64_t v = std::uint64_t(p) * PER + i + 1;
        while (!q.push(v)) std::this_thread::yield();
      }
      producers_done.fetch_add(1);
    });
  for (int c = 0; c < C; ++c)
    threads.emplace_back([&, c] {
      std::uint64_t v;
      for (;;) {
        if (q.pop(v)) { sums[c] += v; ++counts[c]; }
        else if (producers_done.load() == P) { if (!q.pop(v)) break; sums[c] += v; ++counts[c]; }
        else std::this_thread::yield();
      }
    });
  for (auto& t : threads) t.join();
  const std::uint64_t n = std::uint64_t(P) * PER;
  const std::uint64_t total = std::accumulate(sums.begin(), sums.end(), std::uint64_t(0));
  const std::uint64_t got = std::accumulate(counts.begin(), counts.end(), std::uint64_t(0));
  assert(got == n && total == n * (n + 1) / 2);         // every value consumed exactly once
  std::printf("mpmc: %d producers, %d consumers, %llu items, each consumed exactly once\n", P, C, (unsigned long long)got);
}
```

### CPU performance: caches, false sharing, page faults and SIMD

A modern CPU core reads its L1 cache in about four cycles and main memory in a few hundred, moves data in 64-byte cache lines, and translates addresses through a translation lookaside buffer whose entries cover 4 KB pages (or 2 MB with huge pages). Three consequences are measurable in a few lines. **Access order**: summing a 2,048 by 2,048 float image in row order uses every byte of each cache line and lets the hardware prefetcher stream ahead; column order touches one float per line and a new page every few rows. **False sharing**: two threads updating different variables that share a cache line force the line to bounce between their cores' caches, each write invalidating the other core's copy, although no data is shared logically. **First touch**: freshly allocated memory is mapped lazily, so the first write to each page takes a page fault into the kernel. The laboratory measures all three; on the machine used for this book, the run recorded by `tools/check_cpp.py` gave 1.8 ms for row order against 11.7 ms for column order, 38.1 ms against 9.3 ms for two threads incrementing counters on one cache line against separate lines (2 million increments each), and 17.9 ms for a first write of 64 MB against 4.0 ms for a second. Timings vary by machine and run and are printed, not asserted; the ratios are the lesson.

**SIMD** instructions process 8 floats at once with AVX2 (16 with AVX-512, 4 with ARM NEON). Compilers vectorise simple loops automatically, at `-O2` in recent GCC releases, when they can prove there is no aliasing (hence `__restrict`) and the loop has a simple trip count; intrinsics such as `_mm256_fmadd_ps` give explicit control where the compiler cannot vectorise, typically for shuffles, deinterleaving of packed RGB, table lookups and saturating arithmetic. Intrinsics for a newer instruction set are confined to functions compiled for it (`__attribute__((target("avx2,fma")))` in GCC and Clang) and called only after a run-time check of the CPU, so that one binary runs everywhere. The laboratory normalises 6.2 million bytes (three 1080p planes) to floats three ways. In the recorded run, the loop with vectorisation disabled took 2.10 ms, the compiler's auto-vectorised version 1.30 ms and explicit AVX2 with fused multiply–add 1.13 ms (other runs on the same machine ranged from 0.8 to 1.5 ms for the two vectorised versions, in either order); all three agree to $4.8\times10^{-7}$. Explicit intrinsics bought nothing here because once vectorised the loop is limited by memory bandwidth: it reads 6.2 MB and writes 24.9 MB of floats, about 31 MB per call, which at about 1 ms is roughly 30 GB/s, near what one core can stream. The real optimisation for pre-processing is therefore not faster arithmetic but less traffic: fuse colour conversion, resize and normalisation into one pass that writes the network's input once, ideally in half precision and on the device that will consume it.

```cpp
// ---- fence C: caches, false sharing and first-touch page faults ----
#include <cstring>

struct Unpadded { std::atomic<std::uint64_t> a{0}, b{0}; };
struct Padded { alignas(64) std::atomic<std::uint64_t> a{0}; alignas(64) std::atomic<std::uint64_t> b{0}; };

template <typename S>
double bump_two_counters(S& s, int iters) {
  auto t0 = std::chrono::steady_clock::now();
  std::thread t1([&] { for (int i = 0; i < iters; ++i) s.a.fetch_add(1, std::memory_order_relaxed); });
  std::thread t2([&] { for (int i = 0; i < iters; ++i) s.b.fetch_add(1, std::memory_order_relaxed); });
  t1.join(); t2.join();
  assert(s.a.load() == std::uint64_t(iters) && s.b.load() == std::uint64_t(iters));
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void test_memory_effects() {
  const int iters = 2'000'000;
  Unpadded u; Padded p;
  const double ms_shared = bump_two_counters(u, iters), ms_padded = bump_two_counters(p, iters);
  std::printf("two threads, %d increments each: counters on one cache line %.1f ms, on separate lines %.1f ms\n",
              iters, ms_shared, ms_padded);
  const int n = 2048;                                     // 2048 x 2048 floats, 16 MB
  std::vector<float> m(std::size_t(n) * n, 1.0f);
  auto t0 = std::chrono::steady_clock::now();
  double s1 = 0; for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) s1 += m[std::size_t(y) * n + x];
  auto t1 = std::chrono::steady_clock::now();
  double s2 = 0; for (int x = 0; x < n; ++x) for (int y = 0; y < n; ++y) s2 += m[std::size_t(y) * n + x];
  auto t2 = std::chrono::steady_clock::now();
  assert(s1 == s2);
  std::printf("sum of a 2048x2048 float image: row order %.1f ms, column order %.1f ms\n",
              std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(t2 - t1).count());
  const std::size_t bytes = std::size_t(64) << 20;        // 64 MB, freshly mapped by the allocator
  std::unique_ptr<char[]> buf(new char[bytes]);
  auto touch = [&](char v) {                                 // write every byte, then read one byte per page
    auto ta = std::chrono::steady_clock::now();
    std::memset(buf.get(), v, bytes);
    long check = 0; for (std::size_t i = 0; i < bytes; i += 4096) check += buf[i];
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
    assert(check == long(v) * long(bytes / 4096));
    return ms;
  };
  const double first = touch(1), second = touch(2);
  std::printf("writing 64 MB: first touch %.1f ms, second touch %.1f ms (prefault or mlockall before real-time work)\n", first, second);
}
```

```cpp
// ---- fence D: SIMD normalisation of a planar uint8 image to float: no vectorisation, auto-vectorised, AVX2 ----
#include <immintrin.h>

__attribute__((optimize("no-tree-vectorize")))
void normalise_novec(const std::uint8_t* src, float* dst, int n, float a, float b) {
  for (int i = 0; i < n; ++i) dst[i] = float(src[i]) * a + b;
}
void normalise_auto(const std::uint8_t* __restrict src, float* __restrict dst, int n, float a, float b) {
  for (int i = 0; i < n; ++i) dst[i] = float(src[i]) * a + b;        // a simple loop the compiler may vectorise
}
__attribute__((target("avx2,fma")))
void normalise_avx2(const std::uint8_t* src, float* dst, int n, float a, float b) {
  const __m256 va = _mm256_set1_ps(a), vb = _mm256_set1_ps(b);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));   // 8 x u8
    const __m256 x = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));                  // widen to 8 x float
    _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(x, va, vb));                             // x * a + b
  }
  for (; i < n; ++i) dst[i] = float(src[i]) * a + b;
}

void test_simd() {
  const int n = 3 * 1920 * 1080;                          // three planes of a 1080p frame
  std::vector<std::uint8_t> img(n);
  for (int i = 0; i < n; ++i) img[i] = std::uint8_t((std::uint32_t(i) * 2654435761u) >> 24);
  const float a = 1.f / (255.f * 0.226f), b = -0.449f / 0.226f;
  std::vector<float> r0(n), r1(n), r2(n);
  auto time_it = [&](auto fn, std::vector<float>& out) {
    double best = 1e9;
    for (int rep = 0; rep < 5; ++rep) {
      auto t0 = std::chrono::steady_clock::now(); fn(img.data(), out.data(), n, a, b);
      best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    return best;
  };
  const double t_novec = time_it(normalise_novec, r0), t_auto = time_it(normalise_auto, r1);
  if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) { std::printf("simd: AVX2/FMA not available, skipped\n"); return; }
  const double t_avx = time_it(normalise_avx2, r2);
  float max_diff = 0.f;
  for (int i = 0; i < n; ++i) max_diff = std::fmax(max_diff, std::fmax(std::fabs(r0[i] - r1[i]), std::fabs(r0[i] - r2[i])));
  assert(max_diff < 1e-5f);
  std::printf("normalise 6.2 M bytes to float (best of 5): no vectorisation %.2f ms, auto-vectorised %.2f ms, AVX2+FMA %.2f ms, max difference %.1e\n",
              t_novec, t_auto, t_avx, (double)max_diff);
}
```

The C++ laboratory ends by running every test; the build compiles all of the chapter's C++ fences as one program, with warnings as errors, and runs it again under ThreadSanitizer.

```cpp
int main() {
  test_ring();
  test_blur();
  test_mpmc();
  test_moves();
  test_memory_effects();
  test_simd();
  std::printf("c++ laboratory passed\n");
  return 0;
}
```

### Rust for systems code

Rust interviews for perception and robotics roles test whether a candidate understands what the compiler guarantees and where the guarantees end. Every value has one **owner**; assigning or passing it **moves** ownership (the source can no longer be used) unless the type is `Copy`; **borrowing** gives references that are either shared and read-only (`&T`, any number) or exclusive and mutable (`&mut T`, exactly one), and the borrow checker proves at compile time that no reference outlives its referent. These rules exclude use-after-free, double free and iterator invalidation in safe code. Thread safety follows from two marker traits: a type is `Send` if it can be moved to another thread and `Sync` if it can be shared between threads by reference; `Rc` (non-atomic reference counting) is neither, `Arc` is both when its contents are, and a data race in safe Rust is a compile-time error. **`unsafe`** blocks allow dereferencing raw pointers, calling foreign functions and implementing `Send` or `Sync` manually; they do not switch off the borrow checker, they mark code whose correctness the programmer must argue, and a sound library keeps the `unsafe` code small and its invariants documented. A lock-free ring buffer in Rust needs the same acquire–release reasoning as in C++ (Rust adopted the C++ memory model) and an `unsafe impl Sync` justified by that reasoning.

**Interoperating with C and C++** goes through the C ABI: Rust functions marked `extern "C"` and `#[no_mangle]` can be called from C, and C functions are declared in `extern "C"` blocks (generated from headers by `bindgen`). Ownership must be explicit at the boundary: a buffer allocated by one side must be freed by the same side, usually through a matching `free` function, and C++ exceptions must not unwind across it. C++ classes cannot be used directly; the `cxx` crate generates safe bindings for a restricted subset. In practice, mixed codebases keep hot kernels and vendor SDKs (CUDA, TensorRT, camera drivers) in C or C++ and write new orchestration, networking and parsing code in Rust, where memory-safety bugs are most often exploited.

```rust
// fragment: an exclusive borrow prevents mutation while a shared view exists (compile-time error if uncommented)
let mut frame = vec![0u8; 1920 * 1080];
let view = &frame[..];          // shared borrow
// frame.clear();               // error[E0502]: cannot borrow `frame` as mutable because it is also borrowed as immutable
println!("{}", view.len());
```

## GPU acceleration

On an embedded GPU or a discrete card, the pipeline should keep data on the device. Typical structure: the camera writes frames into memory the GPU can read without a copy (unified or DMA buffers on Jetson-class systems; pinned host memory on discrete cards, which allows asynchronous transfers); pre-processing runs as GPU kernels (debayering, resize, colour conversion and normalisation fused into one kernel to avoid writing intermediate images); inference runs in an engine; post-processing either runs on the GPU or copies only small results back. **CUDA streams** let transfers of one frame overlap with computation on another; **CUDA graphs** record a fixed sequence of kernel launches and replay it with a single launch, removing per-kernel launch overhead that dominates for small models at high frame rates. Chapter 38 explains the GPU execution model and Chapter 39 kernel writing.

The **roofline model** says whether a kernel is limited by computation or by memory bandwidth: with peak arithmetic $\Pi$ and bandwidth $\beta$, a kernel performing $F$ operations on $B$ bytes attains at most $\min(\Pi,\beta F/B)$. The ratio $F/B$ is its **arithmetic intensity**, and the **ridge point** $\Pi/\beta$ separates the regimes. For an illustrative edge accelerator with 20 TFLOP/s of dense half-precision arithmetic and 200 GB/s of memory bandwidth (ridge point 100 FLOP/byte), a 3 by 3 convolution with 64 input and output channels on a 56 by 56 feature map has intensity 264 and is compute-bound; the same layer with a 1 by 1 kernel has intensity 32 and can reach at most 6.3 TFLOP/s; a depthwise-like 3 by 3 convolution (one channel per group) has intensity 4.5 and is limited to under 1 TFLOP/s. This is why depthwise-separable networks designed to reduce FLOPs often run slower than expected on GPUs, and why operator fusion, which removes memory round trips, is the main optimisation of inference engines.

```python
peak_tflops, bw_gbs = 20.0, 200.0                         # illustrative edge accelerator, dense FP16
ridge = peak_tflops * 1e12 / (bw_gbs * 1e9)
def conv_intensity(h, w, cin, cout, k, bytes_per=2):
    flops = 2 * h * w * cin * cout * k * k
    traffic = bytes_per * (h * w * cin + h * w * cout + cin * cout * k * k)
    return flops / traffic, flops
for name, args in (("3x3 conv 56x56x64->64", (56, 56, 64, 64, 3)), ("1x1 conv 56x56x64->64", (56, 56, 64, 64, 1)),
                   ("depthwise-like 3x3, cin=cout=1 per group", (56, 56, 1, 1, 3))):
    ai, fl = conv_intensity(*args)
    attainable = min(peak_tflops, ai * bw_gbs / 1000)
    print("%-42s intensity %6.1f FLOP/B -> %s-bound, attainable %.1f TFLOP/s" % (name, ai, "compute" if ai > ridge else "memory", attainable))
print("ridge point %.0f FLOP/byte" % ridge)
```

### Embedded GPUs: shared memory, accelerators and graphs

Jetson-class modules differ from a PC with a discrete card in ways that change the design. The CPU, GPU, deep-learning accelerators, ISP and video codecs share one pool of DRAM: the Jetson AGX Orin 64 GB module, for example, has 204.8 GB/s of LPDDR5 bandwidth for everything, two NVDLA deep-learning accelerators beside the GPU, and power modes from 15 to 60 W. There is no PCIe copy between host and device, so "zero copy" is the natural mode (memory allocated as pinned or managed is accessible from both sides), but the bandwidth is shared, so a CPU thread streaming through memory slows the GPU kernels, and the budget must be computed for the whole pipeline (the edge-constraints laboratory below does so for four cameras). Caching differs too: memory that both CPU and GPU access may be mapped uncached on one side, so CPU code that reads a GPU output buffer element by element can be very slow; copying it once into cached memory is faster.

The **deep-learning accelerators** run supported layers (convolutions, pooling, element-wise operations, a subset of activations) at lower power than the GPU, in INT8 or FP16, and TensorRT can build an engine for a DLA core with GPU fallback for unsupported layers. Every fallback is a transition between DLA and GPU with a synchronisation and a memory round trip, so a network that is 95 percent DLA-compatible may run slower on the DLA than on the GPU; the useful pattern is to place a whole, fully supported network (a second detector, a segmentation head) on the DLA and run it concurrently with the GPU's work. NVIDIA's DLA documentation notes that the DLA's share of the module's peak INT8 throughput is larger in the low-power modes, which makes it most valuable exactly when power is constrained.

**CUDA graphs** capture a sequence of kernel launches and memory operations once and replay it with a single launch. Launch overhead is a few microseconds of CPU time per kernel; the laboratory's illustrative model, with 5 µs per launch against 0.3 µs per kernel when replayed in a graph, shows that for 200 small kernels totalling 2 ms of GPU work, individual launches add 33 percent overhead and a graph 2.9 percent, while for 20 larger kernels the difference is small (4.8 against 0.3 percent). Graphs are static: kernel parameters, grid sizes and memory addresses are fixed at capture. Dynamic shapes are handled by capturing one graph per shape bucket (batch sizes 1, 2, 4, 8, or a few input resolutions) and padding inputs to the bucket, or by updating a graph's node parameters before replay when only pointers or scalars change; memory used inside a graph must stay allocated at the same addresses, which is another reason to preallocate.

### Pre- and post-processing kernels

The network is often not the slowest part of a pipeline: decoding, colour conversion, resizing and normalisation before it, and box decoding and non-maximum suppression after it, can take as long when written naively. **Fused pre-processing** computes each output element of the network's input tensor directly from the camera's NV12 or Bayer frame: one thread per output pixel computes its source coordinates for the resize, reads the needed luma and chroma samples, converts to RGB, normalises, and writes the planar half-precision value, so the frame is read once and the tensor written once. The kernel below shows the structure; it is not compiled by this book's checker, which has no CUDA toolchain, and its arithmetic is the same as in the CPU laboratory above.

```cpp
// fragment: a fused NV12 -> resized, normalised, planar FP16 tensor kernel (CUDA; not compiled here)
__global__ void preprocess_nv12(const uint8_t* y, const uint8_t* uv, int src_w, int src_h, int pitch,
                                __half* out, int dst_w, int dst_h, float3 mean, float3 inv_std) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x, yo = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dst_w || yo >= dst_h) return;
  const float sx = (x + 0.5f) * src_w / dst_w - 0.5f, sy = (yo + 0.5f) * src_h / dst_h - 0.5f;  // pixel-centre convention
  const int ix = min(max(int(sx + 0.5f), 0), src_w - 1), iy = min(max(int(sy + 0.5f), 0), src_h - 1);  // nearest, for brevity
  const float Y = y[iy * pitch + ix], U = uv[(iy / 2) * pitch + (ix & ~1)] - 128.f, V = uv[(iy / 2) * pitch + (ix & ~1) + 1] - 128.f;
  const float r = Y + 1.402f * V, g = Y - 0.344f * U - 0.714f * V, b = Y + 1.772f * U;   // BT.601 full range
  const int plane = dst_w * dst_h, i = yo * dst_w + x;                                     // coalesced writes along x
  out[i] = __float2half((r / 255.f - mean.x) * inv_std.x);
  out[plane + i] = __float2half((g / 255.f - mean.y) * inv_std.y);
  out[2 * plane + i] = __float2half((b / 255.f - mean.z) * inv_std.z);
}
```

Two details in it are the source of many silent accuracy losses: the **pixel-centre convention** of the resize (the `+0.5` and `-0.5`, which must match the resize used in training, a mismatch shifting every coordinate by half a pixel), and the **colour matrix and range** (BT.601 or BT.709, full or limited range), which must match the camera's encoding; both are invisible in a visual check and show up only as a drop in accuracy against the reference pipeline.

**Non-maximum suppression** is sequential in its definition: keep the highest-scoring box, remove those that overlap it by more than a threshold, repeat. GPU implementations split it into a parallel part and a cheap sequential part. Boxes are sorted by score; one thread block per row computes a bit mask of the later boxes it suppresses. Two boxes overlap enough for suppression if their intersection area divided by their union area, called **intersection over union** (IoU), exceeds the threshold. These comparisons account for the $O(n^2)$ work and can be evaluated in parallel. A single thread then scans the boxes in order, keeping a box if no kept box has suppressed it and OR-ing its mask into a running "removed" mask, which is $O(n^2/64)$ word operations when rows contain 64-bit words. Tied scores keep their original input order in both laboratory implementations. The laboratory implements the textbook greedy loop and the bit-mask formulation and checks that they keep the same 77 boxes out of 296. **Class-aware** suppression, which suppresses only boxes of the same class, can be run as one class-agnostic pass by offsetting each box's coordinates by its class index times a constant larger than the image, so boxes of different classes never overlap; on three random classes the laboratory checks that this keeps exactly the boxes of a per-class loop (143). TensorRT and the major detection libraries provide such kernels (and plugins that fuse box decoding with NMS), so the engineering decision is usually where the post-processing runs and whether its output must return to the CPU, not how to write it.

```python
def iou_matrix(b):
    x1, y1, x2, y2 = b.T; area = (x2 - x1) * (y2 - y1)
    xx1 = np.maximum(x1[:, None], x1[None]); yy1 = np.maximum(y1[:, None], y1[None])
    xx2 = np.minimum(x2[:, None], x2[None]); yy2 = np.minimum(y2[:, None], y2[None])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    return inter / (area[:, None] + area[None] - inter)
def nms_greedy(b, s, thr):
    order = list(np.argsort(-s, kind="stable")); keep = []
    while order:
        i = order.pop(0); keep.append(i)
        order = [j for j in order if iou_matrix(b[[i, j]])[0, 1] <= thr]
    return keep
def nms_bitmask(b, s, thr):
    order = np.argsort(-s, kind="stable"); bs = b[order]; n = len(b)
    mask = np.triu(iou_matrix(bs) > thr, 1)                                    # parallel part: one row per box
    removed = np.zeros(n, bool); keep = []
    for i in range(n):                                                         # sequential part: a scan over bit rows
        if removed[i]: continue
        keep.append(order[i]); removed |= mask[i]
    return keep
empty_boxes, empty_scores = np.empty((0, 4)), np.empty(0)
assert nms_greedy(empty_boxes, empty_scores, 0.5) == []
assert nms_bitmask(empty_boxes, empty_scores, 0.5) == []
tie_boxes = np.array([[0, 0, 2, 2], [0, 0, 2, 2], [5, 5, 7, 7]])
tie_scores = np.array([0.8, 0.8, 0.8])
assert nms_greedy(tie_boxes, tie_scores, 0.5) == [0, 2]
assert nms_bitmask(tie_boxes, tie_scores, 0.5) == [0, 2]
rn = np.random.default_rng(1564)
centres = rn.uniform(0, 600, (30, 2)); boxes = []
for c in centres:
    for _ in range(rn.integers(5, 15)):
        cc = c + rn.normal(0, 6, 2); wh = rn.uniform(40, 80, 2) * rn.uniform(0.9, 1.1); boxes.append(np.r_[cc - wh / 2, cc + wh / 2])
boxes = np.array(boxes); scores = rn.random(len(boxes))
k1, k2 = nms_greedy(boxes, scores, 0.5), nms_bitmask(boxes, scores, 0.5)
print("NMS on %d boxes: greedy keeps %d, bitmask keeps %d, identical %s" % (len(boxes), len(k1), len(k2), sorted(k1) == sorted(k2)))
cls = rn.integers(0, 3, len(boxes))
k3 = nms_bitmask(boxes + (cls * 10_000.0)[:, None], scores, 0.5)              # class-aware NMS by offsetting boxes per class
k4 = [int(np.flatnonzero(cls == c)[j]) for c in range(3) for j in nms_bitmask(boxes[cls == c], scores[cls == c], 0.5)]
print("class-aware NMS, 3 random classes: offset trick keeps %d, per-class loop keeps %d, identical %s" % (len(k3), len(k4), sorted(k3) == sorted(k4)))
```

### Streams, the timeline, and a profiling walk-through

A CUDA **stream** is an ordered queue of device operations. A device with copy engines that support concurrent transfer and computation can overlap work scheduled in different streams. Host memory used for that overlap must be **pinned**, meaning the operating system will keep its pages resident. A copy involving pageable memory may use an internal staging buffer and block the host. Check the device's copy-engine capability and inspect the stream timeline before assuming overlap. [NVIDIA CUDA C++ Programming Guide, Overlap of Data Transfer and Kernel Execution](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-c-programming-guide/index.html#overlap-of-data-transfer-and-kernel-execution) With one stream, frame $i+1$'s upload waits for frame $i$'s download, so the period is the sum of the three stages; with two or three streams and double buffering, frame $i+1$ uploads while frame $i$ computes, and the period is the slowest stage. The laboratory models frames arriving every 10 ms with a 3 ms upload, 8 ms of compute and a 1 ms download. On one stream the pipeline's capacity is 83 frames per second, below the 100 arriving, so latency grows from 111 ms over the first 100 frames to 1.9 s over the last 100; with overlapped streams it sustains 100 frames per second at a constant 12.0 ms per frame. Overlap changes throughput, not the latency of an individual frame, which is still the sum of its stages.

This is what to look for in a profiler. **Nsight Systems** shows, per CPU thread and per GPU stream, the CUDA API calls, kernels, copies and synchronisations on one time axis. A typical first trace of a vision pipeline shows four patterns, and each has a standard fix. *Gaps between kernels* while the CPU is busy launching mean launch-bound execution: fuse kernels or use CUDA graphs. *Copies and kernels never overlapping*, with copies marked as pageable, mean missing pinned memory or a single stream: pin the buffers and give each pipeline stage a stream with events between them. *Long `cudaStreamSynchronize` or `cudaDeviceSynchronize` calls on the CPU thread*, often followed by small device-to-host copies, mean the CPU waits for the GPU every frame, for example to read a detection count: move the dependent post-processing to the GPU, or read results one frame late. *A periodic long frame* aligned with another process's activity (the video encoder, the display compositor, a logging thread flushing to disk) means contention, found by enabling the trace for all processes or correlating with `perf sched`. Only after the timeline is dense does kernel-level optimisation pay, and then **Nsight Compute** places each kernel on the roofline and reports achieved memory bandwidth, occupancy, and the stall reasons of its warps. The order matters: optimising a kernel that is 10 percent of a timeline that is 50 percent idle cannot help much.

```python
def pipeline(n_frames, h2d, comp, d2h, overlap, period=10.0):
    # three engines (copy-in, compute, copy-out); with overlap, frame i+1's copy runs during frame i's compute
    t_in = t_c = t_out = 0.0; lat = []
    for i in range(n_frames):
        arrive = i * period
        if overlap:
            s_in = max(t_in, arrive); t_in = s_in + h2d
            s_c = max(t_c, t_in); t_c = s_c + comp
            s_o = max(t_out, t_c); t_out = s_o + d2h
        else:
            s_in = max(t_out, arrive); t_in = s_in + h2d; t_c = t_in + comp; t_out = t_c + d2h
        lat.append(t_out - arrive)
    return n_frames / t_out * 1000, np.mean(lat[:100]), np.mean(lat[-100:])
for ov in (False, True):
    fps, lat0, lat1 = pipeline(1000, 3.0, 8.0, 1.0, ov)
    print("frames every 10 ms; copy 3, compute 8, copy back 1 ms; %-19s throughput %.0f frames/s, latency first 100 frames %.1f ms, last 100 %.1f ms"
          % ("overlapped streams:" if ov else "one stream:", fps, lat0, lat1))
for kernels in (20, 200):
    for launch_us, label in ((5.0, "individual launches"), (0.3, "CUDA graph replay")):
        compute_us = 2000.0
        print("%3d kernels, %4.0f us of GPU work: %-19s overhead %.1f%% (CPU-bound if launch cost exceeds kernel time)"
              % (kernels, compute_us, label, 100 * kernels * launch_us / (kernels * launch_us + compute_us)))
```

## Inference engines and quantisation

**TensorRT** compiles a trained network (usually exported to ONNX) into an engine optimised for a specific GPU: it fuses layers (convolution, bias and activation into one kernel), selects the fastest kernel for each layer by timing candidates on the device ("tactics"), chooses memory layouts, and runs in reduced precision (FP16, INT8, and on recent hardware FP8 or INT4 for some layers). Engines are specific to the GPU model and TensorRT version, so they are built on or for the target device and versioned with it. Practical issues include operators that the ONNX exporter or TensorRT does not support (handled by rewriting the model or writing plugins), dynamic input shapes (which need optimisation profiles specifying ranges), numerical differences between the engine and the training framework (which must be measured on a validation set, not assumed), and engine build time. Alternatives include ONNX Runtime with execution providers, TVM, OpenVINO for Intel hardware, and vendor toolchains for neural processing units.

**INT8 quantisation** maps real values to 8-bit integers with a scale per tensor or per channel, $x\approx s\cdot\mathrm{round}(x/s)$ clipped to $[-127,127]$. Weights are well behaved; activations need **calibration** on representative data to choose the clipping range. Clipping at the maximum observed value wastes resolution on rare outliers; clipping lower saturates them. In the laboratory, an activation that is Gaussian except for 0.1 percent heavy-tailed outliers has a maximum of 27.8; clipping there gives a mean squared error of $4.0\times10^{-3}$ on the bulk of values, while clipping at the 99.99th percentile (8.7) reduces it tenfold to $4.0\times10^{-4}$ and at the 99.9th percentile (3.4) to $9.7\times10^{-5}$, at the price of a larger total error because the outliers are saturated. Which choice is right depends on whether the outliers carry information; TensorRT's entropy calibrator chooses the threshold that minimises the divergence between the original and quantised distributions, and the decision is validated by task accuracy on held-out data. When post-training quantisation loses too much accuracy, **quantisation-aware training** simulates rounding during fine-tuning (Chapter 45).

```python
acts = np.concatenate([rng.normal(0, 1, 200_000), rng.standard_t(3, 200) * 4])
bulk = np.abs(acts) < 4
def quant_err(x, clip, bits=8):
    q = 2 ** (bits - 1) - 1; s = clip / q
    e = (x - np.clip(np.round(x / s), -q, q) * s) ** 2
    return e.mean(), e[bulk].mean()
for name, clip in (("max", np.abs(acts).max()), ("99.99th pct", np.percentile(np.abs(acts), 99.99)),
                   ("99.9th pct", np.percentile(np.abs(acts), 99.9))):
    tot, blk = quant_err(acts, clip)
    print("int8 clip by %-12s range %6.2f: MSE all %.2e, MSE on the bulk |x|<4 %.2e" % (name, clip, tot, blk))
```

Numerics also matter for accumulation. Half precision has a 10-bit mantissa, so adding a small value to a large running sum can have no effect: in the laboratory, summing 20,000 values of 0.001 in a half-precision accumulator stops at 4.0, because at 4 the spacing between representable numbers (about 0.004) exceeds twice the increment, whereas a single-precision accumulator gives 20.008. Inference kernels accumulate in higher precision for this reason, and custom kernels must too.

```python
vals = np.full(100_000, 1e-3, dtype=np.float16)
acc16 = np.float16(0)
for v in vals[:20000]: acc16 = np.float16(acc16 + v)
print("sum of 20,000 x 0.001: fp16 accumulator %.3f, fp32 accumulator %.3f (exact 20.000)"
      % (float(acc16), float(vals[:20000].astype(np.float32).sum())))
```

### TensorRT in depth: explicit quantisation, precision, plugins and shapes

**Building an engine** has two phases. The builder parses the network (from ONNX), applies graph optimisations (constant folding, layer fusion such as convolution with bias, batch normalisation and activation, elimination of transposes and copies), and then, for each layer or fused group, times the candidate kernel implementations ("tactics") on the actual device and picks the fastest that satisfies the precision rules. Timing every tactic makes builds slow, minutes for large networks, so the **timing cache** records the measured times by layer signature and device and can be serialised and reused across builds, which makes rebuilds deterministic as well as fast (without it, timing noise can select different tactics on different builds, giving engines with slightly different numerics). The serialised **engine** is specific to the GPU architecture and TensorRT version. At run time an execution context binds input and output buffers and enqueues the engine on a stream.

**Dynamic shapes** are declared with optimisation profiles that give, per input, a minimum, an optimum and a maximum shape; the builder selects tactics for the optimum and guarantees correctness over the range, so an engine built for batch 1 to 16 with optimum 8 may be slower at batch 1 than an engine built for batch 1. Several profiles can be built into one engine and selected per context, which is how one engine serves a fixed-resolution camera path and a variable-batch server path. **Refitting** replaces weights without rebuilding: an engine built as refittable (and, since TensorRT 10, optionally *weight-stripped*, shipped without weights and refitted on the device from the original model) lets a model be updated in the field without a slow build on the target, at some cost in optimisation for certain layer patterns according to the release notes.

**Precision** is where TensorRT's interface has changed most in recent versions. In the older *weakly typed* mode, builder flags permitted FP16 or INT8 and the builder chose each layer's precision for speed, using an **implicit quantisation** workflow in which INT8 scales came from a calibrator (`IInt8EntropyCalibrator2` and others) run on sample data at build time. TensorRT 10 deprecated implicit quantisation and weak typing in favour of **explicit quantisation**: the network itself contains QuantizeLinear and DequantizeLinear (Q/DQ) operators with their scales, inserted by a quantisation toolkit (NVIDIA's TensorRT Model Optimizer, or PyTorch's quantisation tools) before export, and the network is *strongly typed*, so every tensor's type is determined by the graph rather than chosen by the builder. TensorRT 11 removed the calibrator interfaces and the precision flags and treats all networks as strongly typed, according to its migration guide. The consequence for engineers is that quantisation decisions (which layers, what scales, per-tensor or per-channel) are made and validated in the training framework, where they can be fine-tuned by quantisation-aware training, and the engine executes exactly those decisions. TensorRT then **propagates and fuses** Q/DQ pairs: a DequantizeLinear on a convolution's input and weights followed by a QuantizeLinear on its output becomes a single INT8 convolution with the scales folded into its epilogue, so placement matters; a Q/DQ pair at a point where TensorRT cannot fuse it leaves a real quantise–dequantise round trip that costs time and accuracy, which is why the initial explicitly quantised engine is sometimes slower than the implicit one until Q/DQ placement follows the toolkit's recommended patterns.

**Calibration algorithms** choose the clipping threshold $c$ of each activation tensor from sample data. *Max* uses the largest observed magnitude. *Percentile* uses a high percentile. *MSE* minimises the mean squared quantisation error over $c$. *Entropy* (the algorithm described by Migacz, 2017, and used in TensorRT's entropy calibrator) builds a histogram of magnitudes with 2,048 bins and, for each candidate threshold, compares the reference distribution clipped at that threshold (outliers added to the last bin) with the same slice of the histogram quantised into 128 levels, choosing the threshold that minimises the Kullback–Leibler divergence between them; clipping is penalised because the clipped outlier mass appears in the reference but not in the quantised candidate. The laboratory applies all five to activation magnitudes that are Gaussian except for 0.1 percent heavy-tailed outliers. The thresholds are 25.22 (max), 9.24 (99.99th percentile), 3.50 (99.9th percentile), 7.88 (entropy) and 14.78 (MSE-optimal), with mean squared errors of $3.28\times10^{-3}$, $3.36\times10^{-3}$, $1.38\times10^{-2}$, $4.50\times10^{-3}$ and $1.71\times10^{-3}$. Each criterion is optimal for its own objective; none of them is the task metric, so the final choice is made by accuracy on held-out data, per layer where it matters.

**Layer sensitivity and mixed precision.** Networks are rarely equally sensitive in every layer, so a standard procedure quantises one layer at a time, measures the effect on the output (or on task accuracy), and keeps the most sensitive layers in higher precision. The laboratory applies 4-bit weight quantisation to each layer of a four-layer network in turn, where the third layer has four output channels with 25 times larger weights. With per-tensor scales, that layer is by far the most sensitive (relative output error 0.382 against 0.128 to 0.189 for the others), because its large channels set the scale and the other channels are quantised to a few levels; with per-channel scales, the sensitivities become similar (0.106 to 0.128), showing that per-channel scaling, not higher precision, is the fix for that kind of sensitivity. Assigning precision greedily from the least sensitive layer, with the rest in INT8, the output error grows from 0.013 (all INT8) to 0.106, 0.157, 0.224 and 0.252 as one to four layers move to INT4; the curve, measured with task accuracy rather than output error, is what a deployment decision is read from. Interactions between layers make one-at-a-time sensitivity an approximation, which is why the final assignment is always validated as a whole.

**Debugging accuracy loss** proceeds layer by layer. Polygraphy, NVIDIA's debugging tool, can run the same ONNX model in ONNX Runtime and in TensorRT with every intermediate tensor marked as an output, and compare them with tolerances; the first layer where the difference jumps is the culprit, typically a layer whose INT8 range is badly calibrated, an FP16 overflow in a normalisation or attention softmax, or an operator whose TensorRT implementation differs from the framework's (resize modes and coordinate conventions are a classic). The fixes are to change that layer's precision constraint (keeping it in FP32 or FP16), to fix its scales, or to rewrite the operator. **Plugins** implement layers TensorRT does not support: since TensorRT 10 the `IPluginV3` interface, with separate capability interfaces for build-time properties (output shapes and types, supported formats) and run-time execution, replaces the deprecated `IPluginV2` family. A plugin must declare which formats and precisions it supports, so that the builder can avoid conversions around it, and it participates in tactic timing; a slow or format-restricted plugin breaks fusion around it.

```python
rcal = np.random.default_rng(1562)
acts_mag = np.abs(np.concatenate([rcal.normal(0, 1, 200_000), rcal.standard_t(3, 200) * 4]))    # activation magnitudes
def qerr(x, clip, bits=8):
    q = 2 ** (bits - 1) - 1; s = clip / q
    return ((x - np.clip(np.round(x / s), -q, q) * s) ** 2).mean()
def entropy_threshold(x, bins=2048, levels=128):
    hist, edges = np.histogram(x, bins=bins, range=(0, x.max()))
    best, best_kl = None, np.inf
    for i in range(levels, bins + 1, 16):
        ref = hist[:i].astype(float)
        p = ref.copy(); p[i - 1] += hist[i:].sum()                                   # reference: outliers clipped into the last bin
        # candidate: the unclipped slice quantised into `levels` bins, expanded back over its non-zero bins
        chunks = np.array_split(np.arange(i), levels); qd = np.zeros(i)
        for c in chunks:
            nz = ref[c] > 0
            if nz.any(): qd[c[nz]] = ref[c].sum() / nz.sum()
        pn, qn = p / p.sum(), qd / qd.sum(); m = pn > 0
        kl = np.sum(pn[m] * np.log(pn[m] / np.maximum(qn[m], 1e-12)))
        if kl < best_kl: best_kl, best = kl, edges[i]
    return best
cands = {"max": acts_mag.max(), "99.99th pct": np.percentile(acts_mag, 99.99), "99.9th pct": np.percentile(acts_mag, 99.9),
         "entropy (KL)": entropy_threshold(acts_mag)}
grid = np.linspace(1, acts_mag.max(), 400); cands["MSE-optimal"] = grid[np.argmin([qerr(acts_mag, c) for c in grid])]
for name, c in cands.items():
    print("calibrator %-12s threshold %6.2f, int8 MSE %.2e" % (name, c, qerr(acts_mag, c)))
rs_ = np.random.default_rng(1563)
widths = [64, 256, 256, 256, 10]
Ws = [rs_.normal(0, 1 / math.sqrt(a), (a, b)) for a, b in zip(widths[:-1], widths[1:])]
Ws[2][:, :4] *= 25                                                      # one layer with a few large-weight output channels
Xc = rs_.normal(size=(2000, 64))
def forward(Wl):
    h = Xc
    for i, Wm in enumerate(Wl):
        h = h @ Wm
        if i < len(Wl) - 1: h = np.maximum(h, 0)
    return h
ref_out = forward(Ws)
def fq(Wm, bits, per_channel):
    q = 2 ** (bits - 1) - 1
    s = (np.abs(Wm).max(0, keepdims=True) if per_channel else np.abs(Wm).max()) / q
    return np.clip(np.round(Wm / s), -q, q) * s
def rel_err(out): return np.linalg.norm(out - ref_out) / np.linalg.norm(ref_out)
for pc in (False, True):
    sens = [rel_err(forward([fq(Wm, 4, pc) if j == i else Wm for j, Wm in enumerate(Ws)])) for i in range(4)]
    print("INT4 one layer at a time (%s scales): output error per layer %s" % ("per-channel" if pc else "per-tensor", np.round(sens, 4)))
order = np.argsort(sens)
for k in range(5):
    chosen = set(order[:k]); Wl = [fq(Wm, 4, True) if i in chosen else fq(Wm, 8, True) for i, Wm in enumerate(Ws)]
    print("  %d least-sensitive layers in INT4, rest INT8: output error %.4f" % (k, rel_err(forward(Wl))))
```

## Batching, scheduling and edge constraints

Batching amortises fixed per-call overhead and improves GPU utilisation, but adds latency: waiting to fill a batch and processing a larger one. With 4 ms of fixed overhead and 1.5 ms per item, batch sizes of 1, 4 and 16 give 182, 400 and 571 items per second, with average waits to fill the batch, at 120 arrivals per second, of 0, 12.5 and 62.5 ms. Real-time single-stream systems usually run with batch size one (or batch across cameras captured simultaneously); servers serving many streams use dynamic batching with a maximum wait.

```python
overhead_ms, per_item_ms = 4.0, 1.5
for b in (1, 4, 16):
    service = overhead_ms + per_item_ms * b
    print("batch %2d: service %5.1f ms, throughput %5.0f items/s, added wait to fill batch at 120 items/s %5.1f ms"
          % (b, service, 1000 * b / service, 1000 * (b - 1) / 120 / 2))
```

Edge devices add **power and thermal limits**: a module may offer power modes from 7 to 60 watts, and sustained load can trigger thermal throttling that reduces clock speeds and raises latency after minutes of operation, so benchmarks must run long enough under the deployment enclosure's thermal conditions. **Shared resources**: the GPU, memory bandwidth and CPU are shared with other processes (video encoding, networking, control), so latency is measured under realistic concurrent load. **Heterogeneous accelerators**: deep-learning accelerators and video codecs on the same chip can offload work from the GPU. **Updates**: models and software are deployed over the air with versioning, staged rollout and rollback (Chapter 87).

**Thermal behaviour, quantified.** A module's temperature follows, to first order, a thermal RC circuit: $\tau\thinspace dT/dt=T_\text{amb}+PR_\text{th}-T$, with thermal resistance $R_\text{th}$ from die to ambient (set by the heat sink and enclosure) and a time constant $\tau$ of minutes. Its steady state is $T_\text{amb}+PR_\text{th}$; if that exceeds the throttling limit, the firmware lowers clocks until it does not, and since dynamic power scales roughly with frequency times voltage squared, and voltage with frequency, power falls roughly with the square of the clock in this simplified model. The laboratory uses $R_\text{th}=1.6$ °C/W, $\tau=120$ s, a 35 °C enclosure and a 95 °C limit. At a sustained 30 W the module settles at 83 °C, below the limit, and inference stays at 20.0 ms; at 45 W the steady state would be 107 °C, so within ten minutes the clock is throttled to about 91 percent and inference takes 22.0 ms, a 10 percent slowdown that a one-minute benchmark (63 °C, still 20.0 ms) never shows. The numbers are illustrative; the method, measuring for longer than several time constants in the real enclosure at the real ambient temperature, is not.

**Memory bandwidth, budgeted.** On a shared-memory module every stage's traffic adds up. Four 1080p cameras at 60 frames per second in NV12 (1.5 bytes per pixel) write 746 MB/s into memory; reading them once for pre-processing, writing a 640 by 384 planar FP16 input per camera and reading it once in the network's first layer brings the total to 2.20 GB/s before the network's own activations and weights, the encoder, the display and the CPU are counted. Against 204.8 GB/s this is small, but networks at batch 1 are often bandwidth-bound (their weights are read for every frame), and two extra copies of each frame, or a CPU thread converting colour spaces, can matter more than a faster kernel. The bandwidth budget belongs in the design document beside the latency budget.

**Tracking and post-processing** after detection (Kalman prediction, association by the Hungarian algorithm or a greedy matcher, the low-score second stage of ByteTrack, and re-identification embeddings) is developed in Chapter 154. Its cost in a real-time system is usually small (association of tens of objects takes microseconds) except for re-identification, which runs a second network per detection and should be batched across detections and run only for tracks that need it (new or recently lost), and its latency effect is the delay between a detection and a confirmed track, which the track-confirmation rule (for example, three consecutive matches) sets.

```python
def thermal(power_w, minutes=20, r_th=1.6, tau_s=120.0, t_amb=35.0, t_max=95.0, base_ms=20.0):
    T = t_amb; clock = 1.0; out = []
    for s in range(minutes * 60):
        p = power_w * clock ** 2                                              # power falls roughly with clock and voltage
        T += (t_amb + p * r_th * 1.0 - T) / tau_s
        if T > t_max: clock = max(0.5, clock - 0.01)
        elif T < t_max - 3 and clock < 1.0: clock = min(1.0, clock + 0.005)
        out.append((T, base_ms / clock))
    return np.array(out)
for pw in (30.0, 45.0):
    th = thermal(pw)
    print("sustained %.0f W in a 35 C enclosure: temperature after 1 / 10 / 20 min %.0f / %.0f / %.0f C, inference latency %.1f / %.1f / %.1f ms"
          % (pw, th[59, 0], th[599, 0], th[-1, 0], th[59, 1], th[599, 1], th[-1, 1]))
cam_bytes = 1920 * 1080 * 1.5 * 60 * 4                                        # four NV12 1080p60 streams
print("4 x 1080p60 NV12 capture writes %.0f MB/s; with one read for preprocessing, one RGB-planar write at 640x384 fp16 and one read by inference: %.2f GB/s"
      % (cam_bytes / 1e6, (2 * cam_bytes + 2 * (640 * 384 * 3 * 2 * 60 * 4)) / 1e9))
```

### Practice with a frame dropped before inference

A tracker receives frames at 60 per second, roughly one every 16.7 ms. The device sometimes takes 24 ms to process a frame. If every arriving frame waits in an unbounded queue, even a short overload can make the displayed prediction stale. For a live preview, compare keeping only the newest unprocessed frame with reducing image resolution to stay under budget. Record the capture time of each displayed result and the count of frames dropped before inference. A low model-runtime median alone cannot tell you whether the on-screen result tracks the current scene. If a downstream tracker assumes equally spaced samples, pass the actual capture-time interval when it receives a frame after a drop.

### Trace a busy GPU with one pending frame

The camera captures at 0, 10, 20, 30 and 40 ms. A frame can wait in one pending slot. A new capture replaces any frame still waiting there. Once the worker takes a frame, it owns that capture buffer through 1 ms of host preparation and 20 ms of GPU processing. The GPU reads the capture buffer through the end of those 20 ms. Then the host needs 3 ms to publish the prediction and holds the worker slot until publishing is done. Within this model the stages for distinct frames do not overlap. Which frames reach the tracker, how old are they when published, and when can the driver take the buffers back?

**Worked answer.** Frame 0 starts immediately and finishes at $1+20+3=24$ ms. Frame 10 waits, but frame 20 replaces it and is ready when the worker becomes free. Frame 20 starts at 24 ms and finishes at 48 ms. While it runs, frame 40 replaces frame 30. The final frame starts at 48 ms and finishes at 72 ms. The delivered capture times are 0, 20 and 40 ms, with ages $24-0=24$, $48-20=28$ and $72-40=32$ ms. Two of five arrivals are dropped. The delivered frames finish 24 ms apart, or about 41.7 frames per second while busy. Give the tracker the 20 ms capture interval between delivered observations, even though completions are 24 ms apart.

The capture buffer for an active frame may be released when the GPU finishes reading it, at 21, 45 or 69 ms in this trace, assuming publishing uses a separate output buffer. Wait for a device completion event. Submitting GPU work on the host establishes intent to read, and releasing on submission could let a driver overwrite the image while a kernel is still using it. The dropped pending frames have never been submitted, so their buffers may be released when those frames are replaced. The one pending slot is an application queue bound. The camera and in-flight work still need enough distinct buffers to respect their own lifetimes.

```python
captures = [0, 10, 20, 30, 40]
worker_time = 1 + 20 + 3
free_at = 0
next_capture = 0
published, dropped = [], []
while next_capture < len(captures):
    start = max(free_at, captures[next_capture])
    while next_capture + 1 < len(captures) and captures[next_capture + 1] <= start:
        dropped.append(captures[next_capture])
        next_capture += 1
    capture = captures[next_capture]
    free_at = start + worker_time
    published.append((capture, start + 1 + 20, free_at))
    next_capture += 1
assert published == [(0, 21, 24), (20, 45, 48), (40, 69, 72)]
assert dropped == [10, 30]
assert [finish - capture for capture, _, finish in published] == [24, 28, 32]
```

## Tooling, profiling and containers

Optimise with measurements, not intuition. **CPU profiling**: `perf` and flame graphs show where time goes; **GPU profiling**: NVIDIA Nsight Systems shows the timeline of CPU threads, CUDA API calls, kernels and transfers (gaps between kernels and serialised copies are the usual findings), and Nsight Compute analyses individual kernels against the roofline. **Debugging**: gdb or lldb, core dumps, and sanitizers; for GPU code, compute-sanitizer finds out-of-bounds accesses and races. **Instrumentation**: per-stage timestamps logged with each frame allow latency distributions to be computed in production. **Version control**: small commits with tests, code review, and reproducible builds. **Containers**: Docker images pin the operating system, libraries and toolchains; the NVIDIA Container Toolkit exposes GPUs inside containers; for Jetson, images must match the device's JetPack and driver versions; multi-stage builds keep deployment images small; and cross-compilation or emulated builds produce binaries for ARM targets from x86 build servers.

Testing real-time vision code combines **unit tests** of kernels against reference implementations (as the laboratory does for the blur), **golden-image tests** on recorded inputs with tolerances, **latency regression tests** on the target hardware in continuous integration, **replay** of recorded camera data through the full pipeline, and **soak tests** that run for hours to expose leaks, thermal effects and rare races.

## Real-time view synthesis and telepresence

Immersive telepresence systems capture a person with several cameras, reconstruct a three-dimensional representation, transmit it, and render it for the viewer's eye positions on a light-field or stereo display, all within a latency that keeps conversation natural. This combines nearly everything in this chapter and in Chapter 157: synchronised multi-camera capture, real-time depth or volumetric reconstruction, neural view synthesis that must run at display rate, compression to fit network bandwidth, and rendering that tracks the viewer's head with minimal latency. Research directions include reducing the number of cameras with learned priors, transmitting compact representations (features, Gaussians or depth plus colour) instead of video, and robustness to lighting, occlusion and unusual appearance. The engineering constraints (latency budgets per stage, synchronisation, bandwidth, GPU time per frame) decide which research ideas can ship.

## Worked design: a 60 fps multi-camera person tracker on an embedded GPU

**Requirements.** Four 1080p global-shutter cameras at 60 fps, detection and 2D pose of up to 10 people, 3D fusion, output to a robot controller within 50 ms at the 99th percentile, on a 30-watt embedded module.

**Budget.** Exposure and readout 5 ms; capture into GPU-accessible buffers 3 ms; pre-processing (fused resize and normalise) 2 ms; batched detection and pose for four images 18 ms (INT8 TensorRT engine at 640 by 384 per camera); post-processing and tracking 3 ms; 3D fusion and triangulation 2 ms; output 1 ms; total about 34 ms, leaving margin for jitter and thermal effects.

**Architecture.** Hardware-triggered cameras; a capture thread per camera writing into ring buffers of DMA buffers; a GPU worker that takes the latest synchronised set of four frames, runs pre-processing and inference in one CUDA graph on one stream while the next set is captured; a CPU thread for tracking and fusion; lock-free queues with latest-frame semantics between stages; per-stage timestamps in every message.

**Validation.** Accuracy of the INT8 engine against the FP32 model on recorded data; latency distributions under thermal soak in the enclosure; behaviour when a camera drops out (fusion continues with three views, with the health status reported); and a replay suite in continuous integration.

## Interview questions with model answers

**"Your pipeline's latency grows over time. Why?"** A stage is slower than the input rate and frames accumulate in an unbounded queue. Bound the queue, drop old frames (or always take the latest), and speed up or parallelise the slow stage; measure per-stage time to find it.

**"Why can't you just use the timestamp when the frame arrives?"** Arrival time includes variable transfer and buffering delays; fusion with other sensors and motion compensation need the exposure time in a shared clock. Use driver or hardware timestamps and synchronise clocks.

**"Why might a network with fewer FLOPs run slower on a GPU?"** Its layers (depthwise or pointwise convolutions, many small operations) have low arithmetic intensity and are memory-bound, and launch overhead dominates for small kernels. Fusion and architectures with higher intensity can be faster despite more FLOPs.

**"How do you choose INT8 calibration?"** Calibrate on representative data, compare max, percentile and entropy calibrators by task accuracy on a validation set, use per-channel weight scales, keep sensitive layers in FP16 if needed, and fall back to quantisation-aware training when post-training quantisation loses too much.

**"Explain acquire–release ordering in a ring buffer."** The producer writes the element and then stores the tail index with release ordering; the consumer loads the tail with acquire ordering before reading the element. Release–acquire guarantees the consumer sees the element's contents written before the index was published.

**"How do you profile a GPU pipeline?"** Nsight Systems for the timeline (gaps, serialised transfers, CPU stalls, launch overhead), Nsight Compute for individual kernels against the roofline, per-stage timestamps in production, and comparisons under realistic load and thermal conditions.

## Hard interview questions with worked answers

**Q1 (jitter). "Average latency is 30 ms but every few seconds a frame takes 120 ms. Find the cause."** Candidates: garbage collection or allocation in the loop (allocate up front), a lower-priority thread holding a lock needed by the real-time thread (use lock-free queues or priority inheritance), page faults from memory not locked in RAM, GPU contention with another process (video encoder, display), thermal throttling, or periodic logging flushing to disk. Correlate per-stage timestamps with system traces (Nsight Systems, `perf sched`) at the slow frames.

**Q2 (accuracy loss). "After converting to TensorRT INT8, mAP dropped 4 points on night images only."** Calibration data lacked night images, so activation ranges suit daytime statistics and saturate or underuse the range at night. Recalibrate with representative data including night conditions, try per-channel or percentile calibration, keep the most sensitive layers in FP16, and evaluate by condition.

**Q3 (multi-camera). "A stereo depth pipeline gives good depth when static but warped depth when the robot turns."** Unsynchronised exposure between cameras or rolling shutter: during rotation, the two images correspond to different poses or rows to different times. Use hardware triggering and global-shutter sensors, or model rolling-shutter timing; verify with a rotating calibration target.

**Q4 (container). "The model runs in your development container but crashes on the device."** Mismatched CUDA, TensorRT or driver versions between the image and the device's installed stack, an engine built for a different GPU, or a different CPU architecture. Build images from the device's base image (matching JetPack on Jetson), build engines on the target, and test the deployment image on hardware in continuous integration.

**Q5 (design trade-off). "You can afford either a larger model at 30 fps or a smaller one at 60 fps for a robot arm's visual servoing. How do you decide?"** By the closed-loop requirement: control bandwidth and latency determine tracking error; halving latency and doubling rate often matter more than a few points of accuracy, but only if the smaller model's errors remain within the controller's tolerance. Measure task-level performance (servoing error, success rate) for both on the robot, not detection metrics alone.

**Q6 (memory model). "Your SPSC queue works on the x86 test rig but delivers corrupted frames on the ARM robot. The code uses relaxed atomics for the indices. Explain."** With relaxed stores, nothing orders the write of the frame data before the store of the new tail index, so on ARM, whose memory model allows stores to become visible out of order, the consumer can see the index advance before the data. x86 keeps stores in order (TSO), which hides the bug. Publish with a release store and read the index with an acquire load; then the data write happens-before the consumer's read. ThreadSanitizer would have reported a data race on the payload on any platform, which is why it belongs in continuous integration.

**Q7 (vector growth). "A profile shows megabytes of memcpy every time a `std::vector<Frame>` grows, although `Frame` has a move constructor. Why?"** The move constructor is probably not `noexcept`. `std::vector` must keep the strong exception guarantee on reallocation, so it moves elements only if moving cannot throw and copies them otherwise (`std::move_if_noexcept`), as the laboratory's 1,023 copies show. Mark the move operations `noexcept` (or let the compiler generate them, which it does as `noexcept` when the members allow), reserve capacity up front, and in a real-time loop avoid growth entirely with preallocated pools.

**Q8 (real-time Linux). "A 1 kHz control thread at SCHED_FIFO priority 80 occasionally misses its deadline by 2 ms. What do you check?"** In order: whether the kernel is PREEMPT_RT (a non-RT kernel has long non-preemptible sections); page faults (call `mlockall` and prefault stacks and buffers; the laboratory's first touch of 64 MB is several times slower than the second); locks shared with lower-priority threads without priority inheritance; interrupts and other threads on the same core (isolate it with `isolcpus` and `nohz_full`, steer interrupts away); CPU idle-state exit latency and frequency scaling; system management interrupts from firmware, visible as unexplained gaps in `hwlatdetect`; and RT throttling if the thread spins without blocking. Measure with `cyclictest` and scheduler tracing (`trace-cmd`) around the missed deadlines.

**Q9 (queueing). "The inference stage runs at 80 percent utilisation and the median latency is fine, but the p99 latency is three times the median. Should you buy a faster GPU?"** Not necessarily. Waiting time grows as $\rho/(1-\rho)$ times the variability of arrivals and service, so at 80 percent utilisation the tail is dominated by queueing caused by variance, not by mean service time. First reduce variability: fixed input sizes, no allocation in the loop, CUDA graphs for stable launch times, isolation from other GPU work. Then reduce utilisation under load by dropping frames (latest-frame policy) rather than queueing them. A faster GPU lowers $\rho$, which helps, but a more predictable pipeline at the same utilisation may help more and costs less.

**Q10 (quantisation). "Explicit INT8 quantisation of your detector loses 3 points of mAP, and Polygraphy shows the first large divergence at a concatenation that merges two branches. What happened?"** A concatenation needs both inputs at the same scale to stay in INT8; if the branches were given different scales, TensorRT either requantises one of them, adding error, or falls back to higher precision around the concatenation. Inspect the Q/DQ scales on both inputs, unify them (quantisation toolkits have rules for concatenation and element-wise addition), or keep that region in FP16; then check the engine's layer precisions in the build log and measure per-layer sensitivity rather than guessing.

**Q11 (zero copy). "Your Jetson pipeline captures at 60 frames per second but the CPU is at 70 percent. The trace shows `memcpy` in the capture thread and in a colour-conversion thread. Redesign it."** The frames are copied out of the capture buffers into user memory and converted on the CPU. Use DMA buffers end to end: capture into buffers the GPU or the hardware converter can access directly, run colour conversion, resize and normalisation as one fused GPU kernel that writes the network's input tensor, and return the capture buffer to the driver as soon as the kernel has read it. Each removed copy saves memory bandwidth shared with the GPU and some latency, and frees the CPU for tracking and control.

**Q12 (codec latency). "Your teleoperation video has 180 ms of glass-to-glass latency over a local network. Where can the time be, and what would you change?"** Decompose by measurement (LED and photodiode for the total, per-stage timestamps for the parts). Typical contributors are encoder configuration (each B-frame adds a frame interval, lookahead adds several frames, rate control with large buffers), a jitter buffer sized for the internet rather than a local network, decoder buffering of several frames, and display buffering (triple buffering, compositor delay, the display's own processing). Disable B-frames and lookahead, use intra refresh, cap frame size, shrink the jitter buffer to the measured local jitter, configure the decoder for low-latency output and render through a low-latency display path; then remeasure.

## Exercises

**Exercise 156.1.** A pipeline has stages of 8, 15 and 6 ms, each on its own core. What are its maximum throughput and its minimum per-frame latency? What happens at 90 fps input?

*Solution.* Throughput is limited by the slowest stage: $1000/15\approx67$ fps. Latency is the sum, 29 ms. At 90 fps the second stage cannot keep up; without dropping frames its queue grows by about 23 frames per second.

**Exercise 156.2.** Compute the arithmetic intensity of a fully connected layer with batch $B$, $n$ inputs and $m$ outputs in FP16, and the batch size at which it becomes compute-bound with a ridge point of 100.

*Solution.* FLOPs $2Bnm$; bytes $2(Bn+Bm+nm)$. For large $n=m$, intensity $\approx Bn^2/(2Bn+n^2)\approx B$ when $B\ll n$, so it becomes compute-bound at roughly $B\approx100$; at batch 1 it is strongly memory-bound (weights are read once per input).

**Exercise 156.3.** Why must the ring buffer capacity be a power of two in the laboratory's implementation?

*Solution.* The index is reduced modulo the capacity with a bitwise AND, `t & (N-1)`, which equals `t % N` only for powers of two; it also lets indices increase without wrapping logic, since unsigned overflow of the difference remains correct.

**Exercise 156.4.** A rolling-shutter camera reads 1,080 rows in 20 ms. A drone yaws at 180 degrees per second with a horizontal field of view of 90 degrees over 1,920 pixels. What is the skew across the image?

*Solution.* Angular rate in pixels: $180\cdot1920/90=3{,}840$ px/s; over 20 ms, 77 pixels of skew between top and bottom rows.

**Exercise 156.5.** Explain why per-channel weight quantisation helps convolutional networks.

*Solution.* Output channels can have weight ranges differing by orders of magnitude; one per-tensor scale wastes resolution on small-range channels. Per-channel scales give each channel its own range at negligible cost, since the scale is applied to the channel's output.

**Exercise 156.6.** Using Kingman's approximation, find the utilisation at which a stage with service time 10 ms and squared coefficients of variation $c_a^2=0$, $c_s^2=0.2$ has a mean waiting time of 5 ms.

*Solution.* $E[W]=\frac{\rho}{1-\rho}\cdot0.1\cdot10$ ms $=\frac{\rho}{1-\rho}$ ms, so $\rho/(1-\rho)=5$ and $\rho=5/6\approx0.83$. Because the approximation is conservative at moderate load for periodic arrivals, the true waiting time there is lower, but the steep growth near $\rho=1$ is real.

**Exercise 156.7.** Prove that in the SPSC ring, the consumer never reads a slot before the producer's write to it is complete, stating which memory orders the argument uses.

*Solution.* The producer writes slot $k \bmod N$ and then stores `tail` $=k+1$ with release; the write is sequenced before the store. The consumer reads slot $k$ only after an acquire load of `tail` returns a value greater than $k$, which is either $k+1$ or a later value stored by the producer, in the release sequence headed by the store of $k+1$; so that store synchronises with the load. Sequenced-before, then synchronises-with, then sequenced-before gives happens-before from the write to the read. Relaxed ordering for either operation breaks the chain.

**Exercise 156.8.** Why does a lock-free stack implemented with a single compare-and-swap on a head pointer suffer from ABA, and why does the bounded MPMC queue of this chapter not?

*Solution.* The stack's compare-and-swap checks only that the head pointer has the expected value; if the node was popped, freed, reallocated and pushed again between the read and the compare-and-swap, the pointer matches but its `next` field is stale, and the swap installs a dangling pointer. The bounded queue compares ticket numbers and per-cell sequence numbers that increase monotonically (a cell's sequence is `pos`, then `pos + 1`, then `pos + N`), so a stale view never matches a newer state, and it stores values in a fixed array, so no memory is freed.

**Exercise 156.9.** A camera's V4L2 timestamps are flagged as end-of-frame. Exposure is 8 ms and readout 16 ms. What offset must be applied to obtain the time of the middle of the exposure of the middle row, and why does it matter for fusion with an IMU?

*Solution.* The end of frame is the end of readout of the last row. The middle row finished exposing about half a readout earlier (8 ms) and the middle of its exposure is half an exposure before that (4 ms), so subtract 12 ms. An uncorrected 12 ms offset produces attitude errors of $\omega\times12$ ms during rotation, 0.06 rad at 5 rad/s.

**Exercise 156.10.** In the laboratory's network, why does per-channel weight quantisation make the third layer no more sensitive than the others, while per-tensor quantisation makes it the most sensitive?

*Solution.* Four output channels of that layer have weights 25 times larger. A per-tensor scale is set by the largest weight, so the other 252 channels are quantised with a step 25 times too coarse for them, to a handful of 4-bit levels. Per-channel scales give each output channel its own step, so the large channels no longer degrade the others.

**Exercise 156.11.** A network with 150 kernels of about 10 µs each runs at batch 1. Launch overhead is about 5 µs per kernel. Estimate the frame time with individual launches, with a CUDA graph (0.3 µs per kernel), and say what changes if the CPU thread is also preempted occasionally.

*Solution.* GPU work is 1.5 ms. With individual launches the CPU issues kernels at 5 µs each, faster than the GPU executes them at 10 µs, so the GPU stays fed and the frame takes about 1.5 ms plus the first launch, but the CPU thread is busy for 0.75 ms per frame; with a graph, about 1.5 ms and almost no CPU time. If the CPU is preempted while issuing launches, the GPU starves and the frame stretches by the preemption time; the graph is issued in one call and is immune, which is the stronger reason to use it in real-time systems.

## Fundamentals and follow-up

### Real-time vision scheduling

**Fundamentals.** A camera supplies one frame every 20 ms. Processing takes 30 ms on one serial worker. Can a queue process every frame indefinitely with finite delay?

**Follow-up.** Design a queue for bounded frame age when maintaining the latest tracking state.

### Worked solutions

**Fundamentals.** Arrivals run at 50 frames per second and capacity is about 33.3 frames per second. Keeping all frames makes the queue grow under sustained load.

**Follow-up.** Use a bounded queue and replace stale pending frames with the latest unless the algorithm requires intervening frames. Carry capture timestamps and report end-to-end age and drop rate. If the tracker needs every frame for motion updates, redesign the compute path or use a lightweight intermediate update rather than silently skipping model inputs.

## Further reading

Samuel Williams, Andrew Waterman and David Patterson, "Roofline: an insightful visual performance model for multicore architectures" (Communications of the ACM, 2009); NVIDIA, *CUDA C++ Programming Guide* and *TensorRT Developer Guide* (current versions, docs.nvidia.com); Benoit Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference" (CVPR 2018); Szymon Migacz, "8-bit inference with TensorRT" (GTC 2017), for entropy calibration; Hao Wu et al., "Integer quantization for deep learning inference: principles and empirical evaluation" (2020); Andrew Howard et al., "MobileNets" (2017), and Mingxing Tan and Quoc Le, "EfficientNet" (ICML 2019), on FLOPs versus latency; Anthony Williams, *C++ Concurrency in Action* (2nd edition, 2019), for atomics and memory ordering; Scott Meyers, *Effective Modern C++* (2014); Ulrich Drepper, "What every programmer should know about memory" (2007); Brendan Gregg, *Systems Performance* (2nd edition, 2020); the Linux Media Infrastructure userspace API documentation for V4L2 (kernel.org); the GenICam standard (EMVA); Steve Klabnik and Carol Nichols, *The Rust Programming Language* (current edition). On queueing and real time: J. F. C. Kingman, "The single server queue in heavy traffic" (1961); the Linux kernel documentation on real-time scheduling, `SCHED_DEADLINE` and PREEMPT_RT (kernel.org; PREEMPT_RT merged in Linux 6.12, 2024); Lui Sha, Ragunathan Rajkumar and John Lehoczky, "Priority inheritance protocols" (IEEE Transactions on Computers, 1990). On the memory model and lock-free structures: Hans Boehm and Sarita Adve, "Foundations of the C++ concurrency memory model" (PLDI 2008); Dmitry Vyukov's bounded MPMC queue (1024cores.net); Maged Michael, "Hazard pointers" (IEEE TPDS 2004) and WG21 paper P2530 (hazard pointers for C++26); Paul McKenney, *Is Parallel Programming Hard, And, If So, What Can You Do About It?* (current edition), for RCU and memory ordering on real hardware. On media: the GStreamer documentation on latency and clocks; the WebRTC specification and RFC 3550 (RTP). On TensorRT: NVIDIA, *TensorRT Developer Guide* sections on working with quantized types (10.x) and the 10.x-to-11.x migration guide, for the deprecation and removal of implicit quantisation and calibrators; NVIDIA TensorRT Model Optimizer and Polygraphy documentation; NVIDIA's Deep-Learning-Accelerator-SW repository, for DLA characteristics on Orin. Chapters 38, 39, 44–46, 66, 87, 154, 155 and 157 develop related topics.
