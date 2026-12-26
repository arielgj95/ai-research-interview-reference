# Real-time vision systems: C++, GPUs, TensorRT and edge deployment

A model needs 12 milliseconds per image. Yet its answer describes a scene that is half a second old. How is that possible? The images waited in a queue between the camera and the model. The benchmark started its clock when an image reached the GPU, so it never saw the waiting.

This chapter follows one image, called a **frame**, from the light on the sensor to the action that depends on it. On the way we ask the same four questions again and again. How long does this step take? Who owns the memory of the frame at this moment? When may that memory be used again? What do we do when frames arrive faster than we can process them?

The answers lead us through the whole system: first time and queues, then cameras and the operating system, then C++ with several threads, then the GPU, then the program that runs the network, and at the end a complete design.

**What you should know.** The Python examples need only the basics. For the C++ part, you should be able to read a class and a loop. Threads, locks and atomic variables are explained here. Convolution is explained in Chapter 11, and the GPU itself in Chapter 38. A **millisecond** (ms) is a thousandth of a second, a **microsecond** (µs) a millionth.

```python
import math
import numpy as np
rng = np.random.default_rng(156)
```

## Latency budgets: glass to glass

### Two numbers that people confuse

**Latency** is the time that one frame needs from start to end. **Throughput** is the number of frames that are finished per second. They are not each other's inverse.

Take three steps: prepare the image in 5 ms, run the network in 16 ms, and clean up the result in 4 ms.

*Three workers.* Each step has its own worker, like stations on an assembly line. One frame still needs $5+16+4=25$ ms. But while the network works on frame 1, frame 2 is already being prepared. In a long run, one frame leaves the line every 16 ms, because everybody waits for the slowest station. That is $1000/16=62.5$ frames per second.

*One worker.* The same worker does all three steps. The latency is again 25 ms if nothing waits. But the next frame can start only after 25 ms, so the throughput falls to $1000/25=40$ frames per second.

So more workers raise the throughput, and they do not make a single frame faster. For that, a step itself must become shorter. In both cases, waiting adds to the 25 ms.

### Where the clock starts and stops

**Glass-to-glass latency** is the time from an event in front of the camera lens to the moment when it is visible on the display. For a robot there is no display. There the clock stops when the controller receives the result. Fix the two end points before you measure anything. Otherwise two people will report different numbers for the same system.

Between the end points we find: the exposure of the image, reading it out of the sensor, the transfer to memory, the preparation, the network, the cleaning up of the result, and the output. Between any two of these steps, the frame may wait. The **age** of a result is the time since its frame was captured, with all the waiting included.

### What happens when the input is too fast

A camera delivers 30 frames per second, one every 33.3 ms. The network needs 40 ms on average. We cannot process every frame. What should we do with the rest? The program below compares three rules.

Rule 1: **keep everything.** The queue may grow without a limit.

Rule 2: **keep at most four waiting frames.** When a fifth arrives, the oldest waiting frame is thrown away.

Rule 3: **keep only the newest frame.** This is called a **latest-frame policy**.

**By hand.** With rule 1, each frame adds $40-33.3=6.7$ ms of delay that is never made up. After 600 frames this is $600\cdot6.7=4{,}000$ ms. The last results are four seconds old. With rule 3, the worker takes the newest frame when it becomes free. This frame is between 0 and 33.3 ms old, on average 16.7 ms. Then 40 ms of work follow. So the typical age is about $16.7+40=57$ ms.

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

The program confirms this. With rule 1 the median age is 2,010 ms, and the last 50 results are 3,832 ms old on average. With rule 2 the median is 156 ms, with rule 3 it is 57 ms. The price: rule 2 throws away 97 of 600 frames, rule 3 throws away 102.

Look at these two numbers again. Rules 2 and 3 lose almost the same number of frames, because the loss depends on the speed of the worker, not on the queue. But rule 2 gives results that are 100 ms older. For a live view, a longer queue is no advantage when the overload lasts.

When is a queue good? When the overload is *short* and every frame counts, for example in a recording. Then the queue must be long enough for the longest burst, and the average speed must be sufficient. Always report three things: the median age, a high percentile such as the 99th (called **p99**: 99 percent of the values lie below it), and the share of dropped frames.

### The worst age with one waiting place

Interviewers like to ask for a guarantee, not an average. Let $S$ be the time to process one frame and $T$ the time between two frames, both constant. There is one waiting place, and a new frame replaces the old one in it.

If $S$ is smaller than $T$, the worker is always free when a frame arrives. The age of every result is exactly $S$.

If $S$ is at least $T$, the worker finds a waiting frame when it becomes free. That frame is at most $T$ old, because after $T$ a newer one would have replaced it. So the age of the result lies between $S$ and $S+T$.

With $S=40$ and $T=33.3$ ms, no result is older than $73.3$ ms. The 79 ms in the program come from the random part of the processing time. This little formula, "work plus one period", is worth remembering.

### Little's law: how many frames are on their way?

**Little's law** connects three averages of any system that does not fill up over time:

```math
L=\lambda\cdot W .
```

Here $\lambda$ (lambda) is the number of frames that enter per second, $W$ is the time that a frame spends inside, in seconds, and $L$ is the number of frames inside at the same time.

**Why it is true.** Imagine that each frame pays one euro for every second it spends inside. We can count the money in two ways. Per frame: $\lambda$ frames enter each second and each pays $W$ euros, so $\lambda W$ euros per second. Per moment: at any time $L$ frames are inside and each pays one euro per second, so $L$ euros per second. Both count the same money. (A strict proof also takes care of the beginning and the end of the measured time.)

**Example.** At 60 frames per second and 50 ms from capture to output, $L=60\cdot0.05=3$ frames are on their way at the same time. If each frame holds its camera buffer the whole time, three buffers are in use on average, and the camera needs at least one more to write into. If you own only three buffers, the camera will lose frames even though the average speed is sufficient.

### Measuring latency end to end

The software cannot know when the light arrived at the sensor, and it cannot know when the display showed the image. So the total time must be measured from outside.

A common set-up uses a small light (an LED) that a microcontroller switches on. The camera looks at the light. On the display, a light sensor (a photodiode) sits exactly where the image of the light appears. The microcontroller measures the time between switching and the reaction of the sensor. Repeat this thousands of times, at random moments, and you have the whole distribution, not only an average. Move the light to another place in the image too: a display draws its lines from top to bottom, so the lower part appears later. For a robot, the microcontroller records the moment when the control message arrives.

Inside the software, every frame carries **time stamps**: one from the capture, and one at the start and end of each step. All of them must come from a **monotonic clock**, a clock that never jumps back (`CLOCK_MONOTONIC` on Linux). The normal clock of the computer can jump when it is corrected over the network.

If several computers are involved, their clocks must agree. The **Precision Time Protocol** (PTP, IEEE 1588) does this over the local network. With time stamps made by the network hardware, the clocks can agree to better than a microsecond.

Now compare. The total from outside is always larger than the sum of the steps from inside. The difference is the part that the software does not see: exposure, reading the sensor, transfer and display. If the difference is 80 ms, it is useless to make the network 2 ms faster.

### Queueing: why a stage at 95 percent load is a bad idea

So far the processing time was constant. In reality it varies. Then frames can wait even if the worker is fast enough *on average*.

Let $S_n$ be the processing time of frame $n$, $W_n$ the time it waited, and $A_{n+1}$ the time between the arrivals of frame $n$ and frame $n+1$. How long does frame $n+1$ wait? Count from the arrival of frame $n$. The worker becomes free after $W_n+S_n$. The next frame arrives after $`A_{n+1}`$. If the worker is free first, nobody waits. Otherwise the difference is the waiting time:

```math
W_{n+1}=\max(0,\;W_n+S_n-A_{n+1}) .
```

This is **Lindley's recursion**.

**By hand.** Frames arrive every 10 ms. The work takes 8, 15, 8, 8 ms. Frame 1 waits $0$. Frame 2 waits $\max(0,0+8-10)=0$. Frame 3 waits $\max(0,0+15-10)=5$. Frame 4 waits $\max(0,5+8-10)=3$. Frame 5 waits $\max(0,3+8-10)=1$. One slow frame delayed the three frames after it.

The **utilisation** $\rho$ (rho) is the share of time in which the worker is busy: the average processing time divided by the average time between arrivals. With 8 ms of work every 10 ms, $\rho=0.8$. If $\rho$ is above 1, the queue grows for ever. If times vary, the average wait also has no limit at exactly 1.

How long is the wait below 1? **Kingman's approximation** gives a good idea:

```math
E[W]\approx\frac{\rho}{1-\rho}\cdot\frac{c_a^2+c_s^2}{2}\cdot E[S].
```

$E[\cdot]$ means the average. The number $c_a$ describes how irregular the arrivals are: the standard deviation of the time between arrivals, divided by its average. The number $c_s$ is the same for the processing times. For a perfectly regular camera, $c_a=0$.

Read the three factors one by one.

The first depends only on the load. At $\rho=0.5$ it is $0.5/0.5=1$. At $0.8$ it is $0.8/0.2=4$, at $0.9$ it is 9, and at $0.95$ it is 19. The last few percent of load are very expensive.

The second is the irregularity. If nothing varies, it is zero and nobody waits, even at a high load.

The third is the size of the work itself.

**Example.** A camera is regular, $c_a^2=0$. The network needs 10 ms on average with $c_s^2=0.1$, so the standard deviation is $\sqrt{0.1}\cdot10=3.2$ ms. At $\rho=0.8$ the estimate is $4\cdot0.05\cdot10=2$ ms.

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

The program simulates Lindley's recursion with 200,000 frames. In the first table the camera is regular and $c_s^2=0.1$. In the second, both arrivals and work are very irregular ($c_a^2=c_s^2=1$); for this special case the formula is exact.

| Load | Regular camera: mean wait | Kingman | p99 | Irregular: mean wait | Kingman | p99 |
|---|---|---|---|---|---|---|
| 0.50 | 0.0 ms | 0.5 | 0.0 | 10.0 ms | 10 | 77 |
| 0.80 | 0.9 ms | 2.0 | 9.5 | 40.9 ms | 40 | 236 |
| 0.90 | 3.1 ms | 4.5 | 20.5 | 95.8 ms | 90 | 531 |
| 0.95 | 7.8 ms | 9.5 | 42.3 | 203.2 ms | 190 | 1,254 |

Three lessons. First, a regular camera is a gift: at the same load the waits are more than twenty times shorter. Second, for a regular camera the formula is too pessimistic at moderate load. It was made for loads near 1. Third, the average hides the bad cases. At 95 percent load the average wait is 7.8 ms, but one frame in a hundred waits more than 42 ms.

So we plan with reserve. A useful rule of thumb for a stage with varying times is a load below about 0.7. It is a starting point, not a law. And we work on the *variation* as seriously as on the average: always the same input size, no memory allocation while running, no foreign work on the same processor core.

## Cameras and sensors on Linux

### How a camera is connected

A camera can be connected to a Linux computer in several ways.

**USB cameras** and many built-in cameras are used through **V4L2** (Video4Linux2), the video interface of the Linux kernel.

On small computers for robots, the bare sensor is connected by a short cable with the standard **MIPI CSI-2**. It delivers raw values. A special part of the chip, the **image signal processor** (ISP), turns them into a normal picture. The manufacturer offers its own library for this, for example Argus on NVIDIA's Jetson modules.

**Industrial cameras** follow the standard **GenICam** and use USB or network cables. Their settings (exposure, gain, trigger) have standard names that a program can read and change. They can be triggered by an electric signal, and many have a global shutter.

### What the sensor really measures

A simple colour sensor does not measure red, green and blue at each pixel. Each pixel has one colour filter, and the filters form a pattern, the **Bayer pattern**, with two green pixels for each red and each blue one. The ISP estimates the missing colours from the neighbours (**demosaicing**). It also subtracts the dark level, corrects the darker corners of the lens, balances white, reduces noise and changes the brightness curve.

**What goes wrong.** These steps are tuned to look good to people. Two cameras with different ISP settings give different colours and different noise for the same scene. A network trained with one of them may become worse with the other. So the ISP settings belong to the model's input. Store them with the model, and test again when they change.

### Three details that cause most problems

**The time stamp.** Use the time of the capture, not the time when your program received the frame. Between them lie transfer and waiting, and both vary.

**Several cameras at the same time.** For stereo or for 3D reconstruction, all cameras must expose at the same moment. An electric trigger signal does this. If each program thread starts its own camera, the offsets are several milliseconds. A hand that moves at 2 m/s travels 1 cm in 5 ms.

**The shutter.** With a **global shutter**, all rows are exposed at the same time. With a **rolling shutter**, the rows are exposed one after the other. Reading all of them takes some milliseconds, 20 ms in our example. If an object moves during this time, its lower part is recorded later, and the object looks tilted.

**By hand.** An object moves sideways with 200 pixels per second. During 20 ms $=0.02$ s it moves $200\cdot0.02=4$ pixels. That is the shift between the top and the bottom row. At 2,000 pixels per second it is 40 pixels.

```python
rows, readout_ms = 1080, 20.0
for speed_px_s in (200, 2000):
    print("object moving %4d px/s: horizontal skew top-to-bottom %.1f px" % (speed_px_s, speed_px_s * readout_ms / 1000))
```

A long exposure is a different problem: it does not tilt the object, it blurs it. In 5 ms at 2,000 pixels per second, each point is smeared over 10 pixels. Chapter 155 shows how motion estimation can include the rolling shutter.

### The life of a V4L2 buffer

A **buffer** is a piece of memory that holds one frame. The program does not simply "read" from the camera. It lends buffers to the driver and gets them back filled. An interviewer may ask for the exact order of the calls.

First we open the device and ask what it can do (`VIDIOC_QUERYCAP`). Then we choose the size and the pixel format (`VIDIOC_S_FMT`) and read the answer, because the driver may change our wish. We ask for a number of buffers (`VIDIOC_REQBUFS`), make them visible to our program, and give every one of them to the driver (`VIDIOC_QBUF`, "queue"). Now the camera can start (`VIDIOC_STREAMON`).

From here on we run a loop: wait with `poll`, take a filled buffer (`VIDIOC_DQBUF`, "dequeue"), use it, and give it back (`VIDIOC_QBUF`). At the end we stop (`VIDIOC_STREAMOFF`) and release the memory.

The rule of ownership is simple. From QBUF to DQBUF the buffer belongs to the driver, and we must not touch it. From DQBUF to QBUF it belongs to us, and the driver will not write into it.

**What goes wrong.** If we keep the buffers too long, the driver has nowhere to write. Then it drops frames. We can see this: each frame has a **sequence number**. If the numbers jump from 41 to 44, two frames were lost, 42 and 43.

How many buffers? Little's law gave the average number in use. Add at least one for the camera, and some reserve for slow moments. But more buffers are not always better. If we always process the *oldest* filled one, a large pool is just a long queue. When several are ready, take them all out, keep the newest, and give the others back at once.

### Avoiding copies

A frame with 1080 rows and 1920 columns in the common format **NV12** has one byte of brightness per pixel, and half a byte of colour, because the colour is stored at half the resolution in both directions. That makes $1920\cdot1080\cdot1.5=3.1$ million bytes. One copy is cheap. Four cameras at 60 frames per second give $746$ MB per second, and every further copy costs the same amount again, in reading and in writing.

**Zero copy** means that the processor never copies the pixels between the camera and the network. V4L2 knows three kinds of memory.

With `MMAP`, the driver allocates the buffers, and our program sees them in its address space. With `USERPTR`, our program allocates the memory and passes the address. With `DMABUF`, a buffer is represented by a file descriptor, a small number that other devices understand too. Buffers allocated by the driver can be exported in this form (`VIDIOC_EXPBUF`).

The third is the key to zero copy. The camera writes into a buffer, and the GPU or the video encoder reads the same memory. On small modules, all parts of the chip share one memory, so no copy is needed at all. In a PC with a graphics card, the frame must travel once over the PCIe bus. There the best we can do is a single transfer, from memory that the operating system may not move (**pinned** memory), while the processor does other work.

### What exactly does the time stamp mean?

A V4L2 time stamp comes with flags. One says that the monotonic clock was used. Another says which moment is meant: the *start of exposure* (`V4L2_BUF_FLAG_TSTAMP_SRC_SOE`) or the *end of the frame*, when the last pixel was received (`V4L2_BUF_FLAG_TSTAMP_SRC_EOF`). The second is the default.

For motion we want the **middle of the exposure**, because the image shows the average over the exposure time.

**Global shutter, by hand.** All rows are exposed together for 8 ms, and then read out in 16 ms. From the end of the frame we go back over the whole readout (16 ms) and half of the exposure (4 ms): 20 ms.

**Rolling shutter, by hand.** Each row is exposed for 8 ms, but at its own time. The *middle* row is read in the middle of the readout. From the end of the frame we go back over *half* of the readout (8 ms) and half of the exposure (4 ms): 12 ms. Another row has another offset.

If these images are combined with an **IMU**, a sensor for rotation and acceleration, the offset matters. At a turn of 5 rad/s, an error of 12 ms gives a wrong angle of $5\cdot0.012=0.06$ rad, about 3.4 degrees.

### Matching the frames of several cameras

Even with a common trigger, the frames arrive one after the other, and sometimes one is missing. So never match them by position in the queue ("the third from camera A belongs to the third from camera B"). After one lost frame, all later pairs would be wrong.

Match by capture time. Look at the oldest waiting frame of each camera. If all of them lie within a small tolerance, they form a set. If not, the oldest one of all can never get a partner any more, because each camera delivers its frames in order. Throw it away and look again.

```python
def match_sets(queues, tol_ms):
    """queues: capture times per camera, in increasing order. Returns complete sets and the number of dropped frames."""
    pos = [0] * len(queues); sets, dropped = [], 0
    while all(p < len(q) for p, q in zip(pos, queues)):
        head = [q[p] for p, q in zip(pos, queues)]
        if max(head) - min(head) <= tol_ms:
            sets.append(tuple(head)); pos = [p + 1 for p in pos]
        else:
            pos[head.index(min(head))] += 1; dropped += 1        # this frame can no longer find its partners
    return sets, dropped
cam_a = [0.0, 16.7, 33.3, 50.0]
cam_b = [0.2, 33.5, 50.1]                                         # camera B lost the frame at 16.7 ms
print("sets:", match_sets([cam_a, cam_b], tol_ms=2.0))
print("by position, the second pair would differ by %.1f ms" % (cam_b[1] - cam_a[1]))
```

The function finds the three good sets and drops one frame. Matching by position would combine images that are 16.8 ms apart, and nothing would report an error. Each frame is looked at once, so the work grows only linearly with the number of frames.

The tolerance must be larger than the jitter of the time stamps and smaller than half a period. One more decision belongs to the design: how long do we wait for a missing camera? After a fixed time we should go on with the cameras we have and report that one is missing.

### Media pipelines: GStreamer, codecs and WebRTC

If the video is recorded or sent over a network, it must be compressed.

**GStreamer** is a framework that connects ready-made blocks, for example camera, converter, encoder and network output. The blocks agree on a format and pass buffers with time stamps. Each block can report its latency, and the sum is the latency of the pipeline. DeepStream is NVIDIA's extension. It adds blocks for networks and tracking and keeps the images in GPU memory.

A **codec** compresses and decompresses video. Most chips have a special part for it, so it costs little GPU time. But the settings decide the latency. An **I-frame** is stored completely, like a photograph. A **P-frame** stores only changes from an *earlier* frame. A **B-frame** also uses a *later* frame. This saves data, but the encoder must wait until the later frame exists.

**By hand.** With two B-frames in a row at 60 frames per second, the encoder waits two frame periods: $2\cdot16.7=33.3$ ms. With three it is 50 ms.

For live video we therefore switch B-frames off. We also switch off **lookahead**, in which the encoder studies future frames in order to distribute the data. And I-frames are a problem of their own: they are much larger, so they need longer on the network. **Intra refresh** avoids them. It renews a small strip of the image in each frame, so that all frames have about the same size.

**WebRTC** is the standard for live video in browsers and calls. It adapts the data rate to the network. At the receiver, packets arrive irregularly. A **jitter buffer** holds each packet for a short time so that late packets can still be used in the right order. A large buffer adds latency. A small one loses packets.

The program below models a network with a basic delay of 20 ms, a random part of 8 ms on average, and one percent of packets that are delayed by a further 30 to 120 ms.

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

With a buffer of 10 ms, 29.5 percent of the packets are too late. With 20 ms it is 5.0 percent, with 40 ms 1.05 percent, and with 80 ms still 0.56 percent. The step from 40 to 80 ms costs 40 ms of latency for *every* packet and saves only half a percent, because the rare long delays are longer than 80 ms. It is better to accept these losses and to hide them, or to ask for the packet again if there is time. Real buffers measure the delays while running and adapt their size.

### Real-time Linux

**Real time** does not mean "fast". It means that the reaction comes *before a deadline, every time*. A normal operating system is built for a high average speed. Sometimes it lets a program wait for several milliseconds.

**A kernel that can be interrupted.** In a normal kernel, some sections cannot be interrupted. An important thread must wait until they end. The **PREEMPT_RT** option makes almost the whole kernel interruptible. It was developed outside the main kernel for many years and was merged in September 2024, for release 6.12, for x86, ARM64 and RISC-V.

**Who runs first?** The **scheduler** decides. Linux offers several rules.

`SCHED_OTHER` is the normal rule: everybody gets a fair share.

`SCHED_FIFO` and `SCHED_RR` use fixed priorities from 1 to 99. The ready thread with the highest priority runs. With FIFO it runs until it waits for something or a more important thread becomes ready. RR also shares the time among threads of the same priority.

With `SCHED_DEADLINE`, a thread asks for $Q$ ms of computing time in every period of $P$ ms. The kernel runs the thread with the nearest deadline first. It accepts a new thread only if the sum of all $Q/P$ stays below a limit, by default 95 percent of the processors.

**Example.** One thread asks for 4 ms every 10 ms, another 6 ms every 20 ms. The sum is $0.4+0.3=0.7$. On one core, this is accepted. A third that asks for 3 ms every 10 ms would raise it to 1.0 and is refused.

A thread with a real-time priority that never waits can block a whole core. As a protection, the traditional setting limits all real-time threads together to 0.95 s of each second (`sched_rt_runtime_us`). A thread that computes without a break then sees a gap of 50 ms in each second. Newer kernels, from 6.12 on, have another mechanism for this protection, so the exact behaviour depends on the version. The lesson stays the same: a real-time thread should finish its work and then wait for the next event.

### Priority inversion

This is the classic failure, and a favourite interview question. Three threads run on one core. L has a low priority, M a middle one, H a high one. L and H share a **lock**, which only one thread can hold at a time.

L takes the lock at time 0. It needs it for 10 units of work. At time 5, M becomes ready and pushes L aside. M needs no lock, and it computes for 200 units. At time 10, H becomes ready and wants the lock. L holds it. So H must wait for L, and L waits for M.

The most important thread now waits for a middle one that has nothing to do with it.

The remedy is **priority inheritance**. While H waits for the lock, L borrows the high priority of H. L runs, releases the lock, and H can start.

**By hand.** Without inheritance: L has done 5 of its 10 units when M starts. M runs from 5 to 205, L finishes from 205 to 210, and H runs from 210 to 215. With inheritance: at time 10, L gets the high priority, does its last 5 units until 15, and H runs from 15 to 20.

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

The program gives the same times, 215 and 20. In 1997 this fault reset the computer of the Mars Pathfinder probe again and again, until inheritance was switched on for the lock from the ground. In a Linux program, a mutex must be created with the attribute `PTHREAD_PRIO_INHERIT`. A better solution is often to share no lock at all between an important and an unimportant thread.

### Other sources of long delays

**Memory that is not there yet.** When a program asks for memory, Linux first gives only a promise. The real memory page of 4 KB is attached at the first access. This **page fault** costs time in the kernel. So a real-time program calls `mlockall(MCL_CURRENT | MCL_FUTURE)`, which keeps all its pages in memory, and writes once to all its buffers and its stack *before* the real work begins.

**Other work on the same core.** Some cores can be reserved: `isolcpus` keeps normal threads away, `nohz_full` stops the regular timer tick, and `rcu_nocbs` moves some kernel work elsewhere. Hardware interrupts can be sent to other cores too.

**Sleeping cores.** To save energy, an idle core goes to sleep. Waking up takes time, more for deeper sleep. Critical systems forbid the deep states.

How do we know that it worked? The tool `cyclictest` asks to be woken at exact times and records how late it really was. Run it for hours, under full load. Worst values of some tens of microseconds are typical of a well-tuned real-time system. Without tuning, values of milliseconds can appear.

## Writing fast, maintainable C++

### Five habits that give most of the speed

**Follow the memory.** An image is stored row by row. So we also process it row by row. Below we measure how much this matters.

**Do not allocate while running.** Asking for memory can take a lock, or it can go into the kernel. Both take an unknown time. Get all buffers at the start and use them again and again.

**Do less work before you do it faster.** Take a blur that replaces each pixel by the average of the $7\times7$ pixels around it. Done directly, it reads $7\cdot7=49$ values per pixel. But we can first average 7 values in the row, and then average 7 of these results in the column. This gives the same number:

```math
\frac1{49}\sum_{j=-3}^{3}\sum_{i=-3}^{3}x_{r+j,c+i}=\frac17\sum_{j=-3}^{3}\Big(\frac17\sum_{i=-3}^{3}x_{r+j,c+i}\Big).
```

Now we read only $7+7=14$ values per pixel. A filter that can be split like this is called **separable**.

**Use the wide registers.** A processor can apply one instruction to 8 or 16 numbers at once. The compiler does this by itself for simple loops.

**Give the stages their own threads, and connect them with short queues.** The rest of this part is mostly about doing this correctly.

### The first building block: a ring between two threads

A camera thread produces frames, and a worker thread consumes them. Between them we need a queue. The simplest fast one is a **ring buffer** for exactly one producer and one consumer (**SPSC**, single producer, single consumer).

It has $N$ places and two counters that only grow. `tail` counts all frames ever written, `head` counts all frames ever taken. The frame with number $k$ sits in place $k\bmod N$, the remainder of $k$ divided by $N$.

**By hand, with $N=4$.** After six writes and three reads, `tail` is 6 and `head` is 3. So $6-3=3$ frames are waiting: numbers 3, 4 and 5, in the places 3, 0 and 1. The next write goes to place $6\bmod4=2$. Then the difference is 4, and the ring is full. If the counters are equal, the ring is empty.

If $N$ is a power of two, the remainder is just the last bits of $k$. For $N=8$, `k & 7` gives the same as `k % 8`, and it is faster.

The counters are **atomic**: other threads never see a half-written value. What `acquire` and `release` mean comes in the section on the memory model. The words `alignas(64)` put the two counters on different cache lines, which is also explained and measured below.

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

The camera thread offers 2,000 frames, one per millisecond or a little slower. The worker needs three milliseconds per frame. When the ring is full, the camera does not wait; the frame is lost. In one run, 699 frames were queued and 1,301 were lost, and all 699 arrived exactly once and in order. The numbers change a little from run to run.

The blur gives the same result in both forms, up to rounding ($4\cdot10^{-7}$). In the runs on our computer, the separable form was roughly two to three and a half times as fast. The number of reads suggests $49/14=3.5$. But time also goes into memory, not only into arithmetic, so we should not expect the full factor.

**Look at the end of the worker loop.** It reads `done` *before* it looks into the ring. The other order has a gap: the worker finds the ring empty, then the camera writes its last frame and sets `done`, then the worker reads `done` and leaves. The last frame is lost. Such an error may appear once in a million runs.

This ring drops the *newest* frame when it is full, and the frames inside are old. For a live system this is the wrong rule. We build a better box below.

### Code that others can keep alive

Real-time programs live for years. A few rules help.

Let every resource have a clear owner. Give functions that only look at an image a view without ownership, and mark it `const`. Turn compiler warnings into errors. Let every change be tested automatically, also with the **sanitizers**: special builds that detect errors while the program runs. AddressSanitizer finds accesses outside an array, UndefinedBehaviorSanitizer finds forbidden operations, and ThreadSanitizer finds data races between threads. Build files are usually written with CMake, and package managers such as Conan or vcpkg fix the versions of the libraries.

## Modern C++ at interview depth

### Who cleans up? Ownership and RAII

When an object is created in a block, C++ calls its **destructor** automatically at the end of the block, also when an exception leaves the block. This is the basis of a rule with an ugly name, **RAII**: put every resource into an object, and let its destructor release it. The resource can be memory, an open file, a lock or a GPU buffer.

**The order is fixed.** Local objects are destroyed in the reverse order of their creation. When an object of a derived class is built, first the base class is built, then the members in the order of their declaration, then the body of the constructor runs. Destruction goes exactly backwards. This is a common first question in interviews.

The standard library has three owners for memory.

A **`unique_ptr`** is the only owner. It cannot be copied, only handed over. It costs nothing extra compared with a plain pointer in most uses. It is the normal choice.

A **`shared_ptr`** allows several owners. A counter says how many there are. When the last one goes, the object is destroyed. The counter is atomic, so every copy costs time, and the last owner pays for the cleaning up, perhaps in the middle of a real-time loop.

A **`weak_ptr`** looks at an object of a `shared_ptr` without owning it. To use it, we call `lock()` and receive either an owner or nothing.

**What goes wrong.** Two objects own each other with `shared_ptr`. Each counter stays at 1 because of the other object, so neither is ever destroyed. This is a **cycle**. One of the two directions must be a `weak_ptr`.

### Calling through a base class

A program may support several detectors. A base class says what each detector can do. A function marked **`virtual`** is chosen at run time by the real type of the object. Usually each such object holds a hidden pointer to a table of functions. So a call needs an extra look into memory, and the compiler can often not insert the function directly. For one call per frame this does not matter. For one call per pixel it does.

If objects are deleted through a pointer to the base class, the **destructor must be virtual**. Without it, the behaviour is undefined. Typically only the base part is cleaned up, and the memory of the derived part leaks.

```cpp
// ---- fence G: base classes, shared ownership and a cycle ----
#include <memory>
struct Detector {
  static inline int destroyed = 0;
  virtual ~Detector() = default;                     // without `virtual`, deleting through Detector* is undefined
  virtual int run(int pixels) const = 0;
};
struct FastDetector : Detector {
  std::vector<float> weights = std::vector<float>(100, 1.f);
  ~FastDetector() override { ++destroyed; }
  int run(int pixels) const override { return pixels / int(weights.size()); }
};

struct Track { std::shared_ptr<Track> strong; std::weak_ptr<Track> weak; };

void test_ownership() {
  {
    std::unique_ptr<Detector> d = std::make_unique<FastDetector>();
    assert(d->run(1000) == 10);                      // which run() is decided at run time
  }
  assert(Detector::destroyed == 1);
  std::weak_ptr<Track> watch_cycle, watch_weak;
  {
    auto a = std::make_shared<Track>(), b = std::make_shared<Track>();
    a->strong = b; b->strong = a;                    // a cycle: each keeps the other alive
    watch_cycle = a;
    auto c = std::make_shared<Track>(), d = std::make_shared<Track>();
    c->strong = d; d->weak = c;                      // the way back does not own
    watch_weak = c;
  }
  const bool leaked = !watch_cycle.expired(), freed = watch_weak.expired();
  assert(leaked && freed);
  if (auto a = watch_cycle.lock()) a->strong.reset();                          // break the cycle by hand
  assert(watch_cycle.expired());
  std::printf("ownership: derived destructor ran; strong cycle leaked %s, weak back pointer freed %s\n",
              leaked ? "yes" : "no", freed ? "yes" : "no");
}
```

### Copying and moving

A `std::vector` holds a pointer to its data, a size and a capacity. To **copy** it, we need new memory and copy all elements. To **move** it, we only take over the pointer and set the pointer of the source to empty. For an image of 6 MB, a move copies a few bytes.

How does the compiler know when it may move? It moves from objects that are about to disappear, such as the result of a function. For an object with a name, we must give permission: `std::move(x)`. The name is misleading. It moves nothing. It is only a cast that says "you may take the contents of `x`". After the move, `x` still exists and can be destroyed or assigned again, but we should not rely on its value.

The language describes this with **value categories**. An **lvalue** has a place that we can name, such as a variable. A **prvalue** is a pure temporary value, such as the result of `f()`. An **xvalue** is a named place whose contents may be taken, such as `std::move(x)`. A parameter of type `T&&` accepts the last two. Since C++17, `return T(...)` creates the object directly at its destination, without any copy or move.

A class that itself holds a raw resource must think about five functions: destructor, copy constructor, copy assignment, move constructor and move assignment (the **rule of five**). A class whose members clean up after themselves should write none of them (the **rule of zero**). `DeviceBuffer` below stands for a GPU buffer: copying is forbidden, moving is allowed.

### How a vector grows, and one missing word

When a vector is full, it takes a larger piece of memory, moves or copies all elements, and releases the old piece. GCC doubles the capacity each time.

**By hand.** We append 1,000 elements. The capacity is 1, 2, 4, ..., 512, 1,024. At each step, all present elements are transferred: $1+2+4+\dots+512=1{,}023$. So for 1,000 elements there are only about 1,000 transfers. On average each append costs a constant time. This is called **amortised** constant time. But a *single* append can be very slow, namely the one that triggers the growth.

Does the vector move or copy its elements? Suppose a move fails with an exception in the middle. Then half of the elements are already gone from the old place, and the vector is destroyed. The standard promises that this does not happen. So the vector moves only if the move constructor is marked **`noexcept`** (it promises never to throw). Otherwise it copies, if copying is possible.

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

Without `noexcept`: 1,023 copies and no move. With it: no copy and 1,023 moves. The two classes differ in one word. If each element holds an image, this word decides between gigabytes of copying and nothing. If you write a move constructor, mark it `noexcept`. And if the size is known, call `reserve` first.

### Undefined behaviour

Some mistakes have no defined result in C++. The compiler may assume that they never happen, and it uses this assumption to optimise. So the program may seem to work and fail after an update of the compiler.

The most important examples are: reading outside an array, using memory after it was released, using a null pointer, overflow of *signed* integers (the compiler may replace `x + 1 > x` by `true`), two threads that use the same variable without synchronisation while one of them writes, and reading the bytes of a `float` through a pointer to `int`. For the last case, use `std::memcpy`, or `std::bit_cast` from C++20.

### Exceptions in the critical path

An exception that is *not* thrown costs almost nothing with the usual compilers. A thrown one is expensive, often microseconds, and the time is hard to predict. So in the frame loop, expected events should not be exceptions. "The queue is empty" is normal, and the function returns an empty `std::optional`. Exceptions remain useful at the start, for example when a model file is missing.

An exception that leaves the main function of a thread ends the whole program. So each worker thread needs a decision at its top level: report the error, bring the machine into a safe state, and restart or stop.

### Templates, and the binary interface

A **template** is code with an open type, such as `SpscRing<T, N>`. The compiler makes a version for each type that is used. This costs compile time and size, but not speed. `constexpr` allows a computation to be done during compilation. **Concepts** (C++20) state what a type must be able to do, and give readable error messages.

The **binary interface** (ABI) is the agreement between compiled files: how arguments are passed, how objects lie in memory, how names are written. Two libraries that were built with different compilers or library versions may disagree and crash. If you add a private member to a class in a shared library, the size of its objects changes, and old programs break. So stable plugin interfaces are made of C functions or of base classes with only pure virtual functions.

## Threads: from the memory model to safe queues

### Why the order of two lines is not enough

The producer first writes the frame, then raises `tail`. The consumer first reads `tail`, then the frame. It looks safe. But compilers and processors may change the order of memory operations if a *single* thread cannot see the difference. Another thread can see it. It may find the new `tail` and still read old pixels.

The C++ **memory model** says what we can rely on. We need three terms.

**Sequenced before**: inside one thread, one line comes before another.

**Synchronises with**: thread 1 writes an atomic variable with `memory_order_release`. Thread 2 reads this variable with `memory_order_acquire` and gets the value that thread 1 wrote. Then the write synchronises with the read. Think of a parcel: *release* closes the parcel and sends it, *acquire* receives and opens it. Everything that was put in before sending is there after opening.

**Happens before**: a chain of such steps. If A happens before B, then B sees what A wrote (or something newer).

If two threads use the same normal variable, at least one writes, and neither happens before the other, we have a **data race**. That is undefined behaviour, not merely "an old value".

There are two more orders. `memory_order_relaxed` makes only the variable itself atomic and promises nothing about other data. `memory_order_seq_cst` is the default. In addition to acquire and release, all these operations have one common order that all threads agree on. It is the easiest to reason about, and it can cost more.

**Why the bug hides.** Processors of the x86 family keep two stores in their order. An ARM processor may show them to others in another order. So a program with a missing `release` can run for a year on the developer's PC and fail on the robot. (Even on x86 the *compiler* may reorder.)

```cpp
// fragment: the publication bug that acquire/release prevents (not compiled)
buf_[t & (N - 1)] = v;
tail_.store(t + 1, std::memory_order_relaxed);   // BUG: no release, the consumer may see the index before the data
```

### Proof that the ring is correct

Two things must be shown.

**The consumer never reads an unfinished frame.** Frame $k$ goes into place $k\bmod N$. The producer writes the frame and then stores `tail` $=k+1$ with release. The consumer reads frame $k$ only after an acquire load of `tail` gave some value $t>k$.

Which store wrote this $t$? Only the producer writes `tail`, so it was the store of $k+1$ or a *later* one. In both cases, the writing of frame $k$ is sequenced before that store. The store is a release and it synchronises with the load. The load is sequenced before the reading of the frame. This is a chain, so the write happens before the read.

(Older texts use the "release sequence" for the case of a later store. C++20 changed that definition. The argument here does not need it, because every store of `tail` is itself a release.)

**The producer never overwrites an unread frame.** Place $k\bmod N$ is used again for frame $k+N$. The producer writes it only if $(k+N)-h< N$, where $h$ is the value of `head` that it loaded. This means $h>k$, so the consumer has already finished frame $k$ and has stored a larger `head` with release. The producer loaded it with acquire. Again we have a chain: the read of the old frame happens before the new write.

If $h$ is out of date, it is too small. Then the ring looks fuller than it is, and we lose an opportunity but no data. Each thread may read its *own* counter with `relaxed`, because nobody else writes it. $\square$

### A box that always holds the newest frame

Now we build the latest-frame rule for two threads. The writer must never wait, and the reader must never see a frame that is half old and half new.

Two buffers are not enough. While the reader uses one of them, the writer would have to write into the other one. During this time there is no complete new frame anywhere.

With **three buffers** it works. The writer owns one (*back*), the reader owns one (*front*), and one lies in the middle. The writer fills *back* and then exchanges it with the middle. The reader exchanges *front* with the middle, if there is something new in it. One atomic number says which buffer is in the middle, and one extra bit says whether it is fresh.

**By hand.** Start: writer 0, middle 1, reader 2. The writer fills buffer 0 with frame A and exchanges: middle 0 (fresh), writer 1. It fills buffer 1 with frame B and exchanges: middle 1 (fresh), writer 0. Frame A was never read; it is replaced. Now the reader exchanges: it gets buffer 1 with frame B, and the middle is 2 (not fresh). At every moment, the three have three different buffers. So nobody can disturb anybody.

```cpp
// ---- fence E: a mailbox that always holds the newest frame (one writer, one reader) ----
#include <memory>
template <typename T>
class LatestBox {
  std::array<T, 3> buf_{};
  static constexpr unsigned FRESH = 4;               // bit 2: the middle buffer has not been read yet
  alignas(64) std::atomic<unsigned> middle_{1};      // bits 0 and 1: which buffer is in the middle
  alignas(64) unsigned back_ = 0;                    // touched by the writer only
  alignas(64) unsigned front_ = 2;                   // touched by the reader only
 public:
  T& back() { return buf_[back_]; }                  // the writer fills this buffer in place
  bool publish() {                                   // returns true if an unread frame was replaced
    const unsigned old = middle_.exchange(back_ | FRESH, std::memory_order_acq_rel);
    back_ = old & 3u;
    return (old & FRESH) != 0;
  }
  const T* take() {                                  // nullptr if nothing new; valid until the next take()
    if (!(middle_.load(std::memory_order_relaxed) & FRESH)) return nullptr;
    const unsigned old = middle_.exchange(front_, std::memory_order_acq_rel);
    front_ = old & 3u;
    return &buf_[front_];
  }
};

void test_latest_box() {
  struct Image { std::uint64_t id = 0; std::array<std::uint64_t, 512> px{}; };
  auto box = std::make_unique<LatestBox<Image>>();
  const std::uint64_t frames = 2000;
  std::uint64_t replaced = 0, taken = 0, last = 0;
  bool whole = true, newer = true;
  std::thread reader([&] {
    while (last < frames) {                          // the newest frame is never lost, so this ends
      const Image* im = box->take();
      if (!im) { std::this_thread::yield(); continue; }
      for (auto p : im->px) whole = whole && p == im->id;      // a torn image would mix two ids
      newer = newer && im->id > last;
      last = im->id; ++taken;
      std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
  });
  for (std::uint64_t i = 1; i <= frames; ++i) {
    Image& im = box->back();
    im.id = i; im.px.fill(i);
    if (box->publish()) ++replaced;
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  reader.join();
  assert(whole && newer && taken + replaced == frames);
  std::printf("latest-frame box: 2000 written, %llu read, %llu replaced unread, none torn, always newer\n",
              (unsigned long long)taken, (unsigned long long)replaced);
}
```

The exchange uses `acq_rel`, both orders in one step, because a buffer travels in both directions. When the writer gives a frame, the reader must see the complete frame. And when the reader gives a buffer back, its reading must be over before the writer writes into it.

In the test, each image is filled with its own number. The reader checks that all entries are equal. Of 2,000 frames, 553 were read and 1,447 replaced in one run. None was torn, each was newer than the one before, and the last one always arrived.

### Buffers that travel by number

Copying a frame into a queue costs time. Better: allocate a few images at the start, and let only their *numbers* travel. One ring carries the numbers of filled images to the worker. A second ring carries the numbers of free images back.

```cpp
// ---- fence H: a fixed pool of frame buffers; only their numbers travel between the threads ----
template <std::size_t N>
struct FramePool {
  struct Image { std::uint64_t id = 0; std::array<std::uint8_t, 4096> px{}; };
  std::vector<Image> images = std::vector<Image>(N);  // the only allocation, before the threads start
  SpscRing<int, N> free, filled;                      // each ring has one writer and one reader
  FramePool() { for (std::size_t i = 0; i < N; ++i) free.push(int(i)); }
};

void test_frame_pool() {
  FramePool<4> pool;
  std::atomic<bool> done{false};
  std::uint64_t captured = 0, lost = 0, used = 0;
  bool whole = true;
  std::thread worker([&] {
    for (;;) {
      const bool last_round = done.load();             // read this first, then look at the queue
      if (auto i = pool.filled.pop()) {
        const auto& im = pool.images[std::size_t(*i)];
        for (auto p : im.px) whole = whole && p == std::uint8_t(im.id);
        ++used;
        std::this_thread::sleep_for(std::chrono::microseconds(300));
        pool.free.push(*i);                            // finished reading: only now may the camera reuse it
      } else if (last_round) {
        break;
      } else {
        std::this_thread::yield();
      }
    }
  });
  for (std::uint64_t id = 1; id <= 1000; ++id) {
    if (auto i = pool.free.pop()) {
      auto& im = pool.images[std::size_t(*i)];
      im.id = id; im.px.fill(std::uint8_t(id));
      pool.filled.push(*i); ++captured;
    } else {
      ++lost;                                          // no free buffer: exactly what a camera driver does
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  done.store(true);
  worker.join();
  assert(whole && used == captured && captured + lost == 1000);
  std::printf("frame pool: 1000 offered, %llu used, %llu lost, 4 buffers, no copy, no allocation while running\n",
              (unsigned long long)used, (unsigned long long)lost);
}
```

This is the same life cycle as in V4L2, with "filled" and "free" in the place of DQBUF and QBUF. If there is no free image, the camera loses the frame. Memory use is fixed, nothing is allocated or released while running, and the question "may I overwrite this?" has a clear answer: only if the number came back.

### Locks and condition variables

Not every queue must be without locks. If a thread has nothing to do, it should sleep and not ask again and again. The standard tool is a **mutex** (a lock) together with a **condition variable**, on which a thread can sleep until another one wakes it.

A queue with these tools is a very common interview task. There are four points to get right.

**Test the condition again after waking up.** A thread may wake up without a reason (a **spurious wake-up**), or another thread may have been faster. The form `wait(lock, condition)` tests in a loop. A simple `if` is wrong.

**Change the state under the lock.** Otherwise the message can come between "I looked, there is nothing" and "I go to sleep", and the thread sleeps for ever.

**Limit the size.** Without a limit we are back at the queue that grows to four seconds.

**Plan the end.** On `close()`, all sleeping threads must be woken, finish the remaining items, and leave.

```cpp
// ---- fence F: a bounded queue that lets threads sleep, and can be shut down ----
#include <condition_variable>
#include <deque>
#include <mutex>

template <typename T>
class BlockingQueue {
  std::mutex m_;
  std::condition_variable not_empty_, not_full_;
  std::deque<T> q_;
  const std::size_t cap_;
  bool closed_ = false;
 public:
  explicit BlockingQueue(std::size_t cap) : cap_(cap) {}
  bool push(T v) {                                   // waits while full; false once closed
    std::unique_lock<std::mutex> lock(m_);
    not_full_.wait(lock, [&] { return closed_ || q_.size() < cap_; });
    if (closed_) return false;
    q_.push_back(std::move(v));
    lock.unlock();
    not_empty_.notify_one();
    return true;
  }
  std::optional<T> pop() {                           // waits while empty; nullopt once closed and drained
    std::unique_lock<std::mutex> lock(m_);
    not_empty_.wait(lock, [&] { return closed_ || !q_.empty(); });
    if (q_.empty()) return std::nullopt;
    T v = std::move(q_.front());
    q_.pop_front();
    lock.unlock();
    not_full_.notify_one();
    return v;
  }
  void close() {
    { std::lock_guard<std::mutex> lock(m_); closed_ = true; }
    not_empty_.notify_all();
    not_full_.notify_all();
  }
};

void test_blocking_queue() {
  BlockingQueue<int> q(4);
  std::atomic<long> sum{0};
  std::atomic<int> count{0};
  std::vector<std::thread> workers;
  for (int w = 0; w < 3; ++w)
    workers.emplace_back([&] { while (auto v = q.pop()) { sum += *v; ++count; } });
  for (int i = 1; i <= 1000; ++i) { const bool ok = q.push(i); assert(ok); (void)ok; }
  q.close();
  for (auto& w : workers) w.join();                  // all three wake up and leave
  assert(sum == 500500 && count == 1000 && !q.push(1));
  std::printf("blocking queue: 1000 items, 3 workers, sum 500500, all workers left after close()\n");
}

// Two cameras, each with its own lock. scoped_lock takes both without risking a deadlock.
struct Camera { std::mutex m; int frames = 1000; };
void move_frame(Camera& from, Camera& to) {
  std::scoped_lock both(from.m, to.m);
  --from.frames; ++to.frames;
}

void test_two_locks() {
  Camera a, b;
  std::thread t1([&] { for (int i = 0; i < 20000; ++i) move_frame(a, b); });
  std::thread t2([&] { for (int i = 0; i < 20000; ++i) move_frame(b, a); });    // opposite order
  t1.join(); t2.join();
  assert(a.frames == 1000 && b.frames == 1000);
  std::printf("two locks in opposite order: 40000 moves, no deadlock\n");
}
```

### Deadlock

A **deadlock** is a circle of waiting. Thread 1 holds lock A and wants B. Thread 2 holds B and wants A. Neither can continue.

It needs four conditions at the same time. A resource is held by only one thread. A thread keeps what it has while it waits. Nobody can take it away. And the waiting forms a circle. If we break one of them, there is no deadlock.

In practice we break the circle: all threads take the locks in the same order. Or we take all needed locks in one step with `std::scoped_lock`, which avoids the deadlock by itself. The test above moves frames in opposite directions 40,000 times and does not hang. Never call unknown code, for example a callback, while you hold a lock.

### A cache that several threads may use

Another common coding task is a cache with a limited size. When it is full, it removes the entry that was unused for the longest time (**LRU**, least recently used). In our system it could hold the prepared pictures of known persons.

We need two structures. A hash table finds an entry by its key. A linked list keeps the order of use, the newest at the front. The table does not store the value but the *position in the list*. So finding, moving to the front and removing the last entry all take constant time on average.

**By hand, with two places.** Put A, put B: the order is B, A. Get A: the order becomes A, B. Put C: there is no free place, so the last one, B, goes. Now the order is C, A.

For several threads, one lock protects both structures. Three details show experience.

A `get` also needs the full lock, because it changes the order. A lock that admits many readers at once would be wrong here.

The value is returned as a `shared_ptr`. If another thread removes the entry a moment later, our value stays alive until we have finished. A plain reference would point to released memory.

Slow work is done outside the lock. The new value is allocated before the lock is taken. The old one is handed to a local variable that was declared before the lock. Local objects are destroyed in reverse order, so the lock is released first and the old image after it.

```cpp
// A cache with a limited size: when it is full, the entry that was unused for the longest time goes
#include <list>
#include <unordered_map>
template <class K, class V>
class LruCache {
  using Item = std::pair<K, std::shared_ptr<const V>>;
  std::mutex m; std::list<Item> order;                          // front: used most recently
  std::unordered_map<K, typename std::list<Item>::iterator> where;
  const std::size_t limit;
public:
  explicit LruCache(std::size_t n) : limit(n) { assert(n > 0); }
  std::shared_ptr<const V> get(const K& key) {
    std::lock_guard<std::mutex> lk(m);                          // reading also changes the order
    auto it = where.find(key);
    if (it == where.end()) return nullptr;
    order.splice(order.begin(), order, it->second);             // move the entry to the front, no copy
    return it->second->second;
  }
  void put(const K& key, V value) {
    auto fresh = std::make_shared<const V>(std::move(value));   // allocate before taking the lock
    std::shared_ptr<const V> old;                               // released after the lock is gone
    std::lock_guard<std::mutex> lk(m);
    if (auto it = where.find(key); it != where.end()) {
      old = std::exchange(it->second->second, std::move(fresh));
      order.splice(order.begin(), order, it->second); return;
    }
    if (order.size() == limit) {
      old = std::move(order.back().second); where.erase(order.back().first); order.pop_back();
    }
    order.emplace_front(key, std::move(fresh)); where[key] = order.begin();
  }
  std::size_t size() { std::lock_guard<std::mutex> lk(m); return order.size(); }
};
void test_lru() {
  LruCache<char, int> c(2);
  c.put('A', 1); c.put('B', 2); assert(*c.get('A') == 1);
  c.put('C', 3);                                                // B was unused for the longest time
  assert(c.get('A') && !c.get('B') && c.get('C'));
  LruCache<int, int> shared(16); std::vector<std::thread> ts;
  for (int t = 0; t < 4; ++t) ts.emplace_back([&, t] {
    for (int i = 0; i < 20000; ++i) {
      int k = (i * 7 + t) % 40;
      if (auto v = shared.get(k)) assert(*v == k * k);
      else shared.put(k, k * k);
    }
  });
  for (auto& t : ts) t.join();
  assert(shared.size() == 16);
  std::printf("lru cache: A, B, A, C with two places -> B removed; 4 threads, 80000 look-ups, never more than 16 entries\n");
}
```

If many threads wait for this one lock, we split the cache into, say, 16 smaller ones. The hash of the key decides which one is responsible, and each has its own lock. The price is that the oldest entry is now found only within one part, not in the whole cache.

### Many producers and many consumers

With several producers, two of them could want the same place. The queue below, designed by Dmitry Vyukov, gives each place a **sequence number**, and each thread draws a **ticket**.

Place $i$ starts with the number $i$. A producer with ticket $p$ may write into place $p\bmod N$ only when its number is exactly $p$. After writing, it sets the number to $p+1$. This tells the consumer with ticket $p$: your item is ready. After reading, the consumer sets the number to $p+N$. That is the ticket of the producer that will use this place one round later.

**By hand, with $N=4$, place 1.** Its numbers are 1 (free for ticket 1), 2 (filled), 5 (free for ticket 5), 6 (filled), 9, and so on. The number never repeats, so an old value can never be confused with a new one.

How is a ticket drawn without a lock? With **compare-and-swap**: "if the counter is still $p$, set it to $p+1$, and tell me whether it worked". Only one thread can succeed for each $p$. The others look again.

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

Four producers and four consumers move 80,000 items. The test compares their number and their sum with the exact values, and ThreadSanitizer finds no race. This supports the design; it is not a proof.

One detail for experts: a structure is **lock-free** if some thread always makes progress, even if one is stopped at the worst moment. This queue does not quite reach that. If a producer is stopped after drawing a ticket and before writing, the consumers cannot pass this place. For real-time threads this matters: a stopped thread of low priority can delay an important one.

### The ABA problem

Linked structures without locks have a trap. Take a stack as a linked list: A on top, then B, then C. Thread 1 wants to remove A. It reads "the top is A, and the next is B". Then it is interrupted. Thread 2 removes A, removes B, releases B, and puts A back. Thread 1 continues: "is the top still A? Yes." The swap succeeds, and the top is now B, which no longer exists.

The value was A, then something else, then A again. That is why it is called **ABA**. The comparison saw the same value and could not know that the world had changed.

There are several remedies. One can put a counter next to the pointer and compare both. With **hazard pointers**, each thread announces which object it is reading, and nobody releases an announced object. This technique has been accepted for C++26. With **epochs**, removed objects are kept until all threads have passed a certain point. **RCU**, used in the Linux kernel, follows a similar idea: readers work without any lock, and the old version is released when no reader can still see it.

In a video pipeline, the best remedy is to avoid the problem. With a fixed pool and numbers instead of pointers, nothing is released while running.

## CPU performance: caches, page faults and SIMD

### Memory comes in lines

The main memory is slow compared with the processor: an access can take some hundred clock cycles. So there are small fast memories in between, the **caches**. The nearest one, L1, answers in about four or five cycles. Data move in blocks of 64 bytes, called **cache lines** on most of today's PCs. If we read one `float` of 4 bytes, its 15 neighbours come with it.

**Row or column?** Along a row, one of 16 accesses has to fetch a new line, and the processor even guesses the next lines in advance. Along a column, the next value lies 2,048 floats further, so each access needs another line.

**False sharing.** Two threads count in two *different* variables. They share no data. But if both variables lie on the same line, the line must travel between the two cores at every write. Each core takes it away from the other. Putting the variables on different lines, with `alignas(64)`, solves it.

**First touch.** The first write to new memory triggers page faults, as we saw in the part on real-time Linux.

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
  auto touch = [&] (char v) {                                 // write every byte, then read one byte per page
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

One run on our computer gave these times. The image of $2{,}048\times2{,}048$ floats: 1.8 ms along the rows, 10.7 ms along the columns. Two threads with 2 million additions each: 37.8 ms on one line, 9.1 ms on two lines. Writing 64 MB: 16.2 ms the first time, 3.8 ms the second time. Another computer gives other numbers. The ratios of about 6, 4 and 4 show the effect.

### SIMD: one instruction, eight numbers

**SIMD** means "single instruction, multiple data". With AVX2, one instruction works on 8 floats, with ARM NEON on 4.

The simplest way is to help the compiler. It must know that the input and the output do not overlap (the word `__restrict` promises this), and the loop should be simple. For special patterns, we can write the instructions ourselves as **intrinsics**, functions that stand for one instruction each. This is useful when the values must be sorted into another order, for example to separate mixed red, green and blue values. A program for many computers must first ask at run time whether the processor knows the instructions.

The test takes the three colour planes of a 1080p image, 6.2 million bytes, and computes $x\cdot a+b$ for each.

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
  auto time_it = [&] (auto fn, std::vector<float>& out) {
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

In one run the loop without SIMD took 1.94 ms, the version of the compiler 1.22 ms, and our own AVX2 code 0.74 ms. In another run the last two were equal, 0.72 and 0.74 ms. So we should not claim that our intrinsics are better.

Why is the gain not a factor of 8? Count the memory. We read 6.2 MB and write 24.9 MB, together 31 MB. In 0.74 ms that is 42 GB per second for one core. It is likely that the memory, not the arithmetic, is now the limit; a profiler would have to confirm it. This suggests a better plan than faster arithmetic: touch the memory less often. Convert the colours, change the size and normalise in *one* pass, and write the result only once.

The laboratory ends with a program that calls every test. The checking tool of this book compiles all C++ blocks of the chapter as one program, with warnings as errors, and runs it a second time under ThreadSanitizer.

```cpp
int main() {
  test_ring();
  test_blur();
  test_latest_box();
  test_frame_pool();
  test_blocking_queue();
  test_two_locks();
  test_lru();
  test_mpmc();
  test_moves();
  test_ownership();
  test_memory_effects();
  test_simd();
  std::printf("c++ laboratory passed\n");
  return 0;
}
```

### Rust for systems code

Rust is a younger language for the same kind of work. Its compiler rejects many of the errors of this chapter.

Every value has one **owner**. Passing a value to a function **moves** it, and the old name can no longer be used, except for simple types such as numbers. Instead of moving, we can **borrow**: either many references that only read (`&T`), or exactly one that may write (`&mut T`). The compiler checks that no reference lives longer than its value. In safe Rust, this excludes use after release and double release.

```rust
// fragment: an exclusive borrow prevents mutation while a shared view exists (compile-time error if uncommented)
let mut frame = vec![0u8; 1920 * 1080];
let view = &frame[..];          // shared borrow
// frame.clear();               // error[E0502]: cannot borrow `frame` as mutable because it is also borrowed as immutable
println!("{}", view.len());
```

For threads there are two marks. A type is **`Send`** if it may be handed to another thread. It is **`Sync`** if several threads may use it through shared references. The simple counted pointer `Rc` is neither, because its counter is not atomic. `Arc` has an atomic counter and is both, if its content is. A data race in safe Rust does not compile. A deadlock or a wrong order of steps is still possible.

Some things cannot be checked by the compiler, for example a call into a C library. They stand in a block marked **`unsafe`**. The word does not switch off all checks. It allows a few extra operations, and it says: here the programmer must prove the correctness. A ring buffer in Rust needs such a place, and exactly the acquire and release argument from above.

Rust and C++ usually meet through C functions. Three rules hold at this border: memory is released by the side that allocated it, exceptions and panics must not cross it, and the types must have the memory layout of C. In practice, the libraries for cameras, CUDA and TensorRT are used from C++, so many teams keep these parts in C++ and write new network and control code in Rust.

## GPU acceleration

### Keep the image on the GPU

A graphics processor (GPU) has thousands of simple computing units and very fast memory. It is good when the same operation is done for very many pixels. The small programs that run on it are called **kernels**. Chapter 38 explains how they are executed, and Chapter 39 how they are written.

The most important rule for a video pipeline is: the image goes to the GPU once and stays there. Preparation, network and most of the cleaning up run there. Only a small result, such as a list of boxes, comes back.

### Is arithmetic the limit, or memory?

A kernel can be slow for two reasons. The computing units are too slow, or they wait for data. The **roofline model** tells us which reason is possible.

Let $\Pi$ be the highest computing speed of the device (operations per second) and $\beta$ its memory speed (bytes per second). A kernel does $F$ operations and moves $B$ bytes. The quotient $I=F/B$ is its **arithmetic intensity**: the number of operations per byte.

The memory delivers $\beta$ bytes per second. For each byte we can do $I$ operations. So the memory allows at most $\beta I$ operations per second. The computing units allow at most $\Pi$. The smaller limit wins:

```math
\text{speed}\le\min(\Pi,\;\beta I).
```

Both limits are equal at $I=\Pi/\beta$, the **ridge point**. To the left of it, memory is the limit. To the right, arithmetic is.

**Example.** An imaginary device computes 20 trillion operations per second (20 TFLOP/s) and moves 200 GB per second. The ridge point is $20\cdot10^{12}/(200\cdot10^9)=100$ operations per byte.

Now take a convolution on a map with $56\times56$ places, 64 channels in and 64 out, and a $3\times3$ filter. Each output needs $64\cdot9$ multiplications and as many additions. So

```math
F=2\cdot56\cdot56\cdot64\cdot64\cdot9=231{,}211{,}008 .
```

The data are the input ($56\cdot56\cdot64=200{,}704$ values), the output (the same number) and the weights ($64\cdot64\cdot9=36{,}864$ values), together 438,272 values of 2 bytes: $B=876{,}544$. The intensity is $F/B=264$. This is above 100, so arithmetic is the limit.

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

With a $1\times1$ filter there are nine times fewer operations but almost the same data. The intensity falls to 31.7, and at most 6.3 TFLOP/s are possible. In a **depthwise** convolution, each channel is filtered alone. The intensity is only 4.5, and at most 0.9 TFLOP/s remain.

This explains a common surprise. A network with fewer operations can be *slower*. Depthwise layers save operations but hardly any data. It also shows why inference programs merge layers. If the result of one layer goes directly into the next, it need not be written to memory and read again.

The model gives an upper limit, not a prediction. A real kernel may be slower for other reasons.

### Pre-processing in one kernel

The network wants a small image, for example $640\times384$, in the order red plane, green plane, blue plane, with normalised values. The camera delivers a large NV12 image. The simple way is three steps: convert the colours, change the size, normalise. Each step reads and writes a whole image.

The better way starts at the end. For each value of the *result* we ask: which pixels of the camera image do I need? We read only those, compute the colour, normalise, and write once.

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

(This kernel is not compiled by the checker of this book, because it has no CUDA tools.)

Two details in this short code can cost accuracy without any error message.

**Where is the centre of a pixel?** Pixel 0 covers the interval from 0 to 1, so its centre is at 0.5. If we shrink an image with 1,920 columns to 640, the factor is 3. The centre of output pixel 0 is at $0.5\cdot3=1.5$ in the input. That is the centre of input pixel 1, because $1.5-0.5=1$. If we forget the halves, we compute $0\cdot3=0$ and take pixel 0. The whole image shifts by one input pixel. If training used the correct rule, all boxes are now slightly displaced.

**Which colour formula?** There are several standards for turning brightness and colour difference into red, green and blue (BT.601, BT.709), and two ranges: the values go from 0 to 255 or only from 16 to 235. A wrong choice makes the picture only a little too pale. People do not notice it, but the network was trained on other values.

So compare the output of your kernel, number by number, with the pre-processing that was used in training.

### Post-processing: non-maximum suppression

A detector often finds the same person several times, with boxes that lie almost on top of each other. **Non-maximum suppression** (NMS) keeps the best one.

First we need a measure for "almost the same". The **intersection over union** (IoU) of two boxes is the area that they share, divided by the area that they cover together.

**By hand.** Box 1 goes from $(0,0)$ to $(4,2)$, box 2 from $(1,0)$ to $(5,2)$. Each has the area 8. They share the part from 1 to 4, with area $3\cdot2=6$. Together they cover $8+8-6=10$. The IoU is $0.6$.

The algorithm: sort by score. Take the best box and keep it. Delete all others whose IoU with it is above a threshold, for example 0.5. Repeat with the best remaining box.

This goes step by step, but a GPU wants to do everything at once. The solution is to split the work. First, compute the IoU of all pairs *in parallel*. With $n$ boxes that is about $n^2/2$ pairs. Store for each box a row of bits: which later boxes would it delete? Then one thread goes through the boxes in order. If a box is not deleted yet, it is kept, and its row of bits is added to the list of deleted ones. With 64 bits per machine word, this second part needs only about $n^2/64$ steps.

**An important detail.** Only a box that is *kept* may delete others. Suppose A deletes B, and B would delete C, but A does not touch C. Then C stays, because B itself is gone.

**Several classes.** A person and a bicycle may overlap strongly, and both are correct. So NMS should run within each class. There is a trick to do it in one run: move the boxes of class $c$ by $10{,}000\cdot c$ pixels in both directions. Boxes of different classes then never overlap.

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

Both methods keep the same 77 of 296 boxes. With three classes, the trick keeps the same 143 boxes as three separate runs. In real projects one uses a ready library for this. The decision that remains is where it runs, and what must go back to the CPU.

## Streams, the timeline and small modules

### Doing three things at the same time

Each frame needs three steps on the GPU side: copy it in, compute, copy the result out. A **stream** is a list of such commands that are done in order. Commands in *different* streams may overlap, if the hardware has separate units for copying and computing. The memory on the CPU side must be **pinned**, which means that the operating system may not move it. Otherwise the copy may go through an extra buffer and make the CPU wait. NVIDIA describes the conditions in the [CUDA programming guide](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-c-programming-guide/index.html#overlap-of-data-transfer-and-kernel-execution).

**By hand.** Copying in takes 3 ms, computing 8 ms, copying out 1 ms. A frame arrives every 10 ms.

*One stream.* The steps do not overlap. Each frame occupies the GPU for 12 ms, so at most $1000/12=83$ frames per second are possible. But 100 arrive. Every frame adds 2 ms of delay, and after 1,000 frames the delay is about 2 seconds.

*Overlapping streams.* While frame 1 is computed, frame 2 is copied in. The slowest unit needs 8 ms, which is below 10. So nothing piles up, and each frame needs exactly 12 ms.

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
        print("%3d kernels, %4.0f us of GPU work: %-19s starting takes %.1f%% of the total time"
              % (kernels, compute_us, label, 100 * kernels * launch_us / (kernels * launch_us + compute_us)))
```

The program shows 111 ms on average for the first 100 frames and 1,911 ms for the last 100 with one stream, and a constant 12.0 ms with overlap. Overlap raises the throughput. It cannot make a single frame faster than the sum of its steps.

### The cost of starting kernels, and CUDA graphs

The CPU must start every kernel, and each start costs a few microseconds. With 200 small kernels this adds up.

**By hand.** 200 kernels need together 2 ms on the GPU. Each start costs 5 µs, so all starts cost $200\cdot5=1{,}000$ µs $=1$ ms. In the simple model where starting and computing do not overlap, the total is 3 ms. One third of it is overhead. Compared with the pure work, the time grew by 50 percent.

A **CUDA graph** records the whole sequence once and then starts it with a single call. In our example we assume 0.3 µs per kernel. That is $0.06$ ms of overhead, or 2.9 percent of the total. With only 20 large kernels the share falls from 4.8 to 0.3 percent, and it hardly matters.

The model is pessimistic when the kernels are long. Then the CPU starts the next kernel while the GPU still works on the last one, and the starts are hidden. Exercise 156.11 looks at this case.

A graph has a fixed structure. The kernels, their order and the memory addresses are recorded. Parameters of a node, such as a pointer or a size, can be updated later. But a new node or another type of node needs a new graph. If the input size changes, a common solution is one graph for each of a few sizes, for example for batches of 1, 2, 4 and 8, and the input is filled up to the next size.

### Reading a timeline

The tool **Nsight Systems** shows all CPU threads and all GPU streams on one time axis. It is like an X-ray image of the pipeline. Four patterns appear again and again.

*Small gaps between the kernels, while the CPU is busy.* The GPU waits for the next start. Merge kernels, or use a graph.

*Copies and kernels never overlap.* There is only one stream, or the memory is not pinned.

*The CPU waits for a long time in a "synchronize" call in each frame.* The program needs a value from the GPU before it can go on, for example the number of boxes. Do the next step on the GPU as well, or read the value one frame later.

*Every few seconds one frame is much longer.* Something else is using the GPU, the processor or the disk. Record all processes, and look at what happens at that moment.

Only when the timeline is full does it make sense to improve a single kernel. For this there is **Nsight Compute**. It shows for one kernel where it lies under the roofline and why its threads wait.

**Why this order?** A kernel takes 10 percent of the time, and we make it twice as fast. The total falls by only 5 percent. If the GPU is idle half of the time, removing the gaps can bring far more.

### Small modules: one memory for all

A module such as NVIDIA's Jetson has the processor, the GPU, the ISP, the video codec and special units for networks on one chip. All share the same memory. The AGX Orin with 64 GB, for example, has 204.8 GB/s for everything together, and power settings between 15 and 60 W.

This has two sides. No copy between CPU and GPU is needed, because both can use the same memory. But everybody also shares the speed. A CPU thread that copies images slows down the network on the GPU.

**What goes wrong.** Memory that both sides use may not be cached for the CPU. If the CPU then reads a result element by element, each access goes to the slow main memory. Copying the result once into normal memory is faster.

The special units for networks (**DLA**, deep-learning accelerator) need less energy than the GPU, but they know only certain layers. If one layer in the middle is not supported, the data must go to the GPU and back. Each change costs time. A network of which 95 percent run on the DLA can therefore be slower than on the GPU alone. It is best to give the DLA a *whole* network that it supports completely, and to use the GPU for another one at the same time.

### When the accelerator does not know a layer

This is a frequent interview question about devices with special chips. I would try the options in this order.

First, replace the layer by one that is supported and nearly the same, for example a simpler activation function, and train for a short time again. Second, write the layer as a combination of supported ones; a large filter can become several small ones. Third, move the unsupported layers to the end or the beginning of the network, so that there is only one change of device. Fourth, write an own kernel, if the manufacturer allows it. Fifth, run this part on the CPU, but measure the cost of moving the data. Last, choose another network or another chip.

The first question, however, comes before all of these: how much of the total time does this layer take on each device? Without this number the order is only a guess.

## Inference engines and quantisation

### What an inference engine does

A network that was trained in PyTorch can run in PyTorch. But a training framework is made to be flexible. An **inference engine** gives up flexibility and gains speed. It knows the whole network in advance, and it knows on which chip it will run.

NVIDIA's engine for its GPUs is **TensorRT**. Usually the network is first exported to **ONNX**, a file format that lists all operations and their connections. Then TensorRT builds a plan in two phases.

*First it simplifies the network.* Parts that never change are computed once in advance. Layers are merged (**fused**): a convolution, its bias and its activation become one kernel. As the roofline example showed, this saves trips to memory. Unnecessary copies are removed.

*Then it measures.* For each layer there are several possible kernels, called **tactics**. TensorRT runs them on the actual device and keeps the fastest.

The result is also called an **engine**. It fits one type of GPU and one version of TensorRT. So it is built on the target device, or on an identical one, and its version is recorded together with the model.

**What goes wrong.** Three things are typical. The network contains an operation that the export or the engine does not know. Then we rewrite the operation, or we write an extension, a **plugin** (since TensorRT 10 with the interface `IPluginV3`). Second, the results differ slightly from those in training. So compare the accuracy on a validation set and do not assume that it is equal. Third, the build takes minutes, because so many kernels are timed.

For the last point there is the **timing cache**. It stores the measured times, so that a layer that was seen before need not be measured again. This also makes builds more repeatable. Without it, a small disturbance in the measurement can lead to another choice, and two engines from the same model differ slightly.

Other manufacturers have similar tools: OpenVINO for Intel hardware, and special compilers for the network units in phones. ONNX Runtime can pass the work to several of them.

### Inputs whose size changes

A camera always delivers the same size. A server may receive one image or sixteen. For this, an **optimisation profile** gives three sizes for each input: the smallest, the largest, and the one for which the kernels are timed (*opt*).

The engine then works for all sizes in the range, but it is tuned for one of them. If you build for batch sizes 1 to 16 with *opt* 8, a batch of 1 may be slower than in an engine built only for 1. Some tactics are available only if all three sizes are equal. So give a camera path a fixed size. One engine may also contain several profiles.

### Exchanging the weights

A new model version often has the same structure and only new weights. If the engine was built with this in mind, the weights can be replaced without a new build. This is called **refitting**. The new weights must have the same number, type and layout. There is a price: some mergers of layers are not possible, because they would mix the weights with something else. And no inference may run while the weights are being exchanged. An engine can even be shipped without weights and be filled on the device.

### From real numbers to 8 bits

Networks are usually trained with 32 or 16 bits per number. With 8-bit integers (**INT8**), only half of the 16 bits must be moved, and many chips have special fast units for them. This conversion is called **quantisation**.

With 8 bits we use the whole numbers from $-127$ to $127$. We choose a **scale** $s$. The number $x$ is stored as $q$, and read back as $\hat x$:

```math
q=\mathrm{clip}\Big(\mathrm{round}\Big(\frac xs\Big),-127,127\Big),\qquad \hat x=s\cdot q .
```

The word *clip* means: whatever lies outside is set to the nearest end.

**By hand.** We want to cover the range from $-8$ to $8$. So $s=8/127=0.063$. The value $x=1$ gives $1/0.063=15.9$, rounded 16, and read back $16\cdot0.063=1.008$. The error is $0.008$. The value $x=12$ gives 190.5. It is clipped to 127 and read back as $8$. The error is 4.

There are two kinds of error, and they pull in opposite directions. The **rounding error** is at most $s/2$ and gets smaller with a smaller range. The **clipping error** hits large values and gets smaller with a larger range.

How large is the rounding error on average? The distance to the nearest step can be anywhere between $-s/2$ and $s/2$. If all distances are equally likely, the mean of the squared error is

```math
\frac1s\int_{-s/2}^{s/2}e^2\thinspace de=\frac1s\cdot\frac{2}{3}\Big(\frac s2\Big)^3=\frac{s^2}{12} .
```

**What happens in the multiplication?** With $w\approx s_wq_w$ and $x\approx s_xq_x$, a sum of products becomes

```math
\sum_iw_ix_i\approx s_ws_x\sum_iq_{w,i}\thinspace q_{x,i} .
```

The sum contains only whole numbers. The scales are applied once at the end. Each product is at most $127\cdot127=16{,}129$, far too large for 8 bits, so the sum is kept in 32 bits.

This form is **symmetric**: zero is in the middle. An **asymmetric** form adds a shift, the *zero point*. It uses the numbers better if all values are positive, for example after ReLU. TensorRT uses the symmetric form.

### Choosing the range: calibration

For the weights we know all the values. The values between the layers, the **activations**, depend on the image. So we send some hundred typical images through the network and observe the values. This is **calibration**. Then we choose the largest value $c$ that can still be represented. The scale is $s=c/127$.

The obvious choice is the largest value ever seen. The test shows why this can be bad. It takes 200,000 normally distributed values and adds 200 values with a much wider spread, one in a thousand.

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

The largest value is 27.8. With this range, $s=27.8/127=0.219$, and $s^2/12=4.0\cdot10^{-3}$. This is exactly the error in the table. So 99.9 percent of the values suffer from a coarse grid because of a few rare ones.

If we stop at 8.7 (the 99.99th percentile), the error of the normal values falls to a tenth, $4.0\cdot10^{-4}$. At 3.4 it falls to $9.7\cdot10^{-5}$. But now the *total* error is larger, because the rare values are cut off.

Which is right? That depends on whether the rare values matter. A few large activations may be noise, or they may be the only sign of a person at the edge of the image. The numbers cannot tell us. Only the accuracy of the whole network on new images can.

There are four usual rules for $c$. **Max** takes the largest value. **Percentile** ignores a small share at the top. **MSE** takes the $c$ with the smallest mean squared error. **Entropy** compares two histograms, that of the original values and that of the quantised ones, and takes the $c$ for which they are most similar, measured by the Kullback–Leibler divergence (Chapter 4). TensorRT used this last method for many years.

### One scale per layer or one per channel?

The weights of a layer form channels. One channel may have much larger weights than another.

**By hand, with 4 bits** (the whole numbers from $-7$ to $7$). The largest weight in channel A is 2.5, in channel B 0.1. With *one* scale for both, $s=2.5/7=0.357$. The largest weight of channel B becomes $0.1/0.357=0.28$, rounded 0. So *all* weights of channel B become zero. The channel is dead. With its own scale $s_B=0.1/7=0.0143$, channel B uses all its 15 levels.

This is **per-channel** quantisation. It costs almost nothing, because each output channel is multiplied by its own scale only once at the end. For weights it is the normal choice.

### Which layers may be coarse?

Layers react differently. A simple test quantises *one* layer and leaves all the others exact, then measures the error at the output, and repeats this for every layer. This is a **sensitivity analysis**.

The next program does two things. It compares the rules for calibration, and it tests a small network with four layers. In the third layer, four channels have weights that are 25 times larger.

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

**The rules.** Max chooses 25.2, MSE 14.8, the 99.99th percentile 9.2, entropy 7.9, and the 99.9th percentile 3.5. The smallest squared error belongs to the MSE rule, of course, because it searches for exactly that. Each rule is best for its own goal, and none of these goals is the accuracy of your network. (The maximum differs from that of the first test because new random values are used.)

**The layers, with 4-bit weights.** With one scale per layer, the third layer is by far the most sensitive. The error at the output is 0.38, against 0.13 to 0.19 for the others. With one scale per channel, all four lie between 0.11 and 0.13. So the layer did not need more bits. It needed better scales.

**Mixed precision.** Start with 8 bits everywhere: the error is 0.013. Now give 4 bits to the least sensitive layer, then to the next one, and so on. The errors are 0.11, 0.16, 0.22 and 0.25. In a real project we would draw this curve with the task accuracy and choose a point on it. The test of single layers is only a guide, because the errors of several layers act together. The final combination must be tested as a whole.

### Training with quantisation

If the loss is still too large, we continue the training for a short time and round the numbers in the forward pass. The network learns weights that tolerate the rounding. This is **quantisation-aware training** (QAT).

One problem must be solved. The rounding function is a staircase. Its derivative is zero almost everywhere, so no gradient would pass. The trick is to round in the forward pass and to pretend in the backward pass that the function was $\hat x=x$ (inside the range). This is the **straight-through estimator**. Chapter 45 explains it in detail.

### Who decides about the precision?

Here the tool changed, and old tutorials are misleading.

In the older way, the user only *allowed* INT8. The engine received sample data, computed the scales itself, and chose the precision of each layer by speed. This is called implicit quantisation.

TensorRT 10 declared this way outdated, and TensorRT 11 removed it. Now the network itself says where numbers are converted. Two operators are written into the ONNX file: **Q** (quantise) and **DQ** (convert back), each with its scale. A tool such as NVIDIA's Model Optimizer inserts them. The network is **strongly typed**: the type of each number is written in the graph, and the engine only follows it.

The advantage is that the same quantised network can be tested in the training framework, before any engine exists.

The place of the operators matters. A DQ before a convolution and a Q after it are merged with it into one INT8 convolution. If a pair stands where it cannot be merged, the numbers are really converted there and back. That costs time and accuracy. So follow the placement rules of the tool, and look into the build log to see which type each layer got.

### Half precision has its own trap

With 16-bit floating point (**FP16**) there is usually no calibration, and often no loss. But such a number has only 10 bits after the leading one. Between 4 and 8, the distance between neighbours is $4/1024=0.0039$.

**By hand.** The sum is already 4.0 and we add 0.001. The next number above 4.0 is 4.0039. The result 4.001 is closer to 4.0, so it is rounded back. The sum never grows again.

```python
vals = np.full(100_000, 1e-3, dtype=np.float16)
acc16 = np.float16(0)
for v in vals[:20000]: acc16 = np.float16(acc16 + v)
print("sum of 20,000 x 0.001: fp16 accumulator %.3f, fp32 accumulator %.3f (exact 20.000)"
      % (float(acc16), float(vals[:20000].astype(np.float32).sum())))
```

After 20,000 additions, the 16-bit sum is 4.0 instead of 20. The 32-bit sum is 20.008. The small rest comes from the value 0.001 itself, which cannot be stored exactly in 16 bits. So long sums need a 32-bit accumulator. A second limit is the largest number, 65,504. In attention layers or normalisations, intermediate values may exceed it and become infinite.

### "INT8 lost four points of accuracy. Walk me through it."

This is one of the most common questions about deployment. The mistake is to start changing calibration rules at once. First find out *where* the points are lost. Change one thing at a time.

**First, is the comparison fair?** Use the same images, the same pre-processing and the same post-processing for both. In many projects, the camera program shrinks the image in another way than the training code. Then the quantisation is innocent. Test this by running the *original* network in 32 bits with the pre-processing of the device.

**Second, is it the engine or the 8 bits?** Build an engine with 16 or 32 bits. If it already loses points, the export or an operator is guilty, not the quantisation. A classic is the resizing layer, which has several definitions for the pixel centre.

**Third, does the loss already appear in the training framework?** Run the network with the Q and DQ operators there. If the loss is the same, the scales are bad. If the loss appears only in the engine, the engine does something else than the graph.

**Fourth, who loses?** Divide the validation set: day and night, small and large objects, each class. A loss of 4 points on average may be 1 point by day and 15 at night. Then the calibration images probably contained no night images.

**Fifth, which layer?** Compare the intermediate results of both versions, layer by layer. NVIDIA's tool Polygraphy does this. The first layer where the difference *jumps* is the first suspect. In addition, switch single layers back to 16 bits and see which one returns the most points. This is the sensitivity analysis from above.

**Now the repair, from cheap to expensive.** Better calibration images. Scales per channel. Another rule for the range. The few sensitive layers in 16 bits, often the first and the last ones. Then QAT. In the end, measure again: the accuracy for each group of images, and the time on the device. Sixteen bits in the wrong place can cost all the speed that was gained.

## Batching, scheduling and edge constraints

### Is a batch good for a camera?

A GPU works more efficiently if it processes several images together, a **batch**. Each call has a fixed cost, and a batch shares it.

**By hand.** Suppose each call costs 4 ms plus 1.5 ms per image. One image takes 5.5 ms, so $1000/5.5=182$ images per second are possible. Four images take $4+4\cdot1.5=10$ ms, so 400 per second. Sixteen take 28 ms, so 571 per second.

But the images must first arrive. At 120 images per second, one comes every 8.3 ms. In a batch of 4, the first image waits for three others, 25 ms, and the last one does not wait. The average is 12.5 ms. In a batch of 16, the average is 62.5 ms.

```python
overhead_ms, per_item_ms = 4.0, 1.5
for b in (1, 4, 16):
    service = overhead_ms + per_item_ms * b
    print("batch %2d: service %5.1f ms, throughput %5.0f items/s, added wait to fill batch at 120 items/s %5.1f ms"
          % (b, service, 1000 * b / service, 1000 * (b - 1) / 120 / 2))
```

Look at the numbers together. Only 120 images per second arrive, and a batch of 1 can already process 182. So here a batch brings nothing but delay.

The rule: a single camera uses batch size 1. Several cameras that expose *at the same time* form a natural batch, because nobody waits. A server for many users collects images for a short maximum time, for example 5 ms, or until the batch is full.

### Many small limits: the slowest frames

Often a budget is given for p99, and one is tempted to add the p99 of the stages. Is this allowed?

Suppose that three stages each exceed their limit in 1 percent of the frames. The total can exceed the *sum* of the limits only if at least one stage exceeds its own. This happens in at most $1+1+1=3$ percent of the frames. So the sum of three p99 values is a safe limit only for p97. In practice it is often far too pessimistic, because the slow moments rarely coincide. But if all stages are slow at the same time, for example because the chip is hot, it is not. So measure the total for each frame, and do not compute it from the parts.

A related trap is the **cascade**. A small network looks at every frame (8 ms). If it finds something, a larger one checks it (20 ms), which happens in 20 percent of the frames. In half of these, a third one follows (15 ms). The average is $8+0.2\cdot20+0.1\cdot15=13.5$ ms. But 10 percent of the frames need all three: $8+20+15=43$ ms. Since 10 percent is more than 5 percent, the p95 is also 43 ms. A cascade saves energy and average time. It does not save the worst case.

### Heat

A device in a closed box has another limit: heat. If the chip becomes too hot, it lowers its clock to protect itself (**throttling**), and everything becomes slower. This happens only after minutes, so a short benchmark does not show it.

A simple model has two numbers. The **thermal resistance** $`R_{\text{th}}`$ says how many degrees the chip gets warmer per watt, when we wait long enough. The **time constant** $\tau$ says how fast this happens. With power $P$ and the temperature $`T_{\text{amb}}`$ in the box:

```math
\tau\frac{dT}{dt}=T_{\text{amb}}+P\cdot R_{\text{th}}-T .
```

In words: the temperature moves towards the final value $`T_{\text{amb}}+P R_{\text{th}}`$, and the further away it is, the faster it moves.

**By hand.** The box has 35 °C, $`R_{\text{th}}=1.6`$ °C per watt, $\tau=120$ s, and the limit is 95 °C. At 30 W the chip ends at $35+30\cdot1.6=83$ °C. That is fine. At 45 W it would end at $35+72=107$ °C. That is too hot.

When is the limit reached? The solution of the equation is $T(t)=35+72\thinspace(1-e^{-t/120})$. After 60 s this is 63 °C, and all looks well. The limit of 95 °C is reached when $1-e^{-t/120}=60/72$, so $e^{-t/120}=1/6$ and $t=120\ln6=215$ s. A test of one minute shows nothing. After three and a half minutes the clock falls.

How far does it fall? The chip may use only $(95-35)/1.6=37.5$ W. The power of a chip grows with the clock $f$ and with the square of the voltage. If the voltage stays the same, the power is proportional to $f$. If the voltage can be lowered in step with the clock, it is proportional to $f^3$. Reality lies between. Our program uses $f^2$ as a compromise. Then $f^2=37.5/45$, so $f=0.913$, and a computation of 20 ms takes $20/0.913=21.9$ ms. With $f^3$ it would be 21.3 ms.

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

The simulation agrees: after 10 minutes at 45 W, 22 ms instead of 20. The numbers of our device are invented. The method is general: test under full load, in the real box, at the highest outside temperature, and for several times $\tau$.

### How much data moves per second?

The last lines of the program add up the memory traffic of four cameras. The capture writes $4\cdot60\cdot3.11$ MB $=746$ MB per second. The pre-processing reads the same amount. It writes images of $640\cdot384$ pixels with 3 colours and 2 bytes, together 354 MB per second, and the network reads them. The sum is $746+746+354+354=2{,}200$ MB per second.

Compared with 204.8 GB per second this is little. But the network's own traffic comes on top, and that of the encoder and the display. A design document should have a table for the memory traffic next to the one for the time.

### Energy: the second budget

Suppose the task says "at most 5 W". Power is energy per time, so count the energy per image. Let the device use 2 W when idle, and let one image cost 0.2 joule more. Then at $n$ images per second it uses $2+0.2n$ watts. At 10 images per second this is 4 W. At 30 it is 8 W, too much. The limit is $(5-2)/0.2=15$ images per second.

So a network that is fast enough may still be too expensive. The best ways to save are often outside the network: process fewer frames when nothing moves, and use a tracker between the detections (Chapter 154). Or use a special unit that needs less energy per image.

For a whole design under limits of time and power, I would go in this order. Fix the end points and the percentile of the time limit. Measure the empty system: camera, transfer and output, without any network. What remains is for the network. Measure two or three candidate networks *on the real device, warm, with the other programs running*. Choose by accuracy among those that fit. Then decide what happens in a bad moment: a lower frame rate, a smaller network, or a safe stop.

### Updates and tracking

New models reach the devices over the network. They need version numbers, a test on a few devices first, and a way back to the old version (Chapter 87). For devices without a network, see Exercise 156.29.

The tracker that connects detections over time is explained in Chapter 154. For some tens of objects its arithmetic is small compared with the network. There is one exception: if each person is recognised by a second network, the work grows with the number of people. Then put all people of a frame in one batch, and do it only for new or uncertain tracks.

### When dropped frames confuse the tracker

A tracker predicts where a person will be in the next frame. For this it needs the time between the frames. If frames are dropped, this time changes.

**By hand.** A person moves at 300 pixels per second. In 16.7 ms that is 5 pixels, in 33.3 ms it is 10. If one frame was dropped and the tracker still assumes 16.7 ms, it searches 5 pixels behind the person. So always pass the real capture time, never "one step".

### Trace a busy GPU with one waiting place

The next task checks whether you can keep three things apart: the age of the result, the use of the worker, and the use of the buffer.

A camera takes images at 0, 10, 20, 30 and 40 ms. There is one waiting place, and a new image replaces the old one there. For each image the worker needs 1 ms of preparation, then 20 ms on the GPU, which reads the camera buffer during the whole time, then 3 ms to publish the result. Only then does it take the next image. Which images are processed? How old are the results? When can each buffer go back to the driver?

**Step by step.** Image 0 starts at once. The GPU is ready at $1+20=21$, and the result is published at 24. Meanwhile image 10 waited and was replaced by image 20. At 24 the worker takes image 20. Its GPU work ends at $24+21=45$, the publishing at 48. Meanwhile image 30 was replaced by image 40. At 48 the worker takes image 40. It ends at 69 and 72.

The images 0, 20 and 40 reach the tracker, 10 and 30 are lost. The ages are $24-0=24$, $48-20=28$ and $72-40=32$ ms. The results come every 24 ms, but the tracker must use the distance of the *captures*, 20 ms.

The buffers of the processed images are free at 21, 45 and 69, when the GPU has finished reading, and not at 24, 48 and 72. The buffers of the lost images are free as soon as they are replaced.

**What goes wrong.** Giving work to the GPU does not mean that the work is done. A program that returns the buffer right after the start of the kernel lets the camera write into it while the GPU still reads. The result is an image with a new upper half and an old lower half, only sometimes. Wait for the event that says the GPU is finished.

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

**Measure first.** On the CPU, `perf` interrupts the program many times per second and notes which function is running. The result is often drawn as a **flame graph**: the wider a bar, the more time its function used. For the GPU we have the timeline of Nsight Systems and the single-kernel view of Nsight Compute.

**Find errors.** A debugger (`gdb`) stops the program and shows its state. After a crash, a *core dump* keeps that state for later. The sanitizers find memory errors and data races on the CPU, and NVIDIA's `compute-sanitizer` does something similar for GPU kernels.

**Test on five levels.** A test for each kernel compares it with a slow and simple version, as we did for the blur. A test with stored images compares the results with known ones, with a tolerance, because rounding may differ. A test for time runs on the target device and fails if p99 becomes worse. A **replay** sends recorded camera data through the whole program, with the original time stamps, so that an error from the field can be repeated in the office. And a long test over many hours finds leaks, heat and rare races.

**Containers.** A container is a package with the program and all its libraries. So the program runs in the same environment everywhere. But the GPU *driver* is not in the package; it belongs to the machine. Therefore the libraries in the container and the driver outside must fit together. On a Jetson, the container must match the installed system version (JetPack). And a program built for an x86 PC does not run on the ARM processor of a small module. It must be compiled for it, on the device or with a cross compiler.

## Real-time view synthesis and telepresence

**Telepresence** shows a distant person in three dimensions, as if they sat on the other side of the table. Several cameras record the person. A program computes a 3D description, sends it over the network, and the other side draws it for the exact position of the viewer's eyes.

All topics of this chapter meet here. The cameras must expose at the same time. The reconstruction must keep up with the frame rate. The data must fit through the network. And there are *two* time limits. In a conversation, the delay from person to person should stay at a few hundred milliseconds at most. But when the viewer moves their head, the picture must follow within a few tens of milliseconds, or it seems to swim. So the drawing for the new eye position is done on the viewer's own device, from the last 3D description that arrived. It does not wait for the network.

Chapter 157 explains the methods for the 3D description, and calculates the data rates.

## Worked design: a 60 fps multi-camera person tracker on an embedded GPU

**The task.** Four cameras with 1080p, a global shutter and 60 frames per second. Find up to 10 people with their body points, compute their 3D position, and send it to a robot controller within 50 ms in 99 percent of the cases. The module may use 30 W.

### Two conditions, not one

Many candidates add the times of all steps, get a number below 50 ms, and are satisfied. This is only half of the check.

**Condition 1, the latency.** The sum of all steps, plus the waiting, must be below 50 ms.

**Condition 2, the throughput.** A new set of four images arrives every 16.7 ms. Every worker, above all the GPU, must finish its part of one set in less than 16.7 ms.

**A plan that fails.** Suppose the pre-processing takes 2 ms on the GPU and the network 18 ms for four images. The sum of all steps may be 36 ms, well below 50. But the GPU needs $2+18=20$ ms per set. It can do at most $1000/20=50$ sets per second, and 60 arrive. At least one set in six is lost. And the waiting set can be up to 16.7 ms old, so the worst age is about $36+16.7=52.7$ ms, above the limit.

### A budget that works

We start at the period. The GPU should be busy for at most about 70 percent of it: $0.7\cdot16.7=11.7$ ms. With 2 ms for the pre-processing, about 9 ms remain for the network, for all four images together. This is a *demand* on the network, and the first thing to measure. We choose the network size, the resolution and INT8 so that it is met.

| Step | Time | Where |
|---|---|---|
| Middle of the exposure to its end (exposure 4 ms) | 2 ms | sensor |
| Reading out and transfer | 8 ms | sensor, link |
| Pre-processing of four images | 2 ms | GPU |
| Network, batch of four images | 9 ms | GPU |
| Cleaning up, tracking | 3 ms | CPU |
| Matching people between cameras, 3D position | 2 ms | CPU |
| Output to the controller | 1 ms | CPU |
| **Sum** | **27 ms** | |

The GPU is busy for 11 of 16.7 ms, 66 percent. Normally no set waits. If one is disturbed, the next waits for one period at most before it is replaced. So even then the age is about $27+16.7=43.7$ ms, below 50. If heat makes the GPU 10 percent slower, it needs 12.1 ms, still below 16.7.

The times in the table are assumptions for the design. Each must be measured on the device.

The following simulation adds random delays of 1 ms on average to the GPU and to the CPU part, and up to 1 ms when the images arrive.

```python
def tracker_design(gpu_ms, n=60_000, period=1000 / 60, before=10.0, after=6.0, seed=1566):
    """Age of each result: `before` = half exposure and readout, `after` = CPU work, the GPU takes the newest set."""
    r = np.random.default_rng(seed)
    free, i, ages = 0.0, 0, []
    ready = np.arange(n) * period + before + r.uniform(0, 1, n)          # a set is ready to be processed
    while i < n:
        start = max(free, ready[i])
        while i + 1 < n and ready[i + 1] <= start: i += 1                # a newer set replaces the waiting one
        free = start + gpu_ms + r.gamma(2.0, 0.5)                        # jitter of the GPU, mean 1 ms
        ages.append(free + after + r.gamma(2.0, 0.5) - i * period)
        i += 1
    return len(ages) / n, np.percentile(ages, [50, 99])
for gpu in (11.0, 13.0, 20.0):
    share, (p50, p99) = tracker_design(gpu)
    print("GPU work %.0f ms per set: %5.1f%% of the sets used, median age %.1f ms, p99 %.1f ms" % (gpu, 100 * share, p50, p99))
```

With 11 ms of GPU work all sets are used, and 99 percent of the results are younger than 32.5 ms. With 20 ms, only 79 percent of the sets are used, the median age rises to 46.8 ms, and p99 is 56 ms. The task is not fulfilled.

### If the network really needs 18 ms

Then the plan must change. We have four choices. We can make the network smaller or lower the resolution. We can process only every second set, so that 33.3 ms are available, and let the tracker predict the positions in between. We can give a part of the work to another unit, such as the DLA, as long as the total latency still fits. Or we ask for stronger hardware. Which one is right depends on what the controller needs. A prediction over 16.7 ms is harmless for a walking person: at 1.5 m/s the way is 2.5 cm, and the error of the prediction is smaller still.

### The structure

One electric signal triggers all four cameras. One thread per camera takes the filled buffers and passes only their number on. A matching step builds sets with equal capture times.

A GPU thread takes the *newest complete set* from a box as in our `LatestBox`. The pre-processing and the network run as one graph. As soon as the GPU has finished reading, the buffers go back to the cameras.

A CPU thread does the tracking and the 3D part. Each message carries the capture time and the times of all steps. The capture thread and the output thread have real-time priority, their memory is locked, and nothing is allocated while running.

How many buffers? A buffer is held during the transfer, perhaps while waiting, and during the pre-processing. One is being filled, one waits for its partners or for the GPU, one is being read. With one in reserve, that makes four per camera. The test under load must show no gap in the sequence numbers.

### When something breaks

*One camera fails.* After a short time limit, the set is used with three images. Two views are enough for a 3D position, but it becomes less certain, and the message says so.

*The load is too high.* The older set is dropped, never queued. If many are dropped, the system switches to a smaller resolution or to 30 sets per second, and reports it.

*The results stop.* The controller must not trust an old position. It checks the capture time in each message. If it is too old, the robot slows down or stops. This check belongs to the receiver, because a dead sender cannot warn anybody.

### How we would prove that it works

Compare the INT8 network with the original one on recorded data, also separately for dark scenes and for people who hide each other. Measure the whole time with a light and a sensor, in the closed box, for hours, at the highest allowed temperature. Pull out a camera cable while it runs. And run the recorded data through the system after every change of the program.

## Interview questions with model answers

**"Your pipeline's latency grows over time. Why?"** One stage is slower than the camera, and the frames pile up in a queue without a limit. I would record the time of each frame before and after every stage and find the queue that grows. Then I limit this queue and keep only the newest frame. This stops the growth at once. Making the slow stage faster is the second step. I would also check whether it is slow from the beginning or only after some minutes. The second case points to heat.

**"Why can't you just use the timestamp when the frame arrives?"** Between the exposure and the arrival lie the readout, the transfer and perhaps a queue. This time is not constant. If the camera turns at 5 rad/s, an error of 12 ms is already an angle of 0.06 rad. So I use the time stamp of the driver or the hardware, find out which moment it describes, and correct it to the middle of the exposure. All sensors must use the same clock.

**"Why might a network with fewer FLOPs run slower on a GPU?"** Because the GPU may be waiting for memory and not for arithmetic. Depthwise layers do few operations per byte. In our example they can use only 0.9 of 20 TFLOP/s. In addition, many small layers mean many kernel starts. So I compare networks by their measured time on the target device.

**"How do you choose INT8 calibration?"** I take images that cover all conditions of the later use, also night and rain. For the weights I use one scale per channel. For the activations I compare the rules max, percentile, MSE and entropy, and I choose by the accuracy on *other* images, not by the squared error. If a few layers cause most of the loss, they stay in 16 bits. If that is not enough, I train with quantisation.

**"Explain acquire–release ordering in a ring buffer."** The producer first writes the frame, then stores the new counter with *release*. The consumer loads the counter with *acquire*, then reads the frame. If it sees the new counter, it also sees everything that the producer wrote before. Without this pair, the counter may become visible before the frame. The same pair is needed in the other direction, so that the producer does not overwrite a frame that is still being read.

**"How do you profile a GPU pipeline?"** First the whole timeline with Nsight Systems: are there gaps, do copies and kernels overlap, where does the CPU wait? Then the largest single kernel with Nsight Compute. In normal operation, each frame carries its own time stamps. I test under the real load and with a warm device.

## Hard interview questions with worked answers

**Q1 (jitter). "Average latency is 30 ms but every few seconds a frame takes 120 ms. Find the cause."** I would not guess but catch such a frame. Every frame has time stamps per stage, so I see *which* stage was slow. If it was waiting in a queue, I look at the stage behind it. At the same time I record what the system was doing, with Nsight Systems or `perf sched`.

Then I compare with the usual suspects. Memory is allocated in the loop. A thread of low priority holds a lock that is needed. A memory page is used for the first time. Another program uses the GPU, for example a video encoder. A log file is written to disk. The period is a good hint: if it happens every 5 seconds exactly, I look for something that runs every 5 seconds. Heat does not fit well, because it makes *all* frames slower for a long time.

**Q2 (accuracy loss). "After converting to TensorRT INT8, mAP dropped 4 points on night images only."** The first suspicion is that the calibration contained no night images. Then the ranges fit daylight. At night, some activations may be larger and are cut off, or much smaller and use only a few of the 127 steps.

I check this in two steps. Is the 16-bit engine good at night? If yes, the 8 bits are the reason. Then I compare the activation ranges by day and by night in the layers. The repair is to calibrate with both, and perhaps to keep the most sensitive layers in 16 bits. In future, the test reports day and night separately.

**Q3 (multi-camera). "A stereo depth pipeline gives good depth when static but warped depth when the robot turns."** The error depends on motion, so it is about time. There are two candidates. The cameras do not expose at the same moment. Then the distance between the two images of a point contains the motion as well. Or the shutter is rolling, and each row has its own time. Then the error changes from top to bottom.

*How large is it?* The robot turns at 1 rad/s, the focal length is 800 pixels, and the cameras are 5 ms apart. The picture moves by about $800\cdot1\cdot0.005=4$ pixels. A point with a true shift (disparity) of 20 pixels now has 16 or 24. The depth is proportional to one divided by the disparity, so it is wrong by the factor $20/16=1.25$ or $20/24=0.83$.

I test it by photographing a fast light pattern with both cameras. The remedy is a common trigger and a global shutter, or a calculation that knows the time of each row.

**Q4 (container). "The model runs in your development container but crashes on the device."** The container holds the libraries, but the driver belongs to the device. So I compare the versions of driver, CUDA and TensorRT. Then I check whether the engine was built on another type of GPU, and whether the program was compiled for x86 instead of ARM. A crash at the start speaks for these causes. A crash after some time speaks more for too little memory.

To avoid it, build the image from the one of the device manufacturer, build the engine on the target, and test each version on real hardware before it is delivered.

**Q5 (design trade-off). "You can afford either a larger model at 30 fps or a smaller one at 60 fps for a robot arm's visual servoing. How do you decide?"** The goal is the movement of the arm, not the accuracy of the detector. A result that is late describes an old position. If the target moves at 0.5 m/s, 33 ms more delay means 1.7 cm more error, unless we predict. The larger model reduces the measuring error, perhaps from 5 to 3 mm. In this example the fast model wins clearly. With an object that stands still, the larger model wins.

So I estimate both errors, then I test both models in the real control loop and measure the final error and the success rate.

**Q6 (memory model). "Your SPSC queue works on the x86 test rig but delivers corrupted frames on the ARM robot. The code uses relaxed atomics for the indices. Explain."** With `relaxed`, nothing connects the counter with the frame. The consumer may see the new counter and still read old pixels. An x86 processor shows the stores of one core to the others in their order, so the error hides there. An ARM processor may show them in another order.

The repair: store the counter with `release` and load it with `acquire`, for both counters. ThreadSanitizer would have reported the data race on the x86 machine as well, because it checks the rules of the language and not the behaviour of the processor.

**Q7 (vector growth). "A profile shows megabytes of memcpy every time a `std::vector<Frame>` grows, although `Frame` has a move constructor. Why?"** Probably the move constructor is not marked `noexcept`. When the vector grows, it must not lose its elements if an exception occurs. So it copies if moving could throw. One word repairs it. Often it is even better to write no move constructor at all, because the compiler creates a correct one if all members have one.

In a real-time loop the vector should not grow at all. I would call `reserve` at the start or use a fixed pool.

**Q8 (real-time Linux). "A 1 kHz control thread at SCHED_FIFO priority 80 occasionally misses its deadline by 2 ms. What do you check?"** The thread has a period of 1 ms, so it misses two whole periods. Priority 80 is high, so another normal program is not the reason. I check in this order.

Is it a real-time kernel? A normal one has long sections that cannot be interrupted. Are there page faults, so was `mlockall` called and the memory touched in advance? Does the thread share a lock with a less important one, without priority inheritance? Are there interrupts or other real-time threads on the same core? Does the core fall into a deep sleep? Does the thread run without pause, so that the protection against real-time threads stops it? The last suspect is the firmware of the computer, which can interrupt everything without the kernel's knowledge; the tool `hwlatdetect` finds such gaps.

To decide, I record the scheduler with `trace-cmd` and look at what ran in the 2 ms before the missed deadline. In comparison, `cyclictest` shows whether the system or only my program is late.

**Q9 (queueing). "The inference stage runs at 80 percent utilisation and the median latency is fine, but the p99 latency is three times the median. Should you buy a faster GPU?"** Not at once. The wait is about $\rho/(1-\rho)$ times the irregularity. At 80 percent the first factor is 4. There are two ways to reduce the product.

A faster GPU by 20 percent lowers $\rho$ from 0.8 to 0.67, and the factor from 4 to 2. But if I halve the irregularity, I gain the same factor of 2 without new hardware: the same input size each time, no allocation, no foreign program on the GPU. And if I keep only the newest frame, there is a limit for the wait. So first I find out where the variation comes from. If it is in the network itself, for example because of many detected people, I limit their number.

**Q10 (quantisation). "Explicit INT8 quantisation of your detector loses 3 points of mAP, and Polygraphy shows the first large divergence at a concatenation that merges two branches. What happened?"** A concatenation writes two groups of channels next to each other. If the result has *one* scale, both groups must use it. Suppose one branch has values up to 1 and the other up to 20. With the scale $20/127=0.157$, the first branch has only about 6 steps for its positive values. Its details are lost.

I look at the scales of both inputs and of the output. The remedies: bring both branches to a similar size (a normalisation before the merge), keep this place in 16 bits, or let the following layer use one scale per input group, if the tool supports it. If the ranges are already similar, give both inputs the same scale; then nothing must be converted.

**Q11 (zero copy). "Your Jetson pipeline captures at 60 frames per second but the CPU is at 70 percent. The trace shows `memcpy` in the capture thread and in a colour-conversion thread. Redesign it."** Both threads do work that the CPU need not do. The camera should write into a DMA buffer that the GPU can read too. Only its number goes through the queue. One GPU kernel does the colours, the size and the normalisation in one pass. When the GPU reports that it has finished reading, the buffer returns to the driver.

For one 1080p camera, each removed copy saves 187 MB per second of reading and the same of writing. I check two things afterwards: no gap in the sequence numbers, and the same accuracy as before, because the new kernel may treat colours or pixel centres differently.

**Q12 (codec latency). "Your teleoperation video has 180 ms of glass-to-glass latency over a local network. Where can the time be, and what would you change?"** A local network needs about 1 ms, so the time is in the devices. First I measure the total with a light and a sensor, then I add time stamps between the steps.

I expect the following. The camera and the display each cost about one to two frame periods. Two B-frames at 30 frames per second cost $2\cdot33=67$ ms. A lookahead costs one period for each frame it looks ahead. A jitter buffer made for the internet may hold 50 ms or more. The decoder may keep several frames.

I switch off B-frames and lookahead, use intra refresh, limit the size of each frame, shrink the jitter buffer to what the local network needs, and set the decoder to output each frame at once. Then I measure again. Doubling the frame rate also helps, because many of these delays are counted in frames.

## Exercises

**Exercise 156.1.** A pipeline has stages of 8, 15 and 6 ms, each on its own core. What are its maximum throughput and its minimum per-frame latency? What happens at 90 fps input?

*Solution.* The slowest stage decides the throughput: $1000/15=66.7$ frames per second. One frame needs at least $8+15+6=29$ ms. At 90 frames per second, the second stage receives $90-66.7=23.3$ frames per second more than it can process. Without a limit its queue grows by this number every second. After 10 seconds 233 frames are waiting, and the delay is $233\cdot15=3{,}500$ ms.

**Exercise 156.2.** Compute the arithmetic intensity of a fully connected layer with batch $B$, $n$ inputs and $m$ outputs in FP16, and the batch size at which it becomes compute-bound with a ridge point of 100.

*Solution.* Each of the $m$ outputs needs $n$ multiplications and $n$ additions, for each of the $B$ inputs. So there are $2Bnm$ operations. The data are $Bn$ inputs, $Bm$ outputs and $nm$ weights with 2 bytes each: $2(Bn+Bm+nm)$ bytes.

For $n=m$ the intensity is $2Bn^2/(4Bn+2n^2)$. Divide above and below by $2n^2$: $I=B/(1+2B/n)$. If $B$ is much smaller than $n$, this is about $B$. So a batch of about 100 reaches the ridge point.

The exact value follows from $B=100\thinspace(1+2B/n)$, so $B=100/(1-200/n)$. For $n=4{,}096$ this is 105. For $n\le200$ the ridge point is never reached. With batch 1, the intensity is about 1: the memory limits everything, because each weight is fetched for a single use.

**Exercise 156.3.** Why must the ring buffer capacity be a power of two in the laboratory's implementation?

*Solution.* The place is computed with `t & (N-1)`. If $N$ is a power of two, $N-1$ consists of ones in binary, for example $8-1=7=111_2$. The operation then keeps the last three bits, and these are the remainder of $t$ divided by 8. For $N=6$ it fails: $6-1=5=101_2$, and for $t=2=010_2$ the result is 0 instead of 2.

There is a second reason. The counters only grow and one day start again at 0, after $2^{64}$ or $2^{32}$ steps. If $N$ is a power of two, it divides this number, and the places continue in the right order. The difference `tail - head` also stays correct for unsigned numbers.

**Exercise 156.4.** A rolling-shutter camera reads 1,080 rows in 20 ms. A drone yaws at 180 degrees per second with a horizontal field of view of 90 degrees over 1,920 pixels. What is the skew across the image?

*Solution.* First convert the turning into pixels. 90 degrees correspond to 1,920 pixels, so one degree is about 21.3 pixels. At 180 degrees per second that is $180\cdot21.3=3{,}840$ pixels per second. In 0.02 s the picture moves $3{,}840\cdot0.02=77$ pixels. So a vertical pole is displaced by 77 pixels between the top and the bottom row. (We assumed the same number of pixels for each degree. With a real lens it varies a little over the image.)

**Exercise 156.5.** Explain why per-channel weight quantisation helps convolutional networks.

*Solution.* One channel may have weights up to 2.5 and another only up to 0.1. With one common scale the large channel decides the step. The small one uses only a few steps, or it becomes zero completely, as in our example with 4 bits. With a scale for each output channel, every channel uses the full range. The additional cost is tiny: each output channel is a separate sum, and its scale is applied once at the end.

**Exercise 156.6.** Using Kingman's approximation, find the utilisation at which a stage with service time 10 ms and squared coefficients of variation $c_a^2=0$, $c_s^2=0.2$ has a mean waiting time of 5 ms.

*Solution.* Insert the numbers: $E[W]=\frac{\rho}{1-\rho}\cdot\frac{0+0.2}{2}\cdot10=\frac{\rho}{1-\rho}\cdot1$ ms. This should be 5 ms, so $\rho/(1-\rho)=5$. Then $\rho=5-5\rho$, so $6\rho=5$ and $\rho=5/6=0.83$. As the table shows, the formula is too high for a regular camera at moderate load. So the real wait would be shorter than 5 ms.

**Exercise 156.7.** Prove that in the SPSC ring, the consumer never reads a slot before the producer's write to it is complete, stating which memory orders the argument uses.

*Solution.* Let the consumer read frame $k$. Before that, its acquire load of `tail` returned a value $t>k$. Only the producer writes `tail`, and it does so in the order 1, 2, 3 and so on, each time with release. So $t$ was written by the store of $t=k+1$ or by a later one.

Now we have a chain of three steps. In the producer, the writing of frame $k$ comes before the store of $k+1$, and so also before every later store (*sequenced before*). This store synchronises with the load that read its value. In the consumer, the load comes before the reading of the frame. So the writing happens before the reading.

The argument uses release for the store and acquire for the load. If one of them is `relaxed`, the middle link is missing. For the opposite direction (no overwriting of an unread frame) the same is needed for `head`.

**Exercise 156.8.** Why does a lock-free stack implemented with a single compare-and-swap on a head pointer suffer from ABA, and why does the bounded MPMC queue of this chapter not?

*Solution.* The compare-and-swap of the stack only asks: "is the top still the node A?" In the meantime, A may have been removed, and its neighbour B released, and A put back. The answer is yes, but the noted successor B no longer exists.

In the queue, two numbers are compared that never return to an old value: the tickets, and the sequence number of each place, which goes $p$, $p+1$, $p+N$. An old view therefore never fits. In addition, the places are never released. (Strictly speaking, a counter returns to its old value after $2^{64}$ steps. At a thousand million steps per second this takes more than 500 years.)

**Exercise 156.9.** A camera's V4L2 timestamps are flagged as end-of-frame. Exposure is 8 ms and readout 16 ms. What offset must be applied to obtain the time of the middle of the exposure of the middle row, and why does it matter for fusion with an IMU?

*Solution.* The end of the frame is the moment when the last row has been read. The question speaks of the middle row, so we have a rolling shutter. The middle row was read half a readout earlier: $16/2=8$ ms. At that moment its exposure ended. The middle of its exposure is $8/2=4$ ms earlier. Together we subtract 12 ms.

Without the correction, the image is combined with the wrong part of the IMU data. At 5 rad/s the error is $5\cdot0.012=0.06$ rad. With a *global* shutter all rows end their exposure before the readout begins, and we would subtract $16+4=20$ ms.

**Exercise 156.10.** In the laboratory's network, why does per-channel weight quantisation make the third layer no more sensitive than the others, while per-tensor quantisation makes it the most sensitive?

*Solution.* The largest weight sits in one of the four large channels and is about 4.9. So the common step is $4.9/7=0.71$. The weights of the other 252 channels are at most 0.25 in size, which is less than half a step. *All of them are rounded to zero.* The program at the end of this chapter checks this.

Why is the error then only 0.38 and not 1? Because the four large channels carry most of the signal into the last layer, and they survive. With a scale per channel, each small channel has a step that fits it, and the layer behaves like the others.

**Exercise 156.11.** A network with 150 kernels of about 10 µs each runs at batch 1. Launch overhead is about 5 µs per kernel. Estimate the frame time with individual launches, with a CUDA graph (0.3 µs per kernel), and say what changes if the CPU thread is also preempted occasionally.

*Solution.* The pure work is $150\cdot10=1{,}500$ µs $=1.5$ ms.

*Single starts.* The CPU needs 5 µs for each start, the GPU 10 µs for each kernel. The CPU is faster, so the next kernel is always ready in time. The frame takes about 1.5 ms plus one start. But the CPU is busy for $150\cdot5=750$ µs. (Here starting and computing overlap. In the simple model in the text they do not, and the result would be 2.25 ms. Which one is right depends on whether the kernels are longer than their starts.)

*With a graph.* The GPU time is again about 1.5 ms, and the CPU needs only $150\cdot0.3=45$ µs.

*With an interruption.* Suppose the CPU thread is stopped for 2 ms in the middle. With single starts, the GPU soon has nothing to do and waits, and the frame takes up to 2 ms longer. With the graph, everything was handed over at the beginning, and an interruption after that does no harm. So for a real-time system, the more even time can be a better reason for graphs than the shorter one.

### More practice, from easy to hard

I looked for real questions on the web in December 2026. Four pages with preparation questions could be read: one on on-device AI at techinterview.org, one on inference at the edge at PracHub, one on driver assistance at Skill-Lync, and one about a perception role at LockedIn AI, which says itself that it was generated by an AI and is not a confirmed report. A discussion in NVIDIA's developer forum supplied the topic of Exercise 156.27. A report about a phone interview on C++ and image pipelines could not be opened. So these are *typical* questions, not confirmed exam questions of a company. The wording, numbers and solutions here are ours.

**Exercise 156.12 (easy).** A camera delivers 50 frames per second. The network needs 12 ms, everything else 9 ms, all on one worker. Is it fast enough? What is the age of the results? What changes if the network needs 15 ms?

*Solution.* A frame arrives every 20 ms. One frame needs $12+9=21$ ms. That is too long. The worker manages $1000/21=47.6$ frames per second, so about 2.4 per second must be dropped. With one waiting place the age is between 21 and $21+20=41$ ms. With 15 ms the work is 24 ms, 41.7 frames per second are possible, 8.3 are dropped, and the age is at most 44 ms. If the network runs on the GPU and the rest on the CPU at the same time, both parts are below 20 ms and no frame is lost in either case.

**Exercise 156.13 (easy).** A frame keeps its camera buffer for 45 ms on average. The camera has 60 frames per second and four buffers. Can this work without losses?

*Solution.* Little's law: $60\cdot0.045=2.7$ buffers are in use on average. One more is being filled by the camera, together 3.7. Four are just enough on average, but there is almost no reserve. If one frame needs 70 ms, up to $60\cdot0.07=4.2$ buffers are in use, and frames are lost. Better than more buffers: return each one earlier, right after the GPU has read it.

**Exercise 156.14 (easy).** When do you use `unique_ptr`, `shared_ptr` and `weak_ptr`? A pipeline passes frames with `shared_ptr` from thread to thread. Name two disadvantages.

*Solution.* `unique_ptr` for one owner, the normal case. `shared_ptr` if it is truly unknown who will finish last, for example when a frame goes to a detector and to a recorder at the same time. `weak_ptr` for looking without owning, and to break a cycle.

First disadvantage: every copy changes an atomic counter, which travels between the cores. Second: the last thread that lets go releases the memory, and nobody knows in advance which one it is and when. In a real-time loop that is a hidden delay. A fixed pool with numbers avoids both.

**Exercise 156.15 (easy).** Find the error.

```cpp
// fragment: waiting for an item (wrong)
std::unique_lock<std::mutex> lk(m);
if (q.empty()) cv.wait(lk);
Item x = std::move(q.front());
q.pop();
```

*Solution.* After waking up, the queue may still be empty. The thread may have woken up without a reason, or another consumer took the item first. Then `front()` of an empty queue is undefined behaviour. The test must be repeated: `while (q.empty()) cv.wait(lk);` or `cv.wait(lk, [&]{ return !q.empty(); });`. A second gap: nobody can end this thread. The condition should also contain a flag for closing.

**Exercise 156.16 (medium).** The three-buffer box starts with writer 0, middle 1, reader 2. The events are: writer publishes A, writer publishes B, reader takes, writer publishes C, writer publishes D, reader takes, reader takes. Who holds which buffer after each event? Which frames are read?

*Solution.* Write the state as (writer, middle, reader).

| Event | State | Middle fresh? | Remark |
|---|---|---|---|
| start | (0, 1, 2) | no | |
| publish A | (1, 0, 2) | yes | A is in 0 |
| publish B | (0, 1, 2) | yes | B is in 1, A is lost |
| take | (0, 2, 1) | no | reader has B |
| publish C | (2, 0, 1) | yes | C is in 0 |
| publish D | (0, 2, 1) | yes | D is in 2, C is lost |
| take | (0, 1, 2) | no | reader has D |
| take | (0, 1, 2) | no | nothing new, no exchange |

B and D are read. In each row the three numbers are different. That is the reason why nobody writes into a buffer that is being read.

**Exercise 156.17 (medium).** A colleague wants to save memory and uses the latest-frame box with *two* buffers and a lock. The writer copies its frame under the lock, and the reader runs the network (15 ms) under the lock. What happens at 60 frames per second? Give two repairs.

*Solution.* While the network runs, the writer waits for the lock, up to 15 ms. The capture thread cannot return its buffers in this time, and the camera may lose frames. If the reader also has a lower priority, we have priority inversion.

First repair: under the lock only exchange numbers or pointers, never compute. The reader then needs its own buffer for the 15 ms, and this leads to three buffers. Second repair: the reader copies the frame under the lock and computes outside. The lock is then held only for the copy, less than about a millisecond for 3.1 MB, but the copy costs memory traffic.

**Exercise 156.18 (medium).** An image with 1,280 columns is shrunk to 512. Which input position belongs to the centre of output pixel 10? Which one does the wrong formula $10\cdot1280/512$ give? How far are the boxes displaced in the input?

*Solution.* The factor is $1280/512=2.5$. Correct: $(10+0.5)\cdot2.5-0.5=25.75$. So the value is a mixture of the pixels 25 and 26 (one quarter and three quarters, if we use linear interpolation). Wrong: $25$. The difference is $0.5\cdot2.5-0.5=0.75$ input pixels, the same for every column. For a large box this is harmless, for a box that is 10 pixels wide it is not. And the network sees slightly other images than in training.

**Exercise 156.19 (medium). Real-time coding: rolling median.** Latency values arrive one by one. After each value, give the median of the last $k$ values. What is the cost per value?

*Solution.* Keep two things: the values in the order of arrival, to know which one leaves, and the same values sorted. For each new value, remove the oldest from the sorted list and insert the new one at the right place. Binary search finds each place in about $\log_2k$ steps. In a Python list, the elements behind it must also be shifted, so the cost is proportional to $k$, but it is a very fast memory move. For large $k$ one uses two heaps or a balanced tree, with cost proportional to $\log k$.

```python
from bisect import insort, bisect_left
from collections import deque
def rolling_median(values, k):
    last, order, out = deque(), [], []
    for v in values:
        if len(last) == k: order.pop(bisect_left(order, last.popleft()))        # the oldest value leaves
        last.append(v); insort(order, v)
        m = len(order); out.append(order[m // 2] if m % 2 else (order[m // 2 - 1] + order[m // 2]) / 2)
    return out
print("rolling median:", rolling_median([30, 31, 120, 29, 30, 33], 3))
check = np.random.default_rng(1567).integers(0, 50, 500).tolist()
assert rolling_median(check, 7) == [float(np.median(check[max(0, i - 6):i + 1])) for i in range(500)]
```

The values are 30, 30.5, 31, 31, 30, 30. The single value 120 never appears. That is why the median is good for a stable display, and why it is a bad alarm for rare slow frames. For those one needs p99 or the maximum.

**Exercise 156.20 (medium). Real-time coding: merging intervals.** A tracing tool gives the times when each kernel was running, as pairs of start and end. Kernels may overlap. How much of the time was the GPU busy, and what is the longest gap?

*Solution.* Sort by the start. Keep one current interval. If the next one starts before the current one ends, it only extends the end. Otherwise there is a gap, and a new interval begins. The end must be the *maximum* of both ends, because a short kernel can lie completely inside a long one. Sorting costs $n\log n$ steps, the rest $n$.

```python
def busy_time(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], end)
        else: merged.append([start, end])
    gaps = [b[0] - a[1] for a, b in zip(merged, merged[1:])]
    return merged, sum(e - s for s, e in merged), max(gaps, default=0)
print("busy:", busy_time([(0, 4), (1, 2), (3, 6), (9, 12), (12, 13)]))
```

The merged intervals are 0 to 6 and 9 to 13. The GPU was busy for $6+4=10$ of 13 time units, and the longest gap is 3. This gap is the first thing to explain.

**Exercise 156.21 (medium).** A camera at the door may use 30 ms for p95 and 5 W. Network A finds people in 8 ms. Network B recognises the action in 25 ms and runs only when A has found somebody. People are visible in 10 percent of the frames. Is the time limit met? The device uses 1.5 W when idle; A costs 0.05 joule and B 0.3 joule per frame, at 30 frames per second. Is the power limit met?

*Solution.* The mean time is $8+0.1\cdot25=10.5$ ms. But 10 percent of the frames need $8+25=33$ ms, and 10 is more than 5, so p95 is 33 ms. The limit is *not* met, although the average looks excellent. In addition, people do not come at random: when somebody stands at the door, *every* frame is slow for a while. So the useful number is p95 *while a person is there*, again 33 ms. We need B in at most 22 ms. If only A's answer is urgent, we can publish it after 8 ms and send the action later.

The power is on average $1.5+30\cdot(0.05+0.1\cdot0.3)=1.5+30\cdot0.08=3.9$ W. While a person is there, it is $1.5+30\cdot0.35=12$ W. If this lasts for minutes, the limit is broken. Remedy: run B only on every tenth frame. Then $1.5+30\cdot(0.05+0.03)=3.9$ W even with a person in view.

**Exercise 156.22 (medium).** A chip runs a network of 40 layers. The special unit supports 38 of them. On the GPU everything takes 10 ms. On the special unit the 38 layers take 6 ms, and the two others take 0.5 ms on the GPU. Each change between the units costs 0.8 ms. How long does the mixed version take if the two layers are (a) next to each other in the middle, (b) far apart in the middle, (c) the last two?

*Solution.* (a) One trip to the GPU and back: two changes, $6+0.5+1.6=8.1$ ms. (b) Two trips, four changes: $6+0.5+3.2=9.7$ ms, almost no gain. (c) One change: $6+0.5+0.8=7.3$ ms. So the *position* matters more than the number of layers.

The best is to replace the two layers by supported ones: 6 ms and no change. This needs new training and a new test of the accuracy. Even version (b) can make sense, because the GPU is then free for 9.2 of the 9.7 ms and can do something else.

**Exercise 156.23 (medium).** Inference takes 40 ms on your device. After two minutes under load it takes 90 ms. What do you suspect, how do you prove it, and what do you do?

*Solution.* I suspect heat, because the change comes after minutes and stays. To prove it, I record the temperature, the clock and the inference time together, once per second. If the clock falls when the temperature reaches its limit, it is proven. A second test: with a fan, the time should stay at 40 ms. If the clock does *not* fall, I look for other things that grow with time: a memory leak, or a queue that is included in the measurement.

The clock must have fallen to about $40/90=44$ percent, if the arithmetic is the limit. That is a strong fall. So the device is far above what the box can carry away, and small improvements will not be enough. In the short term, choose a lower frame rate or a lower power mode with a *constant* speed; a constant 55 ms is easier to plan with than 40 and then 90. In the longer term, a smaller network, better cooling, or a special unit. And all future benchmarks run for at least 20 minutes in the closed box.

**Exercise 156.24 (medium).** The network takes 30 ms on the developer board and 200 ms on the product with "the same" chip. List the possible reasons and the order in which you would test them.

*Solution.* A factor of almost 7 is too large for normal variation. I start with checks that take a minute.

Does it run on the same unit? If the driver or the engine is missing, the software may silently use the CPU. This would explain such a factor well. I read the log and look at the GPU load. Then: which power mode is set, and what is the clock? Products often use a lower mode than the board. Is the same precision used (16 bits instead of INT8)? Is the memory slower or half as wide in the product? What else is running? Is it hot?

To separate the causes, I run the *same* file with the same test program on both devices, without the rest of the product. If the times are equal there, the reason is in the product's software. If not, it is the hardware or its settings.

**Exercise 156.25 (medium).** A language model with 7 billion parameters is to describe the camera images on a device with 4 GB of memory, with a context of 8,192 tokens. Does it fit with 4 bits per weight? Assume 32 layers, 8 heads for keys and values with 128 numbers each, and 16 bits per stored number.

*Solution.* The weights need $7\cdot10^9\cdot0.5=3.5$ GB. For each token and layer, the model also stores keys and values, the KV cache (Chapter 44): $2\cdot32\cdot8\cdot128=65{,}536$ numbers per token, or 131,072 bytes. For 8,192 tokens that is $1.07$ GB. Together 4.57 GB, without the operating system and the camera. It does not fit.

A cache with 8 bits saves half a gigabyte: 4.04 GB, still too much. A context of 2,048 tokens needs 0.27 GB, together 3.77 GB, but then almost nothing is left for the rest. An honest answer is: take a model with 2 to 3 billion parameters. With 3 billion and 4 bits, the weights need 1.5 GB and leave room.

**Exercise 156.26 (hard).** An INT8 detector lost 4 points of mAP. You have these measurements: original in 32 bits with training pre-processing 52.0; original in 32 bits with the pre-processing of the device 50.5; engine in 16 bits on the device 50.4; INT8 engine 48.0. With INT8, but the last layers in 16 bits, 49.9. What do you conclude, and what do you do?

*Solution.* Split the loss of $52.0-48.0=4.0$ points into its steps. The pre-processing costs $52.0-50.5=1.5$. The engine itself costs $0.1$, which is practically nothing. The 8 bits cost $50.4-48.0=2.4$. Of these, $49.9-48.0=1.9$ come back if the last layers stay in 16 bits, and 0.5 remain.

So there are two independent errors. First repair the pre-processing: compare one image number by number, and look at the pixel centres, the colour formula and the order of the colours. This may give back 1.5 points without costing time. Then keep the last layers in 16 bits, and measure how much time this costs. The last layers of a detector compute positions, where small errors matter. If the time allows it, we expect about $52.0-0.1-0.5=51.4$. I say "expect", because the gains need not simply add up. It must be measured.

What a bad answer looks like: "I would try quantisation-aware training." It costs days and would never find the 1.5 points of the pre-processing.

**Exercise 156.27 (hard).** Design a system for a truck. Two cameras watch the driver and the road, on a small module in a closed metal box. If the driver's eyes are closed for 1.5 seconds, an alarm must sound within 0.5 seconds. In the first prototype, the alarm came 3 seconds too late, although the network needs only 15 ms. What do you do?

*Solution.* *First find the 3 seconds.* The network cannot be the reason. A delay of seconds is almost always a queue. If the cameras send their video over the network (RTSP), the receiver often holds many frames to give a smooth picture. I film a clock with the camera and compare it with the time in the received frame. Then I shrink the buffer and keep only the newest frame.

*Then the rule for the alarm.* "Closed for 1.5 seconds" must be measured with capture times, not with a number of frames. If frames are lost, 45 frames can be 3 seconds instead of 1.5. A single wrong result in between should not start the count again. So we demand, for example, that the eyes are closed in at least 80 percent of the frames in the window.

*The budget of 0.5 seconds.* With 15 frames per second, up to 67 ms pass until the next image. Camera and transfer take 60 ms, waiting for the other work at most 30, the network 15, the sound 50. Together about 220 ms. This is within the limit. So 15 frames per second suffice, and this halves the work compared with 30.

*Batch or not?* The road camera has harder limits than the driver camera, because the road changes quickly. I would not make one wait for the other. The road network has priority, and the driver network runs in between.

*Heat.* In summer it may be 60 °C in the box. If the chip may reach 95 °C and the thermal resistance is 2 °C per watt, only $(95-60)/2=17.5$ W are possible for a long time. This number decides the size of the networks, not the data sheet.

*Safety.* If the camera is covered, or no face is found for some seconds, the system must say so and not stay silent. The test contains drivers with glasses, sunglasses, different faces and darkness, and reports false alarms per hour of driving, separately for these groups. A system with many false alarms will be switched off.

**Exercise 156.28 (hard).** A perception service gets images from six cameras at 30 frames per second. The limit is 50 ms from capture to result. The network needs 3 ms fixed plus 2.5 ms per image. What is the normal plan? What happens when two of the cameras suddenly need a second pass of 2.5 ms per image? Design the reaction to overload.

*Solution.* *Normal.* The period is 33.3 ms. One batch of six takes $3+6\cdot2.5=18$ ms. The load is $18/33.3=54$ percent. If capture, transfer and pre-processing take 14 ms and the rest 6 ms, the age is $14+18+6=38$ ms. Single images would need $6\cdot5.5=33$ ms, with 99 percent load. So the batch is necessary here.

*With the second pass.* As a second call, it takes $3+2\cdot2.5=8$ ms. The GPU works 26 ms per period, 78 percent. The throughput is still sufficient. But the age becomes 46 ms, only 4 ms below the limit. A small disturbance breaks it.

*The reaction.* I would decide in advance what is given up first. Step 1: publish the results of the first pass at once and send the second pass later as an improvement. The important result then keeps its 38 ms. Step 2: the second pass only every second period. Step 3: the side cameras only at 15 frames per second, and the tracker predicts in between. Step 4: a smaller network for all. If even this is not enough, the service reports "not reliable", and the vehicle changes to a safe behaviour.

Each step needs a rule for switching on *and* for switching off. For example: on, if more than 1 percent of the results in the last two seconds are late; off, only after ten calm seconds. With equal rules in both directions the system would jump to and fro. The present step belongs in every message and in the log. And the overload is tested on purpose, by adding artificial load.

**Exercise 156.29 (hard).** Some devices never have contact with the internet. A technician brings a new model on a memory stick once a year. How do you make sure that the new version is good and that a bad one does no harm?

*Solution.* *Before delivery.* The new version is tested on the same hardware, warm, with recorded data from as many places as possible. The accuracy is compared with the old version for each group, and the time and the power are measured.

*On the stick.* The package contains the model, the pre-processing settings, the required versions of driver and engine, and a small set of test images with the expected results. It carries a digital signature. The device installs it only if the signature is valid. Otherwise anybody with a stick could change the device.

*During installation.* The device has two storage places, A and B. The new version goes into the free one. The old one stays untouched. The engine is built on the device, or a finished one is checked for the correct chip and version. Then the device processes the test images itself and compares the results, with a tolerance, and it measures the time. Only if all is well does it switch over.

*Afterwards.* For some time both versions could run on the same images, only the old one acts, and the differences are counted. If the energy or the time does not allow this, take one image in a hundred. If the new version crashes several times or becomes too slow, the device returns to the old one by itself. The device stores its statistics, without images of people if possible, and the technician takes them along on the next visit. This is the only feedback we get, so we must decide in advance what is recorded.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
def check_hand_numbers():
    near = lambda a, b, tol: abs(a - b) <= tol
    # queues
    assert near(1000 / 16, 62.5, 1e-9) and 60 * 0.05 == 3 and near(600 * (40 - 100 / 3), 4000, 1e-6)
    w, waits = 0, [0]
    for s in (8, 15, 8, 8): w = max(0, w + s - 10); waits.append(w)
    assert waits == [0, 0, 5, 3, 1] and near(0.8 / 0.2 * 0.1 / 2 * 10, 2, 1e-9)
    assert near(1920 * 1080 * 1.5 * 240 / 1e6, 746.5, 0.1) and 16 + 4 == 20 and 8 + 4 == 12
    # rings, vectors, separable filters
    assert [k % 4 for k in (3, 4, 5, 6)] == [3, 0, 1, 2] and sum(2 ** i for i in range(10)) == 1023
    x = np.arange(49.0).reshape(7, 7) ** 2; assert near(x.mean(), x.mean(1).mean(), 1e-9)
    # roofline and pixel centres
    F = 2 * 56 * 56 * 64 * 64 * 9; B = 2 * (2 * 56 * 56 * 64 + 64 * 64 * 9)
    assert F == 231_211_008 and B == 876_544 and near(F / B, 263.8, 0.1)
    assert 0.5 * 3 - 0.5 == 1 and (10 + 0.5) * 2.5 - 0.5 == 25.75
    # streams, launches
    assert int(1000 / 12) == 83 and near(0.06 / 2.06, 0.029, 1e-3)
    # quantisation
    s = 8 / 127
    assert round(1 / s) == 16 and near(16 * s, 1.008, 1e-3) and near((27.78 / 127) ** 2 / 12, 3.99e-3, 1e-5)
    e = np.linspace(-0.5, 0.5, 200_001); assert near((e ** 2).mean(), 1 / 12, 1e-4)
    assert round(0.1 / (2.5 / 7)) == 0 and (2 ** 31 - 1) // 127 ** 2 == 133_144
    assert np.float16(4) + np.float16(0.001) == np.float16(4) and np.spacing(np.float16(4)) == 4 / 1024
    third = np.round(Ws[2] / (np.abs(Ws[2]).max() / 7)); assert not third[:, 4:].any()          # exercise 156.10
    # batches, cascade
    assert [4 + 1.5 * b for b in (1, 4, 16)] == [5.5, 10, 28] and near(8 + 0.2 * 20 + 0.1 * 15, 13.5, 1e-9)
    # heat and energy
    assert 35 + 30 * 1.6 == 83 and 35 + 45 * 1.6 == 107 and near(35 + 72 * (1 - math.exp(-0.5)), 63.3, 0.1)
    assert near(120 * math.log(6), 215, 0.1) and near(20 / math.sqrt(37.5 / 45), 21.9, 0.05) and near(20 / (37.5 / 45) ** (1 / 3), 21.25, 0.05)
    assert near((5 - 2) / 0.2, 15, 1e-9)
    # design
    assert 2 + 8 + 2 + 9 + 3 + 2 + 1 == 27 and near(11 / (1000 / 60), 0.66, 1e-9) and 11 * 1.1 < 1000 / 60 < 20
    # exercises
    assert near(1000 / 21, 47.6, 0.05) and near(1.5 + 30 * 0.08, 3.9, 1e-9) and near(1.5 + 30 * 0.35, 12, 1e-9)
    cache = 2 * 32 * 8 * 128 * 2 * 8192; assert near(cache / 1e9, 1.07, 0.005) and near(3.5 + cache / 2e9, 4.04, 0.005)
    B = 100 / (1 - 200 / 4096); assert near(2 * B * 4096 ** 2 / (2 * (2 * B * 4096 + 4096 ** 2)), 100, 1e-6) and near(B, 105.1, 0.1)
    return "all small examples agree"
print(check_hand_numbers())
```

## Fundamentals and follow-up

### Real-time vision scheduling

**Fundamentals.** A camera supplies one frame every 20 ms. Processing takes 30 ms on one serial worker. Can a queue process every frame indefinitely with finite delay?

**Follow-up.** Design a queue for bounded frame age when maintaining the latest tracking state.

### Worked solutions

**Fundamentals.** No. Every second 50 frames arrive, but only $1000/30=33.3$ can be processed. So 16.7 more frames are waiting after each second. If all are kept, the queue and the delay grow without a limit.

**Follow-up.** Keep one waiting place, and let a new frame replace the old one. Then no result is older than $30+20=50$ ms (work plus one period). Each result carries its capture time, and the tracker uses the real time between two captures. Report the age and the share of dropped frames.

If the tracker truly needs every frame, dropping is not allowed. Then use two workers, or a cheap step for every frame, such as following a few points, and the large network only for some of them.

## Further reading

Samuel Williams, Andrew Waterman and David Patterson, "Roofline: an insightful visual performance model for multicore architectures" (Communications of the ACM, 2009); NVIDIA, *CUDA C++ Programming Guide* and *TensorRT Developer Guide* (current versions, docs.nvidia.com); Benoit Jacob et al., "Quantization and training of neural networks for efficient integer-arithmetic-only inference" (CVPR 2018); Szymon Migacz, "8-bit inference with TensorRT" (GTC 2017), for entropy calibration; Hao Wu et al., "Integer quantization for deep learning inference: principles and empirical evaluation" (2020); Andrew Howard et al., "MobileNets" (2017), and Mingxing Tan and Quoc Le, "EfficientNet" (ICML 2019), on FLOPs versus latency; Anthony Williams, *C++ Concurrency in Action* (2nd edition, 2019), for atomics and memory ordering; Scott Meyers, *Effective Modern C++* (2014); Ulrich Drepper, "What every programmer should know about memory" (2007); Brendan Gregg, *Systems Performance* (2nd edition, 2020); the Linux Media Infrastructure userspace API documentation for V4L2 (kernel.org); the GenICam standard (EMVA); Steve Klabnik and Carol Nichols, *The Rust Programming Language* (current edition). On queueing and real time: J. F. C. Kingman, "The single server queue in heavy traffic" (1961); the Linux kernel documentation on real-time scheduling, `SCHED_DEADLINE` and PREEMPT_RT (kernel.org; PREEMPT_RT merged in Linux 6.12, 2024); Lui Sha, Ragunathan Rajkumar and John Lehoczky, "Priority inheritance protocols" (IEEE Transactions on Computers, 1990). On the memory model and lock-free structures: Hans Boehm and Sarita Adve, "Foundations of the C++ concurrency memory model" (PLDI 2008); Dmitry Vyukov's bounded MPMC queue (1024cores.net); Maged Michael, "Hazard pointers" (IEEE TPDS 2004) and WG21 paper P2530 (hazard pointers for C++26); Paul McKenney, *Is Parallel Programming Hard, And, If So, What Can You Do About It?* (current edition), for RCU and memory ordering on real hardware. On media: the GStreamer documentation on latency and clocks; the WebRTC specification and RFC 3550 (RTP). On TensorRT: NVIDIA, *TensorRT Developer Guide* sections on working with quantized types (10.x) and the 10.x-to-11.x migration guide, for the deprecation and removal of implicit quantisation and calibrators; NVIDIA TensorRT Model Optimizer and Polygraphy documentation; NVIDIA's Deep-Learning-Accelerator-SW repository, for DLA characteristics on Orin. Chapters 38, 39, 44–46, 66, 87, 154, 155 and 157 develop related topics.
