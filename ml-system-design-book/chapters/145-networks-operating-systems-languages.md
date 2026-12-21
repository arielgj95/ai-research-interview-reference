# Computer-systems fundamentals for interviews: networks, operating systems, memory and languages

A client reports that an endpoint takes 120 milliseconds. The server spends only 12 milliseconds computing the answer. Where did the rest of the time go? The request may wait for a connection, sit in a queue, or spend most of its time moving a large response over a slow link. A useful diagnosis measures each interval before proposing a fix.

This chapter follows the work from the network into the operating system and down to memory. It also examines how a language runtime changes the cost of the same program. In each setting, you can reason from a short trace. That might be a sequence of bytes sent and acknowledged, a page-table lookup, or two threads writing counters on the same cache line. The exercises ask when a model of that trace predicts the observation and where it stops applying.

## Latency and bandwidth numbers to reason with

Estimates in design rounds rely on orders of magnitude. The following are typical of current server hardware; exact values vary by a factor of two or more, and the ratios matter more than the digits. Chapter 69 gives a longer table and the method for using it.

| Operation | Typical time | Note |
|---|---|---|
| CPU cycle (3 GHz) | 0.3 ns | |
| L1 cache hit | about 1 ns | 32 to 64 KB per core |
| L2 cache hit | about 4 ns | 1 to 2 MB per core |
| L3 cache hit | 10 to 20 ns | tens of MB shared |
| Branch misprediction | about 5 ns | 10 to 20 cycles of wasted work |
| Uncontended mutex lock and unlock | 15 to 25 ns | contended locks cost far more |
| Main memory (DRAM) access | about 100 ns | |
| System call (minimal) | 100 ns to 1 µs | depends on mitigations |
| Context switch between threads | 1 to 5 µs | plus cache and TLB refill afterwards |
| Read 4 KB from NVMe SSD | 20 to 100 µs | |
| Round trip within a data centre | 0.1 to 0.5 ms | |
| Read 1 MB sequentially from memory | about 50 µs | 20+ GB/s per core |
| Read 1 MB sequentially from NVMe SSD | about 0.3 ms | 2 to 7 GB/s |
| Disk seek (spinning disk) | 5 to 10 ms | |
| Round trip across a continent | 30 to 80 ms | speed of light in fibre is about 200,000 km/s |
| Round trip across the Atlantic | 70 to 100 ms | |

Three lessons follow. Memory is about a hundred times slower than the L1 cache, so programs that traverse memory unpredictably (linked structures, hash tables larger than the cache) are limited by memory latency, not arithmetic. A network round trip within a data centre costs as much as thousands of memory accesses, so chatty protocols (many small calls in sequence) dominate latency; batching and parallel calls are the remedies. Cross-region round trips are bounded below by physics; no software makes a synchronous transatlantic write faster than about 70 ms, which is why multi-region systems replicate asynchronously or accept the latency for a small set of strongly consistent operations (Chapter 70).

## Networks

### Layers and what each one does

A network stack is described in layers, each providing a service to the one above. The **link layer** (Ethernet, Wi-Fi) moves frames between machines on the same network segment, addressed by MAC addresses. The **network layer** (IP) moves packets between any two hosts across routers, addressed by IP addresses, best effort: packets can be lost, duplicated, reordered or delayed. The **transport layer** provides communication between processes, addressed by ports: TCP gives a reliable ordered byte stream, UDP gives unreliable datagrams. The **application layer** (HTTP, DNS, gRPC, TLS on top of TCP) defines the messages that programs exchange. The maximum transmission unit of Ethernet is 1,500 bytes, so larger messages are split into many packets, each carrying a maximum segment size (MSS) of about 1,460 bytes of TCP payload.

The layering hides one fact that explains most of what follows: the network layer gives no feedback except loss and delay. A sender learns about congestion only by noticing that packets are lost or take longer, and every congestion-control algorithm is a way of inferring the state of a shared, invisible resource from those two signals.

### TCP: connection set-up and reliable delivery

**Connection set-up.** TCP opens a connection with a three-way handshake: the client sends SYN with an initial sequence number, the server replies SYN-ACK with its own, and the client sends ACK. Data can flow after one round trip (with TCP Fast Open, data can ride on the SYN for repeat connections). Closing uses FIN segments in each direction; the side that closes first stays in the TIME_WAIT state for twice the maximum segment lifetime so that delayed packets of the old connection are not mistaken for a new one, which is why servers that open and close many outbound connections can run out of ports.

**Reliability.** Every byte has a sequence number, and the receiver acknowledges the next byte it expects (a cumulative acknowledgement). Selective acknowledgements (SACK) also report the blocks received beyond a gap, so that the sender retransmits only what is missing. The receiver reorders segments and delivers a contiguous byte stream to the application. A sender detects loss in two ways. **Fast retransmit** treats three duplicate acknowledgements, meaning three later segments arrived while one is missing, as a loss and retransmits at once. The **retransmission timeout** (RTO) fires when no acknowledgement arrives at all.

**Estimating the timeout.** The **round-trip time** is the interval from sending a segment to receiving its acknowledgement. A **retransmission timeout** is how long the sender waits before resending when acknowledgements offer no evidence of progress. Too short a timeout resends delayed segments and adds traffic to a busy network. Too long a timeout leaves a genuine loss unresolved.

Let $R$ be a new valid round-trip measurement. Let $S$ be the previous smoothed round-trip estimate, $V$ the previous smoothed absolute deviation, and $G$ the clock granularity. The first valid measurement initializes $S=R$ and $V=R/2$. For each later measurement, compute the deviation from the **previous** $S$ before updating the two estimates.

```math
V_{\mathrm{new}}=\tfrac34 V+\tfrac14\lvert S-R\rvert,\qquad
S_{\mathrm{new}}=\tfrac78 S+\tfrac18 R .
```

The raw timeout is $S_{\mathrm{new}}+\max(G,4V_{\mathrm{new}})$. The extra term adds slack when round-trip times vary and covers at least one timer tick. It is an engineering rule based on a smoothed absolute deviation, with no universal probabilistic tail guarantee. RFC 6298 recommends raising a computed value below one second to one second. Specific implementations may choose a different floor. An acknowledgement after a retransmission can be ambiguous about which transmission it covers. Karn's rule skips ambiguous samples, and after a timeout the sender doubles the timeout. [RFC 6298, Sections 2–5](https://www.rfc-editor.org/rfc/rfc6298.html#section-2)

#### Work through a retransmission timer update

**Interview prompt.** Before the latest sample, $S=800$ ms and $V=100$ ms. You now measure a round trip of 1,200 ms. The timer has 10 ms granularity. What is the new timeout? What happens if the timer expires and nothing else changes?

**Worked answer.** Start by computing the absolute difference from the old $S$, which is $1{,}200-800=400$ ms. The new deviation is $0.75(100)+0.25(400)=175$ ms. The smoothed round-trip time becomes $0.875(800)+0.125(1{,}200)=850$ ms. Four deviations give 700 ms, which exceeds the 10 ms granularity, so the raw value is $850+700=1{,}550$ ms. The one-second floor has no effect. If that timeout expires, the sender retransmits and doubles the timeout to 3,100 ms. Updating $S$ too early would use an absolute difference of 350 ms and produce 1,500 ms. Updating in the prescribed order keeps the full contribution of the new discrepancy.

```python
from fractions import Fraction

previous_rtt, previous_deviation, sample = 800, 100, 1200
deviation = Fraction(3, 4) * previous_deviation + Fraction(1, 4) * abs(previous_rtt - sample)
rtt = Fraction(7, 8) * previous_rtt + Fraction(1, 8) * sample
timeout = max(1000, rtt + max(10, 4 * deviation))
assert (rtt, deviation, timeout, 2 * timeout) == (850, 175, 1550, 3100)
```

### Congestion control: why AIMD, and what it costs

The sender keeps a **congestion window** $w$, the number of unacknowledged segments it allows in flight, and sends at roughly $w/\mathrm{RTT}$. The receiver's window caps it too, so the effective window is the minimum of the two. To fill a link of bandwidth $B$ with round-trip time $T$, the window must reach the **bandwidth-delay product** $BT$. A 10 Gb/s path with an 80 ms round trip needs $10^{10}\times0.08/8=100$ MB in flight, which requires large socket buffers and window scaling.

The classic algorithm, standardised in RFC 5681, has two phases. In **slow start** the window begins at the initial window (ten segments since RFC 6928) and grows by one segment per acknowledgement, which doubles it every round trip. Slow start ends at the first loss or when the window reaches a threshold. **Congestion avoidance** then grows the window by about one segment per round trip and cuts it on loss: Reno halves it, and CUBIC multiplies it by 0.7. This is **additive increase, multiplicative decrease** (AIMD).

**Why AIMD: the Chiu–Jain argument.** Chiu and Jain (1989) asked which simple rule lets independent senders share a link both efficiently and fairly, when the only feedback is one bit per round: the link is or is not overloaded. Take two flows with rates $x_1,x_2$, a link of capacity $C$, and rules that are linear in the current rate: on "not overloaded" each sender sets $x\leftarrow a_I+b_Ix$, and on "overloaded" $x\leftarrow a_D+b_Dx$. Draw the state as a point in the plane. The **efficiency line** is $x_1+x_2=C$, the **fairness line** is $x_1=x_2$, and the goal is the point where they cross. Jain's fairness index

```math
J=\frac{(x_1+\dots+x_n)^2}{n(x_1^2+\dots+x_n^2)}
```

measures the distance from the fairness line. It equals 1 when all rates are equal and $1/n$ when one flow has everything, and it depends only on the ratios of the rates.

Now track the difference $d=x_1-x_2$ under each rule. An additive step adds the same amount to both rates and leaves $d$ unchanged. A multiplicative step with factor $b$ multiplies $d$ by $b$ and leaves the ratio $x_1/x_2$, and hence $J$, unchanged. Consider the four combinations.

*Additive increase, multiplicative decrease.* The increases leave $d$ unchanged. Each decrease multiplies $d$ by $b_D<1$. The sum $x_1+x_2$ rises by $2a_I$ per round, so it crosses $C$ after finitely many rounds, and decreases therefore happen infinitely often. Hence $\vert d\vert\to0$ geometrically, while the sum oscillates between roughly $b_DC$ and $C$. The state converges to an oscillation around the fair, efficient point.

*Additive increase, additive decrease.* Both steps leave $d$ unchanged, so the initial unfairness persists forever.

*Multiplicative increase, multiplicative decrease.* Both steps preserve the ratio $x_1/x_2$, so $J$ never changes.

*Multiplicative increase, additive decrease.* The increase multiplies $d$ by $b_I>1$ and the decrease leaves it unchanged, so unfairness grows.

Chiu and Jain prove the general version: among linear controls, convergence to efficiency and fairness from every starting point requires additive increase and multiplicative decrease. The argument assumes that both flows receive the same feedback in the same round (synchronous feedback) and have the same round-trip time. Both assumptions fail on real networks, which leads to the next point.

**RTT unfairness.** A window that grows by one segment per round trip makes the rate $x=w/T$ grow by $1/T^2$ per second. If every overload halves both flows (synchronised losses), the AIMD fixed point gives each flow a rate proportional to its growth rate, so the throughput ratio is $(T_2/T_1)^2$. If instead each flow loses packets in proportion to its rate, both see the same loss rate $p$, and the Mathis formula below gives a rate proportional to $1/T$, so the ratio is $T_2/T_1$. Real networks lie between these extremes; Lakshman and Madhow (1997) analysed the synchronised case. A flow with a short round trip therefore gets more than its share of a shared bottleneck. CUBIC was designed in part to reduce this, by making its window a function of time rather than of the number of round trips.

**The Mathis formula, derived.** Consider one long-lived flow in congestion avoidance, with a fixed round-trip time $T$ and no limit from the receiver's window. Losses are detected by duplicate acknowledgements, not timeouts, and there is exactly one loss per cycle. The window then follows a deterministic sawtooth. It falls from $W$ to $W/2$, grows by one segment per round trip back to $W$, and is cut again. A cycle lasts $W/2$ round trips and delivers the area under the sawtooth:

```math
\frac{W}{2}\cdot\frac{3W}{4}=\frac{3W^2}{8}\ \text{segments}.
```

One loss per cycle means a loss rate $p=8/(3W^2)$, so $W=\sqrt{8/(3p)}$. The throughput is the number of segments per cycle divided by the cycle's duration:

```math
\text{throughput}=\frac{3W^2/8}{(W/2)T}\cdot\mathrm{MSS}=\frac{3W}{4T}\mathrm{MSS}=\frac{\mathrm{MSS}}{T}\sqrt{\frac{3}{2p}} .
```

This is the formula of Mathis, Semke, Mahdavi and Ott (1997). Its message is that throughput falls with the round-trip time and with the square root of the loss rate. With a 1,460-byte MSS, an 80 ms round trip and a loss rate of $10^{-4}$, it gives about 18 Mb/s regardless of the link's capacity. With delayed acknowledgements, the window grows by one segment every two round trips, and the constant becomes $\sqrt{3/4}$ instead of $\sqrt{3/2}$. With random rather than periodic losses, the constant changes somewhat, and the laboratory measures it. When losses are frequent enough to cause timeouts, the formula is too optimistic. Padhye, Firoiu, Towsley and Kurose (1998) added the timeout term. With $b$ segments acknowledged per acknowledgement and a base timeout $T_0$, their approximation is

```math
B\approx\frac{\mathrm{MSS}}{T\sqrt{2bp/3}+T_0\min\left(1,3\sqrt{3bp/8}\right)p\left(1+32p^2\right)} ,
```

which reduces to the Mathis form when $p$ is small. The model explains three familiar practices. Bulk transfers over long paths use many parallel connections. Content is cached at edges near users, which shortens $T$. And loss-insensitive algorithms such as BBR were developed.

**Slow start and short flows.** After $r$ round trips of slow start, the sender has sent $\mathrm{IW}(2^r-1)$ segments, so an object of $S$ segments needs $\lceil\log_2(S/\mathrm{IW}+1)\rceil$ round trips. With an initial window of ten segments, 14 KB fit in one round trip and 1 MB needs seven. Most web responses are small, so they finish while still in slow start. Their latency is set by round trips, not bandwidth, and that is why the initial window was raised from about four segments to ten. It is also why connections are reused and why the handshake round trips that TLS 1.3 and QUIC remove matter so much. Slow start overshoots: it doubles until a loss, so it can drop up to half a window of packets at once. CUBIC's HyStart leaves slow start early when it sees round-trip times rise.

**CUBIC.** CUBIC, the default in Linux since 2006 and standardised in RFC 9438 (2023), sets the window as a cubic function of the time $t$ since the last loss:

```math
w(t)=c(t-K)^3+W_{\max},\qquad K=\sqrt[3]{W_{\max}(1-\beta)/c},
```

with $\beta=0.7$ the multiplicative-decrease factor and $c=0.4$. After a loss the window grows quickly, flattens as it approaches the previous maximum $W_{\max}$, and then probes beyond it, slowly at first and then faster. Because growth depends on time rather than on round trips, flows with different round-trip times grow alike, which reduces RTT unfairness. On long, fast paths CUBIC recovers far faster than one segment per round trip would. A "TCP-friendly" region makes it at least as aggressive as Reno on short paths.

**BBR.** Loss-based algorithms fill the bottleneck queue until it overflows, which causes two problems. Buffers that are large relative to the bandwidth-delay product add queueing delay; this is **bufferbloat**, and a 1 MB buffer on a 10 Mb/s link adds 0.8 s. Buffers that are small, or random losses unrelated to congestion, make throughput collapse according to the Mathis formula. BBR (Cardwell, Cheng, Gunn, Hassas Yeganeh and Jacobson, 2016) instead models the path by two quantities. The **bottleneck bandwidth** is estimated as the maximum delivery rate over a window of about ten round trips. The **round-trip propagation time** is estimated as the minimum round-trip time over about ten seconds. BBR aims at the operating point that Kleinrock identified as optimal: in-flight data equal to the bandwidth-delay product, which is enough to keep the bottleneck busy without building a queue. It paces packets at a gain times the estimated bandwidth. It starts up with a gain of about $2/\ln2$, drains the queue that start-up built, and then cycles gains of 1.25, 0.75 and 1 to probe for more bandwidth. It also periodically reduces in-flight data to re-measure the minimum round-trip time.

Because BBR does not treat loss as its primary signal, random loss does not cap its throughput, which is why Google deployed it for its own traffic. Its weaknesses are fairness problems that measurements found in its first version (Ware et al., IMC 2019, among others). Against loss-based flows in deep buffers, BBR's in-flight cap, about two bandwidth-delay products, leaves it a share that does not depend on the number of competing flows. In shallow buffers it dominates them and causes high retransmission rates. Flows with longer round trips get more. BBRv2 and BBRv3 respond to loss and ECN marks with explicit upper bounds on in-flight data. BBRv3 is an IETF working-group draft (draft-ietf-ccwg-bbr, revision 04 of October 2025, intended as Experimental).

**Explicit signals.** Active queue management keeps queues short by dropping or marking packets early: CoDel (RFC 8289) acts on the time packets spend queued. With ECN (RFC 3168), routers mark packets instead of dropping them. In data centres, DCTCP (RFC 8257) reduces its window in proportion to the fraction $\alpha$ of marked packets, $w\leftarrow w(1-\alpha/2)$, which keeps queues near a small threshold and gives low latency at full utilisation. The L4S architecture (RFC 9330–9332, 2023) brings the same idea to the Internet with a separate low-latency queue. Within training clusters, RDMA fabrics use their own rate control, discussed below.

**Laboratory.** The first part simulates two flows under the four rules with one bit of synchronous feedback, starting from rates 80 and 10 on a link of capacity 100. Under AIMD the gap between the rates falls from 70 to zero and Jain's index reaches 1.000. Under AIAD the gap stays exactly 70, giving an index of 0.680. Under MIMD the ratio stays 8, giving an index of 0.623, which is exactly $81/130$, the value for a ratio of 8. The second part gives two AIMD flows round-trip times of 10 and 40 ms. With synchronised losses the throughput ratio is 16.0, the predicted $(40/10)^2$. When each overload drops one packet chosen in proportion to the flows' rates, the ratio is 3.3, between the two limits. The third part runs AIMD with independent packet losses, one round per round trip, and compares the measured rate with the Mathis formula evaluated at the measured loss-event rate. The constant $\text{rate}\times\sqrt p$ is 1.20, 1.28 and 1.30 for loss rates of $10^{-2}$, $10^{-3}$ and $10^{-4}$, against $\sqrt{3/2}\approx1.22$ for the periodic sawtooth. Random losses spread cycle lengths, which raises the mean rate slightly, and at $10^{-2}$ windows are so small that integer halving matters. The last part counts slow-start round trips: 1, 3, 7 and 10 round trips for 14 KB, 100 KB, 1 MB and 10 MB with an initial window of ten segments, and 2, 5, 8 and 11 with four.

```python
# Laboratory: congestion control. Chiu-Jain convergence, RTT unfairness, the Mathis model, and slow-start round trips.
import math, random, time
import numpy as np

# Chiu-Jain: two flows share a link of capacity 100; feedback is one bit per round (overloaded or not).
def two_flows(rule, x=(80.0, 10.0), cap=100.0, rounds=2000):
    x1, x2 = x; gaps = []
    for _ in range(rounds):
        over = x1 + x2 > cap
        if rule == "AIMD":   x1, x2 = (x1 / 2, x2 / 2) if over else (x1 + 1, x2 + 1)
        elif rule == "AIAD": x1, x2 = (max(x1 - 1, 0), max(x2 - 1, 0)) if over else (x1 + 1, x2 + 1)
        elif rule == "MIMD": x1, x2 = (x1 / 2, x2 / 2) if over else (x1 * 1.05, x2 * 1.05)
        gaps.append(abs(x1 - x2))
    tail = slice(rounds - 500, rounds)
    s = (x1 + x2); jain = s * s / (2 * (x1 * x1 + x2 * x2))
    return gaps[0], float(np.mean(gaps[tail])), jain
for rule in ("AIMD", "AIAD", "MIMD"):
    g0, g, j = two_flows(rule)
    print(f"{rule}: initial gap {g0:5.1f}, mean gap over last 500 rounds {g:6.2f}, Jain index at the end {j:.3f}")
assert two_flows("AIMD")[1] < 1 and two_flows("AIAD")[1] > 60 and two_flows("MIMD")[2] < 0.7

# RTT unfairness: in congestion avoidance a flow's rate x = w / RTT grows by 1/RTT^2 per second.
def rtt_share(sync, rtts=(0.010, 0.040), cap=10_000.0, dt=1e-3, T=600.0):
    rng = random.Random(1451); x = [100.0, 100.0]; tot = [0.0, 0.0]
    for _ in range(int(T / dt)):
        for i in range(2): x[i] += dt / rtts[i] ** 2
        if x[0] + x[1] > cap:                                         # the link overflows
            if sync: x = [xi / 2 for xi in x]                         # both flows see a loss
            else:                                                     # the dropped packet is flow i's with probability x_i / sum
                i = 0 if rng.random() < x[0] / (x[0] + x[1]) else 1; x[i] /= 2
        for i in range(2): tot[i] += x[i] * dt
    return tot[0] / tot[1]
sync_ratio, prop_ratio = rtt_share(True), rtt_share(False)
print(f"throughput ratio, RTT 10 ms vs 40 ms: synchronised losses {sync_ratio:.1f}, losses in proportion to rate {prop_ratio:.1f}")
assert 15 < sync_ratio < 17 and 2.5 < prop_ratio < 5

# The Mathis model against AIMD with independent (Bernoulli) packet losses: one round = one RTT.
def aimd_bernoulli(p, rounds=300_000):
    rng = random.Random(1452); w, sent, events = 10, 0, 0
    for _ in range(rounds):
        sent += w
        if rng.random() < 1 - (1 - p) ** w: w = max(w // 2, 1); events += 1   # at least one loss in this window
        else: w += 1
    return sent / rounds, events / sent
for p in (1e-2, 1e-3, 1e-4):
    thr, pe = aimd_bernoulli(p)
    print(f"loss {p:g}: {thr:6.1f} packets per RTT; Mathis sqrt(3/(2p)) at the measured loss-event rate {math.sqrt(1.5 / pe):6.1f}; "
          f"constant C = rate x sqrt(p) = {thr * math.sqrt(pe):.2f}")
    assert 1.1 < thr * math.sqrt(pe) < 1.4

def slow_start_rtts(size_bytes, iw=10, mss=1460):
    segs, cw, r = math.ceil(size_bytes / mss), iw, 0
    while segs > 0: segs -= cw; cw *= 2; r += 1
    return r
for kb in (14, 100, 1000, 10_000):
    print(f"{kb:6d} KB object: {slow_start_rtts(kb * 1000)} round trips of slow start (IW = 10), "
          f"{slow_start_rtts(kb * 1000, iw=4)} with IW = 4")
assert slow_start_rtts(14_000) == 1 and slow_start_rtts(1_000_000) == 7
```

### UDP, and why QUIC exists

UDP adds only ports and a checksum to IP: no connection, no retransmission, no ordering, no congestion control. It suits applications that prefer fresh data to complete data (voice, video calls, games, where a late packet is useless) and protocols that implement their own reliability. **QUIC**, the transport of HTTP/3 (RFC 9000–9002), runs over UDP and implements in user space what TCP and TLS provide: reliable streams, congestion control and encryption. Its advantages are a combined transport and cryptographic handshake (one round trip, or zero for resumed connections), independent streams without TCP's head-of-line blocking (a lost packet delays only the stream it belongs to), and connection migration (a phone moving from Wi-Fi to cellular keeps the connection because it is identified by an ID, not by the IP address and port pair).

**QUIC's loss recovery.** Several of QUIC's design choices correct known problems of TCP. Packet numbers increase monotonically and are never reused: retransmitted data travels in a new packet with a new number. An acknowledgement therefore always identifies which transmission arrived, so every round-trip sample is unambiguous and Karn's problem disappears. Acknowledgement frames carry many ranges, like an unlimited SACK. Three separate packet-number spaces (initial, handshake and application data) keep the handshake's recovery independent. RFC 9002 declares a packet lost when a packet sent at least three numbers later has been acknowledged, or when it is older than $9/8$ of the round-trip time and a later packet has been acknowledged. A **probe timeout** replaces the RTO: it sends new probe packets instead of collapsing the window. Flow control applies both per stream and per connection. Almost all of the header is encrypted, which prevents middleboxes from depending on it and freezing the protocol, and lets QUIC evolve as fast as its user-space implementations. The cost is CPU. Sending and receiving UDP packets one at a time through the kernel is more expensive than TCP's segmentation offload, which is why QUIC stacks rely on generic segmentation offload (GSO) and batching.

### Head-of-line blocking, quantitatively

Suppose $k$ streams are multiplexed on one connection, each carrying an object of $n$ packets, interleaved round robin, and each packet is lost independently with probability $p$. Over TCP, a stream is delayed if any packet sent before its last packet is lost, whichever stream that packet belonged to. Its last packet is at position about $nk$, so the probability is about $1-(1-p)^{nk}$. Over QUIC only its own packets matter: $1-(1-p)^n$. With ten streams of ten packets at 1 percent loss, these are 0.62 and 0.096. Multiplexing over TCP turns a loss on one stream into a delay for most of them. This is why HTTP/2 can be slower than HTTP/1.1 with six parallel connections on lossy mobile networks, and why HTTP/3 moved to QUIC. HTTP/3 also replaced HPACK header compression with QPACK, because HPACK's shared state assumes in-order delivery, which would reintroduce blocking between streams.

The laboratory measures the probability on simulated losses: 0.092 against 0.096 for one stream (the two transports coincide), 0.620 against 0.097 for ten streams, and 0.988 against 0.096 for fifty.

```python
# Laboratory: head-of-line blocking.
# Head-of-line blocking: k streams of n packets, interleaved round robin on one connection, loss rate p.
# Over TCP a stream is delayed if any packet sent before its last one is lost; over QUIC only its own losses matter.
rng_hol = random.Random(1454)
def stall_fraction(k, n, p, transport, trials=4000):
    stalled = 0
    for _ in range(trials):
        lost = [rng_hol.random() < p for _ in range(k * n)]          # packet j carries stream j % k
        s = rng_hol.randrange(k); last = (n - 1) * k + s
        mine = any(lost[s::k]); before = any(lost[:last + 1])
        stalled += before if transport == "tcp" else mine
    return stalled / trials
for k in (1, 10, 50):
    tcp, quic = stall_fraction(k, 10, 0.01, "tcp"), stall_fraction(k, 10, 0.01, "quic")
    print(f"{k:3d} streams of 10 packets, 1% loss: stream delayed by a loss: TCP {tcp:.3f}, QUIC {quic:.3f}")
```

### DNS

The Domain Name System maps names to addresses through a hierarchy. A client asks a **recursive resolver** (run by its ISP, company or a public service); if the answer is not cached, the resolver asks a root server for the top-level domain's servers, then the top-level domain's servers (for `.com`) for the domain's authoritative servers, then an authoritative server for the record. Answers carry a time to live and are cached at every level, so most lookups are answered from a cache in a few milliseconds. Failed lookups are cached too (negative caching). DNS is used for load distribution (several addresses per name, or answers chosen by the client's location, as CDNs do) and for failover (changing the record). Failover is slowed by caching: after a record changes, clients may keep the old address until its time to live expires, so the worst-case switch-over time is the TTL plus the time to detect the failure, and some clients and libraries ignore TTLs altogether. That is why failover inside a region is done by load balancers and DNS handles coarse, slow redirection. DNS runs over UDP with retries; large answers fall back to TCP, and encrypted variants (DNS over TLS or HTTPS) hide queries from the network path.

### TLS 1.3

TLS provides confidentiality, integrity and server authentication on top of TCP (or inside QUIC). The TLS 1.3 handshake (RFC 8446) has one round trip, and each message has a precise job:

1. **ClientHello.** The client sends its supported cipher suites and groups, a random nonce, and one or more **key shares**: ephemeral Diffie–Hellman public values, usually X25519. During 2024–25 major browsers and CDNs began sending a hybrid share that combines X25519 with the post-quantum ML-KEM-768. If the server supports none of the groups offered, it answers with a HelloRetryRequest, which costs an extra round trip.
2. **ServerHello.** The server returns its own key share. Both sides now compute the shared Diffie–Hellman secret, and every later message is encrypted.
3. **EncryptedExtensions, Certificate, CertificateVerify.** The certificate binds the domain name to a public key, signed by a certificate authority that the client trusts. CertificateVerify is a signature, with the certificate's private key, over a hash of the entire handshake transcript so far. It proves that the server holds the key and binds that proof to this particular handshake, so a recorded signature cannot be replayed into another.
4. **Finished** (both sides). Each sends a MAC over the transcript under a key derived from the handshake secret. Finished proves that both sides derived the same keys and saw the same messages, which defeats an attacker who tampered with the unencrypted ClientHello, for example to force a weaker cipher.

The **key schedule** derives every key with HKDF in three stages. An early secret comes from a pre-shared key, or from zeros. A handshake secret mixes in the Diffie–Hellman result. A master secret follows from it. Each traffic key is derived from one of these secrets with a label and a hash of the transcript up to that point. **Forward secrecy** follows from the ephemeral key exchange: the long-term certificate key only signs, so its later theft does not reveal past session keys. TLS 1.3 removed RSA key transport, which lacked this property. The client verifies the certificate chain up to a trusted root, the name in the certificate, the validity period and, where configured, revocation status. Certificate Transparency logs make mis-issued certificates detectable.

**0-RTT and replay.** A client resuming a session can send **early data** in its first flight, encrypted under a key derived only from the pre-shared key. The server contributes no fresh randomness to that key, so an attacker who records the first flight can send it again, and the server cannot tell the copy from the original without keeping state. Early data is therefore safe only for idempotent requests. Servers limit replay with single-use tickets or by recording ClientHellos, at the cost of state. Symmetric encryption after the handshake is cheap: AES-GCM with hardware support runs at several gigabytes per second per core. Mutual TLS, where the client also presents a certificate, authenticates services to each other inside a service mesh.

### HTTP/1.1, HTTP/2 and HTTP/3

HTTP/1.1 sends one request at a time per connection (pipelining exists but is not used in practice), so browsers open several connections per host. **HTTP/2** (RFC 9113) multiplexes many concurrent requests as streams over one TCP connection, compresses headers, and supports server push (little used and now removed by major browsers); it removes HTTP-level head-of-line blocking but keeps TCP's, so on lossy networks one lost packet stalls all streams, as computed above. **HTTP/3** (RFC 9114) runs HTTP over QUIC and removes the transport-level head-of-line blocking too. gRPC uses HTTP/2 streams with Protocol Buffers messages and supports streaming in both directions.

### What happens when you type a URL and press Enter

This classic question tests whether the candidate can connect the layers. A good answer, in order: the browser parses the URL and checks its caches (and HSTS rules that force HTTPS); it resolves the host name through the browser, operating-system and resolver caches and, if needed, the DNS hierarchy; it opens a TCP connection to the address (or a QUIC connection), typically to a CDN edge or load balancer near the user; it performs the TLS handshake and verifies the certificate; it sends an HTTP request with headers and cookies; the edge serves cached content or forwards the request through load balancers to an application server, which may call other services, caches and databases; the response returns with status, headers and body, possibly compressed; the browser parses HTML, discovers CSS, JavaScript and images, fetches them (often from the CDN, over the same multiplexed connection), builds the document and style trees, runs scripts, lays out and paints the page. An interviewer will stop the candidate at any step and ask for more depth: DNS caching, the TLS certificate check, how the load balancer chooses a server, how the server handles the connection, or what dominates the page's load time. The last question has a quantitative answer from this section. A new connection to a server 90 ms away costs one round trip for TCP, one for TLS 1.3 and at least one for the request. A 1 MB page then spends several more round trips in slow start. Round trips, not bandwidth, dominate, which is why CDNs, connection reuse and 0-RTT resumption help most.

### Load balancing at layers 4 and 7

A **layer-4** load balancer routes TCP connections or UDP flows by addresses and ports without parsing the content, which is fast and protocol-agnostic; it typically hashes the connection's 5-tuple so that all packets of a connection reach the same server. A **layer-7** load balancer terminates the connection, parses HTTP or gRPC, and routes each request by path, header or cookie, which enables per-request balancing over long-lived HTTP/2 connections, retries, and canary routing by header; it costs more CPU and adds a hop. Balancing algorithms include round robin, least outstanding requests (better when request costs vary, as for language-model inference), and consistent hashing (to send the same key to the same server for cache locality). Picking two servers at random and sending the request to the less loaded achieves most of the benefit of least-loaded routing with little coordination. Chapter 69 derives this "power of two choices" result, and the laboratory at the end of this chapter reproduces the effect on the maximum load.

**Consistent hashing at layer 4: Maglev.** A software layer-4 balancer running on many machines must send every packet of a connection to the same backend, even when the packets reach different balancer machines (equal-cost multipath routing spreads them) and when backends are added or removed. Google's Maglev (Eisenbud et al., NSDI 2016) does this with a lookup table of prime size $M$, much larger than the number of backends $N$. Each backend derives from its name a permutation of the table positions: an offset and a skip, both from hashes, with a skip between 1 and $M-1$, so the sequence of positions it visits is a permutation because $M$ is prime. The backends then take turns: in each turn, every backend claims the next position in its permutation that is still empty. A packet is sent to the backend that owns the entry at its 5-tuple's hash modulo $M$.

Two properties follow. Balance holds by construction: every backend claims one entry per turn until the table is full, so the entry counts differ by at most one. Disruption is small but not minimal: removing a backend frees its entries, but the turn structure shifts some other assignments too. Maglev also keeps a connection-tracking table, so that established connections stay where they are when the table changes. The laboratory builds a table of 65,537 entries for 20 backends. Every backend gets 3,276 or 3,277 entries. Removing one backend reassigns 0.32 percent of the other backends' entries, against 90 percent for hashing modulo the number of backends.

```python
# Laboratory: Maglev's lookup table: balance, and disruption when a backend is removed.
import hashlib
# Maglev: each backend fills the table in its own permutation order (offset, skip), taking turns.
def maglev_table(backends, M=65537):
    perms = []
    for b in backends:
        h = hashlib.sha256(b.encode()).digest()
        off = int.from_bytes(h[:8], "big") % M; skip = int.from_bytes(h[8:16], "big") % (M - 1) + 1
        perms.append((off, skip))
    nxt = [0] * len(backends); table = [-1] * M; filled = 0
    while True:
        for i, (off, skip) in enumerate(perms):
            c = (off + nxt[i] * skip) % M
            while table[c] >= 0: nxt[i] += 1; c = (off + nxt[i] * skip) % M
            table[c] = i; nxt[i] += 1; filled += 1
            if filled == M: return table
names = [f"backend-{i}" for i in range(20)]
t1 = maglev_table(names); counts = [t1.count(i) for i in range(20)]
t2 = maglev_table(names[:7] + names[8:])                             # backend-7 removed
moved = sum(1 for a, b in zip(t1, t2) if a != 7 and names[a] != (names[:7] + names[8:])[b]) / len(t1)
mod_moved = sum(1 for key in range(len(t1)) if names[key % 20] != (names[:7] + names[8:])[key % 19] and key % 20 != 7) / len(t1)
print(f"Maglev, 20 backends: entries per backend from {min(counts)} to {max(counts)} (ideal {65537 / 20:.0f}); "
      f"removing one moves {100 * moved:.2f}% of the other entries; modulo hashing moves {100 * mod_moved:.1f}%")
assert max(counts) - min(counts) <= 1 and moved < 0.02 and mod_moved > 0.8
```

### RDMA

**Remote direct memory access** lets a network card read or write the memory of a remote machine without involving the remote CPU or either kernel in the data path. A program registers memory regions with the card, which pins them in physical memory and returns keys. It then posts work requests to **queue pairs** (a send queue and a receive queue) and polls a **completion queue**. One-sided operations (READ, WRITE, atomics) touch remote memory directly. Two-sided operations (SEND and RECEIVE) need a receive buffer posted by the remote side. The card implements the transport, usually the reliable-connected mode, so the data path has neither system calls nor copies. Latencies are a few microseconds, and line rate needs little CPU. The costs are memory pinning, a limited cache of connection state on the card (thousands of queue pairs strain it), and a programming model in which design matters: Kalia, Kaminsky and Andersen (ATC 2016) show that the choice between one-sided and two-sided operations and the size of messages change throughput several-fold.

InfiniBand avoids loss with credit-based link-level flow control. RDMA over Converged Ethernet (RoCEv2, over UDP and IP) needs a lossless Ethernet, because its simple go-back-N recovery collapses under loss. Losslessness comes from **priority flow control** (PFC), in which a congested switch port sends pause frames upstream. PFC has its own failure modes. A paused link blocks every flow on it, not only the flows causing congestion, so congestion spreads backwards through the fabric, and cyclic buffer dependencies can deadlock it. **DCQCN** (Zhu et al., SIGCOMM 2015) adds ECN-based rate control so that pauses are rare. Chapter 98 describes how training clusters build these fabrics, with rail-optimised topologies and the collective-communication traffic patterns that stress them. Chapter 41 describes how collectives use them.

### Read a latency trace one interval at a time

A client opens a warmed connection and sends a small request. The measured round-trip network time is 20 ms. The server waits 8 ms in a queue and does 12 ms of work. Its response is 2 MB, and the bottleneck link transmits at 200 Mb/s. Sending the response takes $2\cdot8/200=0.08$ seconds at that rate. If the trace has no overlap, retransmissions or other waits, the total is about $20+8+12+80=120$ ms. The 20 ms already includes propagation in both directions. Adding a separate one-way propagation estimate on top would double-count part of the trip. If queuing and response generation overlap with transmission through streaming, read timestamps on the critical path instead of adding every interval.

## Operating systems

### Processes, threads and the cost of switching

A **process** is a running program with its own virtual address space, file descriptors and other resources; processes are isolated from each other by the hardware's memory protection. A **thread** is a unit of execution within a process; threads share the address space and resources and have their own stacks and registers. Creating a process is more expensive than creating a thread, and communication between processes needs explicit mechanisms (pipes, sockets, shared memory), whereas threads communicate through shared memory and must synchronise.

The kernel scheduler time-slices runnable threads over the CPU cores. A **context switch** saves one thread's registers and restores another's; the direct cost is a microsecond or so, and the indirect cost (the new thread finds caches and the TLB filled with the old thread's data) can be larger. A server with thousands of threads that each block on I/O spends much of its time switching, which motivated event-driven designs.

**`fork` and copy-on-write, with costs.** `fork` creates a child whose address space is a copy of the parent's. The kernel does not copy the memory. It copies the page tables and marks every writable page read-only in both processes. The first write to a page by either process faults, and the kernel then copies that page and makes both copies writable. The cost is not zero, however. Copying the page tables takes time proportional to the mapped memory: with 8-byte entries for 4 KB pages, a process with 100 GB mapped has about 200 MB of page tables. After the fork, every page that either process writes is copied. Redis snapshots its dataset by forking and letting the child write the snapshot, so under a write-heavy load its memory use can approach double. With transparent huge pages, each such fault copies 2 MB instead of 4 KB.

CPython adds a twist. Reading an object updates its reference count, which is a write to the page holding the object. A forked worker that merely reads the parent's objects therefore copies the pages they live on. This is why preloading a large Python model and forking workers often saves less memory than expected. `gc.freeze()` (Python 3.7) moves existing objects out of the collector's view, so that collection does not touch them, and immortal objects (PEP 683, Python 3.12) stop reference counting on some objects entirely. `posix_spawn` and `vfork` avoid copying page tables when the child only executes another program.

### Scheduling theory

A scheduler decides which runnable job gets a CPU next. The quantities of interest are the **response time** of a job (completion minus arrival), its **waiting time**, and **fairness**: whether any job starves or receives less than its share. The classical policies are:

- *first-come first-served* (FCFS);
- *shortest job first* (SJF) and its preemptive form, *shortest remaining processing time* (SRPT), which need job sizes;
- *round robin* (RR) with a time quantum $q$, whose limit as $q\to0$ is *processor sharing* (PS), in which $n$ jobs each receive service at rate $1/n$;
- *multilevel feedback queues* (MLFQ), which approximate SRPT without knowing sizes;
- *proportional-share* schedulers, which divide the CPU in proportion to weights.

**SRPT is optimal.** For one server with preemption, and for any sequence of arrival times and job sizes, SRPT minimises the number of jobs in the system at every moment, and hence the mean response time (Schrage, 1968). The link between the two is that the total response time equals $\int N(t)dt$, where $N(t)$ is the number of jobs present. *Proof sketch.* Record, at each time, the multiset of remaining sizes of all jobs that have arrived, counting completed jobs as zeros. Let $S_k$ denote the sum of the $k$ smallest values. The claim is that for every $k$ and every time, $S_k$ under SRPT is at most $S_k$ under any other policy $\pi$. It holds at time 0, and three kinds of event preserve it.

- *Serving.* SRPT serves the smallest positive remaining size, which belongs to every prefix with $S_k>0$, so SRPT lowers every positive prefix sum at rate 1. Any policy lowers any prefix sum at rate at most 1, and some not at all.
- *Arrivals.* Both policies insert the same new value. Inserting a value $x$ maps $S_k$ to $\min(S_k,S_{k-1}+x)$, a monotone operation, so the inequality survives.
- *Completions.* A job finishing only turns a positive value into a zero, which is already accounted for in the sums.

The number of completed jobs is the largest $k$ with $S_k=0$, so SRPT has completed at least as many jobs as $\pi$ at every moment. Since both have seen the same arrivals, SRPT has at most as many jobs present. $\square$ (The serving step needs care where the sorted order changes, but $S_k$ is continuous in the remaining sizes, so the rate argument goes through.) The assumptions are one server, free preemption and known sizes. With several servers, or with unknown sizes, SRPT is no longer exactly optimal, though it remains a good heuristic.

**Insensitivity of processor sharing.** For Poisson arrivals at rate $\lambda$ and independent sizes $S$ with load $\rho=\lambda\mathrm{E}[S]<1$ (the M/G/1 queue), the mean response time is

```math
\mathrm{E}[T_{\mathrm{FCFS}}]=\mathrm{E}[S]+\frac{\lambda\mathrm{E}[S^2]}{2(1-\rho)},\qquad \mathrm{E}[T_{\mathrm{PS}}]=\frac{\mathrm{E}[S]}{1-\rho}.
```

The first is the Pollaczek–Khinchine formula. FCFS depends on the second moment of the sizes, so a few huge jobs make everyone wait behind them. Processor sharing depends only on the mean, a property called insensitivity (Harchol-Balter, 2013), because a short job never waits for a long one to finish. Exponential sizes give the two policies the same mean. Under heavy-tailed sizes, which is how real job sizes, file sizes and request costs are usually distributed, FCFS is far worse. This is the quantitative reason why time-sharing systems use round robin, and why a server should not let one huge request block a queue of small ones.

**MLFQ.** Operating systems do not know job sizes. A multilevel feedback queue infers them. A new job enters the highest-priority queue. A job that uses up its quantum moves down a level, while a job that blocks for I/O before using its quantum keeps its level. Interactive and short jobs therefore stay at high priority, and CPU-bound jobs sink, which approximates SRPT from observed behaviour. OSTEP (Chapter 8) adds two rules that make it work. Every job is periodically boosted back to the top, which prevents starvation and lets jobs that become interactive recover. The accounting is by total CPU time used at a level rather than per quantum, which prevents a job from gaming the scheduler by yielding just before its quantum ends.

**Proportional share, CFS and EEVDF.** Proportional-share schedulers give each task a weight and aim to give it that fraction of the CPU. Stride scheduling (Waldspurger, 1995) gives each task a *pass* value that advances by $L/w$, for a large constant $L$ and weight $w$, every time the task runs; the task with the smallest pass runs next, so the deviation from the ideal share stays bounded. Linux's Completely Fair Scheduler (CFS, 2007–2023) used the same idea under the name *virtual runtime*. It kept tasks in a red–black tree ordered by virtual runtime and added heuristics for latency-sensitive tasks. Linux 6.6 (2023) replaced CFS with **EEVDF**, "earliest eligible virtual deadline first" (Stoica and Abdel-Wahab, 1995). Each task has a *lag*, the service it should have received under ideal sharing minus the service it has received. A task is eligible when its lag is non-negative, and among eligible tasks the one with the earliest virtual deadline runs. The virtual deadline is the eligible time plus the requested time slice divided by the weight. A task that asks for shorter slices therefore gets earlier deadlines and lower latency without receiving more CPU. This replaced CFS's heuristics with one parameter, and the original paper shows that lags remain bounded by an amount of the order of the largest request.

**Laboratory.** The laboratory simulates an M/G/1 queue at load 0.8 with 200,000 jobs. FCFS is simulated by the Lindley recursion. Processor sharing is simulated exactly by virtual time, which advances at rate $1/n$ while $n$ jobs are present. SRPT is simulated event by event with a heap of remaining sizes. Two size distributions with mean 1 are used: exponential, and Pareto with shape 1.5, truncated at $10^4$ so that simulated means are stable. With exponential sizes, FCFS and PS both give 5.09, as theory predicts, and SRPT gives 2.38. With Pareto sizes ($\mathrm{E}[S^2]=19.1$), FCFS gives 35.2 (the Pollaczek–Khinchine formula gives 36.5), PS gives 4.64 (theory 4.55), and SRPT 2.01. The same load and mean produce a sevenfold difference between FCFS and processor sharing, and SRPT halves the processor-sharing value again.

```python
# Laboratory: mean response time of FCFS, processor sharing (round robin with a tiny quantum) and SRPT, M/G/1 at load 0.8.
import heapq
def jobs(dist, n, lam, rng):
    t, out = 0.0, []
    for _ in range(n):
        t += rng.expovariate(lam)
        if dist == "exp": s = rng.expovariate(1.0)
        else:                                       # Pareto with shape 1.5, scaled to mean 1 (infinite variance in the limit;
            s = min((1 / 3) * rng.paretovariate(1.5), 1e4)   # truncated at 10^4 so that simulated means are stable)
        out.append((t, s))
    return out
def fcfs(js):
    free, tot = 0.0, 0.0
    for a, s in js: free = max(free, a) + s; tot += free - a
    return tot / len(js)
def ps(js):
    # Processor sharing by virtual time: V grows at rate 1/(number in system); job j leaves when V reaches V(a_j) + s_j.
    t, V, h, tot, i = 0.0, 0.0, [], 0.0, 0
    arr = {}
    while i < len(js) or h:
        n = len(h)
        t_dep = t + (h[0][0] - V) * n if h else float("inf")
        if i < len(js) and js[i][0] <= t_dep:
            a, s = js[i]; V += (a - t) / n if n else 0.0; t = a
            heapq.heappush(h, (V + s, i)); arr[i] = a; i += 1
        else:
            fin, j = heapq.heappop(h); V = fin; t = t_dep; tot += t - arr.pop(j)
    return tot / len(js)
def srpt(js):
    t, h, tot, i = 0.0, [], 0.0, 0                 # heap of (remaining work, arrival time)
    while i < len(js) or h:
        if not h: t = max(t, js[i][0])
        nxt = js[i][0] if i < len(js) else float("inf")
        if h and t + h[0][0] <= nxt:
            r, a = heapq.heappop(h); t += r; tot += t - a
        else:
            if h:
                r, a = heapq.heappop(h); heapq.heappush(h, (r - (nxt - t), a))
            t = nxt; heapq.heappush(h, (js[i][1], js[i][0])); i += 1
    return tot / len(js)
rng_sched = random.Random(1455)
res = {}
for dist in ("exp", "pareto"):
    js = jobs(dist, 200_000, 0.8, rng_sched)
    m1 = sum(s for _, s in js) / len(js); m2 = sum(s * s for _, s in js) / len(js)
    pk = m1 + 0.8 * m2 / (2 * (1 - 0.8 * m1))       # Pollaczek-Khinchine mean response time for FCFS
    res[dist] = (fcfs(js), ps(js), srpt(js), pk, m1 / (1 - 0.8 * m1))
    f, p_, s_, pk_, psth = res[dist]
    print(f"{dist:6s}: mean size {m1:.2f}, E[S^2] {m2:6.1f} | FCFS {f:6.2f} (P-K {pk_:6.2f}) | PS {p_:5.2f} (theory {psth:.2f}) | SRPT {s_:5.2f}")
assert abs(res["exp"][1] / res["exp"][4] - 1) < 0.1 and abs(res["pareto"][1] / res["pareto"][4] - 1) < 0.15
assert res["pareto"][0] > 3 * res["pareto"][1] and res["pareto"][2] < res["pareto"][1] and res["exp"][2] < res["exp"][1]
```

### System calls and I/O models

User programs request kernel services through system calls (read, write, open, socket, mmap), which switch the CPU into kernel mode. Network servers handle many connections with one of several I/O models.

**Blocking I/O with a thread per connection** is simple, and each thread costs a stack and a kernel task. Stacks reserve megabytes of virtual memory but touch only tens of kilobytes, so ten thousand mostly idle threads are affordable. A million are not, and when many threads are runnable the switching and cache pollution grow with their number. It works well up to thousands of connections.

**Non-blocking I/O with readiness notification** (`epoll` on Linux, `kqueue` on BSD) lets one thread watch many sockets. With `select` and `poll` the kernel scans the whole set on every call, at $O(n)$ cost per call. `epoll` keeps an interest list in the kernel and a ready list that the network stack fills, so `epoll_wait` costs $O(\text{ready})$. This is how event loops in Node.js, nginx, Python's asyncio and Netty serve tens of thousands of connections per thread. Readiness can be **level-triggered**, reported while data remains, or **edge-triggered**, reported only when new data arrives. Edge-triggered code must read until the call returns `EAGAIN`. Otherwise data left in the buffer produces no new event, and the connection hangs, a classic bug. When several threads wait on one epoll set, a single event can wake them all (a thundering herd), which `EPOLLEXCLUSIVE` and per-thread sets avoid. Readiness does not work for regular files, which always report ready even when a read will block on the disk.

**Completion-based asynchronous I/O** with `io_uring` (Linux 5.1, 2019; Axboe) uses two ring buffers shared between the program and the kernel. The program writes requests into a submission queue and reads results from a completion queue. A single system call submits and reaps many operations, and in polling mode a kernel thread consumes submissions with no system calls at all. It covers files as well as sockets. The price is complexity and a large kernel attack surface: io_uring has been a frequent source of kernel vulnerabilities, and some operators restrict it for that reason.

The cost model for an event loop is simple. Its throughput is bounded by the inverse of the CPU time per event. A blocking call inside a handler stalls every connection on that loop for the call's duration. Python's `async`/`await` is cooperative multitasking on an event loop: a coroutine runs until it awaits, so a CPU-bound function or a blocking library call inside a coroutine stalls every other coroutine on that loop.

### Locks and their kernel support

A **spinlock** acquires a lock word with an atomic instruction (test-and-set or compare-and-swap) and retries in a loop. Naive spinning on the atomic instruction makes the cache line bounce between cores on every attempt. **Test-and-test-and-set** spins on an ordinary read and attempts the atomic operation only when the lock looks free, so waiting cores read their cached copies. **Ticket locks** add first-in-first-out fairness. **MCS queue locks** (Mellor-Crummey and Scott, 1991) give each waiter its own flag to spin on, which removes the coherence traffic entirely. Spinning is right when critical sections are shorter than a context switch and the lock holder is running.

A **blocking mutex** puts waiters to sleep in the kernel. Linux implements it with the **futex** (fast user-space mutex; Franke, Russell and Kirkwood, 2002). The uncontended path is one atomic instruction in user space, with no system call, which is why an uncontended lock costs about 20 ns. Under contention, the waiter calls `futex_wait(addr, expected)`. The kernel puts the caller to sleep only if the word at `addr` still equals `expected`, checked atomically with respect to wake-ups. This prevents the lost-wake-up race in which the holder releases the lock between the waiter's check and its sleep. The releaser calls `futex_wake` only if the word records that someone is waiting. Glibc's mutexes, condition variables and semaphores are built on this.

**Spin then block, as ski rental.** A waiter does not know how long the holder will keep the lock. Suppose blocking costs $C$ (two context switches) and spinning costs the time spent. If the lock is held for a further time $t$, the best choice in hindsight costs $\min(t,C)$. The strategy "spin for time $C$, then block" costs $t$ if $t\le C$ and $2C$ otherwise, so it is never more than twice the optimum. No deterministic strategy does better: an adversary releases the lock just after the waiter blocks. This is the ski-rental problem (Karlin, Manasse, McGeoch and Owicki, 1994), and randomising the spin time improves the guarantee to $e/(e-1)\approx1.58$. Adaptive mutexes in operating systems and language runtimes implement variants of it. The laboratory checks the competitive ratios on holding times from 0.1 to 39.9 µs with $C=4$ µs. Blocking at once has a worst ratio of 40, from a lock released after 0.1 µs. Spinning forever has 9.98, and this ratio grows without bound as holding times grow. Spinning for $C$ has 2.00, and spinning for $4C$ has 5.00.

**Priority inversion.** A low-priority thread holding a lock can be preempted by a medium-priority thread while a high-priority thread waits for the lock, so the high-priority thread is blocked by a thread it should preempt. The Mars Pathfinder lander's repeated resets in 1997 were the famous case. **Priority inheritance** temporarily raises the holder to the waiter's priority, and Linux provides it through priority-inheritance futexes. Other lock pathologies are lock convoys, where a fair lock hands over to a thread that is not yet running and throughput collapses, and writer starvation in reader–writer locks. Chapter 66 covers deadlock, lock-free structures and their progress guarantees.

```python
# Laboratory: spin-then-block against an adversary (the ski-rental argument).
# A waiter does not know how long the lock will be held (t). Spinning costs t; blocking costs C (two context switches).
# The offline optimum is min(t, C). Spinning for time s and then blocking costs t if t <= s, else s + C.
C_SWITCH = 4.0                                                            # microseconds
def cost(s, t): return t if t <= s else s + C_SWITCH
holds = [0.1 * i for i in range(1, 400)]                          # every holding time from 0.1 to 39.9 us
for s, label in ((0.0, "block at once"), (C_SWITCH, "spin for C, then block"), (4 * C_SWITCH, "spin for 4C, then block"), (float("inf"), "spin forever")):
    worst = max(cost(s, t) / min(t, C_SWITCH) for t in holds)
    print(f"{label:24s}: worst-case ratio to the offline optimum {worst:6.2f}")
assert abs(max(cost(C_SWITCH, t) / min(t, C_SWITCH) for t in holds) - 2) < 0.03
```

### Virtual memory and address translation

Each process sees a private virtual address space. The memory-management unit translates virtual addresses to physical ones through **page tables** (pages are usually 4 KB; huge pages of 2 MB or 1 GB reduce translation overhead for large memory users). On x86-64 with 48-bit addresses, the table is a four-level radix tree: each level is indexed by 9 bits of the address, and the last 12 bits are the offset within the page. A fifth level extends this to 57 bits. Recent translations are cached in the **translation lookaside buffer** (TLB). A TLB miss walks the tree, up to four dependent memory references, mitigated by caches of upper-level entries.

**Effective access time.** A translation cache, or TLB, holds recent mappings from virtual pages to physical pages. Assuming the work is serial, let $t_m$ be the ordinary time to finish one data access, and let $t_w$ be the extra time for a page-table walk when the TLB misses. If the TLB hit fraction is $h$, then $h$ of accesses cost $t_m$ and $1-h$ cost $t_m+t_w$. The average is

```math
h t_m+(1-h)(t_m+t_w)=t_m+(1-h)t_w.
```

The **TLB reach** is the number of translations it can hold times the page size. With 1,500 entries and pages of 4 KiB, it is 6,000 KiB, or about 5.86 MiB. With 2 MiB pages the same number of entries would cover 3,000 MiB. Hardware can have different TLB capacities for different page sizes, so treat this as a comparison under equal entry counts.

Suppose accesses independently pick a page uniformly from a 100 GiB embedding table. If 1,500 distinct entries are cached, the next access hits one of those entries with probability $\min(1,1500/M)$, where $M$ is the number of pages in the table. At 4 KiB there are 26,214,400 pages, so the hit probability is about 0.0057 percent. At 2 MiB there are 51,200 pages, and the same model gives about 2.93 percent. The larger pages help, but the access pattern still produces frequent misses. Real workload locality, page-walk caches and overlapping memory operations can change the observed latency.

**Page faults.** Accessing a page that is not in physical memory causes a **page fault**: the kernel allocates a page, reads it from the file it maps, or from swap, and resumes the program. A minor fault (a first touch of allocated memory, or a copy-on-write) costs about a microsecond. A major fault reads from storage and costs about 100 µs on NVMe and milliseconds on disk. Faults enter the effective access time as their rate times their cost. A major-fault rate of one per $10^5$ accesses at 100 µs adds 1 ns per access. One per $10^3$ adds 100 ns, which doubles the cost of every memory access. This is why a process whose working set does not fit in memory slows by orders of magnitude rather than by a few percent.

Virtual memory provides isolation (a process cannot address another's memory), lets the kernel overcommit memory and allocate lazily (memory is reserved but only physically allocated when touched), shares read-only pages (code of shared libraries, and pages after `fork` until one copy writes), and maps files into memory (`mmap`). Under memory pressure the kernel evicts file pages and, if swap is configured, anonymous pages. On Linux, when memory is exhausted, the out-of-memory killer terminates a process, which is how a data-loader worker that grows without bound kills a training job.

### Page replacement, Belady's anomaly and the stack property

When memory is full and a page must be loaded, the kernel chooses a victim. Belady's offline rule, **OPT**, evicts the page whose next use is farthest in the future. It minimises faults (Belady, 1966), and Chapter 112 proves this by an exchange argument and proves that LRU is $k$-competitive. Real policies cannot see the future. **FIFO** evicts the oldest loaded page. **LRU** evicts the least recently used page. **CLOCK** (second chance) approximates LRU cheaply with one hardware reference bit per page. A hand sweeps the frames in a circle, clears set bits and evicts the first page whose bit is already clear.

**Belady's anomaly.** One would expect more memory never to cause more faults. Belady, Nelson and Shedler (1969) showed otherwise for FIFO: on the reference string 1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5, FIFO incurs 9 faults with three frames and 10 with four.

**The stack property.** Mattson, Gecsei, Slutz and Traiger (1970) characterised the policies that cannot behave this way. A policy has the **inclusion property** if, at every time and for every $k$, the set of pages in memory with $k$ frames is a subset of the set with $k+1$ frames. Such policies are called stack algorithms.

*Theorem.* A stack algorithm never incurs more faults with more frames. *Proof.* A reference that hits with $k$ frames finds its page in the $k$-frame memory, which is contained in the $(k+1)$-frame memory, so it also hits there. Hence the faults with $k+1$ frames are a subset of the faults with $k$. $\square$

*LRU is a stack algorithm.* By induction on time, LRU's memory with $k$ frames is exactly the set of the $k$ most recently used distinct pages: a hit leaves that set unchanged, and a fault adds the new page and evicts the least recent one. The $k$ most recently used pages are among the $k+1$ most recently used, so inclusion holds. OPT is also a stack algorithm, with consistent tie-breaking (Mattson et al.). FIFO is not. Which pages it holds depends on when each was loaded, and the load times themselves depend on $k$. CLOCK, an approximation of LRU that keeps FIFO's circular order, is not a stack algorithm either.

The stack property has a practical use beyond the anomaly. For a stack algorithm, each reference has a **stack distance**: the smallest memory size at which it hits. One pass over a trace therefore gives the miss rate for every cache size at once, the miss-ratio curve. Cache-sizing tools sample this curve from production traces, for example SHARDS (Waldspurger et al., FAST 2015).

**Working sets and thrashing.** Denning (1968) defined the working set of a process as the set of pages it referenced during the last $\tau$ time units. A process runs efficiently only when its working set is resident. If the sum of the working sets of the runnable processes exceeds memory, every process faults continually and CPU utilisation collapses. A naive scheduler that responds to low utilisation by admitting more processes makes it worse. That is **thrashing**, and the remedy is to run fewer processes or add memory, never more parallelism. Linux approximates LRU with active and inactive lists, and since Linux 6.1 optionally with a multi-generational LRU.

**Laboratory.** The laboratory implements FIFO, LRU, CLOCK and OPT. On the classic string, FIFO and CLOCK give 9 faults with three frames and 10 with four, LRU gives 10 and 8, and OPT 7 and 6. On 20,000 random strings of 10 to 24 references over six pages, it counts strings on which some increase in frames increases the faults. There are 7 for FIFO, 81 for CLOCK, and none for LRU or OPT. It also checks LRU's inclusion property at every step of every string for every pair of adjacent memory sizes; it held throughout. The random search shows that the anomaly is rare on random strings, but the theorem, not the search, is what rules it out for LRU.

```python
# Laboratory: page replacement. Fault counts of FIFO, LRU, CLOCK and OPT; Belady's anomaly; the inclusion property.
from collections import OrderedDict, deque
def faults(refs, k, policy, trace=False):
    mem, f, states = (OrderedDict() if policy == "LRU" else {}), 0, []
    fifo, hand, ref_bit, frames = deque(), 0, {}, []
    for t, p in enumerate(refs):
        if policy == "LRU":
            if p in mem: mem.move_to_end(p)
            else:
                f += 1
                if len(mem) == k: mem.popitem(last=False)
                mem[p] = True
        elif policy == "FIFO":
            if p not in mem:
                f += 1
                if len(mem) == k: del mem[fifo.popleft()]
                mem[p] = True; fifo.append(p)
        elif policy == "CLOCK":                        # second chance: the hand clears reference bits until it finds a 0
            if p in ref_bit: ref_bit[p] = 1
            else:
                f += 1
                if len(frames) < k: frames.append(p)
                else:
                    while ref_bit[frames[hand]]: ref_bit[frames[hand]] = 0; hand = (hand + 1) % k
                    del ref_bit[frames[hand]]; frames[hand] = p; hand = (hand + 1) % k
                ref_bit[p] = 1
            mem = ref_bit
        elif policy == "OPT":                          # Belady: evict the page used farthest in the future
            if p not in mem:
                f += 1
                if len(mem) == k:
                    def next_use(q):
                        for u in range(t + 1, len(refs)):
                            if refs[u] == q: return u
                        return float("inf")
                    del mem[max(mem, key=next_use)]
                mem[p] = True
        if trace: states.append(set(mem))
    return (f, states) if trace else f
classic = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
for pol in ("FIFO", "CLOCK", "LRU", "OPT"):
    print(f"{pol:5s} on the classic string: " + ", ".join(f"{k} frames {faults(classic, k, pol)}" for k in (3, 4)))
assert faults(classic, 3, "FIFO") == 9 and faults(classic, 4, "FIFO") == 10
rng_pg = random.Random(1456)
anomalies = {pol: 0 for pol in ("FIFO", "CLOCK", "LRU", "OPT")}; inclusion_ok = True; n_strings = 20_000
for _ in range(n_strings):
    refs = [rng_pg.randrange(6) for _ in range(rng_pg.randint(10, 24))]
    for pol in anomalies:
        fs = [faults(refs, k, pol) for k in (1, 2, 3, 4, 5, 6)]
        anomalies[pol] += any(fs[j + 1] > fs[j] for j in range(5))
    for k in (1, 2, 3, 4):                             # LRU's memory with k frames is a subset of its memory with k+1, at all times
        _, a = faults(refs, k, "LRU", True); _, b = faults(refs, k + 1, "LRU", True)
        inclusion_ok &= all(x <= y for x, y in zip(a, b))
print(f"random strings over 6 pages with an anomaly (more frames, more faults), out of {n_strings}: {anomalies}")
print("LRU inclusion property held at every step:", inclusion_ok)
assert anomalies["LRU"] == anomalies["OPT"] == 0 and anomalies["FIFO"] > 0 and inclusion_ok
```

### Files, the page cache and durability

Reads and writes of files go through the **page cache**: a write copies data into memory and returns; the kernel writes dirty pages to disk later, typically within about 30 seconds. A successful `write` therefore does not mean the data is durable. `fsync` forces it to stable storage.

**The crash-consistency problem.** A file system stores files as inodes (metadata and pointers to data blocks), data blocks, allocation bitmaps and directories, which map names to inode numbers. Appending one block to a file updates three structures: the bitmap, the inode and the data block. Disks write blocks independently, so a crash can leave any subset of the three on disk. Some subsets are harmless. If only the data block was written, the file is unchanged. Others are not. An inode that points to a block whose data never arrived exposes garbage, and a bitmap that marks a block used with no inode pointing to it leaks the block. Early file systems repaired such states after a crash with `fsck`, which scans the whole disk and takes hours on large volumes.

**Journaling** applies write-ahead logging (Chapter 70). The file system first writes the update to a journal: a begin record, the new blocks and an end (commit) record. It flushes the journal, and only then writes the blocks to their final places (checkpointing). Recovery replays committed transactions and discards uncommitted ones, so each update is atomic. The commit record must be written only after the rest of the transaction is durable, which requires a cache flush or a write with forced unit access between them.

ext4 offers three modes. *Journal* mode logs data and metadata, so all data is written twice. *Ordered* mode, the default, logs only metadata but writes a file's data blocks to their final place before committing the metadata that points to them, so metadata never points to garbage. *Writeback* mode imposes no order, so it may expose stale data after a crash. Copy-on-write file systems (ZFS, Btrfs) never overwrite live blocks and commit a new tree root atomically, and log-structured designs write everything sequentially.

**What `fsync` promises.** POSIX `fsync(fd)` returns after the file's data and metadata have reached stable storage, provided the device honours cache-flush commands. It does not make the file's *name* durable: on Linux, a newly created or renamed file needs an `fsync` of its directory as well. `fdatasync` skips metadata that is not needed to read the data, such as timestamps. `O_DIRECT` bypasses the page cache, but on its own it does not make writes durable, because the device's cache may still hold them.

**The atomic-replace idiom, and why each step is needed.** To replace a file's contents so that a crash leaves either the old or the new version, never a mixture, a program performs four steps:

1. it writes the new contents to a temporary file in the same directory;
2. it calls `fsync` on the temporary file;
3. it renames the temporary file over the old name;
4. it calls `fsync` on the directory.

The rename is atomic: the name refers to the old inode or the new one, never neither. Step 2 makes the new data durable before the rename can reach the disk, because the rename is issued only after `fsync` returns. Whenever the new name survives a crash, the new data has survived too. Step 4 makes the rename itself durable, so that once it returns the program may report success.

Without step 2, a file system with delayed allocation may persist the rename before the data, leaving a correctly named but empty file. This happened to many ext4 users in 2009, and ext4 then added a heuristic that flushes data on such renames, but POSIX does not require it. Overwriting the file in place, by truncating and rewriting, exposes an empty or partial file after a crash, whatever is flushed. Pillai et al. (OSDI 2014) found crash-consistency bugs of exactly these kinds in many widely used applications, including databases and version-control systems.

**When `fsync` fails.** In 2018 PostgreSQL developers found that on Linux, after a write-back error, the kernel could mark the failed dirty pages clean and report the error to only one caller. A database that retried `fsync` could then see success while its data had never reached the disk. PostgreSQL's response was to treat an `fsync` failure as fatal and recover from its write-ahead log. Rebello et al. (ATC 2020) studied file systems and applications systematically and found that both behave inconsistently after `fsync` failures. The safe rule is that a failed `fsync` means the file's state is unknown, and that only an application with its own log can recover from it.

**Group commit.** A database acknowledges a commit only after its log record is durable, so commit latency is at least one flush. If each commit needs its own flush of duration $F$, throughput cannot exceed $1/F$: 500 commits per second with a 2 ms flush. **Group commit** makes durable, in one flush, all commits that are waiting when the flush starts. A commit then waits on average for about half a flush in progress plus its own flush, roughly $1.5F$, at any load. Throughput is limited by the log's bandwidth, not by the flush rate.

**Laboratory.** The laboratory checks both arguments. The first part is a crash simulator for a model file system. It takes a program of file operations, enumerates every crash point, and at each point enumerates every set of not-yet-durable operations that might have reached the disk. `fsync` forces earlier operations on the same file, and an `fsync` of the directory forces earlier name operations, while data and names otherwise persist independently, as under delayed allocation. For each surviving disk state it records what a reader of the file finds. Overwriting in place and the idiom without its first `fsync` can both leave a corrupt file. The full idiom leaves only the old or the new contents. The second part simulates commits arriving as a Poisson stream with a 2 ms flush. At 200 commits per second, group commit gives a mean commit latency of 2.38 ms and one flush per commit gives 2.68 ms. At 450 per second (90 percent of the ungrouped capacity), the figures are 2.69 and 12.51 ms. At 2,000 and 20,000 per second, group commit stays at 3.00 ms, the predicted $1.5F$, while one flush per commit is unstable.

```python
# Laboratory: crash consistency of a file update, and group commit.
# Model: operations reach the page cache in program order; at a crash, any subset of the not-yet-durable operations may be
# on disk, except that fsync(f) makes every earlier operation on f durable, and fsync(dir) every earlier directory operation.
# Data writes to an inode and directory entries (create, rename) are persisted independently, as in a file system with
# delayed allocation. We enumerate every crash point and every allowed subset, and classify what a reader then finds.
import itertools
def outcomes(program):
    found = set()
    for cut in range(len(program) + 1):
        done = program[:cut]
        durable, pending = set(), []
        for i, op in enumerate(done):
            if op[0] == "fsync":
                for j, q in enumerate(done[:i]):
                    if q[0] != "fsync" and q[1] == op[1]: durable.add(j)
            elif op[0] == "fsyncdir":
                for j, q in enumerate(done[:i]):
                    if q[0] in ("create", "rename"): durable.add(j)
        pending = [j for j, op in enumerate(done) if op[0] not in ("fsync", "fsyncdir") and j not in durable]
        for r in range(len(pending) + 1):
            for subset in itertools.combinations(pending, r):
                on_disk = sorted(durable | set(subset))
                inode_data = {"old": "OLD"}; names = {"f": "old"}
                for j in on_disk:
                    op = done[j]
                    if op[0] == "create": inode_data.setdefault(op[1], ""); names[op[2]] = op[1]
                    elif op[0] == "truncate": inode_data[op[1]] = ""
                    elif op[0] == "write": inode_data[op[1]] = inode_data.get(op[1], "") + op[2]
                    elif op[0] == "rename": names[op[2]] = op[1]
                content = inode_data.get(names.get("f"), "")
                found.add("old" if content == "OLD" else "new" if content == "NEW" else "corrupt")
    return found
in_place  = [("truncate", "old"), ("write", "old", "NEW"), ("fsync", "old")]
no_fsync  = [("create", "tmp", "f.tmp"), ("write", "tmp", "NEW"), ("rename", "tmp", "f")]
full      = [("create", "tmp", "f.tmp"), ("write", "tmp", "NEW"), ("fsync", "tmp"), ("rename", "tmp", "f"), ("fsyncdir", "d")]
for name, prog in (("overwrite in place", in_place), ("temp + rename, no fsync", no_fsync), ("temp + fsync + rename + fsync dir", full)):
    print(f"{name:34s}: possible states after a crash {sorted(outcomes(prog))}")
assert outcomes(full) == {"old", "new"} and "corrupt" in outcomes(no_fsync) and "corrupt" in outcomes(in_place)

# Group commit: transactions arrive as a Poisson process; one flush takes 2 ms and makes durable every transaction
# that was waiting when it started. Without grouping, each transaction needs its own flush.
def commit_latency(lam, flush=0.002, grouped=True, n=100_000):
    rng = random.Random(1457); t, arrivals = 0.0, []
    for _ in range(n): t += rng.expovariate(lam); arrivals.append(t)
    free, i, tot = 0.0, 0, 0.0
    while i < n:
        start = max(free, arrivals[i])
        j = i + 1
        if grouped:
            while j < n and arrivals[j] <= start: j += 1
        free = start + flush
        tot += sum(free - a for a in arrivals[i:j]); i = j
    return tot / n
for lam in (200, 450, 2000, 20_000):
    g = commit_latency(lam); s = commit_latency(lam, grouped=False) if lam < 500 else float("inf")
    print(f"{lam:6d} commits/s: mean commit latency, group commit {1e3 * g:5.2f} ms; one flush per commit "
          + (f"{1e3 * s:6.2f} ms" if s < float("inf") else "unstable (needs more than 500 flushes/s)"))
assert commit_latency(20_000) < 0.0045
```

### Containers

A container is a group of processes isolated by kernel **namespaces** (each container sees its own process IDs, network interfaces, mount points and host name) and limited by **control groups** (cgroups: CPU shares or quotas, memory limits, I/O limits). Containers share the host kernel, which makes them lighter than virtual machines and less isolated. A container's memory limit is enforced by the kernel: exceeding it triggers the out-of-memory killer within the container. A CPU quota throttles the container when it exhausts its share of a period, which shows up as latency spikes in multithreaded services that burst; this is a frequent cause of unexplained tail latency in Kubernetes (hard question Q1 below works through the arithmetic).

## Memory, caches and parallel hardware

### Locality

Caches move data in **cache lines** of 64 bytes. A program that reads memory sequentially uses every byte of each line and benefits from hardware prefetching; a program that jumps around uses one value per line and waits about 100 ns per miss. Two-dimensional arrays stored row by row (C order) should be traversed row by row; traversing them by columns touches a new line on every access. Arrays of structures versus structures of arrays is the same question at a larger scale: storing each field contiguously suits loops that read one field of many records, as columnar formats do for analytics (Chapter 70). The laboratory at the end of the chapter measures the effect of stride on a large array.

### False sharing and cache coherence

Multicore processors keep caches coherent: when one core writes a line, other cores' copies are invalidated (the MESI protocol and its variants). If two threads write different variables that happen to lie in the same cache line, each write invalidates the other core's copy, and the line bounces between cores: **false sharing**. The variables are logically independent but physically shared. The fix is to pad or align per-thread data to separate cache lines, or to accumulate in thread-local variables and combine at the end.

### Memory models in C++, Java and Go

Compilers and processors reorder memory operations for performance; on a single thread the reordering is invisible, but another thread can observe writes in an order different from program order. Chapter 66 defines sequential consistency and shows, with the store-buffering test, how x86's total store order breaks it. It also states the guarantee that languages give in return: programs without data races behave as if sequentially consistent (DRF-SC). This section adds what differs between languages, and the test that interviewers most often ask about.

**The message-passing test.** A writer sets `data = 1` and then `flag = 1`. A reader reads `flag` and then `data`. The bad outcome is that the reader sees the flag set but the old data. Under sequential consistency it is impossible. On x86 it is also impossible at the hardware level, because TSO keeps stores in order with stores and loads in order with loads. ARM and POWER may reorder either pair, so it can happen there. The compiler may reorder the accesses on any processor, because to it they are unrelated ordinary variables. This is why the bug in hard question Q3 below appears on ARM, and why "it works on x86" proves nothing. The laboratory enumerates all interleavings of the test. When neither thread's operations may be reordered, the outcomes are (0, 0), (0, 1) and (1, 1). When either the writer's stores or the reader's loads may be swapped, (1, 0) appears.

**C++.** The C++11 model (Boehm and Adve, 2008) makes a data race on a non-atomic variable undefined behaviour. The compiler may therefore assume that no other thread changes a variable between two reads. It may, for example, load `flag` once outside a spin loop and spin forever. Atomics take a memory order:

- `seq_cst`, the default, gives sequential consistency for the atomics;
- `release` on a store and `acquire` on a load create a happens-before edge when the load reads the value stored, so everything the writer did before the store is visible to the reader after the load, which is exactly what message passing needs;
- `relaxed` guarantees only atomicity and per-variable order, enough for statistics counters but not for publishing data.

On x86, acquire and release cost nothing beyond preventing compiler reordering. On ARM they compile to load-acquire and store-release instructions. Sequentially consistent stores need a full fence on x86.

**Java.** Java's model (Manson, Pugh and Adve, 2005) also guarantees DRF-SC, with `volatile` fields playing the role of sequentially consistent atomics. Unlike C++, it gives racy programs a defined meaning, because Java must stay memory-safe even when programs are wrong. A racy read returns some value that was written to the variable, never one "out of thin air", and `final` fields are safely published once the constructor finishes. Formalising "out of thin air" proved hard: the original causality rules were shown to forbid some optimisations that compilers perform (Ševčík and Aspinall, 2008), and the problem remains open in research. The practical rule is unchanged: use `volatile`, locks or `java.util.concurrent`.

**Go.** Go's memory model was revised in June 2022 to state DRF-SC explicitly, and to make the operations in `sync/atomic` sequentially consistent. Like Java, Go restricts what a race on a single machine word can return: it returns some value written to it. A race on a multiword value, such as an interface, a slice header or a string, can observe a torn value that matches no single write, and that can break memory safety. Go's race detector, like C++'s ThreadSanitizer, finds races dynamically in tests.

```python
# Laboratory: the message-passing litmus test.
import itertools
# Message passing: writer runs data = 1; flag = 1. Reader runs r1 = flag; r2 = data. Outcome r1 = 1, r2 = 0 means
# the reader saw the flag but stale data. Enumerate all interleavings, allowing the hardware to swap two independent
# stores (writer) or two independent loads (reader), as weak models (ARM, POWER) do; release/acquire forbids the swaps.
def mp_outcomes(writer_may_reorder, reader_may_reorder):
    writers = [[("w", "data"), ("w", "flag")]] + ([[("w", "flag"), ("w", "data")]] if writer_may_reorder else [])
    readers = [[("r", "flag", "r1"), ("r", "data", "r2")]] + ([[("r", "data", "r2"), ("r", "flag", "r1")]] if reader_may_reorder else [])
    seen = set()
    for W in writers:
        for R in readers:
            for pos in itertools.combinations(range(4), 2):         # positions of the writer's two operations
                mem, regs, wi, ri = {"data": 0, "flag": 0}, {}, 0, 0
                for k in range(4):
                    if k in pos: mem[W[wi][1]] = 1; wi += 1
                    else: regs[R[ri][2]] = mem[R[ri][1]]; ri += 1
                seen.add((regs["r1"], regs["r2"]))
    return seen
for wr, rr, label in ((False, False, "sequential consistency / release-acquire"), (True, False, "stores may be reordered"),
                      (False, True, "loads may be reordered")):
    out = mp_outcomes(wr, rr)
    print(f"{label:42s}: outcomes {sorted(out)}; stale read (1, 0) possible: {(1, 0) in out}")
assert (1, 0) not in mp_outcomes(False, False) and (1, 0) in mp_outcomes(True, False) and (1, 0) in mp_outcomes(False, True)
```

### Parallel speed-up

Let the original wall-clock time be one unit. Suppose a fraction $s$ must run serially, and the other fraction $1-s$ divides evenly across $n$ processors with no overhead. The serial part still needs $s$ units. The parallel part takes $(1-s)/n$ units. **Amdahl's law** gives the ideal fixed-workload speed-up as the old time divided by the new time.

```math
\text{speed-up}=\frac{1}{s+(1-s)/n}.
```

With five percent serial work and eight processors, the new time is $0.05+0.95/8=0.16875$ units, about $5.93$ times faster. Even with indefinitely many processors the serial part takes 0.05 units, so the speed-up approaches 20. Communication, imbalance and scheduling can lower the achieved speed-up. **Gustafson's law** asks a different question: how much work fits in a fixed elapsed time? If the serial part is a fraction $s$ of that elapsed time on $n$ processors, doing the parallel work on one processor would take $n(1-s)$ units. The scaled speed-up is $s+n(1-s)$.

**Little's law** describes a stable service measured across a consistent boundary. Let $\lambda$ be the mean completed requests per second, $W$ the mean seconds a request spends in that boundary including its queue, and $L$ the mean number of requests there. Then $L=\lambda W$. At 2,000 completed requests per second and 0.050 seconds per request, $L=100$. One way to see the units is to sum each request's residence time over a long observation interval. That sum measures the area under the count-in-system curve. Divide the sum by the duration to get the mean number present. The mean is a starting point for capacity planning, since bursts can require substantially more concurrent work.

### NUMA

Servers with several processor sockets have **non-uniform memory access**: each socket has its own memory, and accessing another socket's memory is slower. Threads that allocate memory on one socket and run on another pay a penalty; pinning threads and memory to the same node, or running one process per socket, avoids it. Data loaders feeding GPUs attached to one socket should run on that socket.

## Programming languages and runtimes

### C++

**Value semantics and lifetime.** Objects in C++ have deterministic lifetimes: a local object is destroyed at the end of its scope, in reverse order of construction, and its destructor runs. **RAII** (resource acquisition is initialisation) ties a resource (memory, file, lock, socket) to an object's lifetime, so that the destructor releases it on every path out of the scope, including exceptions. `std::lock_guard`, `std::unique_ptr` and `std::fstream` are RAII types. Manual `new` and `delete` are replaced by these.

**Smart pointers.** `std::unique_ptr<T>` owns an object exclusively; it cannot be copied, only moved, and deletes the object when destroyed; it has no overhead compared with a raw pointer. `std::shared_ptr<T>` shares ownership through a reference count stored in a separately allocated control block (or together with the object when created by `std::make_shared`); the count is updated atomically, which costs time under contention, and cycles of shared pointers leak because their counts never reach zero. `std::weak_ptr<T>` observes a shared object without owning it and breaks such cycles (a child refers to its parent weakly). A raw pointer or reference in modern code means "non-owning".

**Copy and move.** Copying an object duplicates its resources; moving transfers them, leaving the source in a valid but unspecified state. Move semantics (C++11) make returning and inserting large objects cheap: `std::vector` moves its elements when it reallocates if their move constructor is `noexcept`, and copies them otherwise, which is why move constructors should be marked `noexcept`. `std::move` does not move anything; it casts to an rvalue reference so that a move constructor or assignment can be chosen. Return values are usually constructed directly in the caller's storage (copy elision), so `return local;` is efficient without `std::move`.

**The rule of zero, three and five.** A class that manages no resource directly should declare none of the special member functions (destructor, copy constructor, copy assignment, move constructor, move assignment) and let members such as `std::vector` and `std::unique_ptr` handle everything: the rule of zero. A class that defines a destructor to release a resource almost certainly needs to define or delete the copy operations (rule of three) and should define the move operations (rule of five); otherwise the default copy duplicates a raw handle and the resource is released twice.

**Dynamic dispatch.** A `virtual` member function is called through a pointer stored in each object (to the class's virtual table), so the function chosen depends on the object's dynamic type. A base class used polymorphically needs a virtual destructor; deleting a derived object through a base pointer without one is undefined behaviour. Virtual calls cost an indirect jump and prevent inlining; templates (static polymorphism) resolve calls at compile time at the cost of code size and compile time.

**Undefined behaviour.** Some errors are not checked at run time and give the compiler licence to assume they never happen: out-of-bounds access, use after free, signed integer overflow, data races, dereferencing a null pointer, reading an uninitialised variable. A program with undefined behaviour can appear to work and then fail when optimisation changes. Sanitizers (AddressSanitizer, UndefinedBehaviorSanitizer, ThreadSanitizer) detect many such errors in testing, and Chapter 106 uses them.

**Containers and complexity.** `std::vector` is a contiguous dynamic array with amortised constant-time `push_back` (capacity grows geometrically) and invalidation of iterators and references on reallocation; it is the default container because contiguity is cache-friendly. `std::unordered_map` is a hash table with expected constant time and node-based storage (each element separately allocated); `std::map` is a balanced binary search tree (usually red–black) with logarithmic time and ordered iteration. `std::deque` allows constant-time insertion at both ends. Choosing `std::vector` with sorting and binary search over `std::map` often wins for read-mostly data because of cache behaviour.

### Rust: ownership and borrowing

Rust obtains C++'s performance and deterministic destruction while ruling out use after free, double free, iterator invalidation and data races at compile time, in code that does not use `unsafe`. Three rules do this.

- **Ownership.** Every value has exactly one owner, and it is dropped (destroyed, as by RAII) when its owner goes out of scope. Assignment and passing by value *move* ownership, and the compiler rejects any later use of the moved-from variable. C++ leaves a moved-from object in a valid but unspecified state that the program may still touch.
- **Borrowing.** A program may create references to a value without taking ownership, under the rule "aliasing XOR mutation": at any point there may be any number of shared references `&T` or exactly one mutable reference `&mut T`, never both. Iterator invalidation is a mutation through one path while another path aliases the same data, so it is a compile-time error.
- **Lifetimes.** The compiler checks that no reference outlives the value it refers to, inferring most lifetimes and asking for annotations where a function's signature leaves them ambiguous.

The same rules extend to threads through two marker traits. `Send` means a type may be moved to another thread, and `Sync` means it may be shared between threads by reference. A data race needs two threads with access to the same location, at least one of them writing, without synchronisation. Safe Rust makes that inexpressible: shared mutation across threads requires a type such as `Mutex<T>` or an atomic, and those are `Sync` because they synchronise.

The RustBelt project (Jung, Jourdan, Krebbers and Dreyer, POPL 2018) proved, in a formal model, that the type system is sound and that several standard libraries built with `unsafe` (such as `Rc`, `Arc`, `Mutex` and `Cell`) uphold its guarantees. The guarantees stop at `unsafe` code, whose author must uphold the invariants by hand. Rust does not prevent deadlocks, leaks (reference-counted cycles leak in Rust as in C++), or race conditions at the level of program logic. `Rc<RefCell<T>>` and `Arc<Mutex<T>>` move the borrow check to run time, where violations panic instead of failing to compile.

### Garbage collection

A garbage collector frees memory that the program can no longer reach. An object is **live** if it is reachable from the roots (globals, stacks and registers) by following pointers. There are two basic families.

**Tracing** collectors find the live objects by traversing the graph from the roots and reclaim everything else. Mark-sweep marks reachable objects and then sweeps the heap for unmarked ones. Mark-compact also slides survivors together to remove fragmentation. Copying collectors (Cheney's algorithm) copy survivors into a fresh space, so their work is proportional to the live data only.

**Reference counting** keeps in each object a count of the pointers to it and frees the object when the count reaches zero. Reclamation is immediate and incremental, but every pointer write updates counts, which is costly and, with threads, needs atomic instructions. Freeing one object can cascade into freeing a large structure, which is a pause of its own. And a cycle of objects that point to each other never reaches zero.

Bacon, Cheng and Rajan (2004) showed that the two families are duals. Tracing computes the live set starting from the roots. Reference counting computes the dead set by propagating decrements from objects that died. Practical collectors are hybrids that sit between the two. CPython uses reference counting plus a tracing cycle collector that runs only over container objects. Many reference-counting systems defer counting of stack references to reduce write costs.

**Concurrent marking and the tri-colour invariant.** Stopping the program for a whole trace gives a pause proportional to the live heap, so modern collectors mark while the program (the *mutator*) runs. Dijkstra, Lamport and colleagues (1978) described marking with three colours. *White* objects have not been reached. *Grey* objects have been reached, but their pointers have not yet been scanned. *Black* objects have been scanned. Marking repeatedly takes a grey object, greys its white children and blackens it, and when no grey objects remain, the white objects are garbage.

The **strong tri-colour invariant** says that no black object points to a white one. If it holds when marking ends, every reachable object is black. A mutator running concurrently can break it with two actions. It stores a pointer to a white object into a black object, which will not be scanned again. It then deletes the only other path to that object, from a grey object. The white object is reachable but will be freed.

A **write barrier**, a few instructions the compiler adds to pointer stores, prevents this. An *insertion barrier* (Dijkstra) greys the target of every stored pointer. A *deletion barrier* (Yuasa, "snapshot at the beginning") greys the old target of every overwritten pointer. Go has used a hybrid of the two since version 1.8, which removed the need to rescan stacks. The laboratory runs incremental marking on random heaps against an adversarial mutator that, after each marking step, moves a white child from a grey object into a black object. Without a barrier, all 300 collections free a reachable object. With the insertion barrier, none do.

**The generational hypothesis.** Most objects die young (Lieberman and Hewitt, 1983; Ungar, 1984). A generational collector allocates into a small *nursery* and collects it often. Tracing work is proportional to the survivors, which are few, so a minor collection is cheap. Survivors are promoted to an old generation that is collected rarely. The catch is pointers from old objects to young ones. A minor collection must treat them as roots without scanning the old generation, so a write barrier records them in a *remembered set* or a card table. In the laboratory, lifetimes are drawn from a mixture in which 95 percent of objects live about 1 ms and 5 percent about 100 s, and a 64 MB nursery fills in 64 ms. At a minor collection, 6.5 percent of the nursery is still live, about 4 MB to trace instead of the whole heap.

**Pause time, throughput and memory.** Take a stop-the-world tracing collector with live data $L$, heap size $H$, allocation rate $a$ and marking speed $m$. A collection is needed each time the free space $H-L$ fills, every $(H-L)/a$ seconds, and it pauses for about $L/m$. The fraction of time spent collecting is therefore

```math
\frac{L/m}{(H-L)/a+L/m}.
```

It falls as the heap grows relative to the live data, while the pause stays $L/m$ whatever the heap size. With $L=1$ GB, $a=1$ GB/s and $m=10$ GB/s, the laboratory's table gives 28.6 percent of the time collecting with a heap 1.25 times the live data, 9.1 percent at twice, 3.2 percent at four times, and 1.4 percent at eight. The pause is 100 ms in every case. This is the fundamental space–time trade-off of tracing collection. Hertz and Berger (OOPSLA 2005) measured that Java collectors needed several times more memory than explicit memory management to match its run time.

Go exposes the trade-off directly. Its collector, concurrent, non-moving and not generational, sets the heap target at the live heap times $(1+\mathrm{GOGC}/100)$, and since Go 1.19 also honours a soft memory limit (`GOMEMLIMIT`). Concurrent collectors such as G1, Shenandoah and ZGC (generational since JDK 21, 2023) bound pauses by doing most of the work concurrently. ZGC targets pauses under a millisecond. They pay in barrier costs, in CPU used by collector threads, and in extra memory. In latency terms, a collector's pauses add directly to tail latency (Chapter 69), which is why services sensitive to the 99th percentile tune heap sizes, use concurrent collectors, or avoid allocation on hot paths.

```python
# Laboratory: incremental tri-colour marking with a concurrent mutator, with and without a write barrier.
# Heap: objects 0..n-1 with pointer fields; root set {0}. The collector does one marking step at a time; between steps
# the mutator may move a pointer: it copies a reference from a grey object into a black object and deletes it from the grey one.
rng_gc = random.Random(1458)
def collect(n_obj, barrier, steps_between=1):
    heap = {i: set() for i in range(n_obj)}
    for i in range(1, n_obj): heap[rng_gc.randrange(i)].add(i)        # a random tree rooted at 0: everything reachable
    for _ in range(n_obj): a, b = rng_gc.randrange(n_obj), rng_gc.randrange(n_obj); heap[a].add(b)
    colour = {i: "white" for i in heap}; grey = [0]; colour[0] = "grey"
    def reachable():
        seen, st = {0}, [0]
        while st:
            for c in heap[st.pop()]:
                if c not in seen: seen.add(c); st.append(c)
        return seen
    while grey:
        g = grey.pop(); colour[g] = "black"
        for c in heap[g]:
            if colour[c] == "white": colour[c] = "grey"; grey.append(c)
        for _ in range(steps_between):                                # mutator: move a white child from a grey to a black object
            blacks = [o for o in heap if colour[o] == "black"]
            greys = [o for o in grey if any(colour[c] == "white" for c in heap[o])]
            if not blacks or not greys: continue
            b, g2 = rng_gc.choice(blacks), rng_gc.choice(greys)
            w = rng_gc.choice([c for c in heap[g2] if colour[c] == "white"])
            heap[b].add(w)
            if barrier and colour[w] == "white": colour[w] = "grey"; grey.append(w)   # Dijkstra insertion barrier
            heap[g2].discard(w)
    live = reachable(); freed = {o for o in heap if colour[o] == "white"}
    return len(live & freed)                                          # live objects the sweep would free
lost = {b: sum(collect(60, b) > 0 for _ in range(300)) for b in (False, True)}
print(f"collections (out of 300) that freed a live object: no barrier {lost[False]}, insertion barrier {lost[True]}")
assert lost[True] == 0 and lost[False] > 0

# Reference counting cannot free a cycle; CPython's cycle collector (a tracing pass) can.
import gc, weakref
class Node: pass
gc.collect(); gc.disable()
a, b = Node(), Node(); a.other, b.other = b, a; probe = weakref.ref(a)
del a, b
alive_after_refcount = probe() is not None
found = gc.collect(); gc.enable()
print(f"cycle alive after its last external reference is dropped: {alive_after_refcount}; "
      f"after gc.collect(): {probe() is not None} ({found} unreachable objects found)")
assert alive_after_refcount and probe() is None

# The cost of a stop-the-world tracing collector. Live data L, heap H, allocation rate a, marking speed m.
# A collection runs every (H - L) / a seconds and pauses for L / m seconds, so the fraction of time collecting is
# (L / m) / ((H - L) / a + L / m). Generational collection traces only the young survivors.
L, a_rate, m = 1.0, 1.0, 10.0                                          # GB, GB/s, GB/s
for H in (1.25, 1.5, 2.0, 4.0, 8.0):
    gc_time = (L / m) / ((H - L) / a_rate + L / m)
    print(f"heap {H:4.2f} x live: pause {1e3 * L / m:.0f} ms every {1e3 * (H - L) / a_rate:6.0f} ms, time in GC {100 * gc_time:5.1f}%")
# Generational: lifetimes are a mixture (95% die after ~1 ms of allocation, 5% live long). Survivors of a 64 MB nursery:
ages = [rng_gc.expovariate(1 / 0.001) if rng_gc.random() < 0.95 else rng_gc.expovariate(1 / 100.0) for _ in range(200_000)]
nursery_s = 0.064 / a_rate                                             # time to fill the nursery
survive = sum(1 for x in ages if x > rng_gc.uniform(0, nursery_s)) / len(ages)
print(f"fraction of a filled 64 MB nursery still live at a minor collection: {100 * survive:.1f}% "
      f"(a minor collection traces about {64 * survive:.1f} MB instead of the whole heap)")
assert survive < 0.1
```

### Python: reference counting, the GIL, free threading and the JIT

Chapter 106 covers the Python object model in depth: names are references to objects, mutability and aliasing, the costs of built-in containers, default arguments evaluated once, generators and closures. The questions that remain for a systems round are about the interpreter. CPython manages memory by **reference counting**, freeing an object when its count reaches zero, plus a generational cyclic garbage collector that finds unreachable cycles. Deterministic freeing is why files are closed promptly when their last reference disappears, although `with` statements make it explicit. Python 3.14.0 shipped an incremental cycle collector intended to shorten pauses. After reports of significant memory pressure in production, Python 3.14.5 (May 2026) reverted to the previous generational collector.

**Why the GIL exists.** Every object's reference count is updated on almost every operation. Making those updates atomic would slow single-threaded code, and so would giving every dict and list its own lock. The **global interpreter lock** instead lets only one thread execute Python bytecode at a time. It makes reference counting and built-in containers safe at the cost of parallelism. A thread waiting for the lock asks the running thread to release it, which happens at the next opportunity after a switch interval of 5 ms (`sys.getswitchinterval()`). Threads do not speed up CPU-bound Python code. They do overlap I/O, because blocking calls release the lock, and native extensions (NumPy, PyTorch, `hashlib` on large buffers, compression) release it while they compute. This is why a training data loader can use threads for decoding in C libraries but uses processes for Python-heavy augmentation. The GIL does not make Python code thread-safe: `counter += 1` is several bytecodes, and a switch can fall between them (Chapter 66). Multiprocessing pays for pickling data between processes; shared memory or memory-mapped files avoid copying large arrays.

**The free-threaded build.** PEP 703 made the GIL optional through several mechanisms. With *biased reference counting*, the thread that owns an object updates its count without atomic instructions and other threads use a separate atomic count. *Immortal objects* (PEP 683) need no counting at all, and some objects use *deferred* reference counting. The mimalloc allocator makes heap traversal possible without the GIL. *Per-object locks* (critical sections) protect built-in containers, and lock-free reads of dicts and lists rely on safe memory reclamation.

The free-threaded build appeared as experimental in Python 3.13 (October 2024). Under PEP 779, accepted in June 2025, it became officially supported but still optional in Python 3.14. Whether it becomes the default is undecided. Its single-thread overhead, about 40 percent in 3.13, was reported as 5 to 10 percent in 3.14. In 3.13, importing a C extension that has not declared itself free-thread-safe re-enables the GIL at run time with a warning. Free threading makes correct locking more important, not less: code that relied on the GIL to make sequences of operations appear atomic was already wrong, and now fails more often. (Chapters 66, 106 and 127 describe the build as experimental, which was its status in 3.13.)

**JIT compilation.** An interpreter executes bytecode one instruction at a time and pays for dispatch and for dynamic type checks. A **just-in-time compiler** compiles frequently executed code to machine code while the program runs. Modern JITs (HotSpot's tiers, V8, PyPy's tracing JIT) rely on **speculation**. They observe the types that actually occur, compile code specialised to them behind cheap guards, and **deoptimise**, returning to the interpreter, when a guard fails. Two consequences matter in interviews. Performance depends on warm-up, so benchmarks must exclude it. And code that keeps changing types at one site defeats specialisation.

CPython 3.11 added a specialising adaptive interpreter (PEP 659), which rewrites bytecodes into type-specialised forms at run time; it is the main reason 3.11 was about 25 percent faster than 3.10. Python 3.13 added an experimental copy-and-patch JIT (PEP 744), disabled by default. Its future is unsettled: in 2026 the Steering Council asked for a standards-track PEP, and reports from September and October 2026 describe the project as paused or slated for removal. Machine-learning code mostly gets compiled speed from domain-specific JITs instead: Numba for numerical loops, and XLA and `torch.compile` for tensor programs (Chapter 47).

**Laboratory.** The laboratory measures what threads buy under the GIL on this machine, which runs CPython 3.12 with the GIL. Four threads each run a pure-Python loop, and separately four threads each hash 4 MB buffers with `hashlib.sha256`, which releases the GIL. The speed-up, four times the work divided by the time taken relative to one thread, was 0.85 to 1.13 for the pure-Python loop and 3.91 to 4.06 for hashing, across recorded runs.

```python
# Laboratory: what threads buy under the GIL. Pure-Python work holds the lock; hashlib releases it for large buffers.
import sys, threading, hashlib
gil = getattr(sys, "_is_gil_enabled", lambda: True)()
def py_work(n=300_000):
    s = 0
    for i in range(n): s += i * i
    return s
blob = bytes(range(256)) * (4 * 4096)                                  # 4 MB
def c_work(reps=6):
    for _ in range(reps): hashlib.sha256(blob).digest()
def timed(fn, n_threads):
    best = float("inf")
    for _ in range(3):
        ts = [threading.Thread(target=fn) for _ in range(n_threads)]
        t0 = time.perf_counter()
        for t in ts: t.start()
        for t in ts: t.join()
        best = min(best, time.perf_counter() - t0)
    return best
speed = {}
for name, fn in (("pure Python loop", py_work), ("sha256 of 4 MB buffers", c_work)):
    t1, t4 = timed(fn, 1), timed(fn, 4)
    speed[name] = 4 * t1 / t4                                          # 4 times the work in t4 seconds
    print(f"{name:24s}: 1 thread {1e3 * t1:6.1f} ms, 4 threads doing 4x the work {1e3 * t4:6.1f} ms, speed-up {speed[name]:.2f}")
print("Python", sys.version.split()[0], "GIL enabled:", gil)
if gil: assert speed["pure Python loop"] < 1.5 and speed["sha256 of 4 MB buffers"] > 2.0
```

## Implementation laboratory

This final laboratory checks the numbers used in the chapter and demonstrates three effects. It computes the bandwidth-delay product and the loss-limited TCP throughput used in hard question Q2. It reproduces the "power of two choices" in load balancing, which Chapter 69 derives. And it checks Little's law in a simulated queue. It also measures the effect of memory stride on a large array. Timings vary between machines, so the test asserts only that the strided access is slower per element, which holds on any cached memory hierarchy.

```python
import math, random, time
import numpy as np

# Bandwidth-delay product and the loss-limited throughput of one TCP connection.
bdp_bytes = 10e9 * 0.080 / 8
assert bdp_bytes == 100e6                                     # 100 MB in flight for 10 Gb/s at 80 ms
mss, rtt, p = 1460, 0.080, 1e-4
mathis_bps = (mss * 8 / rtt) * math.sqrt(3 / (2 * p))
assert 17e6 < mathis_bps < 19e6                               # about 18 Mb/s
print("BDP %.0f MB, loss-limited throughput %.1f Mb/s" % (bdp_bytes / 1e6, mathis_bps / 1e6))

# Amdahl's and Gustafson's laws.
amdahl = lambda s, n: 1 / (s + (1 - s) / n)
assert abs(amdahl(0.05, 10**9) - 20) < 1e-6
assert abs(amdahl(0.05, 64) - 15.42) < 0.01
gustafson = lambda s, n: s + (1 - s) * n
assert abs(gustafson(0.05, 64) - 60.85) < 1e-9

# Power of two choices: maximum load when throwing n balls into n bins.
random.seed(0)
def max_load(n, choices):
    bins = [0] * n
    for _ in range(n):
        cand = [random.randrange(n) for _ in range(choices)]
        bins[min(cand, key=bins.__getitem__)] += 1
    return max(bins)
n = 100_000
one = max_load(n, 1); two = max_load(n, 2)
# Theory: about ln n / ln ln n for one choice, ln ln n / ln 2 for two choices.
assert one >= 6 and two <= 4 and one > two
print("max load with one choice:", one, " with two choices:", two)

# Little's law in a simulated single-server queue (M/M/1 at utilisation 0.8).
random.seed(1)
lam, mu, t, busy_until = 0.8, 1.0, 0.0, 0.0
waits, area, last, in_system, events = [], 0.0, 0.0, 0, []
arrivals = []
for _ in range(200_000):
    t += random.expovariate(lam)
    start = max(t, busy_until)
    busy_until = start + random.expovariate(mu)
    arrivals.append((t, busy_until))
    waits.append(busy_until - t)
W = sum(waits) / len(waits)
T_end = arrivals[-1][0]
# Average number in system: integrate occupancy over time using arrival/departure events.
ev = sorted([(a, 1) for a, d in arrivals] + [(d, -1) for a, d in arrivals if d <= T_end])
occ, prev, integral = 0, 0.0, 0.0
for time_, delta in ev:
    if time_ > T_end: break
    integral += occ * (time_ - prev); occ += delta; prev = time_
L = integral / T_end
lam_hat = len(arrivals) / T_end
assert abs(L - lam_hat * W) / L < 0.03                     # L = lambda * W
assert abs(W - 1 / (mu - lam)) / (1 / (mu - lam)) < 0.05    # M/M/1: W = 1/(mu - lambda) = 5
print("Little: L=%.2f, lambda*W=%.2f, W=%.2f (theory 5)" % (L, lam_hat * W, W))

# Memory stride: reading every 16th float64 (one per 128-byte span) vs contiguous reads.
a = np.ones(32 * 1024 * 1024 // 8 * 4)                      # 128 MB, larger than any cache
def per_element(view, reps=3):
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter(); view.sum(); best = min(best, time.perf_counter() - t0)
    return best / view.size
contiguous = per_element(a[: a.size // 16])
strided = per_element(a[::16])
assert strided > contiguous
print("ns per element: contiguous %.2f, stride-16 %.2f" % (contiguous * 1e9, strided * 1e9))
```

The power-of-two-choices result is a striking piece of probability: with one random choice, the fullest of $n$ servers receives about $\ln n/\ln\ln n$ times the average load, whereas with two choices it receives about $\ln\ln n/\ln 2$ more than the average, an exponential improvement obtained by looking at one extra server. Chapter 69 derives both results and the conditions under which they hold. Load balancers that cannot track global load use the rule for that reason.

## Interview questions with model answers

**"TCP or UDP for a video call?"** UDP-based transport (RTP over UDP, or QUIC datagrams): a late video frame is useless, so retransmitting it, as TCP would, only delays newer frames; the application tolerates loss, adapts its bitrate, and uses forward error correction for important packets.

**"Why can a server with idle CPUs have high latency?"** It may be waiting rather than computing: on locks, on I/O to disks or remote services, on a connection pool or thread pool that is exhausted (Little's law: concurrency limits throughput when latency rises), on garbage-collection pauses, or on CPU throttling by a container quota, which shows as idle time on average and stalls in bursts.

**"Process or thread for parallel work in Python?"** Processes for CPU-bound Python code because of the global interpreter lock; threads or asyncio for I/O-bound work; native libraries that release the lock can use threads for CPU work.

**"What is a page fault and is it always bad?"** An access to a virtual page without a valid physical mapping, handled by the kernel. Minor faults (first touch of allocated memory, copy-on-write) are normal and cheap; major faults read from disk and are slow; frequent major faults indicate the working set does not fit in memory.

**"What does `fsync` guarantee?"** That the file's data and metadata written so far have reached stable storage according to the device, so they survive a power failure; `write` alone only copies into the page cache. A new file also needs its directory fsynced for its name to be durable.

**"`unique_ptr` or `shared_ptr`?"** `unique_ptr` by default: one owner, zero overhead, clear lifetime. `shared_ptr` only when ownership is genuinely shared and the last owner is not known statically, accepting the atomic reference counting and the risk of cycles (broken with `weak_ptr`).

**"What is false sharing?"** Two threads writing different variables on the same cache line, which causes the line to bounce between cores' caches and can slow both threads by an order of magnitude; fixed by padding to separate lines or by thread-local accumulation.

**"Why does TCP use additive increase and multiplicative decrease?"** Because, with one bit of shared feedback, it is the linear rule that drives competing flows to an equal and efficient share: additive steps leave the difference between two flows' rates unchanged, and each multiplicative decrease shrinks it by the decrease factor, so the difference vanishes while the total oscillates around capacity. Additive decrease never reduces the difference, and multiplicative increase never changes the ratio (Chiu and Jain, 1989).

**"What does BBR do differently from CUBIC?"** CUBIC treats loss as the congestion signal and fills the bottleneck buffer until it overflows. BBR estimates the bottleneck bandwidth and the minimum round-trip time and paces at the bandwidth with about one bandwidth-delay product in flight, so random loss does not throttle it and queues stay short. Its weaknesses are fairness against loss-based flows (it depends on buffer depth) and, in its first version, high retransmission rates in shallow buffers; BBRv3 adds loss and ECN responses.

**"Can giving a process more memory increase its page faults?"** Under FIFO replacement, yes: Belady's anomaly, 9 faults with three frames and 10 with four on 1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5. Under LRU or the optimal policy, no: they are stack algorithms, whose memory with $k$ frames is always contained in their memory with $k+1$, so every hit with fewer frames is a hit with more.

**"Why does a garbage-collected service show latency spikes, and what are the knobs?"** Pauses: a stop-the-world collection pauses for a time proportional to the live data, and a collection happens every time the free heap fills. More heap headroom makes collections rarer but not shorter; concurrent collectors (G1, ZGC, Go's) shorten pauses at a cost in barriers, CPU and memory; reducing allocation on hot paths reduces both.

**"Will the free-threaded Python build make my program faster?"** Only if it is CPU-bound, multithreaded, and its threads spend their time in Python code rather than in extensions that already release the GIL; single-threaded code runs somewhat slower (5 to 10 percent in 3.14), and C extensions must support the build.

## Hard interview questions with worked answers

**Q1 (tail latency after moving to Kubernetes). "A service's p99 latency doubled after it moved into containers with a CPU limit of 4 cores, though average CPU usage is 2 cores. What is happening?"** The CPU quota is enforced per scheduling period (100 ms by default): the container may use 400 ms of CPU time per period across all its threads. A multithreaded service that bursts, for example 16 threads busy at once during a garbage collection or a batch of requests, consumes the 400 ms in 25 ms of wall time and is then throttled for the remaining 75 ms of the period; requests arriving during throttling wait. Average usage hides this. Confirm with the cgroup throttling counters (`nr_throttled`, `throttled_time`). Remedies: raise or remove the limit (keep requests for scheduling), reduce the number of busy threads to match the quota (size thread pools and runtime parallelism to the limit), or shorten the period.

**Q2 (bulk transfer between regions). "Copying a 2 TB checkpoint between regions over a 10 Gb/s link takes 12 hours with one connection. Why, and how do you fix it?"** At full rate, 2 TB takes $2\times10^{12}\times8/10^{10}=1{,}600$ s, about 27 minutes, so the transfer achieves about 3.7 percent of the link, about 370 Mb/s. A single TCP connection over 80 ms is limited by its window: 370 Mb/s at 80 ms is a window of about 3.7 MB, typical of default buffer limits, and loss limits it further (the Mathis bound above). Fixes: raise socket buffer limits so the window can reach the bandwidth-delay product (100 MB), use many parallel connections (object-storage tools split files into parts and upload them in parallel), use a congestion-control algorithm less sensitive to random loss (BBR), and compress or deduplicate unchanged shards.

**Q3 (memory ordering bug). "A thread fills a buffer and then sets a boolean flag `ready = true`; another thread spins until `ready` and then reads the buffer. It works on x86 and fails occasionally on ARM. Why?"** Without synchronisation, the compiler or an ARM processor may make the flag's store visible before the buffer's stores, so the reader sees `ready` and stale data; x86's stronger ordering of stores hides the bug, but the program has a data race and is wrong on any platform. Make the flag `std::atomic<bool>`, store it with release ordering after filling the buffer and load it with acquire ordering before reading, which establishes a happens-before edge from the writes to the reads; or use a mutex or a condition variable.

**Q4 (corrupted checkpoint). "After a node lost power, a training job resumed from a checkpoint file that turned out to be truncated. The code writes the checkpoint with `torch.save(state, path)`. What happened and how do you make it safe?"** Writing to the final path overwrites the previous checkpoint in place: the data sits in the page cache, and a crash before write-back leaves a partial file under the good name, while the previous checkpoint is already gone. Use the atomic-replace idiom: write to a temporary file in the same directory, `fsync` it, `rename` it over the final name, and `fsync` the directory; keep the previous checkpoint until the new one is verified (a checksum stored with it), and treat an `fsync` error as a failed checkpoint. On object storage the semantics differ: a PUT of a whole object is atomic, so write to a new key and update a manifest last.

**Q5 (HTTP/2 slower on mobile). "After moving from HTTP/1.1 with six connections to HTTP/2 with one, page loads got faster on Wi-Fi but slower on a lossy cellular network. Why?"** HTTP/2 multiplexes all streams on one TCP connection, so a lost packet blocks every stream until it is retransmitted, and the single connection's congestion window is halved where with six independent windows one loss costs only a twelfth of the combined rate. With ten streams of ten packets at 1 percent loss, a given stream is delayed by some loss with probability about 0.62 over one TCP connection against about 0.10 per stream over QUIC. HTTP/3 removes transport-level blocking; another option is to tune the number of connections.

**Q6 (periodic p99 spikes). "A Java service with a 6 GB heap and about 4 GB of live data shows 99th-percentile latency spikes every second or two. What do you check?"** The garbage-collection log: if young collections promote steadily and old collections pause, the heap has only 2 GB of headroom, so at a high allocation rate collections are frequent and each pause traces a large live set. Measure allocation rate and pause times; then raise the heap (the time in collection falls roughly as the inverse of the headroom), reduce allocation on hot paths, or switch to a concurrent collector (G1 with a pause target, or ZGC) and accept its CPU and memory cost. Check also that the container's memory limit leaves room for the larger heap.

**Q7 (forked workers use too much memory). "A server loads a 10 GB Python model and forks 16 workers to share it copy-on-write, but memory use grows to over 100 GB within minutes. Why?"** Reading a Python object writes its reference count, and the cyclic collector writes to the objects it scans, so pages of the shared model are copied into each worker as soon as they are touched; copy-on-write shares only pages that nobody writes. Remedies: keep large data in buffers that are not Python objects (NumPy arrays or tensors in shared memory, memory-mapped files), call `gc.freeze()` before forking so that the collector stops touching the old objects, or load the model after forking in a single serving process with threads for I/O.

## Exercises

**Exercise 145.1.** A service has an average latency of 40 ms and must handle 5,000 requests per second. What concurrency does it need, and what happens if its thread pool has 150 threads and each request holds a thread for its whole duration?

*Solution.* By Little's law, $L=\lambda W=5{,}000\times0.04=200$ requests in flight on average, more at peaks. With 150 threads, throughput is capped at $150/0.04=3{,}750$ requests per second; the excess queues, latency grows, and with timeouts the service fails requests. Increase the pool, make the waiting asynchronous so that threads are not held during I/O, or reduce latency.

**Exercise 145.2.** Estimate the time for a client in Europe to fetch a small page over HTTPS from a server in the eastern United States with a round-trip time of 90 ms, for a new connection with TCP and TLS 1.3, and for HTTP/3 with a resumed session.

*Solution.* New connection: DNS (assume cached), TCP handshake one round trip, TLS 1.3 one round trip, request and response one round trip: about 270 ms plus server time. HTTP/3 with zero-round-trip resumption sends the request with the first flight: about one round trip, 90 ms plus server time. A CDN edge near the client shortens all round trips.

**Exercise 145.3.** A program sums a 1,000 by 1,000 matrix of float64 stored row by row, once by rows and once by columns. Explain which is faster and by roughly how much the column traversal wastes memory bandwidth.

*Solution.* Row order reads each 64-byte cache line once and uses all 8 values in it; column order jumps 8,000 bytes between consecutive accesses and uses one value per line loaded, so it loads up to 8 times more data and defeats prefetching when the matrix (8 MB) exceeds the cache levels close to the core. The row traversal is typically several times faster.

**Exercise 145.4.** Why does a `std::vector<std::string>` copy all its strings when it grows, if the move constructor of the element type were not `noexcept`?

*Solution.* Reallocation must give the strong exception guarantee: if constructing an element in the new storage throws, the vector must remain unchanged. If moving could throw, a failure halfway would leave some elements moved out of the old storage, so the vector copies instead, keeping the old elements intact. `std::string`'s move constructor is `noexcept`, so in practice it is moved.

**Exercise 145.5.** With 10 percent serial work, what speed-up do 8 and 64 workers give under Amdahl's law, and what scaled speed-up under Gustafson's law?

*Solution.* Amdahl: $1/(0.1+0.9/8)\approx4.7$ and $1/(0.1+0.9/64)\approx8.8$, bounded by 10. Gustafson: $0.1+0.9\times8=7.3$ and $0.1+0.9\times64=57.7$, because the parallel part is assumed to grow with the machine.

**Exercise 145.6.** A single TCP connection runs over a path with a 30 ms round trip and a loss rate of $10^{-3}$, with a 1,460-byte segment. Estimate its throughput from the Mathis formula, and the number of parallel connections needed to reach 1 Gb/s if each sees the same loss rate.

*Solution.* $\frac{1460\times8}{0.03}\sqrt{1500}\approx3.9\times10^5\times38.7\approx15$ Mb/s, so about 67 connections. The estimate assumes the connections' losses are independent of their number; in reality adding connections raises the loss rate at a shared bottleneck, which is why the Mathis bound is an argument against long, lossy single-connection transfers rather than a recipe for exactly 67 connections.

**Exercise 145.7.** Three jobs of sizes 10, 1 and 1 arrive together at one CPU. Compute their mean response time under FCFS in the order given, under SRPT and under processor sharing.

*Solution.* FCFS: completions at 10, 11 and 12, mean 11. SRPT: 1, 2 and 12, mean 5. Processor sharing: each job gets a third of the CPU until the two short jobs finish at time 3; the long one has 9 units left and finishes at 12, mean 6. SRPT is optimal by the exchange argument in the text; processor sharing is close to it without knowing sizes.

**Exercise 145.8.** Compute the FIFO page faults for the reference string 1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5 with three and four frames, and explain in one sentence why LRU cannot show this behaviour.

*Solution.* Nine and ten. LRU's memory with $k$ frames is the set of the $k$ most recently used pages, which is contained in the set of the $k+1$ most recently used, so any reference that hits with three frames also hits with four.

**Exercise 145.9.** A service has 4 GB of live data, allocates 2 GB/s, and its stop-the-world collector marks 8 GB/s. With a 6 GB heap, how often does it collect, how long are the pauses, and what fraction of time is spent collecting? What heap size brings that fraction down to 5 percent?

*Solution.* A collection every $(6-4)/2=1$ s, each pausing $4/8=0.5$ s, so $0.5/1.5\approx33$ percent of the time. For 5 percent, $(H-L)/a$ must be 19 times the pause, 9.5 s, so $H-L=19$ GB and $H=23$ GB. The pause remains 0.5 s at any heap size, which is why a latency-sensitive service needs a concurrent collector rather than only a larger heap.

**Exercise 145.10.** A database's log flush takes 1 ms. What commit throughput can it reach without group commit, and what is the approximate commit latency with group commit at high load?

*Solution.* Without grouping, at most 1,000 commits per second, with latency rising sharply as the load approaches it (an M/D/1 queue). With grouping, each commit waits on average for half of the flush in progress and then its own flush, about 1.5 ms, independent of load until the log's bandwidth is exhausted.

**Exercise 145.11.** A second-level TLB has 1,536 entries. What is its reach with 4 KB pages and with 2 MB pages, and what does that imply for random lookups into a 20 GB embedding table?

*Solution.* 6 MB and 3 GB. With 4 KB pages almost every random lookup misses the TLB and pays a page walk on top of the cache miss; with 2 MB pages about 3/20 of the table is covered, so misses are less frequent and each walk is shorter by one level; 1 GB pages cover the table with a few entries.

## Fundamentals and follow-up

### Networks and concurrency

**Fundamentals.** A round trip takes 40 ms on an established connection. A client performs three dependent request-response exchanges. What latency lower bound follows from this alone?

**Follow-up.** Three read-only requests are independent. Compare parallel execution and batching, and name a limit to the ideal latency.

### Worked solutions

**Fundamentals.** Three serialized round trips take at least $3\cdot40=120$ ms under the stated timing and dependency assumptions.

**Follow-up.** Parallel sends can overlap round trips and approach one round-trip time with adequate bandwidth and server capacity. A batched request can also use one round trip but may serialize work internally. Measure connection scheduling, congestion, server queueing and response sizes to determine how close either scheme gets to the ideal.

## Further reading

*Networks.* James Kurose and Keith Ross, *Computer Networking: A Top-Down Approach* (8th edition, 2021), and Larry Peterson and Bruce Davie, *Computer Networks: A Systems Approach* (6th edition, 2021, also open online), cover the layers, TCP, congestion control and DNS; Ilya Grigorik, *High Performance Browser Networking* (2013, freely available online), explains latency, TCP, TLS and HTTP/2 from the performance point of view. Van Jacobson, "Congestion avoidance and control" (SIGCOMM 1988), introduced slow start, the variance-based timeout and AIMD in TCP; Dah-Ming Chiu and Raj Jain, "Analysis of the increase and decrease algorithms for congestion avoidance in computer networks" (Computer Networks and ISDN Systems, 1989), proves why AIMD; Matthew Mathis, Jeffrey Semke, Jamshid Mahdavi and Teunis Ott, "The macroscopic behavior of the TCP congestion avoidance algorithm" (ACM SIGCOMM CCR, 1997), and Jitendra Padhye, Victor Firoiu, Don Towsley and Jim Kurose, "Modeling TCP throughput" (SIGCOMM 1998), derive the throughput models; T. V. Lakshman and Upamanyu Madhow (IEEE/ACM Transactions on Networking, 1997) analyse RTT unfairness. RFC 5681 (congestion control), RFC 6298 (retransmission timer), RFC 6928 (initial window), RFC 9438 (CUBIC, 2023), RFC 8257 (DCTCP), RFC 8289 (CoDel), RFC 9330 (L4S), RFC 8446 (TLS 1.3), RFC 9000–9002 (QUIC) and RFC 9113–9114 (HTTP/2 and HTTP/3) are the specifications. Neal Cardwell, Yuchung Cheng, C. Stephen Gunn, Soheil Hassas Yeganeh and Van Jacobson, "BBR: congestion-based congestion control" (ACM Queue, 2016), and the IETF draft draft-ietf-ccwg-bbr (BBRv3) describe BBR; Ranysha Ware et al., "Modeling BBR's interactions with loss-based congestion control" (IMC 2019), analyses its fairness. Daniel Eisenbud et al., "Maglev: a fast and reliable software network load balancer" (NSDI 2016); Michael Mitzenmacher, "The power of two choices in randomized load balancing" (IEEE TPDS, 2001); Anuj Kalia, Michael Kaminsky and David Andersen, "Design guidelines for high performance RDMA systems" (ATC 2016); Yibo Zhu et al., "Congestion control for large-scale RDMA deployments" (SIGCOMM 2015).

*Operating systems.* Remzi and Andrea Arpaci-Dusseau, *Operating Systems: Three Easy Pieces* (freely available online), covers processes, scheduling including MLFQ and proportional share, virtual memory, concurrency, locks and file-system crash consistency and journaling; Abraham Silberschatz, Peter Galvin and Greg Gagne, *Operating System Concepts* (10th edition, 2018), is the standard alternative. Mor Harchol-Balter, *Performance Modeling and Design of Computer Systems* (2013), treats scheduling in queues, including processor sharing and SRPT; Linus Schrage, "A proof of the optimality of the shortest remaining processing time discipline" (Operations Research, 1968); Ion Stoica and Hussein Abdel-Wahab, "Earliest eligible virtual deadline first" (technical report, 1995). László Belady, Robert Nelson and Gerald Shedler, "An anomaly in space-time characteristics of certain programs running in a paging machine" (CACM, 1969); Richard Mattson, Jan Gecsei, Donald Slutz and Irving Traiger, "Evaluation techniques for storage hierarchies" (IBM Systems Journal, 1970); Peter Denning, "The working set model for program behavior" (CACM, 1968). Thanumalayan Sankaranarayana Pillai et al., "All file systems are not created equal" (OSDI 2014), and Anthony Rebello et al., "Can applications recover from fsync failures?" (ATC 2020), study crash consistency and `fsync` failures. Jens Axboe, "Efficient IO with io_uring" (2019); Hubertus Franke, Rusty Russell and Matthew Kirkwood, "Fuss, futexes and furwocks" (Ottawa Linux Symposium, 2002); John Mellor-Crummey and Michael Scott, "Algorithms for scalable synchronization on shared-memory multiprocessors" (ACM TOCS, 1991); Anna Karlin, Mark Manasse, Lyle McGeoch and Susan Owicki, "Competitive randomized algorithms for nonuniform problems" (Algorithmica, 1994). Ulrich Drepper, "What every programmer should know about memory" (2007), explains caches, TLBs and NUMA in depth.

*Languages and runtimes.* Hans-J. Boehm, "Threads cannot be implemented as a library" (PLDI 2005), and Hans-J. Boehm and Sarita Adve, "Foundations of the C++ concurrency memory model" (PLDI 2008); Jeremy Manson, William Pugh and Sarita Adve, "The Java memory model" (POPL 2005); the Go memory model (go.dev/ref/mem, revised June 2022). Richard Jones, Antony Hosking and Eliot Moss, *The Garbage Collection Handbook* (2nd edition, 2023), is the reference for collectors; David Bacon, Perry Cheng and V. T. Rajan, "A unified theory of garbage collection" (OOPSLA 2004); Edsger Dijkstra, Leslie Lamport et al., "On-the-fly garbage collection: an exercise in cooperation" (CACM, 1978); David Ungar, "Generation scavenging" (1984); Matthew Hertz and Emery Berger, "Quantifying the performance of garbage collection vs. explicit memory management" (OOPSLA 2005). PEP 703 (making the GIL optional), PEP 779 (criteria for supported status of free-threaded Python, accepted June 2025), PEP 683 (immortal objects), PEP 659 (the specialising adaptive interpreter) and PEP 744 (the JIT) describe CPython's runtime changes. Ralf Jung, Jacques-Henri Jourdan, Robbert Krebbers and Derek Dreyer, "RustBelt: securing the foundations of the Rust programming language" (POPL 2018), and Steve Klabnik and Carol Nichols, *The Rust Programming Language*. Scott Meyers, *Effective Modern C++* (2014), covers smart pointers, move semantics and related idioms; Herb Sutter and Andrei Alexandrescu, *C++ Coding Standards* (2004), gives the rules of thumb behind them.
