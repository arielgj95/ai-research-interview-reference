# Robotics and autonomous-driving machine-learning systems

A camera reports where an object was when it took a picture. The robot needs to know where that object is relative to its own body now. The two answers can differ because the robot moved, the camera is mounted away from its centre, or the measurement arrived late.

This chapter follows measurements from capture to a state estimate and then to a decision. A system design needs to account for timing and coordinate frames as well as model accuracy. The practice cases use simple traces so you can see which assumption changes the result.

## The control hierarchy and its contract

Physical systems run several control loops at different rates. **Low-level controllers** (joint torque, motor current, steering and braking actuators) run at hundreds to thousands of hertz with hard real-time guarantees, usually classical controllers on dedicated microcontrollers. **Mid-level control** (trajectory tracking, model-predictive control, whole-body control) runs at tens to hundreds of hertz. **Policies and planners** (choosing motions, grasps, trajectories) run at a few to tens of hertz. **Task-level reasoning** (what to do next, which skill to use, interpreting instructions) runs at around one hertz or slower and is where large vision-language models fit. Each layer consumes the output of the layer above as a target and must remain safe when that output is late, missing or wrong.

The **contract** between a learned policy and the rest of the system specifies its inputs (which sensors, at which rates, with which latencies), its outputs (end-effector poses or joint positions, absolute or relative, in which frame; trajectories over a horizon), its rate and deadline, and what happens on violations. A central design principle is that **hard safety stays outside the learned model**: joint and workspace limits, force limits, collision checks, speed limits near humans, emergency stops and, in vehicles, minimal-risk manoeuvres are enforced by verified deterministic layers that can override or bound the policy's commands. A vision-language model should not command motors directly: it is too slow, too variable in latency, and not verifiable; it should set goals or select skills for faster controllers below.

## What latency does to a control loop

"The worst case matters more than the average" has a precise form for feedback control. A delay of $\tau$ seconds between measuring the state and applying the command multiplies the loop's frequency response by $e^{-i\omega\tau}$, which leaves the gain unchanged and subtracts $\omega\tau$ radians of phase at frequency $\omega$. A loop is stable (by the Nyquist criterion, for an open loop that is itself stable or marginally stable, like a double integrator) as long as the phase at the crossover frequency $\omega_c$, where the loop gain is one, stays above $-\pi$. The **phase margin** $\phi_m$ is the distance from $-\pi$ at crossover, so the largest delay the loop tolerates is the **delay margin**

```math
\tau^\ast=\frac{\phi_m}{\omega_c}.
```

A sampled controller that updates every $T$ seconds and holds its command adds about $T/2$ of effective delay (the zero-order hold). For a proportional–derivative controller $u=-k_px-k_dv$ on a double integrator $\ddot x=u$, the loop transfer function is $(k_p+k_ds)/s^2$, crossover solves $k_p^2+k_d^2\omega^2=\omega^4$, and $\phi_m=\arctan(k_d\omega_c/k_p)$. With $k_p=4$ and $k_d=3$ these give $\omega_c=3.244$ rad/s, a phase margin of 67.7° and a delay margin of 0.364 s. Three design consequences follow. Faster loops (higher $\omega_c$) tolerate less delay, so a stiff low-level controller cannot have a slow component inside it. A learned policy at 5 Hz with 200 ms of inference latency contributes about 0.3 s of effective delay, most of this loop's margin, which is why such a policy sets targets for a faster controller rather than closing the fast loop itself. And jitter matters through its tail: a loop must remain stable at the largest delay it will see, not the mean, which is what bounded execution times and pre-allocated memory on the onboard computer buy. Chapter 156 treats latency measurement and scheduling in real-time pipelines.

**Laboratory.** The PD loop above simulated with continuous and sampled control and increasing delays; the ratio of late to early oscillation amplitude is below one for a stable loop and above one for an unstable one.

```python
import numpy as np

# Lab 94.A: how much delay a PD loop on a double integrator tolerates (delay margin = phase margin / crossover).
R94A_KP, R94A_KD = 4.0, 3.0
r94a_wc = np.sqrt((R94A_KD**2 + np.sqrt(R94A_KD**4 + 4*R94A_KP**2))/2)     # |kp + i kd w| = w^2
r94a_pm = np.arctan2(R94A_KD*r94a_wc, R94A_KP)                             # phase margin (rad)
print(f"crossover {r94a_wc:.3f} rad/s, phase margin {np.degrees(r94a_pm):.1f} deg, delay margin {r94a_pm/r94a_wc:.3f} s")

def r94a_growth(delay, period=0.0, dt=1e-3, T=30.0):
    """Simulate x'' = u(t - delay) with u = -kp x - kd v sampled every `period` s; return late/early amplitude."""
    n, lag = int(T/dt), int(round(delay/dt))
    x, v, u_hist, u_held, next_sample = 1.0, 0.0, [0.0]*(lag + 1), 0.0, 0.0
    amp = []
    for i in range(n):
        t = i*dt
        if t >= next_sample - 1e-12:
            u_held = -R94A_KP*x - R94A_KD*v
            next_sample += period if period > 0 else dt
        u_hist.append(u_held)
        a = u_hist[-1 - lag]
        v += a*dt; x += v*dt
        amp.append(abs(x))
    amp = np.array(amp)
    return amp[int(0.8*n):].max()/max(amp[int(0.2*n):int(0.4*n)].max(), 1e-12)

for r94a_d in (0.20, 0.30, 0.34, 0.38, 0.42):
    print(f"continuous control, delay {r94a_d:.2f} s: late/early amplitude ratio {r94a_growth(r94a_d):9.3g}")
for r94a_rate in (50, 10, 5):
    r94a_T = 1/r94a_rate
    print(f"sampled at {r94a_rate:2d} Hz with 0.20 s compute delay (effective delay about {0.20 + r94a_T/2:.2f} s): "
          f"ratio {r94a_growth(0.20, period=r94a_T):9.3g}")
```

The loop is stable at 0.34 s of delay (amplitude ratio 0.0626) and unstable at 0.38 s (ratio 5.3), bracketing the predicted margin of 0.364 s. With 0.20 s of computation, sampling at 5 Hz gives an amplitude ratio of $7.76\times10^{-5}$, close to that of a continuous loop with 0.30 s of delay ($1.02\times10^{-4}$), as the half-period rule predicts.

## Sensors, time, and alignment

Robots and vehicles carry cameras, lidar, radar, inertial measurement units, wheel encoders, joint encoders, force–torque sensors, microphones and GNSS. Each has its own rate, latency and clock. **Time alignment** is one of the most important data problems: a training example must associate the action taken at time $t$ with the observations that were actually available to the system at $t$, not with frames captured later or delivered later. Clocks are synchronized (PTP, hardware triggers), every message carries its capture timestamp and its arrival time, and joins use the latest observation captured before the decision and available by then, the same point-in-time principle as in Chapter 72. Errors here leak the future into training (a policy that learns from a camera frame captured after the action) or train on stale observations that serving will not see.

**Latency compensation** accounts for the delay between observation and action: the state is propagated forward by the expected latency using a dynamics model, or the policy is trained with the same latency distribution it will face. **Observation age** is monitored at runtime; stale inputs trigger degraded behaviour. **Multi-rate fusion** combines high-rate proprioception (hundreds of hertz) with low-rate vision (tens of hertz) in models that accept inputs with different timestamps. **Calibration** (camera intrinsics and extrinsics, sensor-to-body transforms) drifts with temperature, vibration and impacts, and must be monitored, since a miscalibrated sensor produces systematic errors that look like model failures.

### Practice with a measurement that arrived too late

A controller acts at 100 ms. A camera frame captured at 80 ms is available at 105 ms, while a range measurement captured at 90 ms is available at 96 ms. Only the range measurement can inform the action under a zero-additional-wait policy. An offline reconstruction can use the camera frame to analyze the event, but an online replay must respect availability. To combine a later frame with range data, express both in a declared coordinate frame and time. For a static point measured as $(2,0)$ in a sensor frame that is rotated 90 degrees counterclockwise relative to the robot and mounted at $(1,0)$ in robot coordinates, first rotate the point to $(0,2)$, then add the translation to get $(1,2)$. If the robot moves between capture and action, use the appropriate time-indexed pose before comparing points. Test the transform with a known landmark and record timestamp as well as geometry errors.

### Use the robot pose from the time of capture

In a tabletop simulation, a cart drives east at 1 metre per second. Its map position at camera capture is $(2,1)$ metres. Its camera sits 0.2 metres forward of the cart's centre and points east. The camera reports a fixed marker 0.8 metres ahead of the camera and 0.3 metres to its left. The message arrives 100 ms after capture. Where should the map place the marker?

The coordinates of a point are measured relative to an origin and axes. Here the camera's forward and left axes already match the map's east and north axes, so only translations are needed. At capture the camera origin is $(2+0.2,1)=(2.2,1)$. Add the marker's displacement to get $(2.2+0.8,1+0.3)=(3.0,1.3)$. A fixed marker still occupies that map location after the message arrives. If you instead start from the cart's arrival-time position, it has moved $1\cdot0.1=0.1$ metres. The same calculation would put the marker at $(3.1,1.3)$, an error of 0.1 metres east.

Now rotate the cart and camera counterclockwise by 90 degrees at the same capture position. Forward points north and left points west. The camera's offset and the marker's displacement together are 1.0 metre forward and 0.3 metres left, so the mapped position becomes $(2-0.3,1+1.0)=(1.7,2.0)$. When axes differ, rotate the displacement before adding the map position. In replay, use only measurements available by the original decision time and retrieve the pose for each measurement's capture time.

```python
from fractions import Fraction

forward = Fraction("0.2") + Fraction("0.8")
left = Fraction("0.3")
assert (2 + forward, 1 + left) == (3, Fraction("1.3"))
assert (2 + Fraction("0.1") + forward, 1 + left) == (Fraction("3.1"), Fraction("1.3"))
assert (2 - left, 1 + forward) == (Fraction("1.7"), 2)
```

## Autonomous driving: perception, prediction, planning

The autonomous-driving stack is the most developed example of a large learned physical system. **Perception** detects and tracks objects (vehicles, pedestrians, cyclists), estimates drivable space, lanes, traffic signals and signs, and localizes the vehicle against maps. Modern perception fuses cameras, lidar and radar in a **bird's-eye-view** representation, in which features from all sensors are projected into a common top-down grid around the vehicle (BEVFusion, BEVFormer), with temporal fusion across frames; **occupancy networks** predict which 3D cells are occupied, which handles objects outside known classes. **Prediction** forecasts the future trajectories of other agents as multimodal distributions (a car may turn or go straight), conditioned on the map and on interactions among agents. **Planning** chooses the ego vehicle's trajectory, balancing safety, progress, comfort and traffic rules, with a learned component (imitation of human driving, scoring of candidate trajectories) combined with rule-based constraints and optimization. **End-to-end** models map sensors directly to trajectories (as in UniAD and production systems that train planning jointly with perception), which removes hand-designed interfaces and can learn subtle behaviour, at the cost of interpretability and harder verification; most deployed systems keep explicit intermediate representations for safety monitoring even when trained jointly.

The **operational design domain** (ODD) defines where the system is designed to operate (road types, speeds, weather, lighting, geography); the system must detect when it leaves its ODD and hand over or execute a minimal-risk manoeuvre. Safety engineering follows standards for functional safety (ISO 26262) and for the safety of the intended functionality (ISO 21448, SOTIF), which addresses hazards from performance limitations of perception and decision functions, exactly where learned components fail.

## Learned manipulation policies

For manipulation and mobile robots, policies map observations (camera images, proprioception, possibly language instructions) to actions. **Behaviour cloning** trains the policy to imitate demonstrations, usually collected by teleoperation; it is the first baseline because it is simple and data-efficient for narrow tasks. Its main weakness is **covariate shift**: small errors take the robot to states the demonstrations never visited, where errors compound. Remedies include collecting **intervention data** (a human corrects the robot when it errs, as in DAgger), noise injection during demonstration, and recovery behaviours, with the caveat that intervention data is biased toward failure states and must be weighted accordingly.

**Action representation** matters. Demonstrations are **multimodal**: going around an obstacle on the left or on the right are both correct, and a policy trained with mean-squared error averages them into driving into the obstacle, as the laboratory shows. Representations that capture multiple modes avoid this: **mixture density** outputs, **discretized actions** with classification (per-dimension bins or learned action tokens), and **diffusion policies**, which generate actions by iterative denoising and represent complex multimodal distributions well (Chi et al., 2023). **Action chunking** predicts a sequence of future actions (for example, the next second at 50 Hz) rather than one step, which reduces compounding errors, handles pauses in demonstrations, and allows the policy to run at a lower rate than control; overlapping chunks executed with **temporal ensembling** (averaging the predictions from successive chunks for each time step) or receding-horizon execution smooth the motion. Relative actions (deltas) versus absolute targets, and end-effector versus joint space, are contract choices with consequences for generalization across robots.

**Vision-language-action models** (VLAs) start from a pretrained vision-language model and fine-tune it to output actions, as discrete action tokens or through an action head (a diffusion or flow model conditioned on the VLM's features), trained on large multi-robot datasets with **embodiment conditioning** and normalized action spaces across robots (as in RT-2, Open X-Embodiment, OpenVLA and π0). They bring language understanding and visual generalization from internet-scale pretraining, at the cost of inference latency that is high for control rates, which motivates hierarchical designs (the VLA at a few hertz producing action chunks or subgoals, a fast controller below), visual token compression, and on-robot accelerators.

### Practice tracing a 10 Hz control loop

A robot must publish one high-level control update every 100 ms. Its critical path has 20 ms of sensor synchronization, 50 ms of inference and 20 ms of command checks. If these stages run in order, the path takes 90 ms and leaves 10 ms for scheduling and transport. Check the deadline against capture timestamps. An output sent on schedule can still be based on an old frame.

If one inference takes 200 ms, a serial worker can complete at most five inferences per second. Launching jobs every 100 ms without controlling the queue only increases the age of the decisions. A separate fast controller can execute a short approved action segment between slower policy updates, while retaining a defined fallback when an update misses its deadline. Measure control quality in simulation under realistic delays and check that stale outputs are rejected before testing with physical hardware.

## Simulation, sim-to-real, and world models

Simulation provides data and evaluation that real robots cannot: millions of episodes, dangerous scenarios, exact ground truth, and reproducibility. **Vectorized** physics simulators run thousands of environments in parallel on accelerators, which makes reinforcement learning for locomotion and dexterous manipulation feasible. The **sim-to-real gap** (differences in physics, sensing, rendering, latency and actuation) is narrowed by **domain randomization** (training across randomized physical parameters, textures, lighting and delays so that the real world looks like one more variation), **system identification** (measuring real parameters and calibrating the simulator), **residual learning** (learning corrections on top of a model-based controller), and fine-tuning on real data.

For autonomous driving, **log replay** re-runs recorded sensor data through new software (open-loop: the vehicle's own trajectory is fixed, so the evaluation cannot show how others react to a different ego behaviour), and **closed-loop simulation** places the planner in a simulated world where other agents react, built from logged scenes with reactive agent models. **Neural simulation** reconstructs scenes from logs with neural rendering (NeRF and Gaussian splatting, Chapter 51) so that new viewpoints can be rendered when the ego vehicle deviates from the logged path, which makes closed-loop sensor simulation realistic.

**World models** learn to predict future observations or latent states given actions. They support model-based planning (searching over actions with the learned model, as in model-predictive control), data generation, and evaluation; large video world models trained on driving or robot data are an active direction. Their errors compound over long horizons, so they are used with short horizons, uncertainty estimates, and real-world validation.

**Reinforcement learning** on real robots is expensive and risky, so it is used mostly in simulation, offline on logged data with conservative methods that avoid actions unsupported by the data (Chapter 30), or online in constrained settings with safety layers and resets. Reward design is hard; success detectors (learned or scripted) and language-conditioned rewards from vision-language models are increasingly used, with verification against human judgment.

## The fleet data engine

A fleet of robots or vehicles observes far more than it can upload: a single autonomous vehicle produces terabytes per hour of raw sensor data. The **data engine** decides what to keep and turns it into training and evaluation data (Figure 94.1). **Triggers** on the vehicle or robot select interesting data: disengagements and human interventions, hard braking, disagreements between models (the production model and a shadow model), low perception confidence, rare object classes detected, map changes, and queries designed by engineers ("upload scenes with construction zones at night"). **Event-triggered logging** keeps a rolling buffer and uploads the seconds around each trigger, subject to bandwidth and storage budgets and to privacy rules (blurring faces and licence plates, limiting retention).

![Figure 94.1. A fleet data engine. Triggers on the edge select scenes; offboard models auto-label them; mined scenarios feed training, regression suites and simulation; new models are evaluated in closed loop and in shadow mode before rollout to the fleet.](../diagrams/sd-av-data-engine.pdf)

**Auto-labelling** uses **offboard** models that are far larger and slower than onboard ones and see the whole sequence, past and future (which onboard models cannot), to produce high-quality labels: 3D boxes and tracks, lane geometry, future trajectories of agents. Human annotators review and correct a fraction, especially rare classes and disagreements. **Scenario mining** searches the growing database for situations matching a description (embedding search over scenes, structured queries over tracks: "a pedestrian crossing between parked cars"), assembles training sets for weak areas, and builds **regression suites** of scenarios for evaluation. The loop then trains, evaluates and deploys new models, and the next round of triggers targets their remaining failures. **Dataset versioning** ties every model to the exact scenes, labels and labelling-model versions used.

## Estimating fleet rates from triggered data

Triggers select what is uploaded, and that selection is deliberately biased toward interesting events. Data selected this way is the right training material and the wrong evidence for fleet-wide rates: the share of hard braking among uploaded clips says more about the trigger than about the fleet. If each segment $i$ of driving is uploaded with a probability $\pi_i$ that is known and logged at the moment of selection, the **Horvitz–Thompson** estimator of the fleet mean of an outcome $y$,

```math
\hat\mu_{\text{HT}}=\frac1N\sum_{i\in\text{uploaded}}\frac{y_i}{\pi_i},
```

is unbiased, because each segment's term has expectation $\pi_i\cdot y_i/\pi_i=y_i$. The ratio (Hájek) form divides by $\sum1/\pi_i$ over uploads instead of $N$, trading a small bias for lower variance. Unbiasedness requires **positivity**: every segment must have $\pi_i>0$. A trigger that never fires below a threshold makes the rate in that region invisible, and no reweighting recovers it; the remedy is a small random **floor** of uploads from all driving, which also serves as the unbiased evaluation sample for slices the triggers ignore. The same logic applies when triggered clips are used to evaluate a model: scenario-level metrics computed on mined data must be reweighted by selection probabilities before they are read as fleet-level performance, and the probability of selection must be logged with the clip, since it cannot be reconstructed later when the trigger has changed.

**Laboratory.** Two million one-minute segments with a difficulty score and a hard-braking indicator whose rate rises with the score; a trigger uploads segments above a score of 0.05 with probability rising in the score, scaled to 40,000 uploads, with an optional random floor.

```python
# Lab 94.D: estimating a fleet-wide rate from triggered uploads (Horvitz-Thompson weights).
r94d_rng = np.random.default_rng(9451)
R94D_SEG = 2_000_000                                  # one-minute driving segments in a day of fleet operation
r94d_score = r94d_rng.beta(1.0, 12.0, R94D_SEG)        # an onboard "difficulty" score per segment
r94d_y = r94d_rng.random(R94D_SEG) < 0.002 + 0.25*r94d_score**2   # a hard-braking event (the quantity of interest)
r94d_true = r94d_y.mean()

def r94d_estimate(floor, budget=40_000):
    # A trigger fires only above a score threshold, more often for harder segments; a random floor keeps
    # every segment eligible; probabilities are scaled to the upload budget and logged with each upload.
    pi = floor + (1 - floor)*np.where(r94d_score > 0.05, np.clip(r94d_score/0.4, 0, 1), 0.0)
    pi = np.minimum(pi*budget/pi.sum(), 1.0)
    up = r94d_rng.random(R94D_SEG) < pi
    naive = r94d_y[up].mean()
    ht = np.sum(r94d_y[up]/pi[up])/R94D_SEG
    hajek = np.sum(r94d_y[up]/pi[up])/np.sum(1/pi[up])
    return up.sum(), naive, ht, hajek

print(f"true fleet rate {r94d_true:.5f}")
for r94d_floor in (0.0, 0.01, 0.05):
    r94d_runs = np.array([r94d_estimate(r94d_floor)[1:4] for _ in range(20)])
    r94d_n, *_ = r94d_estimate(r94d_floor)
    print(f"floor {r94d_floor:4.2f}: {r94d_n} uploads; naive mean of uploads {r94d_runs[:, 0].mean():.5f}; "
          f"Horvitz-Thompson {r94d_runs[:, 1].mean():.5f} (sd {r94d_runs[:, 1].std():.5f}); Hajek {r94d_runs[:, 2].mean():.5f} "
          f"(sd {r94d_runs[:, 2].std():.5f})")
```

The true fleet rate is 0.00477. The mean among uploads is about twice that (0.00868–0.01005) under every design, because uploads are chosen for difficulty. Without a floor, Horvitz–Thompson gives 0.00374, too low by the events in segments the trigger never sees, and the Hájek form gives 0.00691, the rate among eligible segments. With a 1% floor both are unbiased (0.00480, standard deviation 0.00065 across 20 repetitions); a 5% floor lowers the standard deviation to 0.00042 at the same upload budget.

## Onboard inference

Onboard computers have fixed power and thermal budgets (tens to hundreds of watts in robots, a few hundred in vehicles) and run many models concurrently: perception for each camera, fusion, tracking, prediction, planning, monitoring. The latency budget from sensor capture to actuation is typically 100–200 ms for driving and tighter for fast manipulation, and the **worst case** matters more than the average: a planner that usually answers in 60 ms but sometimes in 140 ms may miss its control deadline. Real-time scheduling assigns models to accelerators and cores with priorities, bounded execution times and pre-allocated memory; models are quantized and compiled for the target hardware (Chapter 87), with **shape stability** (fixed input sizes) to avoid recompilation and timing variance. **Degraded modes** handle sensor or compute failures: if a camera fails, the system relies on remaining sensors with reduced capability and may restrict speed or stop. **Over-the-air updates** deliver new models with staged rollout and rollback, as in Chapter 87, with additional regulatory and safety validation for vehicles.

## Safety architecture

Safety is layered. The **learned policy** proposes actions. A **safety controller** checks them against constraints (collision checks against perceived obstacles with margins, joint and velocity limits, force limits, speed limits near people), modifying or rejecting unsafe commands; **control barrier functions** formalize this as a minimal modification of the commanded action that keeps the system within a safe set. **Monitors** detect anomalies: out-of-distribution inputs (low perception confidence, novel scenes), inconsistent sensor data, model disagreement, stale inputs, and violations of expected behaviour. On detection, the system executes a **fallback**: slow down, stop safely, hand over to a human (with enough warning time), or execute a minimal-risk manoeuvre (pull over). **Emergency stops** are hardware-level. In vehicles, redundancy (independent sensing and compute for the safety path) protects against single failures. The safety case documents hazards, mitigations and evidence, and learned components are treated as potentially failing parts whose failures the architecture must contain.

## Control barrier functions, derived

A safety filter must modify a learned policy's command as little as possible while guaranteeing that the system never leaves a safe set. **Control barrier functions** (Ames et al., 2019) make this precise. Let the safe set be $\mathcal C=\lbrace s:h(s)\ge0\rbrace$ for a differentiable function $h$ of the state, and let the dynamics be control-affine, $\dot s=f(s)+g(s)u$. If the command keeps

```math
\dot h(s,u)=\nabla h(s)^\top\big(f(s)+g(s)u\big)\ge-\alpha\big(h(s)\big)
```

for a class-$`\mathcal K`$ function $\alpha$ (increasing, $\alpha(0)=0$), then $h$ cannot cross zero from above: on the boundary $h=0$ the condition requires $\dot h\ge0$, and inside the set it allows $h$ to decrease no faster than $\alpha(h)$, so by a comparison argument $h(t)\ge0$ for all $t$ if $h(0)\ge0$ (forward invariance). The filter solves, at every control step,

```math
u^\ast=\arg\min_u\Vert u-u_{\text{nom}}\Vert^2\quad\text{subject to}\quad\nabla h^\top(f+gu)\ge-\alpha(h),
```

a quadratic program with one affine constraint per barrier. With a single constraint $a^\top u\ge c$ the solution is closed form: $u^\ast=u_{\text{nom}}$ if $a^\top u_{\text{nom}}\ge c$, and otherwise $u_{\text{nom}}+a(c-a^\top u_{\text{nom}})/\Vert a\Vert^2$, the projection onto the half-space.

The guarantee has assumptions, and each is a failure mode. **Feasibility**: the constraint must be satisfiable within actuation limits. For a vehicle approaching a stop line at $x_{\max}$ with speed $v$, the naive barrier $h=x_{\max}-x$ has relative degree two (acceleration does not appear in $\dot h$), so the barrier used is the distance minus the braking distance, $h=x_{\max}-x-v^2/(2a_{\max})$; its derivative $\dot h=-v-va/a_{\max}$ contains the command, and full braking $a=-a_{\max}$ gives $\dot h=0$, so the constraint is always feasible. The filter is then $a\le a_{\max}(\alpha h/v-1)$. **Model accuracy**: if the road gives less braking than $a_{\max}$, the barrier promised a stop that physics cannot deliver. **Delay**: the condition is enforced on the command, and a command that takes effect later was computed for a state that has since changed. **Discretization**: the derivation is in continuous time, and a filter applied every $\Delta t$ can overshoot by an amount of order $\Delta t$; discrete-time barrier conditions or a margin fix this. **Perception**: $h$ is evaluated on estimated states, so the filter is only as safe as the estimate. In practice margins are sized from these errors, and the barrier's parameters (here $a_{\max}$) are set conservatively for the operating domain.

**Laboratory.** A vehicle at 20 m/s, 50 m from a stop line, under a reckless nominal policy that keeps accelerating at 3 m/s², with the filter assuming 6 m/s² of braking and $\alpha(h)=2h$.

```python
# Lab 94.B: a control-barrier-function filter that keeps a vehicle from passing a stop line.
R94B_XMAX, R94B_AMAX, R94B_ALPHA = 50.0, 6.0, 2.0   # stop line (m), braking assumed by the filter (m/s^2), class-K gain

def r94b_h(x, v, amax=R94B_AMAX, margin=0.0):       # distance to the line minus braking distance
    return R94B_XMAX - margin - x - max(v, 0.0)**2/(2*amax)

def r94b_filter(x, v, a_nom, amax=R94B_AMAX, margin=0.0):
    """Minimal change to a_nom such that dh/dt >= -alpha*h; closed form for one affine constraint."""
    if v <= 0:
        return a_nom
    # dh/dt = -v - v*a/amax  >= -alpha*h  <=>  a <= amax*(alpha*h/v - 1)
    return min(a_nom, amax*(R94B_ALPHA*r94b_h(x, v, amax, margin)/v - 1))

def r94b_run(filtered, true_brake=R94B_AMAX, delay=0.0, margin=0.0, v0=20.0, dt=0.001, T=12.0):
    x, v, worst_h = 0.0, v0, np.inf
    cmds = [0.0]*(int(round(delay/dt)) + 1)
    for i in range(int(T/dt)):
        a_nom = 3.0                                   # a reckless nominal policy: keep accelerating
        a = r94b_filter(x, v, a_nom, margin=margin) if filtered else a_nom
        cmds.append(a); a = cmds[-1 - int(round(delay/dt))]
        a = max(a, -true_brake)                       # the actuator cannot brake harder than physics allows
        v = max(v + a*dt, 0.0); x += v*dt
        worst_h = min(worst_h, r94b_h(x, v))
    return x, worst_h

for r94b_name, r94b_f, r94b_brake, r94b_delay, r94b_m in (
        ('no filter', False, 6.0, 0.0, 0.0), ('filter, exact model, no margin', True, 6.0, 0.0, 0.0),
        ('filter, exact model, 0.1 m margin', True, 6.0, 0.0, 0.1), ('filter, road gives only 4.5 m/s^2', True, 4.5, 0.0, 0.1),
        ('filter, 0.3 s actuation delay', True, 6.0, 0.3, 0.1)):
    r94b_x, r94b_wh = r94b_run(r94b_f, r94b_brake, r94b_delay, r94b_m)
    print(f"{r94b_name:34s} final position {r94b_x:6.2f} m (line at {R94B_XMAX:.0f}); min h = {r94b_wh:7.3f}; "
          f"{'VIOLATION' if r94b_x > R94B_XMAX + 1e-6 else 'safe'}")
```

Without the filter the vehicle is 456 m down the road after 12 s. With the filter and an exact model, the continuous-time guarantee is broken only by discretization: the vehicle stops 1 cm past the line ($\min h=-0.010$) with a 1 ms control step, and a 10 cm margin restores safety (stops at 49.91 m). When the road provides only 4.5 m/s² of braking, the same filter overshoots by 6.94 m; with 0.3 s of actuation delay it overshoots by 3.61 m. The barrier is a guarantee about the model, and its margins must be derived from the model's errors.

## Functional safety, SOTIF and the safety case

Safety standards give engineers a shared way to describe hazards and the evidence required to address them. **ISO 26262** addresses hazards caused by malfunctions of electrical and electronic systems. A hazard analysis rates each hazardous event by **severity** (S0–S3), **exposure** (E0–E4) and **controllability** by the driver (C0–C3), and the combination assigns an **automotive safety integrity level** from A (lowest) to D, or QM (quality management only). The ASIL sets requirements on the development process and on hardware metrics: for ASIL D, a single-point fault metric of at least 99%, a latent fault metric of at least 90%, and a probabilistic hardware failure rate below $10^{-8}$ per hour. **ASIL decomposition** lets a requirement be met by redundant elements of lower ASIL (for example D as two independent B elements) only if their independence, freedom from common-cause failure, is argued, which is the formal basis for diverse redundant sensing and compute in the safety path. ISO 26262 does not address a system that works as designed but whose design is insufficient, which is exactly how learned perception fails. **[ISO 21448 (SOTIF)](https://www.iso.org/standard/77490.html)**, the safety of the intended functionality, covers hazards from functional insufficiencies (a detector that misses pedestrians at dusk) triggered by conditions in the environment. It divides scenarios into four areas, known safe, known unsafe, unknown unsafe and unknown safe, and the process aims to move scenarios out of the unsafe areas by analysis, testing and field monitoring, with validation targets for residual risk; the data engine of this chapter is, in SOTIF's terms, the machinery for discovering unknown unsafe scenarios. **UL 4600** specifies the content of a **safety case** for autonomous products: structured claims, arguments and evidence, including for machine-learned components, with feedback from field data. **ISO/PAS 8800 (2024)** addresses AI in road-vehicle safety specifically: data requirements, the safety lifecycle of learned components and their monitoring. The common thread is that a learned component is treated as an element whose insufficiencies are expected, measured and contained by the architecture, and whose safety claim rests on evidence of the kind computed in the next section.

## Evaluation

Evaluation proceeds through levels of increasing realism and cost. **Offline metrics** on held-out logs (detection mAP, tracking metrics, prediction displacement errors, action prediction loss) are fast and necessary but weakly predictive of closed-loop performance: a policy with lower imitation loss can drive worse, because offline evaluation does not capture how errors compound or how the world reacts. **Closed-loop simulation** on scenario suites measures task success, collisions, rule violations, comfort and progress, with reactive agents. **Hardware-in-the-loop** tests run the onboard software on real hardware with simulated inputs, checking timing. **Real-world evaluation** on test tracks and in operation measures success rates, intervention rates, and safety-critical events.

**Rare events** dominate safety evaluation and are statistically demanding. If failures occur as a Poisson process with rate $\lambda$ per mile, observing zero failures in $n$ miles supports, at confidence $1-\alpha$, the claim $\lambda<-\ln\alpha/n$; at 95% confidence, $n\approx3/\lambda$ (the "rule of three"). To demonstrate a fatal-crash rate below one per 100 million miles, about 300 million failure-free miles are needed, which is why on-road mileage alone cannot validate autonomous vehicles and evaluation relies on simulation, scenario-based testing, and statistical arguments that combine evidence (Kalra and Paddock, 2016). The laboratory computes these requirements. **Intervention rates** need care: they depend on the safety driver's policy, the routes, and the conditions, and a new policy that causes more interventions despite higher task success may be behaving less predictably. **Slice-based** evaluation by scenario type, weather, lighting and geography exposes weaknesses that averages hide.

## Rare-event statistics beyond zero failures

The rule of three covers the case of no failures. Release decisions also need intervals when failures have occurred, comparisons between two systems, and estimates of probabilities too small to observe on the road.

**Exact intervals.** If $k$ events occur in exposure $E$ (miles or hours) under a Poisson model, the exact (Garwood) two-sided interval for the rate at level $1-\gamma$ is

```math
\Big[\frac{\chi^2_{2k,\gamma/2}}{2E},\ \frac{\chi^2_{2k+2,1-\gamma/2}}{2E}\Big],
```

using the duality between the Poisson count and the gamma-distributed waiting time; with $k=0$ the one-sided upper bound $\chi^2_{2,0.95}/(2E)=-\ln0.05/E\approx3/E$ is the rule of three. Two events in three million miles give a 95% interval from 0.081 to 2.408 per million miles: a thirtyfold range, which is why few-event comparisons settle little.

**Comparing two rates.** For two systems with $k_1$ and $k_2$ events in exposures $E_1$ and $E_2$, conditioning on the total $k_1+k_2$ removes the unknown common rate: under the hypothesis $\lambda_1=\rho\lambda_2$, $k_1$ is binomial with $k_1+k_2$ trials and probability $\rho E_1/(\rho E_1+E_2)$. This gives an exact test and, by inversion, an interval for the rate ratio. The comparison must hold the operating domain fixed: miles in different cities, weather, road types or times of day are not exchangeable, so rates are compared within strata and combined (the same stratification logic as Chapter 96's experiments), and human benchmarks must be adjusted for reporting differences (police-reported crashes miss many minor events that an instrumented fleet records).

**How much exposure a claim needs.** Since $\mathrm{Var}(\log\hat\lambda)\approx1/k$ for $k$ events, showing that a rate is at most a fraction $r$ of a known benchmark with one-sided level $\gamma$ and power $1-\beta$ needs about $k=\big((z_{1-\gamma}+z_{1-\beta})/\ln(1/r)\big)^2$ events, and therefore $k/(r\lambda_0)$ of exposure. For a 20% improvement ($r=0.8$) at 5% and 80% power, $k\approx124$; at a fatality rate of about $1.1\times10^{-8}$ per mile this is $1.4\times10^{10}$ miles, the same order as Kalra and Paddock's (2016) figure of about eleven billion miles for this question. Published comparisons of driverless fleets with human benchmarks therefore concentrate on more frequent outcomes (injury crashes, police-reported crashes) where tens of millions of miles give tight intervals (Kusano et al., 2023, at 7.1 million and 2025 at 56.7 million rider-only miles).

**Importance sampling in simulation.** Simulation can sample the conditions that make failures likely, provided the estimate is reweighted. To estimate $p=P(\text{failure})=\mathbb E_p[\mathbf 1\lbrace\text{fail}\rbrace]$, draw scenarios from a proposal $q$ and average $\mathbf 1\lbrace\text{fail}\rbrace\thinspace p(x)/q(x)$, which is unbiased whenever $q>0$ wherever failures occur. The variance is small when $q$ concentrates on the failure region in proportion to $p$; the zero-variance proposal is $p$ restricted to failures, which is unknown, so practical proposals are centred on the **design point** (the most likely failure, the point of the failure boundary closest to the mean in standardized coordinates) or adapted by the cross-entropy method, as in the accelerated evaluation of automated vehicles (Zhao et al., 2016). The relative error of naive Monte Carlo with $n$ samples is $\sqrt{(1-p)/(np)}$, so a probability of $10^{-6}$ needs about $10^8$ samples for 10% precision; a good proposal needs orders of magnitude fewer. The caveat is the model: importance sampling estimates the simulator's failure probability exactly, and the simulator's fidelity in the rare region is itself a claim needing evidence.

**Laboratory.** Exact intervals, a rate comparison, the exposure calculation, and a car-following encounter at 30 m/s in which the ego vehicle, with 0.5 s reaction time and 8 m/s² of braking, collides if the lead vehicle brakes harder than the gap allows; the gap is lognormal (median 45 m) and the lead's braking normal (mean 3, standard deviation 1.5 m/s²).

```python
from scipy import stats
from scipy.integrate import trapezoid
# Lab 94.C: rare-event statistics: exact Poisson limits, rate comparisons, required exposure, importance sampling.
def r94c_garwood(k, exposure, conf=0.95):
    lo = 0.0 if k == 0 else stats.chi2.ppf((1 - conf)/2, 2*k)/(2*exposure)
    hi = stats.chi2.ppf(1 - (1 - conf)/2, 2*k + 2)/(2*exposure)
    return lo, hi
for r94c_k, r94c_miles in ((0, 3e6), (2, 3e6), (10, 3e7)):
    r94c_lo, r94c_hi = r94c_garwood(r94c_k, r94c_miles)
    print(f"{r94c_k:2d} events in {r94c_miles:.0e} miles: two-sided 95% interval {1e6*r94c_lo:.3f} .. {1e6*r94c_hi:.3f} per million miles")
print(f"zero events in 3e6 miles, one-sided 95% bound: {1e6*stats.chi2.ppf(0.95, 2)/(2*3e6):.3f} per million miles (rule of three: 1.000)")

# Two fleets: conditional on the total, the count of fleet 1 is binomial with p = E1*l1/(E1*l1 + E2*l2).
r94c_k1, r94c_e1, r94c_k2, r94c_e2 = 18, 2.5e7, 40, 3.0e7      # events and miles for a new and an old policy
r94c_p0 = r94c_e1/(r94c_e1 + r94c_e2)                          # null: equal rates
r94c_pval = stats.binom.cdf(r94c_k1, r94c_k1 + r94c_k2, r94c_p0)
print(f"rate ratio {r94c_k1/r94c_e1/(r94c_k2/r94c_e2):.3f}, one-sided p-value for 'new is lower' {r94c_pval:.4f}")

# Exposure needed to show a rate 20% below a known benchmark (one-sided 5%, power 80%): events k with
# |log 0.8| >= (z_0.95 + z_0.80)/sqrt(k), since Var(log rate estimate) is about 1/k.
r94c_k = ((stats.norm.ppf(0.95) + stats.norm.ppf(0.80))/np.log(1/0.8))**2
r94c_bench = 1.1e-8                                            # fatalities per mile (order of magnitude for human driving)
print(f"events needed {r94c_k:.0f}; miles needed {r94c_k/(0.8*r94c_bench):.2e}")

# Importance sampling of a rare collision in a car-following scenario (speed 30 m/s).
R94C_V, R94C_TAU, R94C_AEGO = 30.0, 0.5, 8.0                    # ego speed, reaction time, ego braking
def r94c_bstar(g):                                              # lead braking above which the ego collides
    denom = R94C_V*R94C_TAU + R94C_V**2/(2*R94C_AEGO) - g
    return np.where(denom > 0, R94C_V**2/(2*np.maximum(denom, 1e-9)), np.inf)
R94C_GMU, R94C_GSIG, R94C_BMU, R94C_BSIG = np.log(45.0), 0.3, 3.0, 1.5    # gap ~ lognormal, lead braking ~ normal
r94c_grid = np.linspace(1e-3, 200, 400_001)
r94c_pg = stats.lognorm.pdf(r94c_grid, R94C_GSIG, scale=np.exp(R94C_GMU))
r94c_exact = trapezoid(r94c_pg*stats.norm.sf(r94c_bstar(r94c_grid), R94C_BMU, R94C_BSIG), r94c_grid)
print(f"exact collision probability per encounter {r94c_exact:.3e}")
r94c_rng = np.random.default_rng(9441)
r94c_n = 100_000
r94c_g = np.exp(r94c_rng.normal(R94C_GMU, R94C_GSIG, r94c_n)); r94c_b = r94c_rng.normal(R94C_BMU, R94C_BSIG, r94c_n)
r94c_naive = np.mean(r94c_b > r94c_bstar(r94c_g))
print(f"naive Monte Carlo, n = {r94c_n}: {r94c_naive:.3e} ({int(r94c_naive*r94c_n)} collisions seen)")
# Proposal centred on the most likely failure point (the design point): the point of the failure boundary
# b = b*(g) closest to the mean in standardized coordinates; then weight each sample by p/q.
r94c_zg = (np.log(r94c_grid[1:]) - R94C_GMU)/R94C_GSIG
r94c_zb = (r94c_bstar(r94c_grid[1:]) - R94C_BMU)/R94C_BSIG
r94c_j = np.argmin(r94c_zg**2 + np.where(np.isfinite(r94c_zb), r94c_zb, np.inf)**2)
R94C_GQ, R94C_BQ = np.log(r94c_grid[1:][r94c_j]), r94c_bstar(r94c_grid[1:][r94c_j])
print(f"design point: gap {np.exp(R94C_GQ):.1f} m, lead braking {R94C_BQ:.2f} m/s^2")
r94c_m = 10_000
r94c_est = []
for r94c_rep in range(50):
    g = np.exp(r94c_rng.normal(R94C_GQ, R94C_GSIG, r94c_m)); b = r94c_rng.normal(R94C_BQ, R94C_BSIG, r94c_m)
    w = (stats.norm.pdf(np.log(g), R94C_GMU, R94C_GSIG)*stats.norm.pdf(b, R94C_BMU, R94C_BSIG) /
         (stats.norm.pdf(np.log(g), R94C_GQ, R94C_GSIG)*stats.norm.pdf(b, R94C_BQ, R94C_BSIG)))
    r94c_est.append(np.mean(w*(b > r94c_bstar(g))))
r94c_est = np.array(r94c_est)
r94c_rel_is = r94c_est.std()/r94c_exact
r94c_rel_naive = np.sqrt((1 - r94c_exact)/(r94c_exact*r94c_m))
print(f"importance sampling, n = {r94c_m}: mean {r94c_est.mean():.3e}, relative error {r94c_rel_is:.3f} "
      f"(naive Monte Carlo with the same n: {r94c_rel_naive:.1f}); samples saved for equal error: {(r94c_rel_naive/r94c_rel_is)**2:.0f}x")
```

The zero-event bound for three million miles is 0.999 per million (the rule of three gives 1.000). A new policy with 18 events in 25 million miles against an old one with 40 in 30 million has a rate ratio of 0.540 and a one-sided p-value of 0.0180 by the conditional binomial test. Showing a 20% improvement over a fatality benchmark needs 124 events and $1.41\times10^{10}$ miles. The exact collision probability of the encounter is $8.855\times10^{-7}$; naive Monte Carlo with 100,000 samples sees no collision; importance sampling centred on the design point (a 20.1 m gap and 8.80 m/s² of lead braking) estimates $8.904\times10^{-7}$ with a relative error of 2.2% from 10,000 samples, where naive sampling would need about 226,000 times as many for the same precision.

## Deployment

New models reach the fleet through stages. **Simulation and scenario suites** gate candidates. **Shadow mode** runs the new model on the fleet alongside the production model without controlling the vehicle, comparing their outputs and flagging disagreements for review, which tests the model on real distributions without risk. **Canary deployment** to a small part of the fleet, often with safety drivers or in restricted ODDs, precedes broader rollout. Every robot and vehicle reports its model versions, and rollback is immediate. A/B comparisons on robots are confounded by differences between units, sites and tasks, so comparisons are paired by site and task where possible.

## Research state, 2023–2026

The research record is read here at the level of abstracts and technical reports. Benchmarks moved from open-loop displacement errors toward closed-loop or pseudo-closed-loop evaluation: NAVSIM (Dauner et al., 2024) scores planners with simulation-based metrics on real data without reactive agents, a compromise between log replay and full simulation. End-to-end planners in the line of UniAD (Hu et al., 2023) and their successors keep intermediate representations as auxiliary outputs. Vision-language-action models such as π0 (Black et al., 2024), with a flow-matching action head on a pretrained vision-language model, and their successors made general manipulation policies a fleet-scale data problem. Waymo's comparisons of rider-only crash rates with human benchmarks at 7.1 and 56.7 million miles (Kusano et al., 2023, 2025) show how stratified rate comparisons with exact intervals are used in practice. Control barrier functions (Ames et al., 2019) and accelerated evaluation by importance sampling (Zhao et al., 2016) are the established theory behind the filter and the simulation statistics above. Open problems include validating learned simulators in the rare region where they matter, safety cases for end-to-end policies without interpretable intermediate outputs, and comparing fleets across operating domains that differ in ways the data cannot fully adjust for.

## Worked design: a multimodal robot-learning platform

*Objective.* A general manipulation policy for a fleet of hundreds of robots of three embodiments in warehouses and homes, following language instructions, improving continuously from fleet data.

*Control contract.* A VLA-style model runs at 5–10 Hz on an onboard accelerator, taking two to four camera views (compressed visual tokens), proprioception and the instruction, and outputs one-second action chunks of end-effector deltas, executed by a 200 Hz controller with temporal ensembling; a safety layer enforces workspace, speed and force limits and stops on contact anomalies; a task-level planner (a larger vision-language model, possibly in the cloud) decomposes long instructions into skills.

*Data.* Teleoperated demonstrations for new tasks; autonomous episodes with success labels from scripted and learned success detectors; human interventions recorded with their context and weighted for bias; episodes logged with synchronized timestamps (capture and arrival) and per-robot calibration; edge triggers upload failures, interventions, low-confidence episodes and new objects; a dataset index with embodiment, task, scene and outcome metadata; versioned datasets.

*Training.* Pretrained vision-language backbone, fine-tuned on multi-embodiment data with normalized actions and embodiment tokens; diffusion or flow action head for multimodal actions; simulation data from vectorized environments with domain randomization for skills where simulation is faithful; offline RL or reward-weighted fine-tuning on autonomous episodes; distillation and quantization for onboard deployment.

*Evaluation and deployment.* Offline action metrics as a smoke test; simulated task suites; a fixed real-world evaluation protocol per site with paired comparisons; shadow mode for new policies on the fleet with disagreement review; staged rollout by site with rollback; monitoring of success, intervention and safety-stop rates by embodiment, task and site.

## Worked design: an autonomous-driving data engine

*Objective.* Improve perception and planning for a fleet of vehicles in a defined ODD by finding and fixing the long tail of failures.

*Design.* Onboard triggers (disengagements, hard braking, perception–prediction inconsistencies, shadow-model disagreements, rare-class detections, engineer-defined queries) upload 20-second clips with all sensors, subject to a bandwidth budget and privacy blurring; offboard auto-labelling with large temporal models produces 3D tracks, lanes and agent futures, with human review for rare classes and low-confidence labels; a scene database supports embedding and structured queries for scenario mining; training sets are assembled per weakness with balanced sampling; each candidate model is evaluated on detection and prediction metrics, open-loop log replay, closed-loop neural simulation on scenario suites (including mined regressions), and hardware-in-the-loop timing; shadow mode on the fleet precedes release. Metrics include per-scenario pass rates, collision and rule-violation rates in simulation, disengagements per thousand miles by scenario type, and statistical bounds for safety-critical events.

## Implementation laboratory

The laboratory shows the mode-averaging failure of mean-squared-error policies, computes the mileage needed to bound rare failure rates, and measures the smoothing effect of temporal ensembling of action chunks.

```python
import numpy as np
rng = np.random.default_rng(26)

# 1. Multimodal demonstrations: to pass an obstacle, demonstrators steer left (-1) or right (+1).
# MSE regression predicts the average (~0): straight into the obstacle. A classifier over discretized
# actions, or a mixture, picks a mode.
n = 10_000
context = rng.normal(size=(n, 3))
steer = np.where(rng.random(n) < 0.5, -1.0, 1.0) + rng.normal(0, 0.1, n)
from sklearn.linear_model import LinearRegression, LogisticRegression
mse_pred = LinearRegression().fit(context, steer).predict(context)
bins = np.linspace(-1.5, 1.5, 13); labels = np.digitize(steer, bins)
clf = LogisticRegression(max_iter=2000).fit(context, labels)
centers = (bins[:-1] + bins[1:]) / 2
mode_pred = centers[np.clip(clf.predict(context) - 1, 0, len(centers) - 1)]
collide = lambda a: np.mean(np.abs(a) < 0.5)                  # |steer| < 0.5 hits the obstacle
print(f"MSE policy: mean |steer| {np.mean(np.abs(mse_pred)):.2f}, collision rate {collide(mse_pred):.2f}")
print(f"discretized policy: mean |steer| {np.mean(np.abs(mode_pred)):.2f}, collision rate {collide(mode_pred):.2f}")
```

```python
# 2. Rare events: failure-free miles needed to show a rate below lambda at confidence 1 - alpha,
# and miles needed when some failures are observed (exact Poisson upper bound).
from scipy.stats import chi2
def upper_bound(failures, miles, conf=0.95):
    return chi2.ppf(conf, 2 * (failures + 1)) / (2 * miles)
for target, label in [(1e-8, "1 per 100M miles"), (1e-6, "1 per 1M miles"), (1e-5, "1 per 100k miles")]:
    miles = -np.log(0.05) / target
    print(f"{label:17s}: {miles:,.0f} failure-free miles for 95% confidence")
for failures in [0, 1, 5]:
    print(f"{failures} failures in 10M miles: 95% upper bound {upper_bound(failures, 1e7) * 1e6:.2f} per million miles")
```

```python
# 3. Action chunking with temporal ensembling: a policy call at time s predicts actions for s..s+H-1
# with chunk-level and per-step noise. Open-loop execution calls the policy every H steps and plays
# each chunk to the end; temporal ensembling calls it every step and averages, for each time step,
# all predictions that cover it, with weights decaying in the prediction's age.
T, H = 400, 20
target = np.sin(np.linspace(0, 6, T + H))
chunks = {s: target[s:s + H] + rng.normal(0, 0.15) + rng.normal(0, 0.05, H) for s in range(T)}
open_loop = np.array([chunks[t - t % H][t % H] for t in range(T)])
def ensemble(t, m=0.1):
    ages = np.arange(0, min(H, t + 1)); vals = np.array([chunks[t - a][a] for a in ages])
    w = np.exp(-m * ages); return np.sum(w * vals) / w.sum()
ens = np.array([ensemble(t) for t in range(T)])
jerk = lambda x: np.mean(np.abs(np.diff(x, 2)))
print(f"tracking error: chunked open-loop {np.mean(np.abs(open_loop - target[:T])):.3f}, ensembled {np.mean(np.abs(ens - target[:T])):.3f}")
print(f"mean |second difference| (jerkiness): chunked {jerk(open_loop):.3f}, ensembled {jerk(ens):.3f}")
```

The first block shows the regression policy predicting nearly zero steering (mean magnitude 0.02) and hitting the obstacle every time, while the discretized policy commits to a side and never collides. The rare-event block reproduces the scale of the validation problem: 300 million failure-free miles to support a rate below one per 100 million at 95% confidence, and upper bounds that fall slowly as observed failures accumulate. The chunking block shows that executing each chunk open-loop produces jumps at chunk boundaries (the chunk-level noise changes abruptly), while ensembling overlapping predictions averages the noise across chunks, reducing tracking error from 0.13 to 0.03 and jerkiness by a factor of three.

## Interview questions with model answers

**"Why not let a vision-language model control the robot's motors directly?"** It is too slow and variable in latency for control rates, not verifiable, and can be manipulated or wrong; it should set goals or produce action chunks for faster controllers, with hard safety enforced by deterministic layers.

**"Why does behaviour cloning with mean-squared error fail on multimodal demonstrations?"** It predicts the conditional mean, which averages distinct correct behaviours into an incorrect one; use mixture, discretized or diffusion action heads.

**"How do you decide what data a fleet uploads?"** Triggers for interesting events (interventions, hard braking, model disagreement, low confidence, rare classes, engineer queries), rolling buffers around them, bandwidth budgets and privacy filtering.

**"Why can't you validate an autonomous vehicle by driving it?"** Rare failures require enormous mileage: showing a fatal-crash rate below one per 100 million miles at 95% confidence needs about 300 million failure-free miles; simulation, scenario testing and structured safety arguments are needed.

**"What is shadow mode?"** Running a new model on the fleet alongside the production model without control authority, comparing outputs and reviewing disagreements, to test on real distributions without risk.

**"Why does offline imitation loss poorly predict real-world success?"** It does not capture compounding errors, covariate shift, or the reactions of the environment; closed-loop evaluation is needed.

## Hard interview questions with worked answers

**Q1 (sim-to-real). "A policy succeeds 98% in simulation and 65% on the real robot. Diagnose."** Compare failure modes: perception differences (rendering, lighting, textures, camera noise), dynamics (friction, mass, contact, actuator delays and limits), latency (the real loop is slower or more variable), calibration, and object or scene distributions. Test each by targeted randomization in simulation and by system identification on the robot; check timing on hardware; collect a small real dataset of failures and fine-tune; add domain randomization for the identified factors; and evaluate on real tasks with paired comparisons.

**Q2 (latency). "The VLA averages 60 ms per inference but p99 is 140 ms, and the robot stutters. Fix it."** The controller starves when chunks arrive late. Make inference time predictable: fixed input shapes and compiled graphs, pre-allocated memory, dedicated accelerator priority, fewer visual tokens, quantization; run inference asynchronously so that the controller always has the current chunk to execute while the next is computed; size chunk length to cover the worst-case latency; temporal ensembling smooths the handover; and monitor observation age and late-chunk rates.

**Q3 (evaluation). "A new driving policy has fewer collisions in simulation but more disengagements on the road. Which do you trust?"** Both carry information. Disengagements depend on safety drivers' judgment and on the policy's predictability: a policy that drives safely but unusually (assertive gaps, unfamiliar trajectories) may prompt more takeovers. Review the disengagements by scenario, replay them in closed-loop simulation to see whether the policy would have been safe, check whether the simulator's agents react realistically to the new behaviour, and consider comfort and predictability as objectives in their own right.

**Q4 (data). "Auto-labels are used to train the onboard model. What can go wrong?"** The offboard model's errors become training targets, and systematic errors (missed small objects at night, mislabelled rare classes) are learned and hidden, since evaluation with auto-labels shares the errors. Audit auto-labels with human review stratified by class, condition and confidence; keep human-labelled evaluation sets; track label versions; and target human labelling at disagreements between offboard and onboard models.

**Q5 (latency and stability). "The VLA runs at 5 Hz with 200 ms latency. Can it close the arm's position loop directly?"** Only if the loop's delay margin, phase margin divided by crossover frequency, exceeds the policy's effective delay of about latency plus half the sampling period, here about 0.3 s, with margin for jitter at its tail. A stiff position loop with crossover at several radians per second has a delay margin of tenths of a second or less (0.364 s for a PD loop crossing at 3.2 rad/s), so the policy should produce targets or action chunks for a fast local controller rather than close the loop itself.

**Q6 (safety filter). "Prove that your safety layer keeps the vehicle behind the stop line, and say when the proof fails."** Use the barrier $h=x_{\max}-x-v^2/(2a_{\max})$; enforcing $\dot h\ge-\alpha h$ keeps $h\ge0$ by forward invariance, the constraint is linear in the command and always satisfiable by full braking, and the minimal modification is the projection $a\le a_{\max}(\alpha h/v-1)$. The proof assumes the braking model, no delay, continuous-time application and correct state estimates; the laboratory shows 6.9 m and 3.6 m of overshoot when the road gives less braking or the actuator lags, and 1 cm from discretization, so margins are derived from those error sources.

**Q7 (rates). "Our new stack had 18 incidents in 25 million miles against 40 in 30 million for the old one. Is it safer?"** Condition on the total: under equal rates the new stack's count is binomial with 58 trials and probability $25/55$, and 18 or fewer has probability 0.018, so the rate ratio of 0.54 is unlikely to be chance, provided the miles are comparable. Check the operating domains (city, weather, time), compare within strata and combine, report an exact interval for the ratio, and remember that serious outcomes are rarer by orders of magnitude: a 20% improvement in fatalities would need about $10^{10}$ miles to show directly, so it is argued from simulation with importance sampling and from more frequent precursors.

## Exercises

**Exercise 94.1.** How many failure-free operating hours support a failure rate below one per 10,000 hours at 95% confidence?

*Solution.* $-\ln0.05/10^{-4}\approx30{,}000$ hours.

**Exercise 94.2.** A camera captures at 30 Hz with 50 ms of latency to the policy; the policy acts at 10 Hz. When training, which frame should be associated with the action at time $t$?

*Solution.* The latest frame captured at or before $t-50$ ms, the latest one available at $t$, not the frame nearest to $t$, which would not yet have arrived.

**Exercise 94.3.** Why do action chunks reduce compounding errors in behaviour cloning?

*Solution.* The policy commits to a coherent sequence learned from demonstrations rather than re-deciding at every step from slightly shifted states; fewer decision points mean fewer opportunities to drift, and chunks capture temporally correlated behaviour such as pauses.

**Exercise 94.4.** A vehicle generates 4 TB per hour of sensor data and can upload 20 GB per hour. What fraction can be kept, and what does that imply?

*Solution.* 0.5%; selection by triggers and queries is essential, and what is not uploaded is lost, so trigger design determines what the models can learn.

**Exercise 94.5.** Three events occur in 10 million miles. Give the exact 95% interval for the rate.

*Solution.* $[\chi^2_{6,0.025}/(2E),\ \chi^2_{8,0.975}/(2E)]=[1.237/(2\times10^7),\ 17.53/(2\times10^7)]$, about 0.062 to 0.877 per million miles.

**Exercise 94.6.** A PD loop on a double integrator has $k_p=k_d=1$. Find the crossover frequency and the delay margin.

*Solution.* $\omega^4=1+\omega^2$ gives $\omega_c=\sqrt{(1+\sqrt5)/2}\approx1.272$ rad/s; $\phi_m=\arctan(1.272)\approx0.905$ rad; $\tau^\ast\approx0.711$ s.

**Exercise 94.7.** Why is the Hájek estimator biased upward when the trigger never uploads low-difficulty segments, while Horvitz–Thompson is biased downward?

*Solution.* Horvitz–Thompson divides the weighted sum of observed events by the whole fleet's segment count, so events in the never-uploaded region are counted as zero. Hájek divides by the estimated number of eligible segments, so it estimates the rate among eligible segments, which are harder than average.

## Fleet sampling, modality diagnostics and generalization splits

Event-triggered uploads are valuable for finding failures, but they change the observation distribution. Keep an identified random baseline stream with known inclusion probabilities alongside prioritized interventions, disagreements and rare scenarios. Maintain fleet-wide exposure denominators such as operating hours, distance, attempted maneuvers and eligible task counts. An intervention count is not a population failure rate when the upload policy, operating exposure or intervention rule changed. Deduplicate overlapping uploads and retain both selection reasons; do not pretend the union has the random baseline's inclusion probability.

For scale, 10,000 robots each producing a mean 10 Mb/s generate `10,000×10,000,000×86,400/8 = 1.08×10^15` bytes/day, or 1.08 decimal PB. A uniform 1% baseline alone averages 10.8 TB/day, before other sensors, event uploads, replication and metadata. Privacy and task-specific retention still apply. Maintain historical recovery cases even if the current policy rarely reaches those states; a recent-only curriculum can forget how to recover. Estimate population rates from the appropriate sampling design, while evaluating intentionally oversampled rare scenarios as their own strata.

A useful diagnostic interview asks whether the policy uses the information that the task requires. For a contact task, compare intact versus masked or delayed force observations under matched scene and instruction. For a motion task, compare ordered history with a controlled frame-order perturbation. Test causal timing offsets such as 50, 100 and 200 ms using only information available by the action deadline; a “better aligned” evaluation that inserts a future sensor sample is leakage. Include a positive control demonstrating that the task genuinely needs the altered signal. If performance is unchanged, possibilities include redundant modalities, an easy task, insufficient power and actual non-use. It is not a proof that the model ignores the sensor. An offset that improves performance is evidence to investigate timestamp/calibration assumptions, not a completed root-cause diagnosis.

Generalization also needs a split contract. Random adjacent frames from the same episode share objects, lighting, camera pose and often nearly identical actions. They cannot establish unseen-scene transfer. First keep complete episode IDs disjoint, then hold out object identities, sites/scenes or embodiments according to the claim. A withheld frame of the same mug is not an unseen-object test. Evaluate matched task/site conditions with uncertainty and count failed starts and aborted episodes under a declared rule; excluding them can favor a fragile policy.

```python
from math import isclose

fleet_bytes = 10000*10_000_000*86400/8
assert isclose(fleet_bytes/1e15, 1.08)
assert isclose(.01*fleet_bytes/1e12, 10.8)

# A split manifest, not a statistical proof of real robot generalization.
train_episodes = {("siteA", "mug1", "episode1"), ("siteA", "mug2", "episode2")}
new_scene_test = {("siteB", "mug3", "episode3")}
assert train_episodes.isdisjoint(new_scene_test)
assert {x[0] for x in train_episodes}.isdisjoint(x[0] for x in new_scene_test)
assert {x[1] for x in train_episodes}.isdisjoint(x[1] for x in new_scene_test)

# Controlled timing fixture: every sensor sample must have arrived before action.
action_time_ms = 1000
sensor_records = [(850, 870), (950, 1030), (900, 940)]  # capture, arrival
available = [capture for capture, arrival in sensor_records if arrival <= action_time_ms]
assert available == [850, 900]  # capture at 950 is physically earlier but arrived too late
print("Fleet volume, holdout identities and causal sensor-availability checks passed")
```

The earlier temporal-ensembling laboratory uses one policy call per chunk for open-loop execution and one per timestep for ensembling. Its improvement therefore combines call frequency with averaging; it does not isolate an equal-compute averaging effect. A controlled follow-up would use the same per-timestep chunk predictions for both latest-prediction and overlapping-average policies, then compare quality and latency. Real closed-loop actions change future observations, so replaying fixed open-loop targets is only an initial diagnostic.

**Exercise 94.R1.** Triggered uploads show a doubled intervention count while fleet operating hours quadrupled. Did the population intervention rate double? **Solution.** No. Even before accounting for changed upload coverage, the raw count per operating hour halved. Use stable event definitions, complete exposure counters and the appropriate random/stratified sample. The true rate cannot be recovered from a changing selected upload stream alone.

**Exercise 94.R2.** Removing force data has no measurable effect on a free-space reaching benchmark. Does that validate force robustness in contact? **Solution.** No. The benchmark may not require force information. Use contact tasks with a positive control, repeat with uncertainty, and distinguish missing-sensor behavior from an informative but misaligned sensor. Deploy only within the tested control/safety envelope.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Multimodal and Robotics ML Systems" contained 51 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Why multimodal learning is difficult.** Different modalities have different statistical structure. Text is discrete and symbolic. Images are dense spatial arrays. Audio is dense temporal signal. Video is spatial + temporal. Robot proprioception is low-dimensional but high-frequency. Actions may be continuous, discrete, or hybrid. Their sampling rates differ. Their information density differs. Their noise characteristics differ. Their semantics may not align one-to-one. A sentence: “Pick up the red cup” may describe a visual target that occupies only a few pixels. That cross-modal alignment is the learning problem.

**Hierarchical video model.** Local encoder models short clips. Produces clip tokens: $c_1,\dots,c_K$. Higher-level temporal Transformer models: $c_{1:K}$. This reduces sequence length and gives temporal abstraction. Hierarchy is a natural solution for long video.

**Why not let the VLM directly control motors?** Latency. Safety. Control precision. A 500 ms language-model inference loop is incompatible with dynamic stabilization. Model architecture must respect physical control timescales. This is a very likely robotics interview point.

**DAgger for robotics.** Run learner policy. When it reaches states, expert provides corrective action. Aggregate into dataset. Repeat. This expands support around learner's state distribution. For real robots, human intervention is expensive. Simulation can provide cheaper correction.

**MPC principle.** Plan horizon: H. Execute: $a_t$. Observe new state. Replan. Do not execute whole imagined trajectory open-loop. This is exactly the same closed-loop principle as agents, now applied to physical control.

**Consistency/flow-style faster policies.** Can reduce iterative diffusion steps. Distill multi-step generative policy into fewer steps. This is analogous to speeding generative image models. Control latency drives algorithm selection.

**VLA tokenization.** Text: language tokens. Images: visual tokens. Actions: continuous vectors or action tokens. Then one Transformer can model: $P(a|\mathrm{vision},\mathrm{text},\mathrm{state})$. If actions are tokenized, VLA resembles autoregressive language modeling. This makes scaling infrastructure reusable.

**Vector-quantized action chunks.** Learn codebook: $c_1,\dots,c_K$. Map short action trajectory to one or several discrete codes. Then Transformer predicts codes. Decoder reconstructs continuous controls. This compresses action sequence. But codebook quantization error must be acceptable.

**Scene diversity.** Train across: lighting, camera viewpoint, clutter, workspace. Otherwise perception overfits. Multimodal robotics is heavily distribution-shift sensitive.

**Control barrier intuition.** Define safe set: $\mathcal S$. Only actions maintaining state within: $\mathcal S$ are allowed. A barrier/safety filter can enforce. Learned policy optimizes task inside feasible region. This separates learning from hard safety.

**Dataset versioning for robotics.** Each trajectory should include: robot hardware version, camera calibration, firmware, policy version, environment metadata, timestamps, task instruction, success label. Without these, debugging distribution shift is difficult. Robot fleet is a heterogeneous data source.

**Skill library.** Pretrained low-level skills: grasp, open drawer, move to pose. High-level planner selects skill and parameters. This can be more reliable than end-to-end motor actions. End-to-end VLA offers flexibility but may require much more data.

**End-to-End Versus Modular Robotics.** End-to-end: $\mathrm{pixels}+\mathrm{language}\rightarrow \mathrm{motors}$. Advantages: joint optimization, fewer hand-designed interfaces. Disadvantages: data hungry, hard to debug, safety difficult. Modular: perception → planning → control. Advantages: interpretable, replaceable modules, easier safety. Disadvantages: interface errors and hand-engineering. Hybrid is often best.

**When End-to-End Is Attractive.** Massive diverse demonstrations. Task family broad. Intermediate hand-engineered representations would constrain performance. Strong safety layer exists. Compute allows large policy. Generalist VLA systems move in this direction.

**Visual feature caching.** Static camera scene: reuse features for unchanged background. Dynamic regions reprocess. Potentially complex. For robots, simplicity and predictable latency may outweigh small compute savings. Again, profile.

**Spatial coordinate grounding.** A model saying: “the cup” must eventually map to coordinates. Need spatial grounding: bounding box, pixel mask, 3D pose. Pure language representation is insufficient for action. Multimodal system must bridge semantics to geometry.

**Retrieval-Augmented Robotics.** Advantages: rare skill examples can be recalled without retraining. Potentially improves few-shot adaptation. Risks: retrieved trajectory may be geometrically incompatible. Need similarity over task + scene + embodiment. Naive semantic similarity is insufficient.

**Nearest Demonstration Is Not Necessarily Safe.** Two kitchens may look similar but obstacle geometry differs. Retrieval should provide guidance, not blindly replay actions. Use closed-loop adaptation. This is another reason environment state matters.

**Foundation Model + Policy Head.** Use pretrained vision-language model for representation. Freeze much of backbone. Train action head. Advantages: leverages semantic knowledge. Lower training cost. But representation may not encode fine motor details. May need partial fine-tuning.

**Full VLA Fine-Tuning.** Train vision-language backbone with actions. Potentially improves task-specific grounding. But expensive. Can forget general semantics. Requires large diverse robot data. Parameter-efficient adapters may be intermediate solution.

**Cross-Modal Pretraining Before Robotics.** Pretrain on internet image-text/video-text. Then robot demonstrations. This gives semantic knowledge before scarce robotics data. It is data-efficient. But web visual semantics do not directly teach physical affordances. Robot data still needed.

**Masked trajectory modeling.** Mask parts of observation/action sequence. Predict them. Analogous to masked language modeling. This can pretrain multimodal temporal representations. No reward labels needed.

**Multi-task robot policy.** One model handles: 1000 instructions. Language gives task identifier. This shares visual/motor representations. Rare tasks benefit from related common tasks. But negative transfer can occur. Per-task adapters or mixture-of-experts can help if domains conflict.

**MoE and Real-Time Serving.** Expert routing may require cross-device communication. For robot local inference, that may be unacceptable. Dense smaller model may be preferable despite higher active parameter fraction. Hardware topology should influence architecture.

**Open-Loop Offline Metrics Are Insufficient.** Policy A has lower action MSE than B. But B may be more stable under its own state distribution. Only closed-loop rollouts reveal. This parallels ranking metrics versus business outcomes. Deployment feedback changes future inputs.

**Temporal Sampling During Training.** Do not always use every frame. Sample clips. Vary temporal stride. This both augments data and reduces compute. But action alignment must remain correct.

**Bad camera example.** One robot has camera mounted upside down. Without metadata/validation, millions of frames enter training. Model may learn inconsistencies. Fleet data quality monitoring must detect per-device anomalies.

**Per-Robot Distribution Monitoring.** Track: image brightness, frame rate, sensor noise, action distribution, success rate. Outlier robot may have hardware problem. This is data observability at fleet scale.

**Real-Robot Actor–Learner.** Robots act as slow actors. Their environment step is real time. Central learner consumes uploaded trajectories. Policy updates pushed periodically. Unlike simulation, real fleet data may be sparse and expensive. Use every trajectory efficiently.

**Frontier Interview Prompt: “Design a VLA Model for a Robot Fleet”.** Strong opening: “I would separate semantic planning from high-frequency control because a frontier multimodal Transformer cannot safely close a kilohertz motor loop. I would use the VLA model at a lower frequency—perhaps a few hertz—to predict action chunks or subgoals, while a deterministic low-level controller executes them at high frequency under independent safety constraints.” Then: “The policy would condition on language instruction, camera features, and synchronized proprioception. I would use modality-specific encoders and temporal compression so raw video does not explode the context window. Training data must be timestamp aligned: an action at time t may only use sensor information that would have been available by that decision time.” That is immediately strong.

**Continue the VLA Answer With Data.** “I would start with large-scale imitation learning from teleoperation and successful fleet demonstrations, augmented by multimodal internet pretraining for semantic perception. I would include interventions and recovery trajectories because pure expert demonstrations do not cover states induced by the learned policy. Simulation and domain randomization would provide additional coverage for rare and unsafe states.” Then: “Fleet data would be versioned by robot hardware, calibration, policy, sensors, and task. I would selectively upload failures, interventions, and novel episodes rather than stream all raw video continuously.” This shows data-system depth.

**Follow-Up: “MSE or Diffusion Policy?”.** MSE if action distribution is close to unimodal and latency simplicity matters. Diffusion/probabilistic policy if multiple distinct valid trajectories exist. MSE can average modes into invalid motion. Diffusion captures multimodality but costs more inference. Choose from action distribution and control budget.

**Follow-Up: “Why Not Train Only in Simulation?”.** Sim-to-real gap. Policy can exploit simulator artifacts. Real sensors, latency, friction, wear, lighting differ. Use simulation for scale and dangerous states, then fine-tune/evaluate on real robot data. Domain randomization/system identification reduce gap.

**Follow-Up: “How Do You Handle New Objects?”.** Semantic vision pretraining helps recognize them. Use object-agnostic grasping/geometric features. Train on broad object diversity. Potentially retrieve similar demonstrations. But physical affordances still need robot interaction data. Recognition does not equal manipulability.

**Follow-Up: “What if Camera Fails?”.** If camera critical: safe stop or fallback controller. If redundant modalities exist: degrade gracefully. Input should include missing/stale sensor indicators. Train with sensor dropout. Never silently feed zero image as if valid.

**Follow-Up: “What if Policy Latency Suddenly Doubles?”.** Control risk. Monitor p99 latency. If deadline missed, low-level controller should maintain or stop safely. Investigate edge thermal throttling, load, model regression. Latency is part of correctness in robotics.

**Follow-Up: “Why Did Offline Action Error Improve but Robot Success Drop?”.** Possible distribution shift or averaged multimodal actions. Offline dataset reflects expert states. New policy induces different states. Small errors may compound. Run closed-loop evaluation and inspect failure trajectories. This is classic behavior-cloning covariate shift.

**Follow-Up: “How Do You Handle Rare Failures?”.** Keep explicit failure replay set. Upsample interventions/near-misses. Simulate dangerous states. Maintain regression tests. Do not let improved policy stop producing failures and therefore erase them from future data. Historical difficult cases remain valuable.

**Follow-Up: “How Would You Train Across Multiple Robot Types?”.** Use shared semantic/perception backbone. Condition on embodiment. Prefer canonical action representation such as end-effector delta when possible. Use robot-specific adapters/heads for hardware-specific control. Evaluate zero-shot and fine-tuned transfer separately. Cross-embodiment generalization is a representation problem.

**Robotics Evaluation Harness.** Each candidate policy runs same tasks/seeds. Record: video, actions, safety events, timing. Automatic scorer plus human review for ambiguous outcomes. This produces reproducible regression suite. Simulator enables large-scale evaluation before real deployment.

**Communication Between Robots.** Messages consume bandwidth/latency. Learned communication can emerge. But in safety-critical fleet, structured protocols may be preferable. Do not use free-form language between low-level controllers if deterministic message schemas suffice.

**Foundation Robotics Model Scaling.** Possible scaling axes:

```math
\mathrm{parameters}, \mathrm{robot}~\mathrm{hours}, \mathrm{task}~\mathrm{diversity}, \mathrm{embodiment}~\mathrm{diversity}, \mathrm{visual}~\mathrm{diversity}
```

More parameters alone will not solve narrow data. Robotics may be much more data-limited than text LLMs. Physical experience is expensive. Data quality and diversity are central bottlenecks.

**Two-Stage VLA Training.** Stage 1: vision-language pretraining. Stage 2: robot action fine-tuning. Potential stage 3: RL/online adaptation. This is analogous to: pretraining → SFT → RLHF. The same large-model lifecycle pattern appears in robotics.

**Catastrophic Forgetting in VLA Fine-Tuning.** Robot data may be narrow. Fine-tuning entire VLM could destroy broad visual-language capabilities. Use low LR, adapters, mixture with general data, or freeze parts. Evaluate semantic capability after action tuning.

**Tool-Augmented Robot.** Robot may use external tools: map server, object database, navigation planner. The VLA becomes an agent over both physical actions and digital tools. Then all agent-safety principles from Step 16 apply. This is where multimodal agents converge with robotics.

**Frontier Prompt: “Robot Uses Vision, Language, and Force Sensor. How Do You Fuse?”.** I would not simply concatenate raw streams. Encode vision spatially, force/proprioception as numeric temporal features, language with text encoder. Align by timestamp. Use cross-attention or shared Transformer at a rate compatible with the policy. Preserve high-frequency force history through compact temporal encoder. Train with modality dropout and evaluate ablations to verify each stream is genuinely used.

**Frontier Prompt: “How Do You Handle Sensor Misalignment?”.** Use hardware timestamps. Estimate fixed offsets and drift. Resample to common temporal frame or use timestamp-aware asynchronous encoder. In training, only expose signals that would have been available at action time. Validate by synthetic shifts to measure sensitivity.

**Frontier Prompt: “Could You Train End-to-End From Pixels to Torque?”.** Possible, but I'd question latency, data scale, stability, and safety. For high-frequency torque control, I would likely retain deterministic or learned low-level controller and let large multimodal model operate at slower semantic/action-chunk level. End-to-end is justified only if enough high-frequency data and hardware allow robust closed-loop control.

**Frontier Prompt: “How Would You Detect Sim-to-Real Failure?”.** Compare feature/action distributions. Run shadow predictions on real trajectories. Measure uncertainty and intervention. Use small real-world canaries. Inspect failures against randomized simulator conditions. If performance gap clusters around lighting, friction, latency, etc., expand simulation/domain adaptation accordingly.

**Frontier Prompt: “How Do You Improve a Policy With No More Human Demonstrations?”.** Use autonomous successful rollouts, simulation, self-supervised predictive objectives, offline RL, synthetic task generation, reward/verifier models, and active collection of informative failures. But keep safety constraints. The best choice depends on whether reward is reliable and simulation exists.

**Frontier Prompt: “What Limits Generalist Robot Scaling?”.** Real-world data acquisition. Embodiment heterogeneity. Reliable success labels. Safety. Temporal synchronization. Compute/latency at deployment. Physical distribution shift. Semantic internet data is abundant; grounded interaction data is scarce. That imbalance is fundamental.

## Fundamentals and follow-up

### Robotics evaluation and latency

**Fundamentals.** A camera frame is captured 100 ms before a decision. A robot moves at 1 m/s during that period. How far can it travel between capture and decision?

**Follow-up.** A simulator gives high average success but sharp failures under observation lag. Design a safe staged evaluation for a pick-and-place task.

### Worked solutions

**Fundamentals.** At fixed speed the travel is $1\cdot0.1=0.1$ m. This relates sensor staleness to spatial error.

**Follow-up.** Sweep lag and dropped observations in simulation, measuring success and violations of the task's operating limits. Move to a controlled workspace with low speeds, a clearly defined fallback and staged increases in delay and task difficulty. Compare the observed timing distributions with simulation before interpreting any gap as a model failure.

## Further reading

Cheng Chi et al., "Diffusion policy: visuomotor policy learning via action diffusion" (RSS 2023). Tony Zhao et al., "Learning fine-grained bimanual manipulation with low-cost hardware" (ACT, RSS 2023). Anthony Brohan et al., "RT-2: vision-language-action models" (2023); Open X-Embodiment Collaboration (2023); Moo Jin Kim et al., "OpenVLA" (2024); Kevin Black et al., "π0: a vision-language-action flow model" (2024). Stéphane Ross, Geoffrey Gordon and Drew Bagnell, "A reduction of imitation learning to no-regret online learning" (DAgger, AISTATS 2011). Josh Tobin et al., "Domain randomization" (IROS 2017). Zhijian Liu et al., "BEVFusion" (ICRA 2023); Yihan Hu et al., "Planning-oriented autonomous driving" (UniAD, CVPR 2023). Nidhi Kalra and Susan Paddock, "Driving to safety" (RAND, 2016). Aaron Ames et al., "Control barrier functions: theory and applications" (2019). ISO 26262 and ISO 21448 define functional safety and SOTIF. Chapters 30 and 51 develop offline RL and 3D vision.

*Added for the theory sections (November 2026):* Ames et al., "Control barrier functions: theory and applications" (ECC 2019, arXiv:1903.11199); Åström and Murray, *Feedback Systems* (2nd edition, 2021), delay margin; Garwood, "Fiducial limits for the Poisson distribution" (Biometrika 1936); Kalra and Paddock, *Driving to Safety* (RAND, 2016); Zhao et al., "Accelerated evaluation of automated vehicles in car-following maneuvers" (2016, arXiv:1607.02687); Kusano et al., Waymo rider-only crash comparisons at 7.1 million miles (2023, arXiv:2312.12675) and 56.7 million miles (2025, arXiv:2505.01515); Horvitz and Thompson, "A generalization of sampling without replacement from a finite universe" (JASA 1952); ISO 26262:2018; ISO 21448:2022; UL 4600; ISO/PAS 8800:2024; Dauner et al., "NAVSIM" (2024, arXiv:2406.15349); Black et al., "π0" (2024, arXiv:2410.24164).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01).
