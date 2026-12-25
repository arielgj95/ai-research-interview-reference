# Robotics and autonomous-driving machine-learning systems

You reach for a cup on a table. Your eyes tell you where the cup is. Your body knows roughly where your hand is. You choose a movement, start it, notice halfway that you are a little too far to the left, and correct. If somebody pushes the cup, you change the plan. If the cup is hot, you pull back before you have thought about it.

A robot arm, a warehouse cart and a self-driving car do the same four things in a loop. They **sense** the world, **estimate** its state (where am I, where are the others, how fast is everything moving), **plan** a motion, and **control** the motors so that the real motion follows the plan. Then they sense again. This chapter follows that loop from one end to the other, and shows where machine learning helps, where a simple formula does better, and how to keep the machine safe when the learned part is wrong.

One thing makes these systems different from most systems in this book. A recommender that answers late annoys someone. A controller that answers late can make the machine unstable, even if every answer is correct. A wrong recommendation can be replaced a second later. A collision cannot. So time, coordinate frames and safety limits are part of the design from the start, not details added at the end.

The chapter has five parts. The first explains the loop, its clocks and its sensors. The second explains control: how a machine follows a target, starting with the simplest controller there is. The third explains planning, and then puts the pieces together for autonomous driving. The fourth treats learned robot policies and the simulators they are trained in. The fifth covers what happens around a fleet: which data to collect, how to keep a learned system inside safe limits, and how to show with numbers that it is safe. No knowledge of robotics is assumed. State estimation has its own chapter (Chapter 155), and so has real-time software (Chapter 156).

## The control loop and its clocks

A robot does not run one loop. It runs several, stacked on top of each other, and each has its own speed. Speeds are given in **hertz** (Hz), the number of repetitions per second. A loop at 10 Hz repeats every 0.1 seconds.

| Layer | What it decides | Typical rate | Typical method |
| --- | --- | --- | --- |
| Task reasoning | "clear the table", which skill comes next | about 1 Hz or slower | planner, large vision-language model |
| Policy or motion planner | the path of the hand or the car for the next second or more | a few to tens of Hz | search, optimization, learned policy |
| Tracking control | the acceleration, steering or joint speed that follows this path | tens to hundreds of Hz | PID, model-predictive control |
| Low-level control | motor current, brake pressure | hundreds to thousands of Hz | simple controller on its own small computer |

Think of a taxi. The passenger names a destination once. The driver chooses a lane every few seconds, corrects the steering several times per second, and the car's own electronics adjust the engine many times faster than that. Each layer gives the layer below it a **target**, and the lower layer does its best to reach it.

Why not put everything into one big model? Because the slow part would hold up the fast part. If a language model needs half a second for one answer and a robot must correct its balance every few milliseconds, the robot has fallen over before the first answer arrives. The large model should therefore choose goals, or short pieces of motion, and leave the fast corrections to a fast controller.

**The contract.** Where two layers meet, both sides must agree on the details. We call this agreement the **contract** of a policy. It says which sensors go in, how often and how old they may be; what comes out (a position of the hand, an angle for each joint, a path for the next second); whether the output is **absolute** ("go to 0.40 m") or **relative** ("move 2 cm forward"); in which coordinate frame it is expressed; how often it must arrive; and what the layer below does when it arrives late, or does not arrive, or is nonsense. The last point is the one most often forgotten.

**Hard limits stay outside the learned model.** Limits on joint angles, force, speed near people, and the emergency stop are enforced by small, simple, checked programs that can overrule the model. The reason is not that learned models are bad. It is that nobody can check all possible behaviours of a network with a billion parameters, while a rule like "never move faster than 0.25 m/s when a person is within one metre" fits on one line and can be tested completely. (The numbers in this sentence are an example, not a standard.)

### Practice: does a 10 Hz loop fit?

A robot must publish one new command every 100 ms. Getting the sensors together takes 20 ms, the model takes 50 ms and the safety check takes 20 ms, one after the other. Does it fit?

The sum is 90 ms, so it fits, with 10 ms left for passing messages around. That is little. Also note what the sum does not say: a command that is sent on time can still be based on an old picture. The deadline must be checked against the time at which the picture was *taken*.

Now suppose the model takes 200 ms. One worker that handles one picture after another finishes at most five per second. Starting a new job every 100 ms does not help. Jobs pile up in a queue, and every command is based on an older and older picture. The usual solution lets the slow model produce a short piece of motion, such as the next half second. A separate fast controller plays this piece, while the model already computes the next one. If the next piece does not arrive in time, the fast controller follows a rule agreed in advance: hold the position, or slow down and stop. Before anything of this is tried on a real machine, it is tested in simulation with realistic delays, including the check that old outputs are thrown away.

*Likely follow-up: "The model needs 60 ms on average. Why is the robot still stuttering?"* The average does not matter, the slow cases do. If one answer in a hundred takes 140 ms and the loop runs at 10 Hz, the robot misses a deadline every ten seconds on average. Hard question Q2 below works through the repair.

## Sensors, frames and time

### What each sensor is good at

| Sensor | Measures | Good at | Bad at |
| --- | --- | --- | --- |
| Camera | colour and brightness per pixel | signs, lights, lane lines, recognizing things; cheap | distance (one image alone does not give it), darkness, glare |
| Lidar | distance along many laser rays | exact 3D shape, day and night | heavy rain and fog, no colour, few points far away; cost |
| Radar | distance and closing speed of reflections | speed measured directly, rain and fog | coarse direction, false echoes |
| Inertial unit (IMU) | acceleration and turning rate, hundreds of times per second | fast motion, never blocked | small errors add up to a large position error |
| Satellite positioning (GNSS, of which GPS is one) | position on the earth | no error build-up | metres of error without corrections, tunnels, tall buildings; slow |
| Wheel and joint encoders | how far a wheel or joint has turned | precise, fast | wheel slip |
| Force–torque sensor | the push at the robot's wrist | contact, which cameras cannot see | nothing to say before contact |

The weaknesses in the last column are different from row to row. That is the reason for using several sensors: when one fails, another often still works. It is also the honest answer to "camera, lidar or radar?". The choice depends on the speed, the weather, the price and on which failures the others can cover. Chapter 51 explains how camera, lidar and radar data are turned into 3D objects.

### Combining two uncertain measurements

Take a cart that drives along a line. From its wheels it believes it is at 10.0 m. Because wheels slip, this belief has a variance of 4 (a typical error of 2 m; Chapter 3 introduces variance). A position sensor now reports 12.0 m, with a variance of 1. Where is the cart?

Not at 11.0, the plain average, because the second value deserves more trust. The best combination gives each value a weight, and the new information gets the weight

```math
K=\frac{\text{variance of the belief}}{\text{variance of the belief}+\text{variance of the sensor}}=\frac{4}{4+1}=0.8 .
```

The new estimate is the old one plus this share of the surprise: $10.0+0.8\cdot(12.0-10.0)=11.6$ m. The new variance is $(1-0.8)\cdot4=0.8$, which is smaller than both variances we started with. Two uncertain sources together are better than the best one alone, provided that their errors are independent.

This is one step of the **Kalman filter**. The full filter alternates two moves. In *predict*, the cart moves, and its variance grows because motion is uncertain. In *update*, a measurement arrives, and the variance shrinks as above. This also answers the common question of how to combine an IMU and GPS: the fast IMU drives the predict step hundreds of times per second, and each slow GPS position corrects the drift that has built up. Sensors with different rates need nothing special: whenever a measurement arrives, predict up to its time, then update. Chapter 48 derives the filter. Chapter 155 treats its extensions for curved motion and particle filters.

### Coordinate frames

"The cup is 80 cm ahead" means nothing until we say ahead of what. A **frame** is an origin together with a set of axes. A robot has many: the map, the robot's body, each camera, the gripper. The conversion from one frame to another is a rotation followed by a shift:

```math
p_{\text{map}}=R\thinspace p_{\text{body}}+t .
```

Here $`p_{\text{body}}`$ is the point as seen from the body, $R$ is the matrix that rotates the body's axes onto the map's axes, and $t$ is the position of the body's origin in the map. Rotate first, then shift.

**Worked example.** A sensor sees a point at $(2,0)$, two metres straight ahead of itself. The sensor is mounted at $(1,0)$ on the robot and turned by 90 degrees counterclockwise. "Ahead" for the sensor is therefore "left" for the robot, so rotating gives $(0,2)$. Adding the mounting position gives $(1,2)$ in the robot's frame. Doing it in the wrong order, shift and then rotate, gives $(0,3)$, a plausible-looking point in a completely different place.

A frame mistake does not crash the program. It produces a robot that reaches to the wrong place with great confidence. Test every transform with an object at a known position before trusting anything built on it.

The numbers in $R$ and $t$ come from **calibration**. They change slowly, through temperature and vibration, and suddenly, through a bump. A shifted camera looks exactly like a model that has become worse, so the calibration must be monitored too. One practical method is to watch whether two sensors still agree about the same fixed object.

### Every measurement has two times

A measurement has a **capture time**, when the world looked like that, and an **arrival time**, when the program could first use it. Confusing the two causes many of the hardest bugs in robotics.

**Worked example.** A controller must act at time 100 ms. A camera image was captured at 80 ms and arrived at 105 ms. A distance reading was captured at 90 ms and arrived at 96 ms. Which can the controller use? Only the distance reading. The image is older, yet it is not there yet. When engineers study the recording a day later, both are in the file, and nothing in the file prevents a training script from pairing the image with the action at 100 ms. The model would then learn from something that the robot will never have. This is the leakage problem of Chapter 72, on a scale of milliseconds. The rule for building training pairs is: *use the newest measurement that had arrived by the time of the action.*

For this to be possible, all devices need the same clock. That is done with a clock-synchronization protocol over the network (**PTP**, the Precision Time Protocol) or with an electrical signal that triggers several sensors at once. Every message carries both times.

### Practice: where was the robot when the picture was taken?

A cart drives east at 1 m/s. At the moment of capture its centre is at $(2,1)$ in the map. The camera sits 0.2 m ahead of the centre and looks east. It reports a fixed marker 0.8 m ahead of the camera and 0.3 m to the left. The message arrives 100 ms later. Where is the marker?

The axes of the cart match those of the map, so there is no rotation. The camera was at $(2.2,1)$. The marker is at $(2.2+0.8,\ 1+0.3)=(3.0,1.3)$.

The tempting mistake is to use the cart's position at arrival. By then it has moved by 1 m/s times 0.1 s, which is 0.1 m, and the marker lands at $(3.1,1.3)$. The marker did not move. We attached an old picture to a new position. At 1 m/s the error is 10 cm. In a car at 30 m/s the same bug gives 3 m.

Now turn the cart so that it faces north, at the same place. Forward is north, and left is west. In total the marker is 1.0 m forward and 0.3 m left, so it is at $(2-0.3,\ 1+1.0)=(1.7,2.0)$.

```python
from fractions import Fraction

forward = Fraction("0.2") + Fraction("0.8")
left = Fraction("0.3")
assert (2 + forward, 1 + left) == (3, Fraction("1.3"))
assert (2 + Fraction("0.1") + forward, 1 + left) == (Fraction("3.1"), Fraction("1.3"))
assert (2 - left, 1 + forward) == (Fraction("1.7"), 2)
```

Three habits follow. Keep a short history of the robot's own positions, so that the position at any capture time can be looked up. Watch the **observation age**, the time since capture of the newest input, while the robot runs, and slow down when it grows. And when the action will only take effect after a known delay, predict the state forward to that moment and decide for *that* state. This last step is called **latency compensation**, and it is the standard answer to the interview question "how do you handle 100 ms of actuation delay?".

*Likely follow-up: "The inputs come at 200 Hz, 30 Hz and 10 Hz. How does one network read them?"* Do not simply repeat the slow ones and hope. Give the network the newest value of each sensor together with its age, or a short time window of the fast sensors summarized by a small encoder. Train with the same delays, and with some inputs missing, so that the network has seen such cases.

## Feedback control from the beginning

### The idea, and the simplest controller

You want a car to drive at 20 m/s. One way is to compute the right gas pedal position in advance. This is **open-loop** control. It fails as soon as the road goes uphill, because nothing looks at the actual speed. The other way measures the speed, compares it with the target and corrects. This is **feedback** or **closed-loop** control. The difference between target and measurement is the **error**, written $e$. The value that we may choose, here the acceleration produced by the engine, is the **control input**, written $u$.

The most used controller in industry builds $u$ from three simple parts and is named after them: **PID**, for proportional, integral, derivative:

```math
u(t)=k_p\thinspace e(t)+k_i\int_0^t e(s)\thinspace ds+k_d\thinspace\frac{de}{dt}(t).
```

The three numbers $k_p$, $k_i$ and $k_d$ are the **gains**. The first term looks at the error now, the second at all past error, the third at where the error is heading. We add them one at a time and watch what each repairs.

**P: push in proportion to the error.** Our car loses speed through air drag. Model it as $\dot v=u-0.1v$, where $v$ is the speed and the dot means "rate of change". Use $u=k_p(20-v)$ with $k_p=0.4$. At the start the error is 20 and the push is 8 m/s² (we ignore for now that no ordinary car can do this). As the speed rises, the push falls. Where does it settle? It settles where the speed no longer changes, so set $\dot v=0$:

```math
0.4\thinspace(20-v)-0.1v=0\quad\Rightarrow\quad 8=0.5v\quad\Rightarrow\quad v=16 .
```

The car stops accelerating at 16 m/s and never reaches 20. This is not a programming mistake. To hold a speed against drag, the engine must push all the time, and a proportional controller pushes only if there is an error. It *needs* an error to work. This lasting gap is called the **steady-state error**. A larger gain makes it smaller, with $k_p=1.9$ the car settles at 19 m/s, but never zero, and large gains bring other trouble, as we shall see.

**I: remember the past error.** Add the running sum of the error. As long as the car is too slow, the sum grows, and so does the push. The sum stops changing only when the error is zero. So if the system settles at all, it settles at zero error, and the sum has then found by itself the push needed against drag, wind or a hill. That is the whole purpose of the integral term.

**D: brake before you arrive.** A speed is easy, because drag slows the car by itself. Now control a *position*: a cart on a rail with $\ddot x=u$ (two dots: acceleration), target $x=0$. With P alone, $u=-k_px$, this is a spring. The cart is pulled to the target, arrives at full speed, overshoots, is pulled back, and swings forever. We need something like friction. A term proportional to the speed gives it: $u=-k_px-k_dv$. How much? The equation $\ddot x+k_d\dot x+k_px=0$ has solutions $e^{rt}$ with $r^2+k_dr+k_p=0$. By the quadratic formula there is no swinging when $k_d^2\ge4k_p$, that is, when $k_d\ge2\sqrt{k_p}$. With $k_p=4$ that means $k_d\ge4$. The smallest such value is called **critical damping**: the fastest approach without overshoot from rest.

**Computing it.** A computer cannot integrate, but it can add. With a step of $\Delta t$ seconds the integral becomes a running sum of $e\cdot\Delta t$, and the derivative becomes the last change divided by $\Delta t$.

**Worked example.** Target 20, measured speed 10, $\Delta t=0.5$ s, $k_p=0.4$, $k_i=0.05$, no D term, sum still zero. The error is 10. The sum becomes $10\cdot0.5=5$. The command is $0.4\cdot10+0.05\cdot5=4.25$.

### What goes wrong in practice

**Windup.** A real motor has a limit. Suppose that the car can accelerate at no more than 2.5 m/s². At the start the controller asks for 8 and gets 2.5. The car speeds up slowly, and during all this time the sum keeps growing. When the target speed is reached, the sum is huge and keeps pushing. The car goes far past 20 m/s and must stay above it long enough for the negative errors to eat up the sum. This is **integral windup**, and "name one way to handle it" is a reported interview question. The simplest remedy is to stop adding to the sum while the command is at its limit and the error would push it further. This is called conditional integration or clamping. Another is to reduce the sum in proportion to the difference between the requested and the delivered command (back-calculation).

**Noise.** The derivative divides a small change by a small time step. If the sensor noise is 0.1 and $\Delta t$ is 0.01 s, the computed derivative jumps by about 10. So the measurement is smoothed before the derivative is taken, at the price of some delay.

**Derivative kick.** If the target jumps, the error jumps, and its derivative is enormous for one step. The remedy is to take the derivative of the *measurement* instead of the error. The target does not appear in it, so nothing kicks.

**Tuning.** Start with $k_p$ alone and raise it until the response is fast and just begins to swing. Add $k_d$ to calm the swinging. Add a small $k_i$ if a lasting error remains. Change one gain at a time and look at a plot of target and measurement. If a rough model of the machine exists, compute the gains from it first, as we did with $2\sqrt{k_p}$, and only fine-tune by hand.

### Laboratory: a PID speed controller

The car has drag as above. After 60 seconds a hill begins that takes away 0.4 m/s². The last two controllers have an engine limit of 2.5 m/s².

```python
import numpy as np

# Lab 94.E: speed control. Car: dv/dt = u - 0.1 v - hill, with |u| <= u_max (m/s^2).
class PID:
    def __init__(self, kp, ki, kd, dt, limit=np.inf, anti_windup=True):
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
        self.limit, self.anti_windup = limit, anti_windup
        self.integral, self.previous = 0.0, None

    def step(self, target, measured):
        error = target - measured
        # Derivative of the measurement, not of the error: a jump of the target gives no kick.
        rate = 0.0 if self.previous is None else (measured - self.previous)/self.dt
        self.previous = measured
        candidate = self.integral + error*self.dt
        raw = self.kp*error + self.ki*candidate - self.kd*rate
        u = float(np.clip(raw, -self.limit, self.limit))
        pushing_further = raw != u and np.sign(raw) == np.sign(error)
        if not (self.anti_windup and pushing_further):
            self.integral = candidate             # freeze the sum while the motor is at its limit
        return u

def r94e_drive(controller, seconds=120.0, target=20.0, hill=0.0, hill_from=60.0):
    v, speeds = 0.0, []
    for i in range(int(seconds/controller.dt)):
        slope = hill if i*controller.dt >= hill_from else 0.0
        v += (controller.step(target, v) - 0.1*v - slope)*controller.dt
        speeds.append(v)
    return np.array(speeds)

r94e_dt = 0.01
for r94e_name, r94e_c in (
        ("P,  kp = 0.4", PID(0.4, 0.0, 0.0, r94e_dt)),
        ("P,  kp = 1.9", PID(1.9, 0.0, 0.0, r94e_dt)),
        ("PI, kp = 0.4, ki = 0.05", PID(0.4, 0.05, 0.0, r94e_dt)),
        ("PI, limit 2.5, no anti-windup", PID(0.4, 0.05, 0.0, r94e_dt, 2.5, False)),
        ("PI, limit 2.5, anti-windup", PID(0.4, 0.05, 0.0, r94e_dt, 2.5, True))):
    r94e_v = r94e_drive(r94e_c, hill=0.4)
    print(f"{r94e_name:30s} speed at 60 s {r94e_v[5999]:6.2f}, at 120 s (hill) {r94e_v[-1]:6.2f}, "
          f"highest {r94e_v.max():6.2f} m/s")
```

**What it shows.** With P alone, the car settles at 16.00 m/s, exactly as computed, and falls to 15.20 on the hill. A larger gain gives 19.00 and 18.80. With the integral term, it reaches 20.00 and returns to 20.00 on the hill. With the engine limit and no protection, it shoots up to 23.96 m/s. Freezing the sum removes the overshoot, with a highest speed of 20.00.

*Likely follow-up: "Your line-following robot swings from side to side. Fix it."* First find out why, because there are several causes with different repairs. The gain may be too high, or the damping too low: lower $k_p$ or raise $k_d$. There may be delay between camera and wheels: measure it, because delay causes swinging even with gains that were fine before (next section). The robot may look at the line directly under itself: look further ahead. The motor may have a dead zone, so that small commands do nothing, and the integral term then hunts back and forth. Record target, measurement and command with timestamps, and plot them before changing any number.

## What delay does to a control loop

### Why a late correction can be worse than none

Imagine a shower where hot water needs ten seconds to reach you. You feel cold and turn the tap to hot. Nothing happens, so you turn further. Then scalding water arrives, you turn to cold, too far again, and so on. Your corrections are sensible. They are only late, and a late correction arrives when the situation has already reversed.

This can be made exact. Any swinging motion is built from sine waves. Take one wave with **angular frequency** $\omega$, in radians per second; one full swing of $2\pi$ radians takes $2\pi/\omega$ seconds. If it is delayed by $\tau$ seconds, it does not get smaller. It lags behind by the angle $\omega\tau$, called the **phase**. A delay of 0.1 s on a slow wave with $\omega=1$ is a lag of 0.1 radians (6 degrees), which is harmless. On a fast wave with $\omega=20$ it is 2 radians (115 degrees), and the correction has almost reversed. So the same delay hurts fast loops much more than slow ones.

### The delay margin

Now follow a sine wave once around the loop, for the cart $\ddot x=u$ with $u=-k_px-k_dv$. The question is whether the wave comes back larger or smaller, and whether it comes back in step with itself. If it returns with the same size and in step, it feeds itself and swings forever. That is the edge of instability.

*Size.* To go from acceleration to position, a wave is integrated twice. Each integration divides its size by $\omega$. The controller adds two waves, $k_px$ and $k_dv$. The second has size $k_d\omega$ and is a quarter turn ahead of the first, so the two add like the sides of a right triangle: the size is $\sqrt{k_p^2+k_d^2\omega^2}$. Once around the loop, the wave is multiplied by

```math
\frac{\sqrt{k_p^2+k_d^2\omega^2}}{\omega^2}.
```

This is 1 at one particular frequency, the **crossover frequency** $\omega_c$. Squaring gives $\omega_c^4=k_p^2+k_d^2\omega_c^2$.

*Phase.* Integrating twice turns the wave by half a turn. The minus sign in $u$ turns it by another half. Together that is a full turn, exactly in step, which is why P alone swings forever. What saves us is the $k_dv$ part, which pulls the wave *ahead* by the angle $\phi_m=\arctan(k_d\omega_c/k_p)$. This lead is the **phase margin**, the distance from the edge.

*Delay.* A delay takes $\omega_c\tau$ away from this lead. The lead is used up when $\omega_c\tau=\phi_m$. So the largest delay that the loop survives, its **delay margin**, is

```math
\tau^\ast=\frac{\phi_m}{\omega_c}.
```

**Worked example.** Take $k_p=4$ and $k_d=3$. Write $z=\omega_c^2$. Then $z^2=16+9z$, so $z=(9+\sqrt{81+64})/2=10.52$ and $\omega_c=3.244$ rad/s. The lead is $\arctan(3\cdot3.244/4)=67.7$ degrees, which is 1.181 radians. The delay margin is $1.181/3.244=0.364$ seconds.

(The argument compares only the wave at the crossover frequency. The Nyquist criterion from control theory makes it a proof for loops like this one, where the open loop is not unstable by itself and the loop gain falls through 1 only once.)

**A slow controller also delays.** A digital controller that computes every $T$ seconds and holds its command in between uses a command that is, on average, $T/2$ old. So a policy that runs at 5 Hz ($T=0.2$ s) and needs 200 ms to compute acts with an effective delay of about $0.2+0.1=0.3$ seconds. That is most of the 0.364 seconds that this loop can stand.

### Laboratory: finding the edge

The program simulates the cart with a growing delay and compares how large the swings are late in the run with how large they were early. A ratio below 1 means that they die out. Above 1 they grow.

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

**What it shows.** With 0.34 s of delay the swings shrink (ratio 0.0626). With 0.38 s they grow (ratio 5.3). The predicted edge of 0.364 s lies between the two. A controller at 5 Hz with 0.20 s of computing behaves almost like a continuous one with 0.30 s of delay: $`7.76\times10^{-5}`$ against $`1.02\times10^{-4}`$. The half-period rule works.

Three design rules follow. A fast loop tolerates little delay, so nothing slow belongs inside it. A slow learned policy should give targets to a fast controller instead of closing the fast loop itself. And a loop must survive its *worst* delay, not its average delay, which is why robot software fixes input sizes, reserves memory in advance and limits the running time of every step. Chapter 156 shows how this is measured and scheduled.

## Following a path

### A simple model of a car

A car cannot move sideways. To know what steering does, replace the two front wheels by one in the middle and the two rear wheels by one in the middle. This is the **bicycle model**. Let $L$ be the **wheelbase**, the distance between the axles, and $\delta$ the steering angle. Draw a line through the rear axle and another through the front wheel's axle. They meet at the point around which the car turns. The rear axle, the front wheel and this point form a right triangle with one side $L$, one side $R$ (the turning radius) and the angle $\delta$ at the turning point. So $\tan\delta=L/R$.

A car with speed $v$ on a circle of radius $R$ turns at $v/R$ radians per second. With the position $(x,y)$ of the rear axle and the heading $\theta$ (the direction in which the car points), the complete model is

```math
\dot x=v\cos\theta,\qquad \dot y=v\sin\theta,\qquad \dot\theta=\frac{v}{L}\tan\delta .
```

**Worked example.** With $L=2.7$ m and $\delta=0.1$ rad, about 6 degrees, $R=2.7/0.1003=26.9$ m. At 10 m/s the car turns by $10/26.9=0.37$ radians per second.

The model ignores tyre slip. That is acceptable at low speed and gentle curves. Hard manoeuvres need a **dynamic** model with tyre forces. In a real car with two front wheels, the inner wheel must turn a little more than the outer one, because its circle is smaller. The linkage that does this is called Ackermann steering.

### How far from the path am I?

The signed sideways distance to the path is the **cross-track error**. "Write a function for the cross-track error between two waypoints" is a collected interview question. Let the waypoints be $A$ and $B$ and the car's position $P$. Put $d=B-A$ and $q=P-A$. Then

```math
e=\frac{d_xq_y-d_yq_x}{\Vert d\Vert}.
```

The numerator is the area of the parallelogram spanned by $d$ and $q$. Area divided by base is height, and the height is the distance we want. The sign is positive when $P$ is to the left of the direction of travel.

**Worked example.** $A=(0,0)$, $B=(4,3)$, $P=(2,3)$. The numerator is $4\cdot3-3\cdot2=6$ and the length is 5, so $e=1.2$ m to the left. How far along the segment are we? Project: $(4\cdot2+3\cdot3)/25=0.68$, so 68% of the way. When this number passes 1, switch to the next pair of waypoints. Forgetting that switch, and dividing by zero when $A=B$, are the two mistakes that the interviewer looks for.

### Two classical steering laws

**Pure pursuit** does what you do on a bicycle: look at a point on the path some distance ahead, and steer along the circle that leads there. Let the point be $a$ metres ahead and $b$ metres to the left, seen from the car. A circle that starts in the driving direction has its centre at $(0,R)$. The point lies on it if $a^2+(b-R)^2=R^2$. Multiply out: $a^2+b^2=2bR$. With $\ell^2=a^2+b^2$, the square of the distance to the point,

```math
\frac1R=\frac{2b}{\ell^2},\qquad \delta=\arctan\frac{L}{R}.
```

**Worked example.** The point is 8 m ahead and 1 m to the left. Then $\ell^2=65$ and $1/R=2/65=0.031$, so $R=32.5$ m and $\delta=\arctan(2.7/32.5)=0.083$ rad, or 4.7 degrees. Passengers feel the sideways acceleration $v^2/R$: at 10 m/s that is $100/32.5=3.1$ m/s², already a firm turn. This is why speed and path must be planned together.

The only setting is the look-ahead distance. If it is short, the car follows closely but reacts nervously. If it is long, the car is smooth but cuts corners. It is usually made longer at higher speed.

**The Stanley controller**, named after the car that won a desert race for driverless cars in 2005, adds two corrections: turn to match the direction of the path, and turn towards the path by an angle that grows with the cross-track error, $\arctan(ke/v)$ with a gain $k$. Dividing by the speed makes the correction gentler when driving fast. The error is measured at the front axle.

### Laboratory: a lane change with two steering laws

```python
# Lab 94.F: a kinematic bicycle model follows a lane change with two steering laws.
R94F_L, R94F_V, R94F_DT = 2.7, 10.0, 0.01                    # wheelbase (m), speed (m/s), time step (s)
r94f_xs = np.arange(0, 160, 0.1)
r94f_ys = 3.5/(1 + np.exp(-(r94f_xs - 50)/5))               # shift by one lane (3.5 m) around x = 50 m
r94f_path = np.c_[r94f_xs, r94f_ys]
r94f_heading = np.arctan2(np.gradient(r94f_ys), np.gradient(r94f_xs))

def r94f_nearest(p):
    """Index of the nearest path point and the signed cross-track error (positive: left of the path)."""
    i = int(np.argmin(((r94f_path - p)**2).sum(1)))
    dx, dy = p - r94f_path[i]
    return i, np.cos(r94f_heading[i])*dy - np.sin(r94f_heading[i])*dx

def r94f_pure_pursuit(x, y, th, lookahead):
    i, _ = r94f_nearest((x, y))
    d = np.hypot(r94f_xs[i:] - x, r94f_ys[i:] - y)
    j = i + int(np.argmax(d >= lookahead))                  # first point at the look-ahead distance
    dx, dy = r94f_path[j] - (x, y)
    left = -np.sin(th)*dx + np.cos(th)*dy                   # sideways offset in the vehicle frame
    return np.arctan(R94F_L*2*left/(dx**2 + dy**2))

def r94f_stanley(x, y, th, gain):
    i, e = r94f_nearest((x + R94F_L*np.cos(th), y + R94F_L*np.sin(th)))   # measured at the front axle
    return r94f_heading[i] - th - np.arctan(gain*e/R94F_V)

def r94f_run(law, setting, delay=0.0):
    x, y, th = 0.0, 0.0, 0.0
    queue, errors, steers = [0.0]*int(round(delay/R94F_DT)), [], []
    while x < 120:
        queue.append(float(np.clip(law(x, y, th, setting), -0.6, 0.6)))
        steer = queue.pop(0)
        x += R94F_V*np.cos(th)*R94F_DT; y += R94F_V*np.sin(th)*R94F_DT
        th += R94F_V*np.tan(steer)/R94F_L*R94F_DT
        errors.append(abs(r94f_nearest((x, y))[1])); steers.append(steer)
    return max(errors), errors[-1], np.sum(np.abs(np.diff(steers)))

for r94f_name, r94f_law, r94f_set, r94f_delay in (
        ("pure pursuit, 4 m", r94f_pure_pursuit, 4, 0.0), ("pure pursuit, 8 m", r94f_pure_pursuit, 8, 0.0),
        ("pure pursuit, 20 m", r94f_pure_pursuit, 20, 0.0), ("Stanley, gain 2", r94f_stanley, 2, 0.0),
        ("pure pursuit, 4 m, 0.3 s late", r94f_pure_pursuit, 4, 0.3), ("pure pursuit, 8 m, 0.3 s late", r94f_pure_pursuit, 8, 0.3),
        ("pure pursuit, 20 m, 0.3 s late", r94f_pure_pursuit, 20, 0.3)):
    r94f_worst, r94f_last, r94f_turn = r94f_run(r94f_law, r94f_set, r94f_delay)
    print(f"{r94f_name:31s} largest error {r94f_worst:5.2f} m, error at the end {r94f_last:5.2f} m, total steering movement {r94f_turn:6.2f} rad")
```

**What it shows.** Without delay, a short look-ahead of 4 m follows the lane change to within 0.03 m, 8 m gives 0.14 m, and 20 m cuts the corner by 0.54 m, with the calmest steering. With 0.3 s of delay the order changes. The short look-ahead becomes unstable: the steering goes left and right (8.17 radians in total instead of 0.14) and the car is 3.53 m off the path at the end. The longer ones stay stable. The 8 m version even has a *smaller* largest error than before, 0.06 m. That is a coincidence, not a benefit of delay: looking ahead makes the car turn too early, the delay makes it turn too late, and here the two happen to cancel. The lesson is the delay margin again. A nervous controller is a fast loop, and fast loops do not tolerate delay.

## Optimal control: LQR and MPC

### LQR: choosing the gains by stating a cost

With PID we picked gains by trial. Another approach states what we want as a cost, and lets mathematics find the gains. Suppose that the state changes linearly, $x_{t+1}=Ax_t+Bu_t$, and that we pay for being away from zero and for using effort:

```math
\sum_t\left(x_t^\top Qx_t+u_t^\top Ru_t\right).
```

This is the **linear-quadratic regulator** (LQR). The best controller turns out to be a fixed matrix times the state, $u=-Kx$. A small case shows why.

**Worked example.** Take one number as the state, $x_{t+1}=x_t+u_t$, and the cost $x^2+2u^2$ per step. Guess that the best total cost from state $x$ is $Px^2$ for some number $P$. Whatever we do now, we pay for this step and then the best cost from the next state:

```math
Px^2=\min_u\left[x^2+2u^2+P(x+u)^2\right].
```

Set the derivative with respect to $u$ to zero: $4u+2P(x+u)=0$, so $u=-\frac{P}{2+P}\thinspace x$. Put this back and simplify: $P=1+\frac{2P}{2+P}$, which gives $P^2-P-2=0$ and so $P=2$ (the other root, $-1$, is impossible for a cost). The gain is $2/(2+2)=0.5$: move half of the way in every step. If effort were free, the same calculation gives a gain of 1, and we would jump to zero at once. Chapter 30 derives the matrix version, called the Riccati equation.

Compared with PID, LQR handles several coupled variables at once and replaces three gains by a cost that says what we care about. It needs a model. In its standard form the horizon is infinite, which gives a constant $K$; a finite horizon gives gains that change over time. It has no built-in integral term, so a constant disturbance leaves a constant error unless the running sum of the error is added as an extra state. And it knows nothing about limits.

### MPC: plan, take one step, plan again

**Model-predictive control** (MPC) solves the following problem at every tick: "find the best sequence of commands for the next $N$ steps, according to my model, such that no limit is broken". It then executes only the *first* command, measures the new state, and solves again. The rest of the plan is thrown away or used as a first guess. Re-planning at each step is what makes this feedback. If the wind pushes the car, the next plan starts from where the car really is.

What can MPC take into account that PID cannot? Three things: limits (maximum steering, maximum braking, stay in the lane), the future (a curve that is coming), and several goals at once. The limits are simply written down as inequalities next to the cost, for example $-3\le u\le3$. If the model is linear, the cost quadratic and the limits linear, the problem is a **quadratic program**, which has one best value and is solved in milliseconds for small sizes. With a nonlinear model the solver may stop at a merely local optimum, and its running time varies.

The settings are the time step, the horizon and the weights. The horizon must be long enough to see what matters. A car that needs 4 seconds to stop must not plan only 2 seconds ahead. The price of a long horizon is computing time, and that is delay. Two practical matters come up as follow-ups. First, what if no solution exists, for example because an obstacle suddenly appears? Then turn the less important limits into large costs (**soft constraints**), keep the last good plan, and have an emergency brake that does not depend on the solver. Second, how do you handle a known actuation delay? Start the plan from the state *predicted* for the moment when the command takes effect.

### Laboratory: stopping in front of a wall

A vehicle is 20 m from the place where it must stop and drives towards it at 8 m/s. It can brake and accelerate at no more than 3 m/s². Braking takes at least $8^2/(2\cdot3)=10.7$ m, so there is enough room. LQR computes its command and we cut it off at the limit. MPC has the same cost, but knows the limit and knows that it must not pass the wall.

```python
from scipy.optimize import minimize, LinearConstraint

# Lab 94.G: stop at a wall. State (p, v): p is the position relative to the stopping point; the wall is at p = 0.
R94G_DT, R94G_N, R94G_AMAX = 0.1, 40, 3.0
r94g_A = np.array([[1, R94G_DT], [0, 1.0]]); r94g_B = np.array([0.5*R94G_DT**2, R94G_DT])
r94g_Q, r94g_R = np.diag([1.0, 0.0]), 0.1

# LQR: iterate the Riccati recursion until it stops changing.
r94g_P = r94g_Q.copy()
for _ in range(2000):
    r94g_K = (r94g_B @ r94g_P @ r94g_A)/(r94g_R + r94g_B @ r94g_P @ r94g_B)
    r94g_P = r94g_Q + r94g_A.T @ r94g_P @ (r94g_A - np.outer(r94g_B, r94g_K))
print("LQR gains", r94g_K.round(3))

# MPC: stack the horizon. All future states are F s0 + G u, a linear function of the N accelerations u.
r94g_F = np.vstack([np.linalg.matrix_power(r94g_A, k + 1) for k in range(R94G_N)])
r94g_G = np.zeros((2*R94G_N, R94G_N))
for k in range(R94G_N):
    for j in range(k + 1):
        r94g_G[2*k:2*k + 2, j] = np.linalg.matrix_power(r94g_A, k - j) @ r94g_B
r94g_W = np.kron(np.eye(R94G_N), r94g_Q); r94g_W[-2:, -2:] = r94g_P      # terminal cost from LQR
r94g_H = r94g_G.T @ r94g_W @ r94g_G + r94g_R*np.eye(R94G_N)

def r94g_mpc(s, guess):
    f = r94g_G.T @ r94g_W @ r94g_F @ s
    positions = LinearConstraint(r94g_G[0::2], -np.inf, 1e-6 - (r94g_F @ s)[0::2])   # p_k <= 0 (to a micrometre)
    sol = minimize(lambda u: 0.5*u @ r94g_H @ u + f @ u, guess, jac=lambda u: r94g_H @ u + f, method="SLSQP",
                   bounds=[(-R94G_AMAX, R94G_AMAX)]*R94G_N, constraints=[positions], options={"maxiter": 200})
    assert sol.success, sol.message
    return sol.x

def r94g_run(use_mpc, s=(-20.0, 8.0), steps=80):
    s, guess, track = np.array(s), np.zeros(R94G_N), []
    for _ in range(steps):
        if use_mpc:
            plan = r94g_mpc(s, guess); a = plan[0]; guess = np.r_[plan[1:], 0.0]   # use only the first command
        else:
            a = float(np.clip(-r94g_K @ s, -R94G_AMAX, R94G_AMAX))
        s = r94g_A @ s + r94g_B*a; track.append((*s, a))
    return np.array(track)

for r94g_name, r94g_flag in (("LQR with clipping", False), ("MPC", True)):
    r94g_t = r94g_run(r94g_flag)
    print(f"{r94g_name:18s} furthest position {r94g_t[:, 0].max():6.3f} m, final position {r94g_t[-1, 0]:6.3f} m, "
          f"hardest braking {r94g_t[:, 2].min():5.2f} m/s^2")
```

**What it shows.** LQR drives 12.8 m *through* the wall. At the start its formula asks for $2.789\cdot20-2.362\cdot8\approx37$ m/s² of acceleration, the cut-off turns this into 3, and the vehicle speeds up. When the formula finally asks for braking, it asks for more than the brakes can give. MPC with the same cost and the same brakes stops at the wall, because it saw in its plan that late braking would not be enough. The vehicle is simulated here with exactly the model that MPC uses. With a wrong model or a slippery road, MPC needs a margin, as the section on safety filters shows.

| | PID | LQR | MPC |
| --- | --- | --- | --- |
| Needs a model | no | yes, linear | yes |
| Several coupled variables | awkward | yes | yes |
| Respects limits | no, only cut off afterwards | no | yes |
| Looks ahead | no | only through the cost | yes |
| Work per step | a few operations | one matrix product | an optimization problem |

## Touching things: impedance control

A position controller treats contact as an error to be removed. Tell a stiff arm to go to a point 2 cm behind a table's surface. It feels an error of 2 cm that does not go away, and pushes harder and harder until something breaks.

**Impedance control** makes the hand behave like a spring with a damper:

```math
F=k\thinspace(x_{\text{target}}-x)-d\thinspace\dot x .
```

$F$ is the force that the hand applies, $k$ the chosen stiffness in newtons per metre and $d$ the damping. We no longer command a position. We command *how the hand gives way*.

**Worked example.** With $k=500$ N/m and a target 2 cm inside the table, the hand presses with $500\cdot0.02=10$ N, about the weight of a litre of water, and stays there. With $k=50{,}000$ the same target gives 1,000 N, the weight of a hundred kilograms. Plugging in a connector or wiping a table needs a low stiffness across the surface and a higher one along the directions that must be precise.

To produce the force $F$ at the hand, the motors must apply the joint torques $\tau=J^\top F$, where $J$ is the **Jacobian**, the matrix that turns joint speeds into hand speed (Chapter 154 uses the same matrix to find joint angles). Impedance control thus needs motors that can deliver a commanded torque. A robot that only accepts positions uses the reverse, **admittance control**: measure the contact force, compute how a soft spring would have moved, and command that position. In short, impedance takes motion and gives force, and admittance takes force and gives motion.

## Motion planning: finding a way through

Control follows a path. **Planning** finds one. The robot starts somewhere, the goal is somewhere else, and there are obstacles between them.

### One point instead of a whole robot

A robot has a body, and checking a body against obstacles is awkward. The standard trick is to describe the robot completely by a short list of numbers, its **configuration**. For a round cleaning robot, that is the position of its centre, two numbers. For an arm with six joints, it is six angles. The set of all possible configurations is the **configuration space**, and in it the robot is a single point. The obstacles must be translated too. For the round robot with radius 20 cm, make each obstacle 20 cm larger on all sides, and then move a point. For an arm, the translated obstacles have shapes that nobody can draw, but a program can still answer the question "does the arm touch anything in *this* configuration?". Planning algorithms need only this answer.

**Global and local planning.** A **global** planner finds the whole route on a map, ignoring things that move, and runs once or once per second. A **local** planner looks at the next few seconds and the current sensor data, follows the route roughly, and avoids the person who has just stepped in. If only the local planner runs, the robot can be trapped in a dead end, because every small step out of it first leads away from the goal. If only the global planner runs, it hits whatever is not on the map. Real robots use both.

### Search on a grid: A* and its relatives

Divide the space into cells and connect neighbouring free cells. Finding the shortest route is then the shortest-path problem of Chapter 116. **Dijkstra's algorithm** explores cells in order of their distance from the start, in all directions. **A\*** (say "A star") adds to this distance an estimate $h$ of what remains, and so explores mainly towards the goal. If $h$ never overestimates, the path is optimal. The straight-line distance never does, because no path is shorter than a straight line.

What if the robot discovers a closed door on its way? Running A* again from scratch works, and wastes effort, because most of the map has not changed. **D\*** and its simpler successor **D\* Lite** search backwards, from the goal to the robot. When the robot has moved and a cell has changed, they repair only the affected distances. "A* or D*?" is therefore a question about whether the map changes while the robot drives.

Grids fail when there are many dimensions. An arm with six joints and cells of 5 degrees has 72 cells per joint and $72^6\approx1.4\times10^{11}$ cells in total. No search can visit that.

### Planning by random sampling: PRM and RRT

The way out is to give up the grid and try random configurations.

A **probabilistic roadmap** (PRM) draws many random free configurations, connects each to its near neighbours when the straight line between them is free, and stores the resulting graph. Any later question "from here to there" is an ordinary shortest-path search in this graph. The preparation pays off if the environment stays the same and many questions come, as for an arm in a fixed cell.

A **rapidly-exploring random tree** (RRT) answers one question and prepares nothing. It grows a tree from the start and repeats four steps. Draw a random point. Find the tree's node nearest to it. Take a step of fixed length from that node towards the random point. If the step is free of collisions, add its end as a new node. In a few percent of the cases use the goal itself as the "random" point, which pulls the tree towards it.

Why does this spread so quickly? A random point lies most likely in a large unexplored region, simply because the region is large. The nearest node is then at the tree's border with this region. So the tree is pulled into the empty parts without any special rule.

**Worked example.** The tree has nodes $(0,0)$ and $(1,0)$, the step is 1, and the random point is $(4,4)$. The distances are $\sqrt{32}=5.66$ and $\sqrt{9+16}=5$, so $(1,0)$ is nearest. The direction from it is $(3,4)/5=(0.6,0.8)$. The new node is $(1.6,0.8)$.

RRT finds *some* path, usually a crooked one. **RRT\*** adds two steps. The new node chooses, among all nodes nearby, the parent that gives the shortest way from the start. Then the nearby nodes check whether going through the new node would be shorter for them, and switch if so. With growing samples the path length approaches the optimum.

What do these methods promise? RRT and PRM are **probabilistically complete**: if a path exists (with some room around it), the probability of finding it approaches 1 as the number of samples grows. This is weaker than it sounds. If no path exists, they run forever without telling you. And a narrow passage takes long, because random points rarely fall inside it.

### Laboratory: grid search against random trees

A point robot must cross a square room of 10 m by 10 m. Two walls force it to go up, then down, then up again. The shortest possible path is known here, because it must touch the corners of the walls.

```python
import heapq

# Lab 94.H: a point robot in a 10 m x 10 m room with two walls. Obstacles are already grown by the robot's radius.
R94H_BOXES = [(3.0, -1.0, 3.6, 7.0), (6.4, 3.0, 7.0, 11.0)]                  # x0, y0, x1, y1; both reach past the room edge
R94H_START, R94H_GOAL = np.array([1.0, 1.0]), np.array([9.0, 9.0])

def r94h_free(p):
    return 0 <= p[0] <= 10 and 0 <= p[1] <= 10 and not any(a < p[0] < c and b < p[1] < d for a, b, c, d in R94H_BOXES)

def r94h_clear(p, q, step=0.02):
    """Is the straight segment free? Checked at points `step` metres apart."""
    n_check = max(int(np.ceil(np.linalg.norm(q - p)/step)), 1)
    return all(r94h_free(p + (q - p)*k/n_check) for k in range(n_check + 1))

def r94h_astar(cell, moves, use_heuristic=True):
    size = int(round(10/cell)); node = lambda p: (int(round(p[0]/cell)), int(round(p[1]/cell)))
    start, goal = node(R94H_START), node(R94H_GOAL)
    h = lambda c: use_heuristic*cell*np.hypot(c[0] - goal[0], c[1] - goal[1])
    best, heap, done = {start: 0.0}, [(h(start), start)], set()
    while heap:
        _, c = heapq.heappop(heap)
        if c == goal:
            return best[c], len(done)
        if c in done:
            continue
        done.add(c)
        for dx, dy in moves:
            d = (c[0] + dx, c[1] + dy)
            if not (0 <= d[0] <= size and 0 <= d[1] <= size) or d in done:
                continue
            if not r94h_clear(cell*np.array(c), cell*np.array(d), cell/2):
                continue
            g = best[c] + cell*np.hypot(dx, dy)
            if g < best.get(d, np.inf):
                best[d] = g; heapq.heappush(heap, (g + h(d), d))
    return np.inf, len(done)

def r94h_rrt(seed, samples, star, step=0.6, goal_bias=0.05, radius=1.5):
    gen = np.random.default_rng(seed)
    pts, parent, cost = [R94H_START], [0], [0.0]
    first, reach = None, []                                   # nodes from which the goal can be reached directly
    for i in range(samples):
        q = R94H_GOAL if gen.random() < goal_bias else gen.uniform(0, 10, 2)
        arr = np.array(pts); dist = np.linalg.norm(arr - q, axis=1); near = int(np.argmin(dist))
        if dist[near] < 1e-9:
            continue
        new = arr[near] + (q - arr[near])*min(1.0, step/dist[near])
        if not r94h_clear(arr[near], new):
            continue
        best_parent, best_cost = near, cost[near] + np.linalg.norm(new - arr[near])
        around = np.flatnonzero(np.linalg.norm(arr - new, axis=1) < radius) if star else []
        for j in around:                                      # RRT*: choose the cheapest reachable parent
            c = cost[j] + np.linalg.norm(new - arr[j])
            if c < best_cost and r94h_clear(arr[j], new):
                best_parent, best_cost = int(j), c
        k = len(pts); pts.append(new); parent.append(best_parent); cost.append(best_cost)
        for j in around:                                      # RRT*: offer the new node as a parent to its neighbours
            saving = cost[j] - (best_cost + np.linalg.norm(new - arr[j]))
            if saving > 1e-9 and r94h_clear(new, arr[j]):
                parent[j] = k; stack = [j]
                while stack:                                  # the whole branch behind j becomes cheaper
                    b = stack.pop(); cost[b] -= saving
                    stack += [c for c in range(1, k + 1) if parent[c] == b]
        if np.linalg.norm(new - R94H_GOAL) < step and r94h_clear(new, R94H_GOAL):
            reach.append(k); first = first or i + 1
            if not star:
                break
    return min((cost[r] + np.linalg.norm(pts[r] - R94H_GOAL) for r in reach), default=np.inf), first

r94h_corners = [R94H_START, np.array([3.0, 7.0]), np.array([3.6, 7.0]), np.array([6.4, 3.0]), np.array([7.0, 3.0]), R94H_GOAL]
print(f"shortest possible path {sum(np.linalg.norm(b - a) for a, b in zip(r94h_corners, r94h_corners[1:])):.2f} m")
R94H_M4 = [(1, 0), (-1, 0), (0, 1), (0, -1)]; R94H_M8 = R94H_M4 + [(1, 1), (1, -1), (-1, 1), (-1, -1)]
for r94h_name, r94h_args in (("Dijkstra, 8 moves", (0.2, R94H_M8, False)), ("A*, 8 moves", (0.2, R94H_M8)), ("A*, 4 moves", (0.2, R94H_M4))):
    r94h_len, r94h_seen = r94h_astar(*r94h_args)
    print(f"{r94h_name:18s} length {r94h_len:6.2f} m, cells expanded {r94h_seen}")
r94h_plain = [r94h_rrt(s, 5000, False) for s in range(20)]
print(f"RRT, 20 seeds: first path after {np.median([f for _, f in r94h_plain]):.0f} samples (median), "
      f"length {np.mean([c for c, _ in r94h_plain]):.2f} m on average, from {min(c for c, _ in r94h_plain):.2f} to {max(c for c, _ in r94h_plain):.2f}")
for r94h_s in (500, 2000):
    r94h_star = [r94h_rrt(s, r94h_s, True)[0] for s in range(5)]
    print(f"RRT*, {r94h_s} samples, 5 seeds: lengths", np.round(sorted(r94h_star), 2))
```

**What it shows.** The best possible length is 18.73 m. Dijkstra and A* find the same path of 20.02 m, but A* looks at fewer cells (1,641 instead of 2,389). The path is longer than the optimum because a grid allows only eight directions, and with four directions it gets worse (24.00 m). RRT needs a few hundred samples, 444 in the middle case, and returns a crooked path of 26.78 m on average. RRT\* comes down to about 20.6 m after 500 samples and 19.2 m after 2,000. In this small flat room the grid is the sensible choice. With six joints, the grid is out of the question.

*Likely follow-up: "The path from RRT is ugly. What do you do?"* Shorten it: pick two random points on the path, and if the straight line between them is free, replace the piece between them. A few hundred attempts remove most detours. Then smooth it, and check the smoothed path for collisions again, because smoothing moves it.

### From a path to a trajectory

A **path** says where. A **trajectory** also says when. A path may be perfectly free and still impossible, because the robot cannot take its corner at that speed.

The simplest timing is the **trapezoid**: accelerate at the limit, cruise, brake at the limit. **Worked example.** Distance 10 m, top speed 2 m/s, acceleration limit 1 m/s². Speeding up takes 2 s and covers $\frac12\cdot1\cdot2^2=2$ m. Braking is the same. The remaining 6 m at 2 m/s take 3 s. The total is 7 s.

In a trapezoid, the acceleration jumps, and passengers feel every jump. Smooth motion uses a polynomial with enough freedom to fix position, speed and acceleration at both ends. These are six conditions, so six coefficients, a polynomial of degree five, called a **quintic**. For a sideways move by $D$ in time $T$ that starts and ends at rest, with $s=t/T$, it is

```math
y(t)=D\thinspace(10s^3-15s^4+6s^5).
```

Check: at $s=1$ the bracket is $10-15+6=1$, and its derivative $30s^2-60s^3+30s^4$ is 0 at both ends. The highest speed, in the middle, is $1.875D/T$. The highest acceleration is $5.77D/T^2$. **Worked example.** A lane change of 3.5 m in 4 s has at most $5.77\cdot3.5/16=1.26$ m/s² of sideways acceleration, which is comfortable. In 2 s it would be four times as much, 5.05 m/s², which is not.

### Lattice planning for vehicles

On a road we do not need to search everywhere. The road itself gives the direction. Describe the car by its distance $s$ along the road's centre line and its offset $d$ to the side. These are called **Frenet coordinates**. In them, every road is straight.

A **lattice planner** produces a fixed menu of manoeuvres that the car can really drive. For example, it combines five end offsets (-3.5, -1.75, 0, 1.75 and 3.5 m), three durations and four end speeds, which gives 60 candidates, each a smooth quintic. It throws out those that hit something, leave the road or demand too much acceleration, gives the rest a cost, and takes the cheapest. Ten times per second it does so again. The strengths are that the effort is fixed and known in advance, and each candidate can be shown and explained. The weakness is that a solution that is not on the menu cannot be found. Another kind of lattice is **hybrid A\***. It is A* in which each move is a short piece of real driving with a certain steering angle, and it is popular for parking.

### Deciding what to do: behaviour planning

Before a trajectory can be planned, something must decide *what* the car is trying to do: follow the car ahead, change lanes, stop at the light. The classical tool is a **finite-state machine**, a list of states and the conditions for switching between them.

| State | Do this | Leave when |
| --- | --- | --- |
| Follow the lane | keep speed and distance | red light, person at a crossing, or slow car ahead |
| Prepare a lane change | match the speed of the gap, signal | gap is free: change; gap lost: back to following |
| Change lane | drive the lane-change trajectory | arrived in the lane; or danger: return |
| Stop at the line | brake smoothly to the line | light is green *and* crossing is empty |
| Emergency | brake hard | standing still and the danger has gone |

Two details show experience. The conditions for entering and leaving a state must differ a little, for example start a lane change if the gap is above 30 m and give up only below 20 m. Otherwise noise in the measurement makes the car switch back and forth. This is called **hysteresis**. And the danger check must be possible from *every* state, which makes the number of arrows grow quickly. A **behaviour tree** avoids that. It is a tree that is read from the top at every tick, and an earlier branch has priority over later ones. "Is there danger? Then brake" stands first and is checked every time, without arrows from every other state.

A simple measure used in such conditions is the **time to collision**: the gap divided by the closing speed. With a gap of 30 m and a closing speed of 6 m/s it is 5 s. It has a blind spot. A car that follows 2 m behind another at the same speed has an infinite time to collision and is still in great danger, since the car ahead may brake. So it is used together with the **time headway**, the gap divided by one's own speed.

## Autonomous driving: the whole stack

An autonomous car runs the loop of this chapter with more of everything: more sensors, more moving objects, more speed. The classical design is a chain of modules.

**Perception** finds the cars, pedestrians and cyclists and follows them over time, finds lanes, lights and signs, and finds the car's own position on a map. Most current systems bring all cameras, lidar and radar into one common picture from above, the **bird's-eye view** (Chapter 51 shows how). The reason is that distances and sizes are honest there: in a camera image, a far car is small, and in the view from above it is as large as a near one. Object detectors know only the classes they were trained on. A sofa on the motorway belongs to none. **Occupancy networks** therefore ask a simpler question for each small cube of space: is something there, whatever it is? You need not know what it is in order not to drive into it.

**Prediction** guesses what the others will do in the next few seconds. The future is not a single path. A car in front of a junction may turn or go straight, so the output is a handful of possible trajectories, each with a probability. The prediction depends on the map, on the other road users, and on our own plan too, since others react to us. For a pedestrian at a crossing, useful inputs are the recent path, speed, body and head direction, the distance to the kerb, the traffic light, and whether others are walking.

**Planning** chooses our own trajectory. **Control** drives it.

### Measuring predictions

Let the predictor give $K$ trajectories. The **average displacement error** (ADE) of one is its mean distance to what really happened, over all time steps. The **final displacement error** (FDE) is the distance at the last step. **minADE** and **minFDE** take the best of the $K$. The **miss rate** is the share of cases in which even the best one ends too far away, for example by more than 2 m.

**Worked example.** The true path has the points $(1,0),(2,0),(3,0)$. Prediction A is $(1,0),(2,1),(3,2)$, with errors 0, 1 and 2, so ADE 1 and FDE 2. Prediction B is $(1,0.3),(2,0.3),(3,0.3)$, with ADE and FDE 0.3. So minADE is 0.3.

These numbers flatter. With minADE, a predictor may spread its guesses in all directions, and one will be close. The probabilities are ignored: if A had 95% and B 5%, a planner that trusts A is misled, and minADE does not notice. And each road user is judged alone, so two cars may be predicted to pass through each other. Add a score that uses the probabilities (for example the log-likelihood of the truth), measure joint predictions, and measure what matters in the end, whether the *planner* does better.

### A planner's cost, and what it must not do

A planner often compares candidates by a weighted sum. Suppose that a car approaches a crossing where a child may step out. Collision counts 100 times its probability, each second lost counts 1, and discomfort counts half the squared deceleration.

| Candidate | Collision probability | Seconds lost | Deceleration | Cost |
| --- | --- | --- | --- | --- |
| Keep going | 0.10 | 0 | 0 | 10.0 |
| Slow down | 0.01 | 2 | 1 m/s² | $1+2+0.5=3.5$ |
| Stop | 0.001 | 4 | 3 m/s² | $0.1+4+4.5=8.6$ |

The cheapest is "slow down", which accepts a one-percent chance of hitting a child in order to save two seconds. The arithmetic is right and the decision is terrible. Raising the weight helps in this example, but the same trade reappears somewhere else. The better design has two stages: first remove every candidate above a strict risk limit, here say 0.2%, and only then compare costs among the rest. Then "stop" is the only one left. The same principle appeared at the beginning: limits are not costs.

### Modular or end-to-end?

In the modular chain each step can be inspected, tested and replaced. Its weakness is the interfaces. If perception passes on only boxes, then the fact that a pedestrian is looking at a phone never reaches the planner. Errors also accumulate from step to step.

An **end-to-end** model goes from sensors to trajectory in one trained network. It can use everything and it optimizes what we finally want. In return it needs very much data, it is hard to find out why it did something, and hard to prove anything about it. A common middle way, of which UniAD (2023) is a published example, trains one network jointly but keeps the intermediate outputs: detected objects, map, predicted paths. They serve as additional training signals, and they can be watched and checked by a separate safety layer. End-to-end becomes attractive when there are large and varied demonstrations, a wide family of tasks, enough onboard computing, and an independent safety layer.

### How much automation?

The SAE levels describe who is responsible.

| Level | Meaning | The human |
| --- | --- | --- |
| 0 | warnings only, or a momentary intervention | drives |
| 1 | steering *or* speed is supported | drives |
| 2 | steering *and* speed are supported | must watch all the time |
| 3 | the car drives under certain conditions | may look away, must take over on request |
| 4 | the car drives, and stops safely by itself if needed, within a defined area | not needed inside that area |
| 5 | drives everywhere and always | not needed |

The large step is from 2 to 3, where responsibility for watching the road moves from the human to the machine. The phrase "within a defined area" at level 4 has a name, the **operational design domain** (ODD): the roads, speeds, weather and times of day for which the system was built and tested. The system must notice when it leaves the domain, and then hand over or perform a **minimal-risk manoeuvre**, such as stopping at the side of the road.

## Learned policies

A **policy** is a function from what the robot senses to what it does. Picking up a sock from a pile is hard to program by hand: nobody can write down the shape of a pile. It is easy to show. So we record a human who steers the robot by remote control (**teleoperation**) and train a network to do the same.

### Behaviour cloning and its weak point

**Behaviour cloning** is ordinary supervised learning: input the observation, output the human's action. It is the first thing to try. It is simple, stable, and works with little data for narrow tasks.

Its weak point is what happens after a small mistake. The human demonstrations show the hand moving *well*. If the learned policy drifts 3 cm to the side, it is in a situation that no demonstration contains. There it is likely to make another mistake, which takes it further away. This is called **covariate shift**: the inputs at run time come from a different distribution than the training inputs, and it is the policy itself that causes the difference.

How bad is it? Suppose that in familiar situations the policy errs with probability $\varepsilon$ per step, and that after its first error it never recovers. If the first error comes at step $t$ of $T$, about $T-t$ steps are lost. Adding up over all steps gives about $\varepsilon\cdot(T-1+T-2+\dots)\approx\varepsilon T^2/2$. The damage grows with the *square* of the length. With $\varepsilon=0.01$ and $T=50$ that is 12.5 bad steps out of 50. An ordinary classifier with the same error rate would make $0.01\cdot50=0.5$ mistakes. Chapter 30 gives the careful version.

The cure is to have data about recovery. **DAgger** (dataset aggregation) lets the *learned* policy run, asks the expert what should have been done in the states that it reached, adds these to the data, and trains again. On real robots, the practical form is **intervention data**: a person watches, takes over when the robot is about to fail, and the corrections are recorded. A cheaper trick is to disturb the robot slightly during the demonstrations, so that the human shows how to come back.

One warning goes with intervention data. It is collected exactly where the policy fails, so it is not a fair sample of the task. If it dominates the training set, the policy learns that everything is an emergency. Mix it with normal data in a controlled proportion.

### Why the average of two good actions can be a bad one

A chair stands in the way. Half of the demonstrators pass it on the left, half on the right. What does a network trained with squared error learn?

Write left as $-1$ and right as $+1$. For a prediction $a$ the expected squared error is $\frac12(a+1)^2+\frac12(a-1)^2=a^2+1$. It is smallest at $a=0$: straight into the chair. Squared error always leads to the mean, and here the mean is the one action that nobody demonstrated. Actions with several separate good answers are called **multimodal**.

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

**What it shows.** The regression steers by 0.02 on average, practically straight on, and hits the obstacle every time. The second model divides the steering range into bins and predicts which bin, as in classification. It chooses a side and never collides.

There are several ways to represent such choices. **Discretized actions** use bins for each action number. With 256 bins over a range of 180 degrees, one bin is 0.7 degrees wide, so rounding costs at most 0.35 degrees. For seven joints one cannot make one class per combination, since $256^7$ is about $7\times10^{16}$. The numbers are therefore predicted one after another, like words in a sentence. A **mixture density** network outputs several bell curves with weights. A **diffusion policy** starts from random numbers and turns them into an action step by step, as image generators do (Chapter 24). It can represent complicated sets of good actions, and is trained stably. Its price is time: at 10 ms per step, 100 steps take a full second, and 10 steps take 100 ms. That is why shorter samplers, flow matching and distilled one- or few-step versions matter for robots more than for images.

*Likely follow-up: "Squared error or diffusion?"* If there is essentially one right action in each situation, squared error is fast and good enough. If several distinct actions are right, use something that can choose. Look at the data: collect the actions recorded in very similar situations and see whether they form one group or several. Often the history helps as well. Once the robot has begun to pass on the left, the choice is no longer open.

### Action chunks

Instead of one action, predict the next second of actions in one go, for example 50 actions at 50 Hz. This is **action chunking**. It helps in three ways. The policy makes fewer decisions, 1 instead of 50, so there are fewer chances to drift. It commits to a plan, instead of hesitating between left and right at every step. And it can be slower than the controller that plays its actions.

The price is that inside a chunk the robot is blind. If the cup is pushed, the old plan continues. So we usually play only the first part of a chunk and then compute a new one (**receding horizon**, the idea of MPC). Or we compute a new chunk at every step and average all predictions made for the same moment, which is called **temporal ensembling**.

**Worked example of the timing.** A chunk covers 1 s at 50 Hz. The model needs 200 ms. When the chunk arrives, 200 ms have passed since the picture was taken, so its first 10 actions belong to the past and must be skipped. Playing them anyway makes the robot jump backwards. At least one new chunk must arrive before the old one runs out: a chunk of 1 s survives a worst-case delay of 1 s and no more.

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

**What it shows.** Playing each chunk to its end gives jumps where one chunk meets the next. Averaging overlapping chunks reduces the tracking error from 0.13 to 0.03 and the jerkiness by a factor of three. The comparison is not fully fair, and it is good to say so: ensembling calls the model at every step, twenty times as often. A fair test would use the same number of calls for both, for example by always playing the newest prediction without averaging. Also, the target here does not react to the actions, unlike a real world.

### Other choices in the output

*Absolute or relative?* "Move 2 cm to the left" is the same action everywhere on the table and transfers well between places, but small errors add up. "Go to $x=0.40$" does not drift, but depends on exact calibration.

*Hand or joints?* Commanding the position of the hand lets robots with different arms share data, and needs inverse kinematics (Chapter 154) to find the joint angles. Commanding joints avoids that step and ties the data to one robot. For very fast tasks some systems command joint torques directly from learned policies, but these are small, fast networks, usually trained in simulation. "Pixels to torque" with one huge model runs into the clock problem of the first section.

*Learned action vocabulary.* A **vector-quantized** chunk replaces a short piece of motion by the index of the closest entry in a learned list of typical motions. A language-model-like network can then predict motion as if it were text. The error of rounding to the nearest entry must be small enough for the task, which has to be measured.

*Memory.* A single picture does not show speed, nor what was in the drawer that is now closed. Give the policy a short history. More history is not automatically better. The policy may learn to simply repeat its own last action, because in demonstrations that is nearly always right.

### Vision-language-action models

Robot data is scarce, and pictures with text are plentiful. A **vision-language-action model** (VLA) starts from a large network that already understands pictures and sentences, and trains it further to output actions. RT-2, OpenVLA and π0 are well-known published examples, and the Open X-Embodiment collection pools data from many robots for this purpose.

The input is the camera pictures, the instruction, and the joint positions. The output is either action tokens, produced like words, or a chunk of numbers from a small extra network (a diffusion or flow **action head**). To train on several kinds of robot, the actions are brought to a common scale, and the network is told which robot it is driving (**embodiment conditioning**). Parts that differ between robots can have their own small output layers.

What is gained is meaning: the model can follow "pick up the dinosaur" although no robot demonstration contained one, because the picture-text training did. What is not gained is touch. Knowing the word "sponge" does not tell how hard to press it. That needs robot data.

*How much to retrain?* If the large network stays frozen and only the action head learns, training is cheap and the general knowledge stays, but fine spatial details may be missing from its features. If everything is trained on narrow robot data, the fit is better, and the model may forget what it knew, which is called **catastrophic forgetting**. Between the two lie small trainable adapters, low learning rates, and mixing the original picture-text data into the training. Test the general abilities again afterwards.

*What limits scaling?* Larger networks alone do not help if the data is narrow. What is missing are hours on real robots, varied places, varied objects and tasks, varied robots, and reliable labels of success. Text can be downloaded. Physical experience must be made, in real time, with machines that break.

### One policy for many tasks

A shared policy that receives the task as a sentence lets rare tasks profit from common ones. But if 90% of the data is "pick and place" and 1% is "open a drawer", the average loss says almost nothing about drawers. Balance the sampling, and report the success of each task separately. Tasks can also disturb each other (**negative transfer**). Then separate adapters or a mixture of experts can help, provided that the extra routing does not make the timing on the robot unpredictable.

An alternative is a **skill library**: "grasp", "open drawer", "move to" are separate trained or programmed skills, and a planner calls them with parameters. This is easier to test and less flexible.

*Likely follow-up: "Could the robot look up a similar demonstration instead?"* Yes, **retrieval** can help with rare tasks without new training. Similar must mean similar in task, geometry *and* robot. Two kitchens may look alike, while the shelf in one is 10 cm lower. Use the retrieved motion as a suggestion to the closed-loop policy, and never replay it blindly.

### Fusing vision, language and touch

The streams differ in kind. A sentence is given once. Images arrive at 30 Hz with a million numbers each. Force arrives at 500 Hz with six numbers. Putting the raw numbers into one long vector drowns the force in pixels. So each stream has its own encoder: a vision network, a text encoder, and a small network over the last 100 ms of force. The results are aligned by capture time and combined by attention. For long videos, a first network summarizes short clips and a second works on the summaries, so that the sequence stays short.

Does the policy really use the force? Do not assume it, test it. Take a task that *requires* touch, such as inserting a plug, and compare the intact policy with one whose force signal is removed, delayed by 50, 100 and 200 ms, or replaced by that of another trial. If the results do not change, several explanations remain: the task can be solved by sight, the number of trials is too small, or the sensor is ignored. So include a control task in which touch is known to be needed. If a certain *shift* of the signal improves the results, suspect the timestamps.

## Simulation

A simulated robot can fall ten thousand times without costing anything. Simulators that run on graphics processors execute thousands of copies in parallel, which makes **reinforcement learning** practical: the robot tries, gets a reward, and improves (Chapter 30). Walking robots are largely trained this way.

### The gap to reality

A policy trained in simulation has learned the simulator, including its mistakes. The real floor has other friction, the real camera has noise, the real motor reacts later. This difference is the **sim-to-real gap**. There are four standard answers, which are often combined.

**System identification** measures the real robot (masses, friction, delays) and sets the simulator accordingly. **Domain randomization** does the opposite: it varies friction, masses, light, textures and delays from one episode to the next, so that the policy must cope with a whole range, and reality is hopefully inside it. Too narrow a range misses reality. Too wide a range produces a policy that is careful everywhere and good nowhere. **Residual learning** keeps a classical controller and learns only a correction on top. **Fine-tuning** on a little real data closes what remains.

*Likely follow-up: "Why not train only in simulation?"* Because the policy will exploit whatever is wrong in the simulator, and because contact, soft objects and wear are simulated poorly. Simulation is for quantity, for dangerous situations and for repeatable tests. Reality decides.

### Replaying a drive is not the same as driving

For cars there is a tempting shortcut: take a recorded drive and run the new software on it. This is **log replay** or **open-loop** testing. It is useful for perception. For planning it has a hole. The recording shows what others did when *our car did what it did then*. If the new software brakes earlier, the recorded car behind us does not react and drives through us.

**Closed-loop** simulation lets the other road users react and moves our car as commanded. Then the camera pictures must be made anew, because the car is now where no recording was made. **Neural simulation** rebuilds the recorded scene in 3D and renders it from the new position (Chapter 51 explains the methods). It works well near the recorded path and worse far away from it.

### World models

A **world model** is a network that predicts what will happen next if a certain action is taken, as pictures or as compact internal states. It can serve as a simulator that was learned instead of programmed. It can also be used for planning: imagine several action sequences, take the best, execute its first step, and start again, as in MPC. Errors grow with every imagined step, so horizons are kept short, and its predictions must be checked against reality. A planner searches for the best imagined result, and will find places where the model is wrongly optimistic. Chapters 152 and 157 go into detail.

### Reinforcement learning on real robots

This is slow, wears out the machine and is dangerous without limits. So it is used mostly in simulation, or **offline** on recorded data, with methods that distrust actions the data does not contain (Chapter 30), or online in a fenced setting with the safety layer switched on. Two practical problems dominate. The first is reward: how does the robot know that it succeeded? A learned success detector is a classifier that makes mistakes, and a policy trained against it will find those mistakes. Check a sample by hand. The second is that "reward only at the end" gives almost no signal. Partial rewards, such as "the hand came closer", help the learning and can teach the wrong thing, such as hovering near the object forever.

When no more human demonstrations can be had, improvement can still come from the robot's own successful attempts, from simulation, from offline learning with rewards, from predicting masked parts of recorded trajectories as a pretraining task, and from choosing to collect exactly those situations where the policy is uncertain. Which one is best depends mainly on whether success can be measured reliably.

## The fleet data engine

A fleet sees far more than it can send home. A single car with several cameras and lidars can produce terabytes per hour. Most of it is an empty road. The **data engine** is the process that decides what to keep and turns it into better models (Figure 94.1).

![Figure 94.1. A fleet data engine. Triggers on the edge select scenes; offboard models auto-label them; mined scenarios feed training, regression suites and simulation; new models are evaluated in closed loop and in shadow mode before rollout to the fleet.](../diagrams/sd-av-data-engine.svg)

**Triggers.** Small programs on the robot watch for interesting moments: a human took over, the brakes were hit hard, two models disagree, the detector was unsure, a rare class appeared, or a condition that an engineer asked for ("construction sites at night"). The robot always keeps the last minute or so in a rolling buffer. When a trigger fires, the seconds before and after are saved and uploaded. Faces and licence plates are blurred, and how long the data may be kept is limited.

**Auto-labelling.** Drawing 3D boxes by hand is slow and expensive. So a large model labels the recordings in the data centre. It has two advantages over the model in the car: it has time, and it can see the *future*. A pedestrian hidden behind a van at second 3 is visible at second 5, and the label at second 3 can be filled in from there. Humans check a sample, especially rare classes and cases where models disagree.

**Mining.** Engineers search the stored scenes for a situation ("a person crossing between parked cars"), using similarity search or conditions on the tracked objects. The results become training data for weak spots, and a fixed set of test scenes, the **regression suite**, that every new version must pass. Difficult old cases stay in this set forever. Once the policy has improved, the fleet no longer produces those failures, so they would silently vanish from recent data, and with them the skill.

**Versioning.** For every recording, store the hardware version, the calibration, the software and policy version, the place, the timestamps, the instruction and the outcome. Without these, nobody can explain later why the model became worse in March. A classic story is the one robot whose camera is mounted upside down: a monthly plot of brightness, frame rate and action statistics *per robot* finds it, and an average over the fleet does not.

### How much data is it?

10,000 robots that each send 10 megabits per second produce $10^4\cdot10^7\cdot86{,}400/8=1.08\times10^{15}$ bytes per day, which is 1.08 petabytes. A random sample of 1% is still 10.8 terabytes per day. This arithmetic, done in the first minute of an interview, shows why "upload everything" is not an answer.

### Measuring a fleet from data that was chosen

Uploaded data is chosen because it is interesting. That makes it good for training and misleading for counting.

**Worked example.** Take 1,000 segments of driving. 900 are easy, and 1% of them contain a hard braking, so 9. The other 100 are difficult, with 20%, so 20. The true rate is $29/1000=2.9$%. The trigger uploads 10% of the easy segments and all difficult ones. On average we receive 90 easy segments with 0.9 events and 100 difficult ones with 20 events. The rate among the uploads is $20.9/190=11$%. That is nearly four times the truth.

The repair is simple. Each uploaded easy segment was one of ten, so let it count ten times. The estimated number of events is $0.9\cdot10+20\cdot1=29$, and dividing by all 1,000 segments gives 2.9% again. In general, if segment $i$ was uploaded with a known probability $\pi_i$, and $y_i$ is 1 if it contains the event, the **Horvitz–Thompson estimator** is

```math
\hat\mu_{\text{HT}}=\frac1N\sum_{i\in\text{uploaded}}\frac{y_i}{\pi_i}.
```

$N$ is the number of all segments, uploaded or not. Why is it right on average? Segment $i$ contributes $y_i/\pi_i$ with probability $\pi_i$, and nothing otherwise. Its expected contribution is $\pi_i\cdot y_i/\pi_i=y_i$, exactly what it would contribute if everything were uploaded.

Two conditions are needed. First, $\pi_i$ must be stored at the moment of the upload. It cannot be reconstructed after the trigger has been changed. Second, every segment must have *some* chance: $\pi_i>0$, called **positivity**. If the trigger never uploads easy segments, then events in them are invisible and no weighting brings them back. The remedy is a small random sample of *everything*, a **floor**. If a segment is selected for two reasons, use its total probability of being uploaded, not that of one reason.

A variant, the **Hájek estimator**, divides by $\sum1/\pi_i$ over the uploads instead of $N$. This sum estimates the number of segments that could have been uploaded. It is slightly biased, often less noisy, and does not need $N$.

### Laboratory: a fleet rate from triggered uploads

Two million one-minute segments each have a difficulty score, and hard braking is more likely where the score is high. The trigger uploads about 40,000 segments, only from those with a score above 0.05, and more often the higher the score. A random floor can be added.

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

**What it shows.** The true rate is 0.00477. The plain average of the uploads is about twice as high in every design (0.00868 to 0.01005). Without a floor, Horvitz–Thompson gives 0.00374: too low, because events in never-uploaded segments count as zero while these segments are still part of $N$. Hájek gives 0.00691: too high, because it describes only the segments that could be uploaded, and those are the harder ones. With a 1% floor Horvitz–Thompson gives 0.00480, with a standard deviation of 0.00065 over 20 repetitions. With a 5% floor and the same number of uploads the deviation falls to 0.00042.

### Splits that match the claim

Two frames taken 0.1 seconds apart are almost the same picture. If one is in the training set and the other in the test set, the test measures memory. So split by whole episodes at least. Beyond that, the split must match the sentence that you want to say. "It works with new objects" needs test objects that never appear in training, and another photo of the same mug is not a new object. "It works in new homes" needs new homes. Count failed starts and aborted trials by a rule fixed in advance. Leaving them out flatters a fragile policy.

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

The script checks the volume calculation, that two sites share neither episode nor object, and the arrival-time rule: at time 1,000 ms the reading captured at 950 ms is not available, since it arrived at 1,030 ms.

## Running on the robot

The onboard computer has a fixed power budget and runs many models side by side. For driving, the total from camera to brake is typically in the order of 100 to 200 ms, and the *worst* case counts. The tools are those of Chapter 87: smaller number formats, compiled models, fixed input sizes, memory reserved in advance, and priorities, so that the safety check never waits for the map update. Some clever tricks lose here. Reusing features for the unchanged part of an image saves work on average, but not in the worst case, when everything moves. A mixture of experts that must fetch experts from another chip has the same problem. A smaller model with steady timing is often preferable.

What belongs in the cloud? Only what may fail. The connection breaks in the basement, so perception, control and the emergency stop are onboard. Long-term planning, training, and answering unusual questions can be remote.

**Degraded modes.** A camera fails. Never feed a black image as if it were a real one. Mark the input as missing, and train the model with inputs randomly missing, so that it knows the mark. Then act on what is left: if other sensors cover the area, continue more slowly. If not, stop safely. The same goes for time. If the 99th percentile of the latency suddenly doubles, look for heat (chips slow down when hot), a new software version, or another process, and meanwhile the fast controller follows its rule for late commands.

*Likely follow-up: "How do you make sure that one failing module does not take down the whole robot?"* Run modules as separate processes with separate memory. Let each send a sign of life at fixed intervals (**heartbeat**), watched by a small independent program, the **watchdog**. Give every message an age limit. Define for each module what the others do without it. Put the emergency stop on hardware that needs none of them. And test it: kill each process on purpose, in simulation first.

## Keeping a learned system inside safe limits

Safety is built in layers, like a building with sprinklers *and* fire doors *and* exits. The learned policy proposes an action. A **safety filter** checks it and changes it if necessary. **Monitors** watch for strange inputs, disagreeing sensors and old data. When something is wrong, a **fallback** takes over: slow down, stop, pull over, or hand over to a human with enough warning time. The **emergency stop** is hardware. The rule behind this design is to treat the learned part as something that will sometimes fail, and to ask what happens then.

### A filter with a proof: control barrier functions

Suppose that a car must not pass a stop line, and the policy may propose anything. We want to change its command as little as possible, and still be certain.

**Step 1: a number that measures safety.** Choose a function $h$ of the state that is positive when safe and zero at the edge. The first idea is the distance to the line, $x_{\max}-x$. It is not good enough. One metre before the line at 20 m/s the distance is positive and the car is lost. We must subtract the distance needed for braking. With maximum braking $a_{\max}$ this is $v^2/(2a_{\max})$, so

```math
h=x_{\max}-x-\frac{v^2}{2a_{\max}}.
```

Now $h\ge0$ means: from here, it is still possible to stop.

**Step 2: a rule for how fast safety may shrink.** Demand at all times

```math
\dot h\ge-\alpha h
```

with a constant $\alpha>0$. In words: far from the edge, $h$ may fall quickly. Near the edge it may fall only slowly. At the edge, it may not fall at all.

**Step 3: why this is enough.** Look at the quantity $e^{\alpha t}h(t)$. By the product rule its derivative is $e^{\alpha t}(\dot h+\alpha h)$. The rule says that the bracket is not negative. So $e^{\alpha t}h(t)$ never decreases, hence $e^{\alpha t}h(t)\ge h(0)$, or

```math
h(t)\ge h(0)\thinspace e^{-\alpha t}\ge0\quad\text{whenever }h(0)\ge0 .
```

The car can approach the edge but not cross it. This is the whole proof. A function $h$ for which such a command always exists is called a **control barrier function**. (In general, $\alpha h$ may be replaced by any increasing function of $h$ that is 0 at 0.)

**Step 4: turn the rule into a limit on the command.** We have $\dot x=v$ and $\dot v=a$. The chain rule gives $\dot h=-v-\frac{va}{a_{\max}}$. Put this into the rule and solve for $a$:

```math
-v-\frac{va}{a_{\max}}\ge-\alpha h\quad\Longleftrightarrow\quad a\le a_{\max}\left(\frac{\alpha h}{v}-1\right).
```

The filter takes the smaller of the policy's command and this limit. Can the car always obey? Yes. With full braking $a=-a_{\max}$ we get $\dot h=0$, which satisfies the rule whenever $h\ge0$.

**Worked example.** The car drives 20 m/s and is 50 m from the line, with $a_{\max}=6$ and $\alpha=2$. The braking distance is $400/12=33.3$ m, so $h=16.7$. The limit is $6\cdot(33.3/20-1)=4.0$ m/s². The policy asks for 3, and the filter lets it pass. A little later, at the same speed, $h=5$. The limit is now $6\cdot(10/20-1)=-3$. The filter overrules the policy and brakes.

**Several limits at once.** With several inputs and several barriers, the filter solves a small optimization problem in every step: find the command closest to the proposed one such that all rules hold. For a single rule of the form $c^\top u\ge b$ the answer can be written down. If the proposal $`u_{\text{nom}}`$ obeys, keep it. Otherwise move it straight to the edge of the allowed region:

```math
u=u_{\text{nom}}+\frac{b-c^\top u_{\text{nom}}}{\Vert c\Vert^2}\thinspace c .
```

**Where the proof ends.** The proof is about a model, and each assumption is a way to fail. If the road is wet and gives less braking than $a_{\max}$, then the promise was false. If the command takes effect 0.3 s late, it was computed for another state. If the computer checks only every millisecond, the car moves a little between checks. If perception puts the line one metre too far away, so does the filter. With several rules, there may be no command that satisfies all of them. The answer to each is a margin derived from the size of the error, and cautious values of $a_{\max}$.

### Laboratory: a reckless policy behind a filter

The car starts as in the example. Its policy always accelerates.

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

**What it shows.** Without the filter, the car is 456 m down the road after 12 seconds. With the filter and a correct model it stops 1 cm behind the line (smallest $h$: $-0.010$), only because the rule is checked in steps of one millisecond. A margin of 10 cm repairs this, and the car stops at 49.91 m. If the road gives 4.5 instead of 6 m/s² of braking, the car overshoots by 6.94 m. With 0.3 s of delay it overshoots by 3.61 m. The filter keeps its promise about the model. Whether the model is true is a separate question.

### Safety standards in plain words

An interviewer at a vehicle company may ask how such a system is approved. Four documents are worth knowing by purpose.

| Document | Question it answers | Example |
| --- | --- | --- |
| ISO 26262 | what if something *breaks*? | a cable to the brake computer fails |
| ISO 21448 (SOTIF) | what if nothing breaks and the system is simply *not good enough*? | the detector misses people at dusk |
| UL 4600 | how do we argue the whole case for a self-driving product? | claims, reasons and evidence in one document |
| ISO/PAS 8800 | what is special about AI components in road vehicles? | requirements on data, monitoring after release |

**ISO 26262** rates each dangerous event by three questions. How bad is it (**severity**, S0 to S3)? How often does the situation occur (**exposure**, E0 to E4)? Can the driver still prevent harm (**controllability**, C0 to C3)? The combination gives a level, from QM (ordinary quality is enough) through ASIL A up to **ASIL D**, the strictest. For the hardware of an ASIL D function, among other things, at least 99% of the single faults must be covered, at least 90% of the hidden ones, and dangerous random failures must be rarer than $10^{-8}$ per hour. A strict requirement may be divided between two independent parts, for example D into two parts of level B, if it can be argued that nothing makes both fail together. That is the formal reason for having two different sensing paths.

[**ISO 21448**](https://www.iso.org/standard/77490.html) describes the typical failure of machine learning, where every part does what it was built to do. It sorts scenarios into four groups: known and safe, known and unsafe, unknown and unsafe, unknown and safe. The work consists in finding the unknown unsafe ones, which is what the data engine does, and making the known unsafe ones safe. All four documents treat a learned component as something whose weaknesses are expected, measured and contained.

## Showing that it is safe

### Levels of testing

| Level | What it tells you | What it cannot tell you |
| --- | --- | --- |
| Metrics on recorded data | is perception better? fast and cheap | whether small errors grow when the policy drives |
| Closed-loop simulation | collisions, success, comfort over many scenarios | whatever the simulator gets wrong |
| Real computer, simulated world (**hardware in the loop**) | is the timing right on the true hardware? | the real sensors |
| Test track, then real operation | the truth | rare events, because there are too few of them |

The first level deceives most often. Policy A may imitate recorded actions more precisely than policy B, and drive worse. The recordings contain only states that the *expert* reached. How the policy behaves in the states that it reaches itself is not tested.

For robots, fix the test protocol: the same tasks, start positions and random seeds for every candidate; record video, actions, timing and safety events; let people judge unclear cases. Alternate old and new policy on the same robot on the same day, since robots, sites and lighting differ.

**Interventions** need care as a metric. They depend on how nervous the supervisor is, and on the route. If the number of interventions doubles while the hours of operation become four times as many, the rate has halved.

### The rule of three

A car has driven one million miles without a serious crash. How safe is it?

Suppose that crashes happen at random with rate $\lambda$ per mile. Then the probability of none in $n$ miles is $e^{-\lambda n}$ (the Poisson distribution at zero, Chapter 3). If $\lambda$ were large, seeing none would be very surprising. Call a rate "excluded" when it would make our observation less likely than 5%:

```math
e^{-\lambda n}<0.05\quad\Longleftrightarrow\quad \lambda>\frac{-\ln0.05}{n}=\frac{2.996}{n}\approx\frac3n .
```

So zero events in $n$ miles support the claim "the rate is below $3/n$" with 95% confidence. This is the **rule of three**. One million clean miles support "fewer than 3 per million miles", and no more.

Turn it around: to claim less than one fatal crash per 100 million miles, about 300 million miles without any are needed. This is a well-known argument (Kalra and Paddock, 2016) for why road testing alone cannot prove that a car is safe.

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

**What it shows.** 300 million clean miles are needed for the first claim. In ten million miles, the upper limit is 0.30 per million with no failure, 0.47 with one, and 1.05 with five.

### When events did happen

With $k$ events in $E$ miles the best estimate is $k/E$, and the **Garwood interval** gives its uncertainty. The idea is the same as before. The upper end is the rate at which seeing $k$ *or fewer* events would have probability 2.5%. The lower end is the rate at which seeing $k$ *or more* would have probability 2.5%. These two equations have a solution in terms of a well-known distribution, the chi-squared distribution, which every statistics library contains:

```math
\left[\frac{\chi^2_{2k,\thinspace0.025}}{2E},\ \frac{\chi^2_{2k+2,\thinspace0.975}}{2E}\right].
```

Here $`\chi^2_{m,\thinspace q}`$ is the value below which a chi-squared variable with $m$ degrees of freedom falls with probability $q$. For $k=0$ the lower end is 0.

**Worked example.** Two events in three million miles. The estimate is 0.67 per million. The interval goes from 0.081 to 2.408 per million. The ends differ by a factor of thirty. With two events we know almost nothing.

### Is the new version safer than the old one?

The new software had 18 incidents in 25 million miles, the old one 40 in 30 million. The rates are 0.72 and 1.33 per million, a ratio of 0.54. Is this luck?

Use a trick that removes the unknown rate. There were 58 incidents in total. *If both versions were equally safe*, each incident would have fallen into the new version's miles with probability $25/55$, like a coin with this bias. So we would expect $58\cdot25/55=26.4$ of them there. We saw 18. The probability of 18 or fewer in 58 such throws is 0.018. That is unlikely to be luck.

It is a statement about these miles only. If the new version drove mostly on motorways and the old one in the city, the comparison is worthless. Compare within the same city, road type, weather and time of day, and then combine (Chapter 96). Comparing with human drivers is harder still, since small bumps are always recorded by the car's sensors and rarely reported by people.

### How many miles does a claim need?

The logarithm of an estimated rate has a standard deviation of about $1/\sqrt k$ when $k$ events were seen. (A count $k$ has standard deviation $\sqrt k$, so its *relative* error is $\sqrt k/k=1/\sqrt k$, and small relative errors are errors of the logarithm.) To show an improvement by a factor $r$, the distance $\ln(1/r)$ must be large compared with this. For a one-sided test at 5% that succeeds in 80% of the cases, it must be 1.645 + 0.842 = 2.487 standard deviations:

```math
\frac{\ln(1/r)}{1/\sqrt k}=2.487\quad\Rightarrow\quad k=\left(\frac{2.487}{\ln(1/r)}\right)^2 .
```

**Worked example.** For a 20% improvement $r=0.8$ and $\ln1.25=0.223$, so $k=(2.487/0.223)^2\approx124$ events. With about 1.1 fatal crashes per 100 million miles as the human benchmark and a car that is 20% better, 124 events take $124/(0.8\cdot1.1\times10^{-8})=1.41\times10^{10}$ miles. That is fourteen billion miles. This is why published comparisons use more frequent outcomes, such as crashes with injuries. Waymo's published comparisons cover 7.1 million and later 56.7 million miles without a driver (Kusano et al., 2023 and 2025).

### Finding rare failures in simulation

A simulator can create situations on request. If a collision happens once in a million encounters, random simulation wastes nearly all its work. **Importance sampling** simulates dangerous situations more often and corrects for it afterwards. It is the same idea as the Horvitz–Thompson weights.

Let scenario $x$ have probability $p(x)$ in reality, and let us draw it with probability $q(x)$ instead. Give each result the weight $p(x)/q(x)$. The average of "failed or not" times weight has the right expected value, because $\sum_xq(x)\frac{p(x)}{q(x)}\text{fail}(x)=\sum_xp(x)\thinspace\text{fail}(x)$. The only condition is that every failing scenario has some chance under $q$.

**Worked example.** A failure occurs in reality with probability 0.001. With 100 ordinary simulations, we usually see none. The standard deviation of the estimate relative to the truth is $\sqrt{0.999/(100\cdot0.001)}=3.16$, an error of 316%. Now draw so that half of the simulations fail, and give each failure the weight $0.001/0.5=0.002$. Each run gives 0 or 0.002 with equal chance: mean 0.001, standard deviation 0.001. For 100 runs, the relative error is $1/\sqrt{100}=10$%. The same work gives an answer thirty times as precise.

How do we choose $q$? A common choice is to centre it on the *most likely* way to fail, called the **design point**. A poor choice is dangerous. If some way of failing is very unlikely under $q$, its rare appearances carry huge weights, and until one appears the estimate looks precise and is too low.

### Laboratory: intervals, comparisons and rare collisions

The last part simulates a car at 30 m/s that follows another. It reacts after 0.5 s and brakes with 8 m/s². The gap and the braking of the car in front are random. A collision happens if the front car brakes too hard for the gap.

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

**What it shows.** The program confirms the numbers above: the interval from 0.081 to 2.408, the ratio 0.540 with probability 0.0180, the 124 events and $1.41\times10^{10}$ miles. For three million miles without events the bound is 0.999 per million, where the rule of three says 1.000. The true collision probability in the simulated encounter is $8.855\times10^{-7}$. A hundred thousand ordinary simulations see no collision at all. Importance sampling around the design point (a gap of 20.1 m and 8.80 m/s² of braking in front) gives $8.904\times10^{-7}$ on average over 50 repetitions, with a relative error of 2.2% for 10,000 samples. Ordinary simulation would need about 226,000 times as many samples for this precision.

Do not oversell this. The method finds the *simulator's* failure probability. Whether reality has the same one depends on whether front cars really brake as the model says, precisely in the rare region where data is scarce.

## Releasing a new version

A new model goes through stages. It must first pass the simulation suite. Then it runs in **shadow mode**: on the real robots, with real inputs, in parallel with the old model, but its outputs are only recorded. The disagreements are reviewed. This costs no risk, and has a limit that is easy to forget: because the new model is not in control, we never see what its own actions would have led to. Next comes a small part of the fleet (**canary**), often with a human supervisor or on easier routes. Then follows everyone, step by step. Each robot reports its version, and going back must be possible at once. An update is never installed while the machine is moving.

## What research was working on, 2023 to 2026

This paragraph is based on abstracts and technical reports, not on a complete review. Evaluation moved from comparing recorded and predicted paths towards tests that simulate the consequences: NAVSIM (Dauner et al., 2024) scores planners on real recordings with simulated outcomes, but the other road users do not react, a compromise between replay and full simulation. End-to-end planners after UniAD (Hu et al., 2023) usually keep intermediate outputs. For manipulation, large vision-language-action models such as π0 (Black et al., 2024) made the collection of varied robot data the central problem. Barrier functions (Ames et al., 2019) and accelerated testing by importance sampling (Zhao et al., 2016) are established theory. Open questions include how to trust a learned simulator exactly where data is rarest, how to argue safety for a model without readable intermediate steps, and how to compare fleets that drive in different places.

## Worked design: stop or go at a pedestrian crossing

*"Design a machine-learning system that decides from several sensors whether the car should stop or go at a pedestrian crossing."* A question of this kind is [reported from Waymo](https://www.glassdoor.co.uk/Interview/Waymo-Interview-E1635890-RVW94197249.htm). We solve it in the order in which you would speak.

**Clarify.** Is there a traffic light? At what speeds? Is the law "stop when somebody waits" or "stop when somebody is on the road"? Day and night? We assume a crossing without a light, 10 m/s (36 km/h), and that the car must yield to anyone who is on the crossing or about to enter it.

**When must the decision be made?** Start with physics, before any model. With 0.3 s until the brakes act, the car travels 3 m. Comfortable braking at 3 m/s² takes $100/6=16.7$ m more, 19.7 m in total. Hard braking at 6 m/s² takes $100/12=8.3$ m, 11.3 m in total. So we must recognize a person's intention at 20 m or earlier for a gentle stop. Between 20 and 11 m only a hard stop helps. Closer than 11 m, the car cannot stop before the line, and only slowing down or steering is left. If parked cars hide the pavement, the right action is to slow down *before* anyone is seen.

**Split the problem.** One network could map pixels to "stop" or "go". It is better to separate what we believe from what we decide. The learned part estimates probabilities: is there a person, where, how fast, and will this person be on the crossing while we pass? The decision is then a transparent rule that can be tested and changed without retraining.

**Inputs and model.** Cameras (body and head direction, pushing a bicycle or a pram), lidar (exact position), radar (speed, also in rain), and the map (where is the crossing). They are fused in the view from above and aligned by capture time. A tracker keeps a history of about 2 seconds per person. The predictor outputs several possible paths for the next 4 seconds with probabilities, from which we compute $p$, the probability of a conflict. A simple first version to compare against is: the person walks on at constant speed. This baseline is hard to beat for someone who is already walking and useless for someone who stands at the kerb.

**The decision.** Let a needless stop cost $C_s$ and a hit cost $C_h$. Going has expected cost $p\thinspace C_h$, stopping $(1-p)\thinspace C_s$. Stopping is better when

```math
p\thinspace C_h>(1-p)\thinspace C_s\quad\Longleftrightarrow\quad p>\frac{C_s}{C_s+C_h}.
```

If a hit counts 10,000 times a needless stop, the threshold is $1/10{,}001$, about 0.0001. This has an uncomfortable consequence. The model must be right about probabilities as small as one in ten thousand, and no data set of ordinary size can verify that (Chapter 11 discusses calibration). So we do not rely on this number alone. We add plain rules: if someone is on the crossing, stop. If someone stands within a metre of the kerb facing the road, slow down so that stopping remains possible. If the view is blocked or a sensor is missing, approach slowly. The cost formula then handles comfort within what the rules permit.

Use hysteresis: after deciding to stop, go again only when the crossing has been clear for a second. A flickering decision is dangerous for cars behind.

**Data and labels.** The label "did this person cross within 4 seconds?" comes for free from the recordings, by looking at the future. But there is a trap: whether people cross depends on what *our car* did. If it slowed down, they went. So the car's own speed must be an input. Rare cases must be sought on purpose: children, wheelchairs, people in costumes, people at night in dark clothes.

**Evaluate.** Count per *encounter*, not per frame. A person seen in 60 frames is one case. Report missed people by distance, light and type of person; how early the correct decision came, compared with the 20 m; needless stops per 100 crossings; and flicker. Then test in closed loop with pedestrians who react, on a track with dummies, in shadow mode, and finally with a supervisor. If there were no missed conflicts in 3,000 encounters, the rule of three allows only the claim "less than one in a thousand".

**What a strong candidate adds unasked.** The time budget, the split between probability and decision, blocked views, and the question of what happens when the model is silent.

## Worked design: a robot-learning platform

*"Design a vision-language-action system for hundreds of robots of three types in warehouses and homes."*

**Opening.** Separate slow understanding from fast control. The large model runs at 5 to 10 Hz on the robot and produces one second of motion at a time. A controller at 200 Hz plays it. A safety layer that is independent of both limits workspace, speed and force, and stops on unexpected contact. An even larger model, possibly in the cloud, may split a long instruction into steps. Nothing dangerous happens if it does not answer.

**Input and output.** Two to four camera views, compressed to few tokens so that the running time stays constant; joint positions; a short force history; the sentence. The output is the movement of the hand relative to its present position, which transfers best between robots, plus the robot type as an input.

**Data.** Start with demonstrations by remote control for each new task. Add the robot's own attempts with a success label, whose detector is checked by people on a sample. Add human corrections, in a limited proportion. Upload failures, corrections, unsure cases and new objects, *and* a small random sample for measuring. Store calibration, versions and both timestamps.

**Training.** A pretrained vision-language network; then all robots together, with a diffusion or flow head for the actions; then fine-tuning per site if needed. Add simulated data for skills that the simulator represents well. Use the robot's own attempts, weighted by success. Finally shrink the model for the onboard chip.

**Evaluation.** Error on recorded actions only as a smoke test. Simulated tasks. Then a fixed set of real tasks per site, old and new policy alternating. Report success, interventions and safety stops per robot type, task and site, with intervals.

**What to say about size.** 10,000 robots that work 8 hours and record 1 GB per hour produce 80 TB per day. So the selection happens on the robot.

## Worked design: a data engine for self-driving cars

*Goal.* Find and repair the rare failures of a fleet inside a defined operating domain.

**On the car.** Triggers for takeovers, hard braking, disagreement between prediction and what then happened, disagreement with a shadow model, rare objects and engineers' requests. Each saves 20 seconds with all sensors, within a bandwidth limit, with faces blurred. A random floor with known probability runs next to them.

**In the data centre.** Large models label tracks, lanes and what everyone did next. People check rare and uncertain cases. A searchable store serves two customers: training sets for known weaknesses, and test suites.

**The gate.** Every candidate passes detection and prediction metrics, replay, closed-loop simulation on the suites, and timing on the real computer, and then shadow mode. Report pass rate per scenario type, collisions and rule violations in simulation, and takeovers per thousand miles by scenario type. For serious events report a bound, not a zero.

**What can go wrong.** The loop feeds on itself: the labels come from a model, the triggers come from a model, and what neither notices never appears. The random floor, human-labelled test sets, and rider and driver reports are the way out.

## Interview questions with model answers

**"Why not let a vision-language model control the motors directly?"** It is too slow, its timing varies, and nobody can check all its outputs. Let it choose goals or short pieces of motion. A fast controller follows them, and a simple, tested layer enforces the limits.

**"Why does behaviour cloning with squared error fail when people solve the task in different ways?"** Squared error leads to the average, and the average of "left" and "right" is "into the obstacle". Use a model that can represent several answers: bins, a mixture, or a diffusion policy.

**"How do you decide what a fleet uploads?"** Triggers for takeovers, hard braking, disagreement, uncertainty, rare objects and special requests, each with the seconds around it. Next to them a small random sample with known probability, so that rates can be measured. All of it within a bandwidth limit and privacy rules.

**"Why can't you prove a self-driving car safe by driving it?"** Serious crashes are too rare. To support "fewer than one fatal crash per 100 million miles" with 95% confidence, one needs about 300 million miles without any, and again after every relevant change of the software. So simulation, scenario tests and a structured argument are needed as well.

**"What is shadow mode, and what does it not show?"** The new model runs on real inputs without controlling anything. It shows disagreements with the old model on real traffic at no risk. It does not show the consequences of the new model's own actions.

**"Why does a lower imitation error not mean better driving?"** The error is measured in states that the expert visited. The policy's own small mistakes lead to other states, where errors add up. Only closed-loop tests show this.

**"PID, LQR or MPC?"** PID for one variable with no good model and spare control power, such as a wheel's speed. LQR for several coupled variables with a linear model and no active limits. MPC when limits or the future matter, and there is time to solve an optimization problem in each step.

**"RRT or A-star?"** A\* on a grid for two or three dimensions, where it is fast and finds the best grid path. RRT for many dimensions, such as arms, where a grid is impossible. RRT's path needs smoothing, and RRT cannot tell you that no path exists.

**"The robot has never seen this object. What now?"** Pretraining on many images helps to recognize it, and grasping based on geometry works without a name. Knowing what it is does not tell how slippery or fragile it is, so approach slowly and with limited force. A car that sees something unknown on the road treats it as an obstacle.

**"How do you handle sensors that are not synchronized?"** Give all devices one clock, stamp every message at capture, estimate fixed offsets and slow drift, and predict or interpolate to a common time. In training, use only what had arrived by the time of the action. Test how sensitive the policy is by shifting one stream on purpose.

**"Imitation or reinforcement learning for behaviour planning?"** Imitation gives natural behaviour from recorded drives and fails in rare states. Reinforcement learning can practise rare states in simulation, and depends on the reward and on how realistic the other road users are. A practical combination is to start with imitation, fine-tune in closed-loop simulation with penalties for collisions while staying close to human behaviour, and keep the safety layer.

**"Which reward would you use for a robot that must reach a goal?"** Reaching gives a large reward, each second a small penalty, a collision a large penalty. Rewarding progress helps learning. Define it as the *decrease* in distance to the goal, so that going back and forth earns nothing. Then watch videos, because the numbers will not show you a trick that the robot has found.

**"How would several robots coordinate?"** With short messages of fixed format, such as position, planned path and claimed area, and with rules for who goes first. They must also behave safely when messages are lost. Free text between low-level controllers adds delay and ambiguity for nothing.

## Hard interview questions with worked answers

**Q1 (from simulation to reality). "A policy succeeds in 98% of the trials in simulation and in 65% on the real robot. Diagnose."** First look at failures, because the *kind* of failure points to the cause. If the hand goes to the wrong place, suspect perception or calibration: feed real images to the perception part and check positions with a ruler. If it goes to the right place and drops the object, suspect friction, mass or motor limits. If it swings, suspect delay: log the time from capture to action. Then confirm each suspicion in the *simulator*: put the suspected error into it (0.1 s of delay, half the friction, shifted camera) and see whether the 98% falls to about 65% with the same kind of failure. Repair what is confirmed, by measuring and correcting it, or by training over a range that includes it. Then add a small set of real recordings. Finally check how sure the 65% is: with 13 successes in 20 trials, the 95% interval reaches from about 41% to 85%.

**Q2 (latency). "The model needs 60 ms on average, but 140 ms in the slowest 1%, and the robot stutters at 10 Hz. Fix it."** The controller has nothing to play when a result comes late. *Separate them*: the controller plays the current piece of motion while the next is computed, and pieces are long enough to cover the slowest case. *Skip* the actions of a new piece that already belong to the past. *Remove the slow cases*: fixed input sizes, compiled model, memory reserved in advance, highest priority on the chip, no other jobs. *Make it faster*: fewer image tokens, smaller number formats. *Watch* the age of the observation and the number of late pieces. Do not begin with a smaller model. The average was never the problem.

**Q3 (evaluation). "A new driving policy has fewer collisions in simulation but more takeovers on the road. Which do you trust?"** Both, for different things. Takeovers depend on what the supervisor expects. A policy that is safe but unusual, for example with small gaps, causes takeovers. Go through them by type and replay each in closed-loop simulation without the takeover. Would it have been a collision? If yes, the simulator's tests had a gap. If no, ask whether the simulated drivers react realistically to the new style. Even harmless surprise is a defect, because people around the car must be able to predict it. Do not release while the disagreement is unexplained.

**Q4 (labels). "You train the onboard model on automatic labels. What can go wrong?"** The labelling model's mistakes become the truth. If it misses small objects at night, the onboard model learns to miss them, *and the test does not show it*, because the test labels have the same gap. So the test set must be labelled by people. Check automatic labels by class, light and distance. Send people the cases where the two models disagree. Store the label version. A subtler problem is that labels that use the future are sometimes impossible to predict from the present. A person fully hidden behind a van is labelled, and the model is punished for not seeing through the van. Mark such labels and leave them out, or train a separate output for hidden areas.

**Q5 (stability). "The model runs at 5 Hz with 200 ms of delay. Can it control the arm's position directly?"** The delay that counts is 0.2 s of computing plus half of the 0.2 s period, so 0.3 s. A loop survives a delay up to its phase margin divided by its crossover frequency. For the example in this chapter that is 0.364 s, which leaves almost nothing. A stiffer arm has a higher crossover frequency and would be unstable. So the model sends targets or pieces of motion, and a fast local loop follows them.

**Q6 (safety filter). "Prove that your safety layer keeps the car behind the stop line, and say when the proof fails."** Let $h=x_{\max}-x-v^2/(2a_{\max})$, the distance left after full braking. Enforce $\dot h\ge-\alpha h$. Then $e^{\alpha t}h$ never decreases, so $h$ stays non-negative. In terms of the command this is $a\le a_{\max}(\alpha h/v-1)$, and full braking always satisfies it. The proof assumes the brakes, no delay, continuous checking and a correct position. In our laboratory, weaker brakes cost 6.94 m, delay 3.61 m, and checking every millisecond 1 cm. Each needs its own margin.

**Q7 (rates). "18 incidents in 25 million miles with the new software, 40 in 30 million with the old. Is it safer?"** If both were equal, the new software's share of the 58 incidents would be random with probability $25/55$. Eighteen or fewer has probability 0.018, so luck is unlikely. Then ask whether the miles are comparable: same cities, roads, weather, hours. Compare within groups. Give an interval for the ratio 0.54, not only a probability. And do not extend the claim to deaths. To show 20% fewer of those would take about $10^{10}$ miles.

**Q8 (planning). "Your planner looks 2 seconds ahead. At 15 m/s with 3 m/s² of braking it hits a parked truck. The perception was perfect. Why?"** Stopping takes $15/3=5$ s and $15^2/6=37.5$ m. In 2 s, the car covers 30 m. The planner sees the truck in its plan for the first time at a distance of 30 m, when it can no longer stop. A plan that is free of collisions *within* its horizon can lead into a state from which every continuation collides. There are two repairs. Make the horizon at least as long as the stopping time. Or demand that every plan ends in a safe state, for example that after 2 seconds the car can still stop within the free space. The second is called a **terminal constraint**, keeps the horizon short, and is exactly the $h\ge0$ of the safety filter.

**Q9 (prediction). "minADE went down by 10%, and the car drives worse. How is that possible?"** minADE takes the best of $K$ guesses. The model may have spread its guesses, so that one is always near, while the probabilities became worse, and the planner uses the probabilities. More possible paths also make a cautious planner brake for things that never happen. Or the gain came from easy cases, such as cars driving straight, while rare turns became worse. Check a score that includes probabilities, separate results by manoeuvre, and test planner and predictor together in closed loop.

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

**Exercise 94.8.** Triggered uploads show a doubled intervention count while fleet operating hours quadrupled. Did the population intervention rate double?

*Solution.* No. Even before accounting for changed upload coverage, the raw count per operating hour halved. Use stable event definitions, complete exposure counters and the appropriate random/stratified sample. The true rate cannot be recovered from a changing selected upload stream alone.

**Exercise 94.9.** Removing force data has no measurable effect on a free-space reaching benchmark. Does that validate force robustness in contact?

*Solution.* No. The benchmark may not require force information. Use contact tasks with a positive control, repeat with uncertainty, and distinguish missing-sensor behavior from an informative but misaligned sensor. Deploy only within the tested control/safety envelope.

## More practice, from easy to hard

Several of these exercises are modelled on questions collected in public lists and reports: a [collection of robotics and self-driving questions](https://gist.github.com/sunsided/b76260626cefb7512a9b3579f1c9660e), an [interview report from Waymo](https://www.glassdoor.co.uk/Interview/Waymo-Interview-E1635890-RVW94197249.htm), a [guide for Aurora](https://dataford.io/interview-guides/aurora/machine-learning-engineer), [reports for robotics engineers](https://static.glassdoor.com.mx/Interview/robotics-engineer-interview-questions-SRCH_KO0,17_IP69.htm), [reports for robotics software engineers](https://static.glassdoor.com.br/Interview/robotics-software-engineer-interview-questions-SRCH_KO0,26_IP23.htm) and a [list on robot software](https://startup.jobs/interview-questions/robotics-software-engineer). We cannot confirm where or how often they were asked. The wording and the numbers here are our own. Try each one before you read the solution.

### Warm-up

**Exercise 94.10.** A lidar sits 1 m in front of the robot's centre and is turned 90° to the left. It sees a post at $(2,0)$ in its own frame. The robot stands at $(5,5)$ in the room and is not turned. Where is the post in the room?

*Solution.* First rotate. The point 2 m "ahead" of the lidar is 2 m to the left for the robot: $(0,2)$. Then add the mounting position: $(1,2)$ in the robot's frame. Then add the robot's position: $(6,7)$.

**Exercise 94.11.** The gains are $k_p=0.5$, $k_i=0.1$, $k_d=0.2$. The error is 2, the sum of past errors times the time step is 3, and the error is falling by 1 per second. What is the PID command? What does each term contribute?

*Solution.* $0.5\cdot2+0.1\cdot3+0.2\cdot(-1)=1.0+0.3-0.2=1.1$. The first term reacts to the present error. The second pushes because the error has lasted. The third holds back because the error is already shrinking.

**Exercise 94.12.** A car drives 20 m/s, reacts after 0.5 s and brakes with 5 m/s². How far does it travel until it stands? And at 40 m/s?

*Solution.* $20\cdot0.5+20^2/(2\cdot5)=10+40=50$ m. At double speed, the first part doubles and the second becomes four times as long: $20+160=180$ m.

**Exercise 94.13.** Two predicted paths for a cyclist have errors of 1, 2 and 6 m, and of 3, 3 and 3 m, at 1, 2 and 3 seconds. Compute ADE and FDE for each. Which is better?

*Solution.* ADE is the average: 3 and 3. FDE is the last error: 6 and 3. ADE calls it a tie, FDE prefers the second. For a car that arrives in one second the first path is better, because its early error is smaller. The metric must fit the time at which the prediction is used.

**Exercise 94.14.** A fleet records 200 segments. The 180 easy ones are uploaded with probability 0.1, the 20 difficult ones always. Among the uploads there are 18 easy segments with 1 event and 20 difficult ones with 6 events. Estimate the event rate of the fleet, and compare with the plain rate.

*Solution.* Plain: $7/38=18.4$%. Weighted: the easy event counts ten times, so $1\cdot10+6\cdot1=16$ events in 200 segments, 8%.

**Exercise 94.15.** Which sensor is strongest for each task: reading a traffic light, measuring the speed of a car in fog, finding the exact edge of a box?

*Solution.* The camera, since only it sees colour. The radar, since radio waves pass through fog and the frequency shift gives speed directly. The lidar, since it measures distance to within a few centimetres. None is strong at all three, which is why they are combined.

### Standard

**Exercise 94.16 (coding).** Write a function that returns the signed cross-track error of a robot at $p$ from the straight line through $a$ and $b$, positive if the robot is to the left of the direction of travel.

*Solution.* The cross product of the direction $b-a$ and the vector $p-a$ is the area of a parallelogram. Dividing by the length of the base $b-a$ leaves its height, which is the distance, with a sign for the side.

```python
import numpy as np

def cross_track_error(a, b, p):
    a, b, p = (np.asarray(x, float) for x in (a, b, p))
    d, r = b - a, p - a
    length = np.hypot(*d)
    if length == 0:
        raise ValueError("the line needs two different points")
    return (d[0]*r[1] - d[1]*r[0])/length

assert np.isclose(cross_track_error((0, 0), (4, 3), (2, 3)), 1.2)      # left of the line
assert np.isclose(cross_track_error((4, 3), (0, 0), (2, 3)), -1.2)     # same place, opposite direction
assert np.isclose(cross_track_error((0, 0), (4, 3), (8, 6)), 0.0)      # on the line
print("cross-track error: checks passed")
```

A natural follow-up is a path made of many short lines. Then find the nearest piece, starting the search at the piece used last, so that a path that crosses itself does not confuse the robot.

**Exercise 94.17 (coding, spoken).** You are asked to write a PID controller on a whiteboard. Which four details separate a usable one from the formula?

*Solution.* First, limit the output to what the motor can do. Second, stop adding to the integral while the output is at its limit and the error pushes further in the same direction, otherwise the sum grows and causes a large overshoot. Third, take the derivative of the *measurement* rather than of the error, so that a change of the target gives no kick, and smooth it. Fourth, use the real time step, and handle the first call, when there is no previous value. The class in the speed-control laboratory contains the limit, the frozen sum and the derivative of the measurement.

**Exercise 94.18.** A robot follows a line on the floor and swings from side to side. What do you check?

*Solution.* First, look at *how* it swings. If the swing grows with speed, suspect delay or a look-ahead that is too short. If it exists at low speed too, the proportional gain is probably too high or there is no damping. If it is small and constant, suspect play in the steering or a motor that does not react to small commands. Then plot command and measured error over time. A command that is far behind the error shows delay. Repairs, in this order: reduce the delay, lower the gain, add a derivative term with a filter, look further ahead, and drive slower in curves.

**Exercise 94.19.** A position sensor has independent noise with a standard deviation of 0.01 m, and is read 1,000 times per second. The speed is computed as the difference of two neighbouring readings divided by the time step. How noisy is it? What do you do?

*Solution.* The variance of a difference of two independent values is the sum of their variances, so the standard deviation is $0.01\sqrt2=0.0141$ m. Divided by 0.001 s this is 14.1 m/s. This is useless for a robot that moves at 1 m/s. Differences over a longer time help: over 0.1 s the noise is 0.14 m/s, but the value is then about 0.05 s old. Better is a filter that also uses a model of the motion, or a sensor that measures speed.

**Exercise 94.20.** Would you use PID, LQR or MPC for: (a) the temperature of a motor; (b) balancing a two-wheeled robot; (c) parking a truck with a trailer in a narrow yard?

*Solution.* (a) PID. There is one slow variable, and no model is needed. (b) LQR. Angle, angular speed, position and speed belong together, and near upright a linear model is good. (c) MPC following a planned path. Walls and the maximum steering angle are active limits, and the future matters: the driver must first steer the wrong way.

**Exercise 94.21.** Choose between A-star, PRM and RRT for: (a) a vacuum cleaner in a flat; (b) one arm that performs thousands of different movements in an unchanged cell; (c) one arm that must reach once into a box it has never seen.

*Solution.* (a) A-star on a grid. Two dimensions are few. (b) PRM. The expensive network of free positions is built once and used for every request. (c) RRT, usually grown from both ends. There is one request, many joints, and nothing worth keeping.

**Exercise 94.22.** The goal lies in a narrow corner. The robot stops 30 cm before it. Name three causes and how to tell them apart.

*Solution.* The *map* may have no free path: walls are grown by the robot's radius plus a margin, and the goal lies inside the grown area. Draw the grown map to see it. The *planner* may be too coarse: with 20 cm cells, or few samples, a narrow gap is not found. Try a finer grid. The *controller* may refuse: the path exists, but a local rule that pushes away from walls balances the pull of the goal. Then the planned path reaches the goal and the driven one does not. For the last case, use a separate manoeuvre with low speed and smaller margin.

**Exercise 94.23.** A model produces pieces of motion of 1 second at 50 commands per second. The observation was taken at $t=0$, and the result arrives at $t=0.26$ s. Which command is executed first, and how many are thrown away?

*Solution.* Command number $k$, counted from 0, belongs to time $k/50$. The first one that does not lie in the past has $k\ge0.26\cdot50=13$. So commands 0 to 12, thirteen in total, are skipped. Starting with command 0 would replay a movement that the arm has already made under the previous piece, and causes a jerk.

**Exercise 94.24.** Write a small decision structure for driving on a motorway: keep the lane, follow, overtake, and react to an emergency.

*Solution.* A behaviour tree asks questions in a fixed order, in every step. (1) Is a collision near, for example time to collision below 2 s? Then brake. (2) Is a sensor missing or the road outside the permitted domain? Then slow down and stop in a safe place. (3) Is there a slow car ahead, the next lane is free behind and ahead, *and* has this been so for one second? Then overtake. (4) Is there a car ahead? Then follow with a gap of 2 seconds. (5) Otherwise keep the lane at the desired speed. The order contains the priorities, so that an emergency interrupts everything. The one second is there to prevent changing one's mind back and forth. An overtaking manoeuvre in progress also needs a rule for breaking it off.

**Exercise 94.25.** You are given 1,000 hours of human driving to train a policy. 95% of it is driving straight on. What is the problem, and what do you do?

*Solution.* A model that always drives straight has a low average error. So the loss hides that turns are not learned. Cut the data into situations and sample turns, stops and merges more often, or give them higher weight. Report the error for each situation. Look for a second trap: the previous action is an excellent predictor of the next one. A model that sees its own past actions may simply repeat them and ignore the road. Leave out or blur this input, or predict changes, and test in closed loop.

### Harder

**Exercise 94.26 (inverse kinematics).** A flat arm has two links of length 1. Its hand should reach $(1,1)$. Find the angles of the joints. Is the answer unique? What happens near $(2,0)$?

*Solution.* The first joint has angle $\theta_1$ from the horizontal, the second bends by $\theta_2$ relative to the first link. The hand's distance $r$ from the base depends only on the bend. By the law of cosines $r^2=1+1+2\cos\theta_2$. Here $r^2=2$, so $\cos\theta_2=0$ and $\theta_2=\pm90^\circ$. With $+90^\circ$ the first link lies along the floor, $\theta_1=0$, and the second points up: $(1,0)+(0,1)=(1,1)$. With $-90^\circ$ the first link points up, $\theta_1=90^\circ$, and the second lies flat: $(0,1)+(1,0)$. So there are two answers, "elbow down" and "elbow up". Choose the one that is nearer to the present position and free of collisions.

Near $(2,0)$ the arm is stretched. There $r^2=2+2\cos\theta_2$ is at its maximum, so a small bend hardly changes $r$. In reverse: moving the hand slightly inward requires a large, fast bend. For example $r=1.99$ needs $\cos\theta_2=0.980$, so $\theta_2=11.5^\circ$: one centimetre of hand movement for more than eleven degrees. This is a **singularity**. In practice one limits joint speeds and accepts a small error of the hand (damped least squares), or keeps away from the stretched position. Chapter 154 treats the general case.

**Exercise 94.27 (two groups).** New software: 20 incidents in 2 million city miles, 8 in 8 million motorway miles. Old software: 72 in 8 million city miles, 1 in 2 million motorway miles. The dashboard says 2.8 against 7.3 per million, "a reduction of 62%". Do you agree?

*Solution.* No. Look inside the groups. City: new $20/2=10$, old $72/8=9$ per million. Motorway: new $8/8=1$, old $1/2=0.5$. The new software has the higher rate in *both*. The total looks better because the new software drove mostly on the motorway, where incidents are rare. Give both the same mix, for example half and half: new $(10+1)/2=5.5$, old $(9+0.5)/2=4.75$. This is Simpson's paradox. Still, be careful in the other direction as well: one incident on the old motorway miles is hardly any evidence. The right conclusion is "no sign of improvement", not "proved worse".

**Exercise 94.28 (safety filter).** A robot must stay 0.5 m away from a person. Its distance is $d$, and it moves towards the person at speed $u$, which we choose directly. Use $h=d-0.5$ and $\alpha=1$ per second to derive a speed limit. What is allowed at $d=1.5$ and at $d=0.7$? What if the person walks towards the robot at 0.8 m/s and $d=1$?

*Solution.* If only the robot moves, $\dot h=\dot d=-u$. The rule $\dot h\ge-\alpha h$ becomes $u\le\alpha(d-0.5)$. At 1.5 m this allows 1 m/s, at 0.7 m only 0.2 m/s. The robot slows down smoothly. If the person approaches with speed $w$, then $\dot h=-u-w$, and the limit is $u\le\alpha(d-0.5)-w=0.5-0.8=-0.3$. The robot must move *back* at 0.3 m/s. If there is a wall behind it, no permitted command exists. A filter that ignores the person's movement would have allowed 0.5 m/s forward. So the filter needs an upper bound on how fast people may approach, and a plan for the case in which it cannot give way.

**Exercise 94.29 (pedestrian prediction).** Design a model that predicts where a pedestrian will be in the next 4 seconds near a crossing. What is the input, the output, the loss and the test?

*Solution.* *Input:* the last 2 seconds of position, taken from the tracker in a fixed frame (not the moving car's), body and head direction, the map with kerb and crossing, traffic light, other people, and our own car's speed. *Output:* for example six paths, each with a probability and an uncertainty that grows with time. One path is not enough, since waiting and crossing are both possible and their average is a person standing in the lane. *Loss:* the negative log-likelihood of a mixture. A common form chooses the path nearest to the truth, trains its position, and trains the probabilities to pick it. If all six paths become the same, start from fixed typical paths. *Baseline:* walking on at constant speed. *Test:* split by recording days and places. Report ADE and FDE of the most probable path, minADE, and the likelihood; miss rate separately for people who start walking, who stop, children, and night. Check calibration: among the cases with "crosses with 30%", do about 30% cross? Finally, test the planner with it in closed loop, because that is what counts.

**Exercise 94.30 (fleet size).** You expect one failure in 50,000 hours of operation. 200 robots run 20 hours per day. How long must they run without failure to support the claim "fewer than one in 50,000 hours" with 95% confidence? How likely is it that a fleet whose true rate is exactly half of this passes?

*Solution.* The rule needs $2.996\cdot50{,}000=149{,}800$ hours. The fleet collects 4,000 hours per day, so 37.4 days. A fleet with half the rate expects $149{,}800/100{,}000=1.498$ failures in this time, and sees none with probability $e^{-1.498}=0.22$. So a robot twice as good as required fails the test in 78% of the cases. A sensible test allows a few failures in exchange for a longer time.

### Challenge

**Exercise 94.31 (how delay eats braking distance).** In the stop-line filter the command acts $\tau$ seconds late. The policy accelerates with up to $a_u$. Propose a corrected $h$ which is safe for the model with delay, and compute the additional distance for $v=20$ m/s, $\tau=0.3$ s, $a_u=3$ m/s² and $a_{\max}=6$ m/s².

*Solution.* The commands of the next $\tau$ seconds have already been sent and cannot be changed. So judge the state at which the new command will *act*, not the present one. In the worst case, the car accelerates with $a_u$ during that time. It travels $v\tau+a_u\tau^2/2=6+0.135=6.135$ m and then has speed $v'=20.9$ m/s. From there it needs $v'^2/(2a_{\max})=36.40$ m. So use

```math
h_\tau=x_{\max}-\left(x+v\tau+\tfrac12a_u\tau^2\right)-\frac{(v+a_u\tau)^2}{2a_{\max}} .
```

In total $6.135+36.40=42.54$ m must be free, instead of 33.33 m: 9.2 m more. If the sent commands are stored, one can compute with them instead of the worst case. The extra margin is then smaller whenever the car is not in fact accelerating. This is the prediction step of the time section, applied to safety.

**Exercise 94.32 (importance sampling that fools you).** A simulator has two ways to fail. Way A has probability $10^{-4}$, way B also $10^{-4}$. Your proposal makes A happen in 50% of the runs, and B with probability $10^{-6}$. You make 1,000 runs. What will you probably report? How would you notice?

*Solution.* Each run with failure A has weight $10^{-4}/0.5=2\times10^{-4}$. In about 500 of 1,000 runs this gives an estimate of $10^{-4}$ for A, with a relative error of about 3%. B appears in 1,000 runs with probability of about 0.1%, so almost surely never. You report $1.0\times10^{-4}$ with a small error bar. The truth is $2\times10^{-4}$. The method is unbiased, and that does not help: once in a thousand such studies B appears, with weight 100, and the report is then absurdly high (0.1). Those rare studies make the average right. The error bar cannot warn you, because it is computed from the runs you have seen. Remedies: look for failures by other means first (search, random simulation in dangerous regions, real incidents). Use a mixture as the proposal, with one part per known way of failing *and* a part that is the real distribution, for example 10%. Then no weight can exceed 10. And compare the results of different proposals.

**Exercise 94.33 (design under time pressure).** "Our delivery robot runs on pavements at 1.5 m/s. Every module can fail. Design what happens in each case." Answer in about five minutes.

*Solution.* Begin with an advantage: this robot is slow and light, so standing still is nearly always safe. With 0.3 s reaction and 1.5 m/s² of braking it stops after $0.45+0.75=1.2$ m. The exception is a road crossing, where standing still is dangerous. So it must decide *before* entering a road whether it can finish crossing. Now the modules. *Camera lost:* do not enter roads. Continue slowly to a waiting place if the lidar works, otherwise stop. *Lidar lost:* stop, unless another independent distance sensor covers the path. *Position lost:* stop on the pavement and find it again by comparing with the map. *Prediction or planning silent:* the controller finishes the last safe path, which always ends with the robot at rest. *Main computer frozen:* a small separate processor misses the heartbeat and brakes. *Network lost:* continue, as nothing on board needs it, but do not start a crossing that requires remote help. *Brake or motor fault:* a mechanical brake that closes when it loses power. All these cases are tested by switching off each module on purpose, and each is counted in operation. Finally, say what remains: a wrong but confident perception triggers none of these alarms. Against that help two different sensors, plausibility checks, and low speed near people.

## Check the hand calculations

The small examples in this chapter are meant to be done on paper. This script recomputes them, so that a printed number can be trusted.

```python
import numpy as np
from math import sqrt, exp, log, atan, atan2, degrees, radians, cos, sin, tan, pi
from scipy.stats import chi2, binom, norm, beta

def same(a, b, tol=6e-3): assert np.allclose(a, b, rtol=0, atol=tol), (a, b)

def check_sensors_and_control():
    K = 4 / (4 + 1); same([K, 10 + K * 2, (1 - K) * 4], [.8, 11.6, .8]); assert 20 + 50 + 20 == 90
    turn = np.array([[0, -1], [1, 0]]); same(turn @ [2, 0] + [1, 0], [1, 2]); same(turn @ np.array([3, 0]), [0, 3])
    same([kp * 20 / (kp + .1) for kp in (.4, 1.9)], [16, 19]); same([30 * .1, .1 / .01], [3, 10])
    def margin(kp, kd):                       # |kp + i kd w| = w^2 at the crossover
        w = sqrt((kd**2 + sqrt(kd**4 + 4 * kp**2)) / 2); phase = atan(kd * w / kp); return w, phase, phase / w
    w, phase, delay = margin(4, 3); same([w**2, w, phase, delay], [10.52, 3.244, 1.181, .364]); same(degrees(phase), 67.7, .06)
    same(margin(1, 1), [1.272, .905, .711]); same([degrees(.1), degrees(2)], [5.7, 114.6], .05)
    R = 2.7 / tan(.1); same([R, 10 / R], [26.9, .37], .02)
    same([(4 * 3 - 3 * 2) / 5, abs((4 * 2 + 3 * 3) / 25)], [1.2, .68])
    same([2 * 1 / 65, 65 / 2, atan(2.7 * 2 / 65), 100 * 2 / 65], [.0308, 32.5, .083, 3.08])
    same([64 / 6, 2.789 * 20 - 2.362 * 8, 500 * .02, 50000 * .02], [10.67, 36.9, 10, 1000], .02)

def check_planning_and_policies():
    same(72**6 / 1.4e11, 1, .01); same([sqrt(32), 5], [5.66, 5]); same(np.array([1, 0]) + np.array([3, 4]) / 5, [1.6, .8])
    f = lambda s: 10 * s**3 - 15 * s**4 + 6 * s**5; s = np.linspace(0, 1, 20001)
    same([np.gradient(f(s), s).max(), np.gradient(np.gradient(f(s), s), s)[5:-5].max()], [1.875, 5.7735], 2e-3)
    same([5.7735 * 3.5 / T**2 for T in (4, 2)], [1.26, 5.05]); assert 5 * 3 * 4 == 60
    same([.05 * 0, 256**7 / 7.2e16], [0, 1], .01); assert .2 * 50 == 10

def check_fleet_and_safety():
    same([29 / 1000, 20.9 / 190, (.9 * 10 + 20) / 1000], [.029, .11, .029], 1e-4)
    limit = lambda h, v=20, a=6, alpha=2: a * (alpha * h / v - 1)
    same([400 / 12, limit(50 - 400 / 12), limit(5)], [33.33, 4, -3])
    c, u, b = np.array([1., 2]), np.array([0., 0]), 5.; new = u + (b - c @ u) / (c @ c) * c; same([c @ new, *new], [5, 1, 2])
    same([-log(.05), -log(.05) / 1e-8 / 1e8], [2.996, 2.996])
    ends = lambda k, miles: [chi2.ppf(.025, 2 * k) / 2 / miles, chi2.ppf(.975, 2 * k + 2) / 2 / miles]
    same(ends(2, 3), [.081, 2.408], 6e-4); same(ends(3, 10), [.062, .877], 6e-4)
    same([18 / 25, 40 / 30, 18 / 25 / (40 / 30), 58 * 25 / 55, binom.cdf(18, 58, 25 / 55)], [.72, 1.333, .54, 26.4, .018], .04)
    z = norm.ppf(.95) + norm.ppf(.8); k = (z / log(1.25))**2; same([z, k, 124 / (.8 * 1.1e-8) / 1e10], [2.487, 124.2, 1.41], .06)
    same([sqrt(.999 / .1), 1 / sqrt(100)], [3.16, .1]); same([beta.ppf(.025, 13, 8), beta.ppf(.975, 14, 7)], [.41, .85])

def check_designs_and_exercises():
    stop = lambda v, t, a: v * t + v**2 / 2 / a
    same([stop(10, .3, 3), stop(10, .3, 6), 1 / 10001], [19.7, 11.3, .0001], .04); same(10000 * 8 / 1000, 80); same(3 / 3000, .001)
    same([15 / 3, 15**2 / 6, 15 * 2], [5, 37.5, 30])
    same(np.array([5, 5]) + [1, 0] + np.array([[0, -1], [1, 0]]) @ [2, 0], [6, 7]); same(.5 * 2 + .1 * 3 - .2, 1.1)
    same([stop(20, .5, 5), stop(40, .5, 5)], [50, 180]); same([np.mean([1, 2, 6]), 3], [3, 3]); same([7 / 38, 16 / 200], [.184, .08], 5e-4)
    same([.01 * sqrt(2) / .001, .01 * sqrt(2) / .1], [14.1, .14], .05); same(.26 * 50, 13)
    hand = lambda p, q: [cos(p) + cos(p + q), sin(p) + sin(p + q)]
    same(hand(0, pi / 2), [1, 1]); same(hand(pi / 2, -pi / 2), [1, 1]); same(degrees(np.arccos((1.99**2 - 2) / 2)), 11.5, .05)
    same([28 / 10, 73 / 10, 1 - 2.8 / 7.3, 20 / 2, 72 / 8, 8 / 8, 1 / 2, (10 + 1) / 2, (9 + .5) / 2], [2.8, 7.3, .62, 10, 9, 1, .5, 5.5, 4.75])
    same([1.5 - .5, .7 - .5, 1 - .5 - .8], [1, .2, -.3])
    hours = -log(.05) * 50000; same([hours / 1000, hours / 4000, exp(-hours / 100000)], [149.8, 37.4, .22], .06)
    ahead, speed = 20 * .3 + 3 * .09 / 2, 20 + .9; same([ahead, speed**2 / 12, ahead + speed**2 / 12 - 400 / 12], [6.135, 36.40, 9.2])
    same([1e-4 / .5 * 500 / 1000 / 1e-4, sqrt(1 / 1000), 1000 * 1e-6, 1e-4 / 1e-6, 100 / 1000], [1, .032, .001, 100, .1])
    same(stop(1.5, .3, 1.5), 1.2)

check_sensors_and_control(); check_planning_and_policies(); check_fleet_and_safety(); check_designs_and_exercises()
print("small examples: all hand calculations confirmed")
```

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

*Added for the control and planning sections (December 2026):* Coulter, "Implementation of the pure pursuit path tracking algorithm" (Carnegie Mellon, 1992); Thrun et al., "Stanley: the robot that won the DARPA Grand Challenge" (Journal of Field Robotics, 2006); Hogan, "Impedance control: an approach to manipulation" (1985); Kavraki et al., "Probabilistic roadmaps for path planning in high-dimensional configuration spaces" (1996); LaValle, "Rapidly-exploring random trees" (1998); Karaman and Frazzoli, "Sampling-based algorithms for optimal motion planning" (2011); Werling et al., "Optimal trajectory generation for dynamic street scenarios in a Frenet frame" (ICRA 2010); Paden et al., "A survey of motion planning and control techniques for self-driving urban vehicles" ([arXiv:1604.07446](https://arxiv.org/abs/1604.07446)).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01).
