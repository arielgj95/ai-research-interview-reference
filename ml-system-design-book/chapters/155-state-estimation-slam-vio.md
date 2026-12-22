# State estimation, SLAM and visual–inertial odometry

A phone is a little lost in a room. Its gyroscope says "you turned by ten degrees since the last picture". Its camera says "the lamp moved from the left of the picture to the middle". Neither statement is exact, they arrive at different times, and they are not even in the same units. The phone still has to answer one question a hundred times per second: *where am I, and how sure am I?*

That question is called **state estimation**. This chapter builds the answer from the smallest possible case, two numbers that disagree, up to the systems used in headsets, drones and self-driving cars. Three names will come back often. **Odometry** estimates how a device moves over time, by adding up small motions. **Visual–inertial odometry** (VIO) does this with a camera and an **inertial measurement unit** (IMU), a small chip that contains gyroscopes, which measure how fast the device turns, and accelerometers, which measure how strongly it is pushed. **Simultaneous localisation and mapping** (SLAM) also builds a map of the surroundings and uses it to correct the motion when a known place is seen again.

The reader needs matrices (Chapter 1), derivatives and the chain rule (Chapter 2), and means, variances and Gaussian distributions (Chapter 3). Chapter 48 presents the Kalman filter as a probabilistic model, Chapter 51 introduces the geometry of cameras, and Chapter 94 shows how a robot uses the result. We repeat what we need from each of them.

The table shows the order of the chapter and why each part is needed.

| Part | The question it answers |
|---|---|
| Kalman filter | How do I combine a prediction and a measurement? |
| Rotations and poses | How do I write down, and correct, an orientation? |
| Extended, error-state, invariant and particle filters | What changes when the formulas are not linear? |
| Visual–inertial odometry | How do camera and IMU help each other? |
| Factor graphs and bundle adjustment | How do I estimate a whole trajectory at once? |
| Front ends, SLAM systems, lidar, maps | Where do the measurements come from, and what is kept? |
| Calibration | How do I learn the lens, the sensor positions and the clock offset? |
| Robustness, evaluation, engineering | How do I survive wrong data, and how do I know it works? |

The first code block only loads the tools used by the laboratories.

```python
import math
import numpy as np
rng = np.random.default_rng(155)
```

## Two numbers that disagree

A tracker follows a cart on a straight rail. From the earlier motion it predicts that the cart is at 10 m. A sensor then reports 14 m. What should the tracker believe?

It depends on how good each source is. Suppose that the prediction is typically wrong by 3 m and the sensor by 1 m. We describe "typically wrong" with the **variance**, the average squared error: 9 m² for the prediction and 1 m² for the sensor. We also assume that neither source is wrong in a preferred direction (both are **unbiased**) and that one error tells us nothing about the other (they are **independent**).

A natural combination is a weighted average. Give the measurement the weight $K$ and the prediction the rest, $1-K$:

```math
\hat x=(1-K)\cdot10+K\cdot14=10+K(14-10).
```

The hat on $\hat x$ means "our estimate of $x$". The second form is the one to remember. We start from the prediction and move part of the way towards the measurement. The difference $14-10=4$ is called the **innovation**: the news in the measurement, the part that the prediction did not expect. The number $K$ is the **gain**. With $K=0$ we ignore the sensor and with $K=1$ we ignore the prediction.

**Which gain is best?** The error of the estimate is $(1-K)$ times the prediction error plus $K$ times the sensor error. Multiplying an error by a constant multiplies its variance by the square of the constant, and the variances of independent errors add. The variance of the estimate is therefore

```math
P(K)=(1-K)^2\cdot9+K^2\cdot1.
```

To find the smallest value, take the derivative with respect to $K$ and set it to zero:

```math
-18(1-K)+2K=0\quad\Rightarrow\quad 20K=18\quad\Rightarrow\quad K=0.9.
```

The second derivative is 20, a positive number, so this point is a minimum. The estimate is $10+0.9\cdot4=13.6$ m, and its variance is $0.01\cdot9+0.81\cdot1=0.9$ m². The estimate lies close to the sensor because the sensor is better, and its variance is smaller than *both* starting variances. Even a poor source helps, provided that we give it a small weight.

With letters instead of numbers, let the prediction have variance $P^-$ (the minus sign means "before the measurement") and the measurement variance $R$. The same three lines give

```math
K=\frac{P^-}{P^-+R},\qquad P=(1-K)P^- ,\qquad \frac1P=\frac1{P^-}+\frac1R .
```

The last formula has a simple reading. The inverse of a variance measures how much we know, and is called the **information**. Independent pieces of information add: here $\tfrac19+1=\tfrac{10}9$, whose inverse is 0.9.

This is already a complete Kalman filter update. Everything that follows keeps the same idea and changes one ingredient at a time: more than one unknown, motion between measurements, curved formulas, orientations, late measurements, wrong measurements.

*Likely follow-up: "What if the two errors are not independent?"* Then the variance formula has one more term, $2K(1-K)c$, where $c$ is the covariance of the two errors. Suppose both sources use the same wrong map. Their errors go in the same direction, averaging helps less than the formula promises, and a filter that assumes independence reports too small a variance. Counting the same information twice in this way is one of the most common faults of real systems, and it appears again several times in this chapter.

## Estimation as inference over a hidden state

### State, input and measurement

The cart example had one unknown. A real device has many. The **state** $x_t$ is the list of all quantities that we want to know at time $t$ and that we need in order to predict the next moment: position, velocity, orientation, and often slowly changing sensor errors. It is *hidden*, because no sensor shows it directly.

Two kinds of data tell us about it. An **input** $u_t$ describes the motion, such as a gyroscope reading or a wheel speed. It helps to predict the new state from the old one:

```math
x_t=f(x_{t-1},u_t)+w_t .
```

The function $f$ is the **motion model**, and $w_t$ is the **process noise**, everything that the model does not know (a slipping wheel, a gust of wind). A **measurement** $z_t$ is some consequence of the state:

```math
z_t=h(x_t)+v_t .
```

The function $h$ is the **measurement model** and $v_t$ is the **measurement noise**. For a satellite receiver, $h$ picks the position out of the state. For a camera, $h$ computes the pixel where a known object should appear.

### The Bayes filter, on a corridor with four cells

Before using any Gaussian, we solve one problem exactly by counting. A robot lives in a ring-shaped corridor with four cells. There are doors in cells 1 and 2 and plain walls in cells 3 and 4. The robot does not know where it starts, so it gives each cell the probability 0.25. Its sensor says "door" with probability 0.8 in front of a door and 0.2 in front of a wall.

**Step 1, a measurement.** The sensor says "door". Multiply each probability by the chance of this reading in that cell: $0.25\cdot0.8=0.2$ for cells 1 and 2, and $0.25\cdot0.2=0.05$ for cells 3 and 4. These four numbers add up to 0.5 and not to 1, so divide by 0.5. The belief is now $(0.4,0.4,0.1,0.1)$.

**Step 2, a motion.** The robot is told to move one cell forward. It succeeds with probability 0.9 and stays where it was with probability 0.1. It can be in cell 2 in two ways: it was in cell 1 and moved, or it was in cell 2 and stayed. The probability is $0.9\cdot0.4+0.1\cdot0.4=0.40$. The same sum for the other cells gives $(0.13,0.40,0.37,0.10)$. The belief has become more spread out, because the motion was uncertain.

**Step 3, another measurement.** The sensor says "door" again. Multiply by $(0.8,0.8,0.2,0.2)$ and divide by the sum 0.518. The belief is $(0.201,0.618,0.143,0.039)$. The robot is now fairly confident that it stands in cell 2, because only a start in cell 1 explains "door, then move, then door" well.

Those three steps are the **Bayes filter**. The symbols only write them for any state. Let $z_{1:t}$ mean all measurements up to time $t$, and let $p(a\mid b)$ mean the probability of $a$ when $b$ is known. The **prediction** adds up all the ways to arrive at $x_t$:

```math
p(x_t\mid z_{1:t-1},u_{1:t}) =
\int p(x_t\mid x_{t-1},u_t)\,
     p(x_{t-1}\mid z_{1:t-1},u_{1:t-1})\,dx_{t-1}.
```

The integral is the sum "came from cell 1 and moved, or came from cell 2 and stayed" for a state that can take any value. The **update** multiplies by the likelihood of the measurement and divides by the total:

```math
p(x_t\mid z_{1:t},u_{1:t})=\frac{p(z_t\mid x_t)\;p(x_t\mid z_{1:t-1},u_{1:t})}{\int p(z_t\mid x)\;p(x\mid z_{1:t-1},u_{1:t})\,dx}.
```

Two assumptions are hidden here. The next state depends on the past only through the present state (the **Markov** assumption), and the noise of one measurement is independent of the noise of the others once the state is known. When the state is missing something important, for example a sensor bias, both assumptions fail, and the usual repair is to add the missing quantity to the state.

*Likely follow-up: "Why do we not always use this exact filter?"* Counting works with four cells. A drone's state has at least fifteen numbers, and a grid with only ten values for each would have $10^{15}$ cells. Every filter in this chapter is a way of avoiding that grid. The Kalman filter keeps only a mean and a covariance. The particle filter keeps a set of random guesses.

### The Kalman filter

The **Kalman filter** is the exact Bayes filter when both models are linear and all the noise is Gaussian. A Gaussian is completely described by its mean and its covariance, so these are the only two things we have to update.

**The covariance matrix, first.** For a state with two entries, position and velocity, the covariance $P$ is a $2\times2$ table. The diagonal contains the two variances. The entry outside the diagonal says how the two errors move together. If we do not know the speed of a car, then after one second we do not know its position either, and the two errors have the same sign: when the speed was underestimated, so was the position. That entry is what allows a position sensor to correct the velocity.

The models are now

```math
x_t=Fx_{t-1}+w_t,\qquad z_t=Hx_t+v_t,
```

with matrices $F$ and $H$, and with noise covariances $Q$ for $w_t$ and $R$ for $v_t$. A known input simply adds a known vector to the predicted mean.

**Prediction.** Let the old estimate be $\hat x$ with covariance $P$. The mean passes through the model: $\hat x^-=F\hat x$. The new error is $F$ times the old error plus $w_t$. A vector error $e$ with covariance $P$ becomes, after multiplication by $F$, an error with covariance $FPF^\top$ (this is the matrix version of "multiply the variance by the square of the constant"). The two errors are independent, so their covariances add:

```math
\hat x^-=F\hat x,\qquad P^-=FPF^\top+Q.
```

**Update.** The innovation compares the measurement with what we expected to measure, $\nu=z_t-H\hat x^-$. Write the prediction error as $e^-=x_t-\hat x^-$. Then $\nu=He^-+v_t$: part of the surprise is our own error seen through $H$, and part is sensor noise. Its covariance is

```math
S=\mathop{\mathrm{Cov}}\nolimits (\nu)=HP^-H^\top+R.
```

The corrected estimate is again "prediction plus gain times innovation", $\hat x=\hat x^-+K\nu$, where $K$ is now a matrix. We find it with one requirement: after a good correction, the remaining error must have nothing more to do with the innovation. If the two were still correlated, we could use the innovation again and improve further. The remaining error is $e^--K\nu$. The covariance between $e^-$ and $\nu$ is $P^-H^\top$, because $v_t$ is independent of $e^-$. So we require

```math
\mathop{\mathrm{Cov}}\nolimits (e^--K\nu,\ \nu)=P^-H^\top-KS=0\quad\Rightarrow\quad K=P^-H^\top S^{-1}.
```

For Gaussian errors, "uncorrelated" also means "independent", so nothing at all is left to learn from this measurement, and the result is the exact mean of the Bayes filter. In one dimension with $H=1$ the formula is $P^-/(P^-+R)$, the gain of the cart.

**The new covariance.** Replace $\nu$ in the remaining error: $e^--K(He^-+v_t)=(I-KH)e^--Kv_t$. The two parts are independent, so

```math
P=(I-KH)P^-(I-KH)^\top+KRK^\top .
```

This is the **Joseph form**. For the best gain it simplifies to $P=(I-KH)P^-$. To see it, multiply out the Joseph form: $P^--KHP^--P^-H^\top K^\top+KSK^\top$. Since $KS=P^-H^\top$, the last term equals $P^-H^\top K^\top$ and cancels the third one. The short form is correct on paper. In a computer the Joseph form is safer, because it is a sum of two terms that are symmetric and cannot be negative, even when $K$ contains a rounding error. In code we also do not invert $S$; we solve the linear system $KS=P^-H^\top$.

**Worked example.** A car has the estimated position 0 m and velocity 1 m/s, each with variance 1 and with no correlation. One second passes. With $`F=\begin{bmatrix}1&1\cr 0&1\end{bmatrix}`$ and no process noise,

```math
\hat x^-=\begin{bmatrix}1\\1\end{bmatrix},\qquad
P^-=\begin{bmatrix}1&1\\0&1\end{bmatrix}\begin{bmatrix}1&0\\0&1\end{bmatrix}\begin{bmatrix}1&0\\1&1\end{bmatrix}=\begin{bmatrix}2&1\\1&1\end{bmatrix}.
```

The position variance has grown to 2, because the unknown velocity acted for one second, and a covariance of 1 has appeared. Now a sensor measures only the position, $H=[1\ \ 0]$, with variance $R=1$, and it reports 2.5 m. The innovation is $2.5-1=1.5$ and its variance is $S=2+1=3$. The gain is $P^-H^\top/S=(2/3,\ 1/3)$, so

```math
\hat x=\begin{bmatrix}1\\1\end{bmatrix}+\begin{bmatrix}2/3\\1/3\end{bmatrix}1.5=\begin{bmatrix}2\\1.5\end{bmatrix},\qquad
P=\begin{bmatrix}2/3&1/3\\1/3&2/3\end{bmatrix}.
```

The velocity was corrected from 1 to 1.5 m/s although nobody measured it. The car was further than expected, the filter knows through the entry 1 of $P^-$ that a wrong speed is a likely reason, and it adjusts the speed too. The same mechanism will later estimate sensor biases, tilt and scale, none of which is measured directly.

*Likely follow-up: "Derive the gain another way."* Choose $K$ to minimise the trace of the Joseph form, that is, the sum of the variances. The derivative with respect to $K$ is $-2P^-H^\top+2KS$; setting it to zero gives the same $K$. This argument does not need Gaussian noise. It shows that the Kalman filter is the best *linear* estimator for any noise with these covariances; only with Gaussian noise is it the best of all estimators.

*Likely follow-up: "Does the covariance depend on the measurements?"* In the linear filter it does not. Neither $S$, $K$ nor $P$ contains $z_t$, so one could compute them before the experiment. That is useful for planning (how accurate would a second sensor make us?), and it is also a warning: the filter does not notice by itself that its measurements are nonsense. We have to check that separately, which is the next subject.

### Is the filter honest? NEES and NIS

A filter reports an estimate and a covariance. It is **consistent** when the covariance describes the errors that it really makes. If it claims 10 cm and is usually wrong by 30 cm, it is **overconfident**. This is dangerous rather than only inaccurate: the gain becomes too small, and the filter then ignores the good measurements that could save it.

We test this in a simulation, where the truth is known. In one dimension, divide the squared error by the claimed variance. The average must be 1. For a state with $n$ entries, the corresponding number is the **normalised estimation error squared**,

```math
\mathrm{NEES}=e^\top P^{-1}e,\qquad e=x-\hat x .
```

For a consistent filter with Gaussian errors it follows the chi-square distribution with $n$ degrees of freedom (the distribution of a sum of $n$ squared standard Gaussian numbers), so its average is $n$. A larger average means overconfidence and a smaller one means excessive caution. With real data the truth is missing, but the innovation is always available. The **normalised innovation squared**, $\mathrm{NIS}=\nu^\top S^{-1}\nu$, should have as average the dimension of the measurement. The innovations should also be **white**: one innovation should not help to predict the next. If they stay positive for a long time, the model is missing something.

**Worked example.** In the car example the innovation was 1.5 with variance 3, so the NIS is $2.25/3=0.75$, an ordinary value for one measurement. An innovation of 6 would give 12. A chi-square variable with one degree of freedom is that large less than once in a thousand cases, so we would suspect a wrong measurement. Rejecting measurements by this rule is called **gating**, and we will use it often.

### Laboratory: a filter that lies about its sensor

The program tracks a constant-velocity target many times and computes the average NEES in three cases. In the first, the filter knows the true measurement noise. In the second, it believes that the variance is ten times smaller than it is, and in the third ten times larger.

```python
def run_kf(R_true, R_model, q=0.05, steps=300, runs=200, dt=0.1):
    F_ = np.array([[1, dt], [0, 1]]); H = np.array([[1.0, 0]])
    Q = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
    nees = []
    for _ in range(runs):
        x = np.zeros(2); xh = np.zeros(2); P = np.eye(2)
        for _ in range(steps):
            x = F_ @ x + rng.multivariate_normal(np.zeros(2), Q)
            z = H @ x + rng.normal(0, math.sqrt(R_true))
            xh = F_ @ xh; P = F_ @ P @ F_.T + Q
            S = H @ P @ H.T + R_model; K = P @ H.T / S
            xh = xh + (K * (z - H @ xh)).ravel(); P = (np.eye(2) - K @ H) @ P
        e = x - xh; nees.append(e @ np.linalg.solve(P, e))
    return np.mean(nees)
print("NEES (expect 2): correct R %.2f; R underestimated 10x %.2f; R overestimated 10x %.2f"
      % (run_kf(1.0, 1.0), run_kf(1.0, 0.1), run_kf(1.0, 10.0)))
```

**What it shows.** With the correct noise the average is 1.92, close to the expected 2. The filter that trusts its sensor too much reaches 11.96: its real squared errors are about six times what it claims. The filter that trusts its sensor too little gives 1.03: it is honest in the safe direction, but it wastes good data.

### The same update as a least-squares problem

There is a second road to the Kalman update, and it leads to the optimisation methods used later in the chapter. Ask which state $x$ is the best compromise between the prediction and the measurement. Each source complains about a proposed $x$ with a squared error, divided by its variance. The total complaint is

```math
J(x)=(x-\hat x^-)^\top(P^-)^{-1}(x-\hat x^-)+(z-Hx)^\top R^{-1}(z-Hx).
```

For Gaussian noise the posterior density is proportional to $\exp(-J(x)/2)$, so the state with the smallest cost is also the most probable one. It is the **maximum a posteriori** (MAP) estimate. Without the first term, we would look only at how well $x$ explains the measurement, which is the **maximum likelihood** estimate (MLE). The prior is the entire difference between the two.

For the cart, $J(x)=(x-10)^2/9+(14-x)^2$. Its derivative, $2(x-10)/9-2(14-x)$, is zero when $x-10=9(14-x)$, that is $10x=136$ and $x=13.6$: the same answer.

In general, setting the gradient to zero gives the **normal equations**

```math
\underbrace{\big((P^-)^{-1}+H^\top R^{-1}H\big)}_{\text{information }\Lambda}\ \hat x=(P^-)^{-1}\hat x^-+H^\top R^{-1}z,\qquad P=\Lambda^{-1}.
```

The matrix on the left adds the information of the prior and that of the measurement, exactly like $\tfrac19+1$. A matrix identity (the matrix inversion lemma, Exercise 155.22) proves that $P=\Lambda^{-1}$ is the same matrix as $(I-KH)P^-$.

Three uses follow. **First**, if $h$ is not linear, we can replace it by a straight line at the current guess, solve, move, and repeat. This is the **Gauss–Newton** method. The extended Kalman filter makes one such step; the **iterated** extended Kalman filter makes several (Bell and Cathey, 1993).

**Second**, a filter may store the **information matrix** $\Lambda=P^{-1}$ instead of $P$. Then adding a measurement is a cheap sum, while the prediction becomes expensive because it needs an inverse. The two matrices also have different zeros, and interviewers like to ask what they mean. Take a random walk with three steps, $x_1$, $x_2=x_1+w_2$, $x_3=x_2+w_3$, where each increment has variance 1. Then

```math
P=\begin{bmatrix}1&1&1\\1&2&2\\1&2&3\end{bmatrix},\qquad
P^{-1}=\begin{bmatrix}2&-1&0\\-1&2&-1\\0&-1&1\end{bmatrix}.
```

The covariance has no zero, since every position is correlated with every other. The information matrix has a zero between $x_1$ and $x_3$, because once we know $x_2$, the first position tells nothing more about the third. A zero in the covariance means "unrelated"; a zero in the information matrix means "unrelated *once the others are known*". Trajectories are chains, so their information matrices are almost empty, and this is why large systems are solved in the information form.

**Third**, numbers in a computer have limited precision. A state may contain metres with a variance near 1 and gyroscope biases with a variance near $10^{-10}$. A **square-root filter** stores a matrix $L$ with $P=LL^\top$ instead of $P$. In one dimension this means storing the standard deviation $10^{-5}$ instead of the variance $10^{-10}$. The range of the numbers is halved in powers of ten, so single precision on a small processor is enough, and $LL^\top$ can never have a negative variance.

### Choosing Q and R

The filter is only as good as its two noise matrices, and interviewers ask how they are chosen in practice. The measurement noise $R$ comes from the sensor: record it while nothing moves and compute the variance, or, for a tracked image point, use the typical error of the tracker (often 0.5 to 1.5 pixels). The process noise $Q$ comes from the IMU's noise figures, derived below, plus a margin for what the model leaves out, such as vibration.

Then we check with data. The innovations should have covariance $S$, average NIS equal to their dimension, and no memory. If the NIS is too large, some noise was set too small. Only the ratio matters for the gain (Exercise 155.1), so the NIS also fixes the overall size. There are automatic methods. **Covariance matching** compares the recent innovations with $S$ and adjusts $R$ or $Q$ while the filter runs. **Autocovariance least squares** (Odelson, Rajamani and Rawlings, 2006) estimates both afterwards from the correlation between successive innovations. Online adjustment needs care: one wild measurement looks like an increase of the noise, and the filter then ignores the good measurements that follow.

### Looking back: the smoother

A filter estimates the present from the past. When the recording is finished we also know the future, and it helps. If at noon you find your car's tank empty, you know more about how much fuel there was at eleven. A **smoother** runs a second pass from the end to the beginning. The **Rauch–Tung–Striebel** smoother corrects each filtered estimate by a fraction of the correction that its successor received:

```math
\hat x_{t\mid T}=\hat x_t+C_t\big(\hat x_{t+1\mid T}-\hat x^-_{t+1}\big),\qquad C_t=P_tF^\top(P^-_{t+1})^{-1}.
```

Here $\hat x_{t\mid T}$ is the estimate at time $t$ given all the data up to the last time $T$.

**Worked example.** At time $t$ the filter has the estimate 1 with variance 1. The model is $x_{t+1}=x_t+w$ with variance 1, so the prediction for the next time is 1 with variance 2. Later data show that the state at $t+1$ was really about 3. Then $C_t=1/2$, and the smoothed estimate is $1+\tfrac12(3-1)=2$. Half of the surprise is attributed to an error in our old estimate and half to the random step between the two times.

A flight controller cannot wait for the future and uses a filter. The computation of reference trajectories, calibration and map building happen after the recording, and use a smoother.

## Rotations and poses

So far the state was a list of ordinary numbers that we could add and average. An orientation is different. Take two compass headings of 359° and 1°. They are almost equal, and their average should be 0°, but the average of the numbers is 180°, the opposite direction. In three dimensions there are more surprises. Hold a book in front of you. Turn it 90° about the vertical axis and then 90° about the axis pointing to your right. Start again and exchange the two turns. The book ends up in a different position, so the order matters.

One could describe an orientation by three angles (yaw, pitch, roll). They work near level flight, but when the pitch reaches 90° the yaw and roll axes line up, one direction of motion is lost, and the derivatives become infinite. This is called **gimbal lock**. Estimators avoid it with a simple plan: *store* the orientation as a full rotation matrix or quaternion, which never has this problem, and *correct* it with a small vector of three numbers, which can be added and averaged. This section makes the plan precise.

### Rotation matrices and frames

A **frame** is a set of three perpendicular axes attached to something: the world, the robot's body, or the camera. A **rotation matrix** $R$ from body to world takes the coordinates of an arrow measured in the body frame and returns the coordinates of the same arrow in the world frame. Its three columns are the body's axes, written in world coordinates.

**Worked example.** A robot has turned 90° to the left. Its forward axis now points along the world's $y$ axis, and its left axis along the world's $-x$ axis. Therefore

```math
R=\begin{bmatrix}0&-1&0\\1&0&0\\0&0&1\end{bmatrix},\qquad
R\begin{bmatrix}1\\0\\0\end{bmatrix}=\begin{bmatrix}0\\1\\0\end{bmatrix}.
```

The columns have length one and are perpendicular, which in matrix form is $R^\top R=I$. So the inverse, which goes from world to body, is just the transpose. Mirror images also satisfy this equation; we exclude them by requiring $\det R=1$. The set of all such matrices is called $SO(3)$. The nine numbers obey six conditions, so a rotation has three free directions: it is a curved three-dimensional surface inside a nine-dimensional space. Adding two rotation matrices leaves the surface. Multiplying them stays on it. A set with such a multiplication and a smooth surface is called a **Lie group**.

### From a small turn to a matrix: hat, exp and log

Consider a body that spins with the angular velocity $\omega$, an arrow along the rotation axis whose length is the speed in radians per second. A point at position $p$ then moves with velocity $\omega\times p$, the cross product. The cross product with a fixed vector is linear in $p$, so we can write it as a matrix:

```math
\omega\times p=[\omega]_\times p,\qquad
[\omega]_\times=\begin{bmatrix}0&-\omega_3&\omega_2\\\omega_3&0&-\omega_1\\-\omega_2&\omega_1&0\end{bmatrix}.
```

The operator that turns a vector into this matrix is called **hat**, and the reverse is called **vee**, written $(\cdot)^\vee$. The matrix is skew-symmetric: its transpose is its negative. We will use one rule constantly: exchanging the two factors of a cross product changes the sign, $`[a]_\times b=-[b]_\times a`$.

A point that spins for one unit of time solves the differential equation $`\dot p=[\phi]_\times p`$. For a number $a$, the solution of $\dot p=ap$ is $p(1)=e^ap(0)$. For a matrix the same is true when the exponential is defined by its series $I+A+A^2/2!+A^3/3!+\dots$. So a rotation about the axis of $\phi$ by the angle $\theta=\lVert\phi\rVert$ is $`\exp([\phi]_\times)`$.

The series can be added up by hand. Let $`A=[\phi]_\times`$. Applying the cross product three times gives back the first one with a factor, $A^3=-\theta^2A$. Every odd power is then a multiple of $A$ and every even power a multiple of $A^2$. Collect them: the odd terms give $1-\theta^2/3!+\theta^4/5!-\dots=\sin\theta/\theta$, and the even ones $1/2!-\theta^2/4!+\dots=(1-\cos\theta)/\theta^2$. The result is **Rodrigues' formula**:

```math
\exp([\phi]_\times)=I+\frac{\sin\theta}{\theta}[\phi]_\times+\frac{1-\cos\theta}{\theta^2}[\phi]_\times^2 .
```

**Worked example.** Let $\phi=(0,0,\pi/2)$, so $\theta=\pi/2$, $\sin\theta=1$ and $\cos\theta=0$. The first term after $I$ is the hat matrix of $(0,0,1)$, whose top-left block is $`\begin{bmatrix}0&-1\cr 1&0\end{bmatrix}`$. The second is its square, with top-left block $-I$. The sum is the matrix of the robot that turned left by 90°.

The opposite direction, from the matrix to the vector, is the **logarithm**. The trace of Rodrigues' formula is $1+2\cos\theta$, which gives the angle, and the part of $R$ that changes sign under transposition gives the axis:

```math
\theta=\arccos\frac{\mathrm{tr}R-1}{2},\qquad \phi=\frac{\theta}{2\sin\theta}(R-R^\top)^\vee .
```

For $\theta$ near 0 the program replaces $\sin\theta/\theta$ and similar fractions by their first series terms, to avoid dividing zero by zero. The case near $\pi$ needs more thought.

### Why the logarithm is delicate near a half turn

For a rotation by $\theta$ about the unit axis $a$, the vector $(R-R^\top)^\vee/2$ equals $\sin\theta\thinspace a$. Near $\theta=\pi$ this vector is almost zero, although the rotation is as large as it can be. Dividing it by $\sin\theta$ divides a rounding error by a tiny number.

The symmetric part of $R$ still contains the axis. From Rodrigues' formula and the identity $`[a]_\times^2=aa^\top-I`$,

```math
\tfrac12(R+R^\top)=\cos\theta\thinspace I+(1-\cos\theta)\thinspace aa^\top .
```

Subtract the known multiple of $I$, divide by $1-\cos\theta$, which is near 2, and the matrix $aa^\top$ remains. Each of its columns is a multiple of $a$; take the longest one and make its length one. The product $aa^\top$ does not know the sign of $a$, so we use the small vector $\sin\theta\thinspace a$ to choose the sign. Exactly at $\pi$ both signs describe the same rotation. A test should therefore compare rotation matrices there, and not axis vectors.

*Likely follow-up: "Matrices or quaternions?"* A **unit quaternion** stores the same rotation in four numbers, $q=(\cos\tfrac\theta2,\ a\sin\tfrac\theta2)$. It is cheaper to multiply and easy to repair after rounding: divide by its length. It has one trap: $q$ and $-q$ are the same rotation, so a program that averages or compares quaternions must first bring them to the same sign. Matrices are more convenient in derivations. Libraries also disagree about the order of the four numbers (real part first or last), so check this before exchanging data.

### Small corrections: left or right

Let $\hat R$ be the current estimate and $\delta\theta$ a small vector that describes the error. There are two ways to attach it:

```math
\text{right:}\quad R=\hat R\exp([\delta\theta]_\times),\qquad\qquad \text{left:}\quad R=\exp([\delta\theta]_\times)\hat R .
```

In the right form the small turn happens first, in the body frame, so $\delta\theta$ is measured along the *body's* axes. In the left form the small turn is added at the end, along the *world's* axes.

**Worked example.** The robot has turned left by 90°. Add a small roll about its own forward axis: the right form has $\delta\theta=(\epsilon,0,0)$. The robot's forward axis is the world's $y$ axis, so the same physical turn in the left form is $(0,\epsilon,0)$. This is $\hat R$ times the first vector. In general

```math
\hat R\exp([\delta\theta]_\times)=\exp([\hat R\thinspace\delta\theta]_\times)\hat R ,
```

and the reason is that rotating a cross product is the same as taking the cross product of the rotated arrows, $`R[\phi]_\times R^\top=[R\phi]_\times`$. The matrix that converts right corrections into left ones is called the **adjoint** of the group. For $SO(3)$ it is $\hat R$ itself, and a covariance changes accordingly: $`\Sigma_{\text{left}}=\hat R\thinspace\Sigma_{\text{right}}\hat R^\top`$.

Neither choice is better in general, but one must be used everywhere. Mixing them is a very common error, and the laboratory below shows why it is hard to notice.

### When the rotation is not small: the Jacobian of exp

For numbers, $e^{a+b}=e^ae^b$. For rotations this fails, since the order of turns matters. If we change a large rotation vector $\phi$ by a small $\delta\phi$, the extra turn is not $\delta\phi$ but a slightly rotated and shortened version of it:

```math
\exp([\phi+\delta\phi]_\times)\approx\exp([\phi]_\times)\exp([J_r(\phi)\delta\phi]_\times).
```

The matrix $J_r$ is the **right Jacobian** of $SO(3)$. There is a picture for it. Imagine turning from 0 to $\phi$ in many small steps. The change $\delta\phi$ is spread evenly over these steps. Each small piece is carried along by the rotation that is still to come, and the total is the average of all these rotated pieces:

```math
J_l(\phi)=\int_0^1\exp(s[\phi]_\times)\thinspace ds,\qquad J_r(\phi)=J_l(-\phi).
```

The left version $J_l$ averages forwards and the right version backwards. Integrating Rodrigues' formula term by term gives the closed form

```math
J_l(\phi)=I+\frac{1-\cos\theta}{\theta^2}[\phi]_\times+\frac{\theta-\sin\theta}{\theta^3}[\phi]_\times^2 .
```

To get $J_r$, change the sign of the middle term. For a small angle both are nearly the identity, $`J_l\approx I+\tfrac12[\phi]_\times`$, and code that forgets them works well until the turns between two states become large. The inverse is also known in closed form, $`J_r^{-1}(\phi)=I+\tfrac12[\phi]_\times+\big(\tfrac1{\theta^2}-\tfrac{1+\cos\theta}{2\theta\sin\theta}\big)[\phi]_\times^2`$, and is needed when we differentiate a logarithm. One more identity will help later. Integrate the derivative of $`\exp(s[\phi]_\times)`$ from 0 to 1 to get

```math
J_l(\phi)[\phi]_\times=\exp([\phi]_\times)-I .
```

### Poses: rotation and translation together

A **pose** contains an orientation and a position. We write it as a $4\times4$ matrix that acts on points with an added 1:

```math
T=\begin{bmatrix}R&t\\0&1\end{bmatrix},\qquad
\begin{bmatrix}Rp+t\\1\end{bmatrix}=T\begin{bmatrix}p\\1\end{bmatrix}.
```

Poses are chained by multiplication. With $`T_{wb}`$ for "body to world" and $`T_{bc}`$ for "camera to body", the camera in the world is $`T_{wc}=T_{wb}T_{bc}`$; neighbouring letters must match, which is an easy way to find errors. The set of poses is called $SE(3)$. The inverse is not the transpose this time: $T^{-1}$ has the rotation $R^\top$ and the translation $-R^\top t$.

The exponential takes six numbers $\xi=(\rho,\phi)$, a constant forward velocity $\rho$ and a constant turning velocity $\phi$, both in the body frame, applied for one unit of time:

```math
\exp(\xi^\wedge)=\begin{bmatrix}\exp([\phi]_\times)&J_l(\phi)\rho\\0&1\end{bmatrix}.
```

The final translation is not $\rho$, since the body turns while it moves. It is the average over all intermediate directions, which is exactly $J_l(\phi)\rho$.

**Worked example.** A car drives forward with $\rho=(\pi/2,0,0)$ and turns left by $\phi=(0,0,\pi/2)$ in the same time. It drives a quarter of a circle with length $\pi/2$, and so with radius 1. A quarter circle of radius 1 ends one metre ahead and one metre to the left. The formula agrees: with $\theta=\pi/2$ the first column of $J_l$ is $(\sin\theta/\theta,\ (1-\cos\theta)/\theta,\ 0)=(2/\pi,2/\pi,0)$, and multiplied by $\pi/2$ this is $(1,1,0)$.

The adjoint of a pose is $`\mathrm{Ad}_T=\begin{bmatrix}R&[t]_\times R\cr 0&R\end{bmatrix}`$ for the order $(\rho,\phi)$. It moves a small motion from one frame to another. The term with $`[t]_\times`$ says that a small rotation far from the origin also produces a displacement, like the end of a long stick. Many systems treat rotation on the group and add translations like ordinary vectors. That is allowed, if it is done everywhere in the same way. An inertial navigation filter can go in the other direction and put rotation, velocity and position into one $5\times5$ matrix, an "extended pose" in a group called $SE_2(3)$; the invariant filter below uses it.

### The derivative that interviewers ask for: a pixel and a pose

A camera sees a known point. How does the pixel move when the camera pose changes a little? This derivative is the core of visual odometry, bundle adjustment and camera calibration, and it is a frequent whiteboard question. We follow four steps.

**Step 1, say the convention.** The pose $(R,t)$ goes from camera to world. A world point $p_w$ then has the camera coordinates $p_c=R^\top(p_w-t)=(X,Y,Z)$, with $Z$ the depth. The pinhole camera divides by the depth and scales to pixels:

```math
\pi(p_c)=\begin{bmatrix}f_xX/Z+c_x\\f_yY/Z+c_y\end{bmatrix}.
```

Here $f_x,f_y$ are focal lengths in pixels and $(c_x,c_y)$ is the image centre. The **reprojection residual** is the measured pixel minus the predicted one, $r=z-\pi(p_c)$.

**Step 2, move the camera a little.** Use the right form: replace $R$ by $`R\exp([\delta\theta]_\times)`$ and $t$ by $t+R\thinspace\delta\rho$, where $\delta\rho$ is a small displacement along the camera's own axes. For small angles $`\exp(-[\delta\theta]_\times)\approx I-[\delta\theta]_\times`$. Then

```math
p_c'\approx(I-[\delta\theta]_\times)R^\top(p_w-t-R\delta\rho)=(I-[\delta\theta]_\times)(p_c-\delta\rho)\approx p_c-\delta\rho+[p_c]_\times\delta\theta .
```

In the last step we dropped the product of two small quantities and used the sign rule, $`-[\delta\theta]_\times p_c=[p_c]_\times\delta\theta`$. The derivative of $p_c$ is therefore the $3\times6$ matrix $`[\ -I\quad[p_c]_\times\ ]`$.

**Step 3, move the point in the image.** Differentiate $\pi$ with respect to $X$, $Y$ and $Z$:

```math
J_\pi=\begin{bmatrix}f_x/Z&0&-f_xX/Z^2\\0&f_y/Z&-f_yY/Z^2\end{bmatrix}.
```

**Step 4, chain them.** The residual has a minus sign in front of $\pi$, so

```math
\frac{\partial r}{\partial(\delta\rho,\delta\theta)}=-J_\pi\begin{bmatrix}-I&[p_c]_\times\end{bmatrix},\qquad
\frac{\partial r}{\partial p_w}=-J_\pi R^\top .
```

**Worked example.** Let $f_x=f_y=500$ and $p_c=(1,\ 0.5,\ 5)$, in metres. The first row of $J_\pi$ is $(100,\ 0,\ -20)$ pixels per metre. If the camera moves 1 cm to its right, the point moves 1 cm to the left in the camera frame, and the pixel shifts by $100\cdot(-0.01)=-1$ pixel. If the camera instead turns by 0.01 rad about its vertical axis, $`[p_c]_\times\delta\theta=(1,0.5,5)\times(0,0.01,0)=(-0.05,0,0.01)`$, and the pixel shifts by $100\cdot(-0.05)-20\cdot0.01=-5.2$ pixels. A turn of about half a degree moves the image five times as much as a sideways step of 1 cm. A distant point would show the turn and not the step. For this reason cameras measure rotation very well and need nearby points, or large motions, to measure translation.

*Likely follow-up: "What changes with left perturbations?"* The derivative with respect to the rotation becomes $`R^\top[p_w-t]_\times`$ and the one with respect to the translation $-R^\top$. They describe the same motion with world axes instead of camera axes. An answer without a stated convention is neither right nor wrong. In an interview, say the convention first, and then say how you would test the result: compare it with a finite difference that uses the library's own update rule.

### Laboratory: exp, log and a deliberate convention error

The program implements the maps above and compares each one with a direct numerical calculation. At the end it finds a camera pose from known points twice, starting from the same guess. The second solver contains a planted error: the derivative assumes right corrections, but the correction is applied on the left.

```python
def hat(w): return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
def vee(W): return np.array([W[2, 1], W[0, 2], W[1, 0]])
def so3_exp(w):
    th = np.linalg.norm(w); W = hat(w)
    if th < 1e-8: return np.eye(3) + W + W @ W / 2
    return np.eye(3) + math.sin(th) / th * W + (1 - math.cos(th)) / th ** 2 * W @ W
def so3_log(R):
    cosine = np.clip((np.trace(R) - 1) / 2, -1, 1)
    skew_axis = vee(R - R.T) / 2
    sine = np.linalg.norm(skew_axis)
    angle = math.atan2(sine, cosine)
    if angle < 1e-8:
        return skew_axis
    if math.pi - angle < 1e-6:
        axis_outer = ((R + R.T) / 2 - cosine * np.eye(3)) / (1 - cosine)
        index = np.argmax(np.diag(axis_outer))
        axis = axis_outer[:, index]
        axis = axis / np.linalg.norm(axis)
        if axis @ skew_axis < 0:
            axis = -axis
        return angle * axis
    return (angle / sine) * skew_axis

test_axis = np.array([1.0, -2.0, 3.0]) / math.sqrt(14)
for test_offset in (0.0, 1e-9, 1e-7, 9e-7, 1.1e-6):
    test_R = so3_exp((math.pi - test_offset) * test_axis)
    assert np.allclose(so3_exp(so3_log(test_R)), test_R, atol=1e-9, rtol=0.0)

def Jr(w):
    th = np.linalg.norm(w); W = hat(w)
    if th < 1e-8: return np.eye(3) - W / 2
    return np.eye(3) - (1 - math.cos(th)) / th ** 2 * W + (th - math.sin(th)) / th ** 3 * W @ W
def Jr_inv(w):
    th = np.linalg.norm(w); W = hat(w)
    if th < 1e-8: return np.eye(3) + W / 2
    return np.eye(3) + W / 2 + (1 / th ** 2 - (1 + math.cos(th)) / (2 * th * math.sin(th))) * W @ W
def Jl(w): return Jr(-w)
rl = np.random.default_rng(1551)
worst = dict(exp_log=0.0, jacobian=0.0, jr_inverse=0.0, adjoint=0.0)
for _ in range(200):
    w = rl.normal(size=3); w *= rl.uniform(0.01, 3.1) / np.linalg.norm(w); d = rl.normal(size=3) * 1e-6
    worst['exp_log'] = max(worst['exp_log'], np.abs(so3_log(so3_exp(w)) - w).max())
    worst['jacobian'] = max(worst['jacobian'], np.abs(so3_exp(w + d) - so3_exp(w) @ so3_exp(Jr(w) @ d)).max() / 1e-6)
    worst['jr_inverse'] = max(worst['jr_inverse'], np.abs(Jr_inv(w) @ Jr(w) - np.eye(3)).max())
    Rr = so3_exp(rl.normal(size=3)); worst['adjoint'] = max(worst['adjoint'], np.abs(Rr @ so3_exp(w) @ Rr.T - so3_exp(Rr @ w)).max())
print({k: '%.1e' % v for k, v in worst.items()}, "(the Jacobian entry is a first-order residual divided by the step)")
w = np.array([1.0, 2, 2]) / 3 * (math.pi - 1e-7)
print("log near pi: error %.1e" % np.abs(so3_log(so3_exp(w)) - w).max())
fxp = fyp = 500.0; cxp, cyp = 320.0, 240.0
def project_cw(R, t, pw):                         # (R, t) is the camera-to-world pose
    pc = R.T @ (pw - t); return np.array([fxp * pc[0] / pc[2] + cxp, fyp * pc[1] / pc[2] + cyp]), pc
def retract_right(R, t, xi): return R @ so3_exp(xi[3:]), t + R @ xi[:3]
def reproj_jac(R, t, pw):                         # d(projection)/d(drho, dtheta) for a right perturbation
    _, pc = project_cw(R, t, pw); X, Y, Z = pc
    Jpi = np.array([[fxp / Z, 0, -fxp * X / Z ** 2], [0, fyp / Z, -fyp * Y / Z ** 2]])
    return Jpi @ np.hstack([-np.eye(3), hat(pc)])
R0, t0, pw0 = so3_exp(np.array([0.1, -0.2, 0.3])), np.array([0.5, -0.2, -3.0]), np.array([0.3, 0.4, 2.0])
Jn = np.zeros((2, 6)); u0 = project_cw(R0, t0, pw0)[0]
for k in range(6):
    e = np.zeros(6); e[k] = 1e-6; Jn[:, k] = (project_cw(*retract_right(R0, t0, e), pw0)[0] - u0) / 1e-6
print("reprojection Jacobian vs finite differences: relative error %.1e" % (np.abs(Jn - reproj_jac(R0, t0, pw0)).max() / np.abs(Jn).max()))
pts_pnp = rl.uniform([-2, -2, 4], [2, 2, 8], (40, 3))
R_true, t_true = so3_exp(np.array([0.05, -0.1, 0.2])), np.array([0.2, 0.1, -0.5])
obs_pnp = np.array([project_cw(R_true, t_true, p)[0] for p in pts_pnp]) + rl.normal(0, 0.5, (40, 2))
def gauss_newton_pnp(update, iters=15):
    R, t = so3_exp(np.array([0.3, 0.2, -0.3])), np.array([0.6, -0.4, 0.4]); hist = []
    for _ in range(iters):
        Hn = np.zeros((6, 6)); b = np.zeros(6); cost = 0.0
        for p, z in zip(pts_pnp, obs_pnp):
            u, _ = project_cw(R, t, p); r = z - u; J = -reproj_jac(R, t, p)
            Hn += J.T @ J; b += J.T @ r; cost += r @ r
        hist.append(math.sqrt(cost / len(pts_pnp))); R, t = update(R, t, np.linalg.solve(Hn, -b))
    return hist
print("RMS reprojection error per iteration, consistent convention:", np.round(gauss_newton_pnp(retract_right)[:8], 2))
print("RMS reprojection error per iteration, left update:          ",
      np.round(gauss_newton_pnp(lambda R, t, xi: (so3_exp(xi[3:]) @ R, t + xi[:3]))[:8], 2))
```

**What it shows.** The logarithm undoes the exponential to about $2\times10^{-15}$, also close to a half turn, and the analytic derivative agrees with finite differences to a relative error of $2\times10^{-7}$. The correct pose solver reaches the noise level, 0.72 pixels, after four or five iterations. The solver with the convention error also reaches it, only two iterations later. This is why the error survives testing. The optimiser still converges, a little more slowly, and the only lasting damage is a covariance expressed in the wrong frame, which nobody looks at until the filter that uses it becomes overconfident.

## Filters for curved models

### The extended Kalman filter

The Kalman filter needs straight-line models. Most sensors are not like that: a camera divides by the depth, and a radar measures a distance, which contains a square root. The **extended Kalman filter** (EKF) replaces each curve by its tangent at the current estimate. The means go through the true functions, and the covariances through the tangents:

```math
\hat x^-=f(\hat x,u),\quad P^-=FPF^\top+Q,\qquad
\nu=z-h(\hat x^-),\quad K=P^-H^\top(HP^-H^\top+R)^{-1},
```

where $F$ is the derivative of $f$ at $\hat x$ and $H$ the derivative of $h$ at $\hat x^-$.

**Worked example.** A robot moves along a straight wall, at position $x$. A radio beacon hangs 3 m away from the wall, opposite the point 0, and measures the distance $h(x)=\sqrt{x^2+9}$. The prediction is $\hat x^-=4$ m with variance 1. The expected distance is $\sqrt{16+9}=5$ m, and the slope is $H=x/\sqrt{x^2+9}=4/5=0.8$. The beacon reports 5.2 m with variance 0.01. Then $S=0.8^2\cdot1+0.01=0.65$, the gain is $0.8/0.65=1.231$, and the estimate is $4+1.231\cdot0.2=4.246$ m. Solving $\sqrt{x^2+9}=5.2$ directly gives 4.247 m, so here the tangent was a good replacement.

Now suppose that the prediction was $\hat x^-=0$. The slope there is 0. The filter concludes that the beacon says nothing about $x$ and does not move, although a distance of 5.2 m clearly says that the robot is about 4.2 m away on one side or the other. This is the typical failure: the EKF is good when the error is small compared with the bend of the curve, and it can be badly wrong, *and confident*, when it is not. The **iterated EKF** draws a new tangent at the improved estimate and repeats the update, which helps when the measurement is precise and the prior is vague. It would not help at the point 0, where the slope is exactly zero and there are two answers.

### Sigma points: move samples instead of tangents

The **unscented Kalman filter** (UKF; Julier and Uhlmann, 1997) does not use derivatives. It picks a few points that have exactly the mean and covariance of the current belief, sends each through the true function, and computes the mean and covariance of the results. For $n$ unknowns it uses $2n+1$ **sigma points**: the mean, and pairs on both sides of it,

```math
\mathcal X_0=\hat x,\qquad \mathcal X_{\pm i}=\hat x\pm\Big(\sqrt{(n+\lambda)P}\Big)_i,\qquad W_0=\frac{\lambda}{n+\lambda},\quad W_{\pm i}=\frac1{2(n+\lambda)} .
```

The square root is a matrix square root (usually a Cholesky factor), the index $i$ takes its column, and $\lambda$ sets how far away the points lie. It is often written as $\lambda=\alpha^2(n+\kappa)-n$ with two tuning constants.

**Worked example.** Let $x$ have mean 1 and variance 1, and let $y=x^2$. The true mean of $y$ is $1^2+1=2$, and its true variance for a Gaussian $x$ is $4\cdot1\cdot1+2=6$. The EKF passes the mean through the function and says 1. Its slope is 2, so its variance is 4. Both are wrong. The UKF with $\lambda=2$ uses the points $1$ and $1\pm\sqrt3$ with weights $\tfrac23,\tfrac16,\tfrac16$. Their squares are $1$, $7.464$ and $0.536$; the weighted mean is $0.667+1.244+0.089=2$ and the weighted variance is 6. Both are right.

Two cautions belong to a full answer. The weight $W_0$ can be negative (for a small $\alpha$), and then the computed covariance may have a negative variance; square-root versions protect against this. And rotations must not be averaged entry by entry: create the sigma points as $`\hat R\exp([\delta\theta_i]_\times)`$ and average their logarithms around the current mean, repeating until the mean stops moving. For visual–inertial odometry the UKF usually brings little, because the strongest curve is in the camera model and iterating handles it. It is attractive when derivatives are hard to obtain or when the updates are rare and the uncertainty is large.

*Likely follow-up: "EKF or UKF: which is more expensive?"* Both contain matrix operations whose cost grows with $n^3$. The UKF evaluates the model $2n+1$ times, 31 times for fifteen unknowns, while the EKF evaluates it once together with its derivative. If the derivative is available and cheap, the EKF is usually faster.

## The inertial sensor

### What an IMU really measures

A gyroscope measures the angular velocity of the device in its own frame. An accelerometer does not measure acceleration. It measures **specific force**: the push that the device feels, which is the acceleration minus gravity. A phone lying on a table does not accelerate, but the table pushes it upwards, and its accelerometer shows 9.81 m/s² upwards. A phone in free fall shows zero.

Let $g=(0,0,-9.81)$ m/s² be gravity in a world frame with $z$ upwards, $R$ the rotation from body to world, and $a$ the true acceleration in the world. The measured values are

```math
\omega_m=\omega+b_g+n_g,\qquad f_m=R^\top(a-g)+b_a+n_a .
```

Each contains a quickly varying noise ($n_g,n_a$) and a **bias** ($b_g,b_a$), an offset that changes slowly over minutes and with temperature. To navigate, we turn the measured force into the world frame and add gravity back: $a=R(f_m-b_a)+g$ (ignoring noise). Integrate once for the velocity and once more for the position.

### Why an IMU alone gets lost

The integration also integrates the errors. A constant accelerometer bias $b_a$ gives the velocity error $b_at$ and the position error $\tfrac12b_at^2$. A gyroscope bias is worse. It tilts the estimated orientation by $b_gt$, and a tilted estimate subtracts gravity in the wrong direction. A small part of gravity, about $g\cdot b_gt$, is left over and looks like a horizontal acceleration. Integrating $gb_gt$ twice gives $\tfrac16gb_gt^3$.

**Worked example.** After 60 s, an accelerometer bias of 0.02 m/s² gives $\tfrac12\cdot0.02\cdot3600=36$ m. A gyroscope bias of 0.01 degrees per second is $1.745\times10^{-4}$ rad/s, and gives $\tfrac16\cdot9.81\cdot1.745\times10^{-4}\cdot216{,}000=61.6$ m. The tilt by then is only 0.6 degrees. The error grows with the cube of the time: after 6 s it is a thousand times smaller, 6 cm. So an IMU is excellent for a second, and useless after a minute. A camera is the opposite: slow, but it does not forget where the wall was.

```python
g, ba, bg = 9.81, 0.02, math.radians(0.01)            # 0.02 m/s^2 accel bias, 0.01 deg/s gyro bias
dt = 0.005; t_end = 60.0; n = int(t_end / dt)
pa = va = 0.0; pg = vg = 0.0; tilt = 0.0
for _ in range(n):
    va += ba * dt; pa += va * dt
    tilt += bg * dt; vg += g * math.sin(tilt) * dt; pg += vg * dt
print("after 60 s: accel-bias drift %.1f m (formula %.1f), gyro-bias drift %.2f m (formula %.2f)"
      % (pa, 0.5 * ba * t_end ** 2, pg, g * bg * t_end ** 3 / 6))
```

The numerical integration gives 36.0 m and 61.65 m, as the formulas say. Inertial systems therefore always estimate the biases while they run, with the help of another sensor.

### From a datasheet to the matrix Q

The noise of an IMU is measured with a long recording at rest. Cut it into windows of length $\tau$ and average each window. The **Allan variance** $\sigma^2(\tau)$ is half the average squared difference between *neighbouring* window averages. For example, the averages 1, 3, 2, 4 have neighbour differences 2, −1, 2, with mean square 3, so the Allan variance is 1.5. Differences between neighbours are used because a slowly drifting bias would otherwise dominate the ordinary variance.

Plot its square root, the **Allan deviation**, against $\tau$ on logarithmic axes. For short windows, averaging removes the fast noise and the curve falls with slope $-\tfrac12$, since the average of $n$ independent numbers has a standard deviation smaller by $\sqrt n$. The height of this line at $\tau=1$ s is the **noise density**, $\sigma_g$ for the gyroscope and $\sigma_a$ for the accelerometer. For long windows, the wandering bias takes over and the curve rises with slope $+\tfrac12$; that line gives the density of the bias random walk, $`\sigma_{bg}`$ or $`\sigma_{ba}`$. The flat bottom between them is called the bias instability. Many filters have no separate term for it and include it by choosing a larger random walk.

The units cause many errors. The gyroscope density has the unit rad/s/$`\sqrt{\text{Hz}}`$, which is the same as rad/$`\sqrt{\text{s}}`$. Datasheets often write it as an angle random walk in degrees per square root of an hour, and 1 deg/$`\sqrt{\text{h}}`$ is $2.9\times10^{-4}$ rad/$`\sqrt{\text{s}}`$. One sample at the period $\Delta t$ has the standard deviation $\sigma_g/\sqrt{\Delta t}$: faster sampling averages less inside each sample, so each sample is noisier. The angle error from one step is that noise times $\Delta t$, and its variance is

```math
\Big(\frac{\sigma_g}{\sqrt{\Delta t}}\Big)^2\Delta t^2=\sigma_g^2\Delta t .
```

This is the entry of $Q$ for one step. Adding up the steps of $t$ seconds gives $\sigma_g^2t$, whatever the sampling rate.

**Worked example.** A gyroscope has the density 0.01 deg/s/$`\sqrt{\text{Hz}}`$. At 200 Hz each sample has a noise of $0.01\sqrt{200}=0.14$ deg/s. After 100 s of integration the angle has a standard deviation of $0.01\sqrt{100}=0.1$ degrees.

Datasheets describe a sensor at rest and at constant temperature. On a real vehicle there is vibration, warming and a small scale error, so filters use larger values, commonly by a factor between 2 and 10, and check the choice with the NIS.

### A measurement that arrives late

A device rotates in a plane. At time zero its heading is estimated as 0 with variance 0.04 rad². The gyroscope reports a constant 0.2 rad/s, and the process noise adds 0.01 rad² per second. A camera reports a heading of 0.10 rad with variance 0.007 rad². The picture was taken at 0.3 s, but because of image processing the result reaches the filter at 0.5 s. What is the heading at 0.5 s?

**Use the time at which the picture was taken.** At 0.3 s the prediction was $0.2\cdot0.3=0.06$ rad with variance $0.04+0.003=0.043$. The innovation is $0.10-0.06=0.04$ and the gain is $0.043/(0.043+0.007)=0.86$. The corrected heading at 0.3 s is $0.06+0.86\cdot0.04=0.0944$ rad, with variance $0.14\cdot0.043=0.00602$. Now repeat the last 0.2 s of motion: the heading becomes $0.0944+0.04=0.1344$ rad and the variance $0.00602+0.002=0.00802$ rad².

**What happens if we use the arrival time.** At 0.5 s the prediction is 0.10 rad, and the camera says 0.10 rad. The innovation is zero. The filter changes nothing and even becomes more confident, although the camera had shown that it was wrong by about 0.04 rad.

So a filter keeps a short history of its states and of the IMU readings. When a late measurement arrives, it goes back, corrects, and replays the history. A second method, **state cloning**, keeps a copy of the pose at the moment of the picture inside the state, and corrects the copy; the correlation between copy and present carries the correction forward. The multi-state filter below is built on this idea.

```python
prediction = 0.2 * 0.3
predicted_variance = 0.04 + 0.01 * 0.3
gain = predicted_variance / (predicted_variance + 0.007)
corrected = prediction + gain * (0.10 - prediction)
variance = (1 - gain) * predicted_variance
remaining_time = 0.5 - 0.3
assert math.isclose(corrected + 0.2 * remaining_time, 0.1344)
assert math.isclose(variance + 0.01 * remaining_time, 0.00802)
assert math.isclose(0.10 - 0.2 * 0.5, 0.0, abs_tol=1e-12)
```

## The error-state Kalman filter for inertial navigation

Most systems that combine an IMU with a camera, a lidar or a satellite receiver contain the filter of this section. "Write down the error dynamics of an IMU filter" is a standard question for these jobs.

### The idea

Orientation cannot be added like a vector, but a *small error* of orientation can. So we split the state in two parts. The **nominal state** is our best guess, with a full rotation matrix. The IMU moves it forward, as if there were no noise. The **error state** is the small difference between truth and guess. The Kalman filter works only on the error state.

The nominal state is $\hat x=(\hat p,\hat v,\hat R,\hat b_a,\hat b_g)$: position, velocity, rotation from body to world, and the two biases. The error state has fifteen numbers, $\delta x=(\delta p,\delta v,\delta\theta,\delta b_a,\delta b_g)$, defined by

```math
p=\hat p+\delta p,\quad v=\hat v+\delta v,\quad R=\hat R\exp([\delta\theta]_\times),\quad b_a=\hat b_a+\delta b_a,\quad b_g=\hat b_g+\delta b_g .
```

This has three advantages. The attitude error has three numbers and is far from any gimbal lock. The errors are small, so tangents are accurate. And the errors change slowly, so corrections can arrive much less often than IMU samples.

### How the errors grow

The true motion obeys $\dot p=v$, $\dot v=R(f_m-b_a-n_a)+g$ and $`\dot R=R[\omega_m-b_g-n_g]_\times`$. The nominal state obeys the same equations with the estimated biases and without noise. Subtract the two and keep only terms with one small factor.

**Position.** The difference of the two equations is $\dot{\delta p}=\delta v$.

**Velocity.** Let $\hat f=f_m-\hat b_a$ be the measured force after removing the estimated bias. The true force is $\hat f-\delta b_a-n_a$, and the true rotation is about $`\hat R(I+[\delta\theta]_\times)`$. So

```math
\dot v=\hat R(I+[\delta\theta]_\times)(\hat f-\delta b_a-n_a)+g .
```

Multiply out. The term $\hat R\hat f+g$ is the nominal acceleration and disappears in the subtraction. Products of two small terms are dropped. With $`[\delta\theta]_\times\hat f=-[\hat f]_\times\delta\theta`$ the rest is

```math
\dot{\delta v}=-\hat R[\hat f]_\times\delta\theta-\hat R\thinspace\delta b_a-\hat R\thinspace n_a .
```

**Attitude.** Suppose first that the gyroscope is perfect, and turn the body. The error $\delta\theta$ is an arrow measured along the body's axes. The arrow keeps its direction in the world while the axes turn under it, so in body coordinates it seems to turn the other way: $`-[\hat\omega]_\times\delta\theta`$, with $\hat\omega=\omega_m-\hat b_g$. The unknown part of the gyroscope signal adds directly to the error. Together

```math
\dot{\delta\theta}=-[\hat\omega]_\times\delta\theta-\delta b_g-n_g .
```

The same result follows by algebra. Differentiate $`R=\hat R\exp([\delta\theta]_\times)`$ on both sides, insert the two equations for $\dot R$, and keep first-order terms (Exercise 155.32 asks for the steps).

**Biases.** They are modelled as random walks: $`\dot{\delta b_a}=n_{ba}`$ and $`\dot{\delta b_g}=n_{bg}`$.

Collected in one matrix, $\dot{\delta x}=F\delta x+Gn$ with

```math
F=\begin{bmatrix}0&I&0&0&0\\0&0&-\hat R[\hat f]_\times&-\hat R&0\\0&0&-[\hat\omega]_\times&0&-I\\0&0&0&0&0\\0&0&0&0&0\end{bmatrix}.
```

Read it row by row, as you would explain it in an interview. A velocity error moves the position. An attitude error turns the measured force, which near hover is mostly the reaction to gravity, so a tilt creates a false horizontal acceleration. An accelerometer bias creates a false acceleration, and a gyroscope bias a growing attitude error.

**Worked example.** A drone hovers level, so $\hat R=I$ and $\hat f=(0,0,9.81)$. Let the attitude error be 1 mrad about the $y$ axis. Then $`-[\hat f]_\times\delta\theta=\delta\theta\times\hat f=(0,0.001,0)\times(0,0,9.81)=(0.00981,0,0)`$ m/s². In one minute this makes a velocity error of 0.59 m/s along $x$. The same coupling works for us in the other direction. If a camera shows that the velocity is wrong by a growing amount, the filter concludes that its tilt is wrong. That is how roll and pitch are corrected without any tilt sensor. A yaw error is a turn about $\hat f$ itself; the cross product is zero, and hovering tells nothing about it.

### One step of the filter

**Propagate.** Over one IMU period, the error moves with the matrix $\Phi=\exp(F\Delta t)\approx I+F\Delta t$, and the covariance follows $P\leftarrow\Phi P\Phi^\top+Q_d$ with $Q_d\approx GQ_cG^\top\Delta t$. Here $Q_c$ is diagonal and contains the squared densities of the previous section. At several hundred hertz this first-order version is accurate. At 20 to 50 Hz one includes the next terms, or computes both matrices exactly with Van Loan's method, which reads them from the exponential of a larger matrix. The neglected terms of $Q_d$ mainly describe how the force noise reaches velocity and position together within one step.

**Update.** A measurement $z=h(x)+v$ is compared with $h(\hat x)$. Its derivative $H$ is taken with respect to the *error state*; for a camera this is the reprojection Jacobian above. The ordinary Kalman update returns an estimated error $\delta\hat x$.

**Inject and reset.** Move the estimated error into the nominal state, $\hat p\leftarrow\hat p+\delta\hat p$, $`\hat R\leftarrow\hat R\exp([\delta\hat\theta]_\times)`$ and so on, and set the error to zero. The attitude error is now measured from a slightly rotated body, so strictly the covariance has to be rotated as well: $P\leftarrow G_rPG_r^\top$, where $G_r$ is the identity except for the attitude block $`I-\tfrac12[\delta\hat\theta]_\times`$ (Solà, 2017). For small corrections this changes almost nothing. It can matter after a large one, for example during the first seconds.

### Laboratory: one minute of flight

The program simulates 60 s of three-dimensional motion with a 100 Hz IMU, biases that wander, and a position measurement ten times per second with 5 cm noise, as from a motion-capture room. It repeats the flight 30 times.

```python
GRAV = np.array([0, 0, -9.81])
sg_d, sa_d, swg_d, swa_d = 2e-3, 2e-2, 2e-5, 4e-4        # noise densities: gyro, accel, gyro-bias walk, accel-bias walk
dt_imu, pos_every, sig_pos = 0.01, 10, 0.05
Qd_imu = np.diag(np.r_[np.zeros(3), np.full(3, sa_d ** 2), np.full(3, sg_d ** 2), np.full(3, swa_d ** 2), np.full(3, swg_d ** 2)]) * dt_imu
def eskf_F(Rh, f_hat, w_hat):
    F = np.zeros((15, 15)); F[0:3, 3:6] = np.eye(3)                     # order: dp, dv, dtheta, dba, dbg
    F[3:6, 6:9] = -Rh @ hat(f_hat); F[3:6, 9:12] = -Rh
    F[6:9, 6:9] = -hat(w_hat); F[6:9, 12:15] = -np.eye(3)
    return F
def run_eskf(seed, reset_jacobian=True, T_end=60.0):
    r = np.random.default_rng(seed)
    bg, ba = r.normal(0, 0.01, 3), r.normal(0, 0.1, 3)
    Rt, vt, pt = np.eye(3), np.zeros(3), np.zeros(3)
    Rh, vh, ph, bgh, bah = so3_exp(r.normal(0, 1e-3, 3)).T, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    P = np.diag(np.r_[np.full(3, 1e-4), np.full(3, 1e-4), np.full(3, 1e-6), np.full(3, 0.1 ** 2), np.full(3, 0.01 ** 2)])
    out = []
    for k in range(int(T_end / dt_imu)):
        t = k * dt_imu
        w = np.array([0.6 * math.sin(0.7 * t), 0.5 * math.cos(0.5 * t), 0.4 * math.sin(0.3 * t + 1)])
        aw = np.array([1.5 * math.sin(0.4 * t), 1.2 * math.cos(0.33 * t), 0.5 * math.sin(0.9 * t)])
        wm = w + bg + r.normal(0, sg_d / math.sqrt(dt_imu), 3)
        fm = Rt.T @ (aw - GRAV) + ba + r.normal(0, sa_d / math.sqrt(dt_imu), 3)
        pt = pt + vt * dt_imu + 0.5 * aw * dt_imu ** 2; vt = vt + aw * dt_imu; Rt = Rt @ so3_exp(w * dt_imu)
        bg = bg + r.normal(0, swg_d * math.sqrt(dt_imu), 3); ba = ba + r.normal(0, swa_d * math.sqrt(dt_imu), 3)
        w_hat, f_hat = wm - bgh, fm - bah; awh = Rh @ f_hat + GRAV          # nominal propagation
        Fd = np.eye(15) + eskf_F(Rh, f_hat, w_hat) * dt_imu
        ph = ph + vh * dt_imu + 0.5 * awh * dt_imu ** 2; vh = vh + awh * dt_imu; Rh = Rh @ so3_exp(w_hat * dt_imu)
        P = Fd @ P @ Fd.T + Qd_imu
        if (k + 1) % pos_every == 0:                                         # position fix
            z = pt + r.normal(0, sig_pos, 3); H = np.zeros((3, 15)); H[:, 0:3] = np.eye(3); Rm_ = sig_pos ** 2 * np.eye(3)
            K = P @ H.T @ np.linalg.inv(H @ P @ H.T + Rm_); dx = K @ (z - ph); IKH = np.eye(15) - K @ H
            P = IKH @ P @ IKH.T + K @ Rm_ @ K.T                              # Joseph form
            ph, vh, Rh = ph + dx[0:3], vh + dx[3:6], Rh @ so3_exp(dx[6:9]); bah, bgh = bah + dx[9:12], bgh + dx[12:15]
            if reset_jacobian:
                G = np.eye(15); G[6:9, 6:9] = np.eye(3) - hat(dx[6:9] / 2); P = G @ P @ G.T
        if (k + 1) % 500 == 0:
            e = np.r_[pt - ph, vt - vh, so3_log(Rh.T @ Rt), ba - bah, bg - bgh]
            out.append((e @ np.linalg.solve(P, e), np.linalg.norm(bg - bgh), np.linalg.norm(ba - bah), math.degrees(abs(e[8]))))
    return np.array(out)
res_eskf = np.array([run_eskf(s) for s in range(30)])
print("ESKF mean NEES over 30 runs: %.1f (expected 15)" % res_eskf[:, :, 0].mean())
print("at 5 s / 60 s: gyro-bias error %.4f / %.4f rad/s, accel-bias error %.3f / %.3f m/s^2, yaw error %.2f / %.2f deg" % (
    *res_eskf[:, [0, 11], 1].mean(0), *res_eskf[:, [0, 11], 2].mean(0), *res_eskf[:, [0, 11], 3].mean(0)))
res_noreset = np.array([run_eskf(s, reset_jacobian=False) for s in range(30)])
print("without the reset Jacobian: mean NEES %.1f" % res_noreset[:, :, 0].mean())
```

**What it shows.** The mean NEES is 14.2 against an expected 15, so the claimed and the real errors agree well. (Twelve times were tested in each of 30 flights. Times within a flight are related, so the effective number of tests is smaller than 360, and a difference of 0.8 is not evidence of a fault.) The gyroscope bias error falls from 0.0038 to 0.0006 rad/s and the accelerometer bias error from 0.031 to 0.007 m/s², although neither was measured. Even the yaw is known to a fraction of a degree. During hover it could not be; here the vehicle accelerates in changing directions, and the acceleration plays the role that gravity plays for tilt. The reset matrix makes no visible difference, as expected for small corrections.

### The invariant extended Kalman filter

The matrix $F$ contains $\hat R$, our own estimate. If the estimate is wrong, the filter also has a wrong idea of how its error develops. The **invariant EKF** (Barrau and Bonnabel, 2017) asks whether the error can be *defined* so that this does not happen.

Start with the attitude alone. The estimate and the truth turn with the same gyroscope signal, $`\dot{\hat R}=\hat R[\omega]_\times`$ and $`\dot R=R[\omega]_\times`$. Define the error as $\eta_R=\hat RR^\top$. Its derivative is

```math
\dot\eta_R=\hat R[\omega]_\times R^\top+\hat R\big(R[\omega]_\times\big)^\top=\hat R[\omega]_\times R^\top-\hat R[\omega]_\times R^\top=0 ,
```

because the transpose of a hat matrix is its negative. The error is constant, whatever the motion. This error looks at the difference in world axes. The earlier one, in body axes, had to turn with the body.

Now do the same for velocity and position, but rotate the true values with $\eta_R$ before comparing: $\eta_v=\hat v-\eta_Rv$ and $\eta_p=\hat p-\eta_Rp$. For an IMU without biases,

```math
\dot\eta_v=\big(\hat Rf+g\big)-\eta_R\big(Rf+g\big)=(I-\eta_R)g,\qquad\dot\eta_p=\eta_v ,
```

since $\eta_RR=\hat R$ cancels the force. The angular rate, the force and the state itself have all disappeared. The error depends only on itself and on gravity.

There is a stronger statement. Write the error as an exponential, $\eta=\exp(\xi)$ in the group $SE_2(3)$, with $\xi=(\xi_R,\xi_v,\xi_p)$. Then $\xi$ obeys

```math
\dot\xi_R=0,\qquad \dot\xi_v=[g]_\times\xi_R,\qquad\dot\xi_p=\xi_v ,
```

a linear equation with constant coefficients, and this is **exact** for errors of any size, not an approximation for small ones. The proof uses $`J_l(\phi)[\phi]_\times=\exp([\phi]_\times)-I`$ (Exercise 155.7). Systems for which this works are called **group affine**.

The practical benefits are that the filter's matrices do not depend on a wrong estimate, that it can recover from large initial errors, and that it does not invent information about directions that cannot be observed, a problem treated below. The limits are just as important in an answer. The property holds for the motion without biases. Real IMUs have biases, which break the exact structure, and practical versions keep most but not all of the benefit (Wu et al., 2017; Hartley et al., 2020). The measurements must also have a suitable form, such as a landmark seen from the body. The **equivariant filter** (van Goor, Hamel and Mahony, 2023) extends the idea to more systems.

```python
from scipy.linalg import expm
def se23_log(R, v, p):
    phi = so3_log(R); Ji = np.linalg.inv(Jl(phi)); return np.r_[phi, Ji @ v, Ji @ p]
def imu_step(R, v, p, w, a, dt):
    acc = R @ a + GRAV
    return R @ so3_exp(w * dt), v + acc * dt, p + v * dt + 0.5 * acc * dt ** 2
A_inv = np.zeros((9, 9)); A_inv[3:6, 0:3] = hat(GRAV); A_inv[6:9, 3:6] = np.eye(3)   # constant invariant-error Jacobian
ri = np.random.default_rng(1553)
for deg in (2, 10, 40):
    w_inv, w_std = 0.0, 0.0
    for trial in range(5):
        R, v, p = so3_exp(ri.normal(size=3)), ri.normal(size=3), ri.normal(size=3)
        ex = ri.normal(size=3); ex *= math.radians(deg) / np.linalg.norm(ex)
        Rh, vh, ph = so3_exp(ex) @ R, v + 0.1 * ri.normal(size=3), p + 0.1 * ri.normal(size=3)
        xi0 = se23_log(Rh @ R.T, vh - Rh @ R.T @ v, ph - Rh @ R.T @ p)
        e0 = np.r_[so3_log(Rh.T @ R), v - vh, p - ph]                  # standard error (R = Rh exp(dtheta))
        dt, n = 0.005, 2000; Phi = np.eye(9)
        for k in range(n):
            t = k * dt
            w = np.array([math.sin(0.9 * t + trial), 0.7 * math.cos(0.4 * t), 0.5])
            a = np.array([math.cos(t), 0.5 * math.sin(2 * t), 9.81 + 0.3 * math.sin(t)])
            F = np.zeros((9, 9)); F[0:3, 0:3] = -hat(w); F[3:6, 0:3] = -Rh @ hat(a); F[6:9, 3:6] = np.eye(3)
            Phi = (np.eye(9) + F * dt) @ Phi                            # standard Jacobian, evaluated along the estimate
            R, v, p = imu_step(R, v, p, w, a, dt); Rh, vh, ph = imu_step(Rh, vh, ph, w, a, dt)
        eR = Rh @ R.T
        w_inv = max(w_inv, np.abs(se23_log(eR, vh - eR @ v, ph - eR @ p) - expm(A_inv * n * dt) @ xi0).max())
        e_true = np.r_[so3_log(Rh.T @ R), v - vh, p - ph]
        w_std = max(w_std, np.linalg.norm(e_true[6:] - (Phi @ e0)[6:]) / np.linalg.norm(e_true[6:]))
    print("initial attitude error %2d deg: invariant error predicted to %.0e; standard EKF position-error misprediction %.0f%%"
          % (deg, w_inv, 100 * w_std))
```

**What it shows.** Five random motions of ten seconds start with an attitude error of 40 degrees. The simple constant-coefficient formula predicts the final error to about $10^{-11}$ on all of them. The usual linear prediction, evaluated along the wrong estimate, misses the position error by 2 percent for an initial attitude error of 2 degrees, by 9 percent for 10 degrees and by 35 percent for 40 degrees.

## Particle filters and Monte Carlo localisation

### When one bell curve is not enough

A cleaning robot is switched on somewhere in a known apartment. Its laser shows a wall on the left and a door ahead. Three places in the apartment look like this. A Gaussian has one centre, and the average of three places may lie inside a wall. We need a belief with several peaks.

A **particle filter** represents the belief by many guesses, called **particles**. Each particle is a complete state (a position and a heading) with a weight. Each cycle has three steps.

**Move.** Every particle is moved according to the odometry, plus its own random noise drawn from the motion model. **Weigh.** Each weight is multiplied by the likelihood of the measurement: how probable is this laser scan if the robot were here? Then the weights are divided by their sum. **Resample.** From time to time, draw a new set of particles in proportion to the weights. Good guesses are copied and bad guesses disappear.

These steps are the Bayes filter of the corridor, with random guesses in the place of the four cells. The method is also called sequential importance sampling with resampling.

### When and how to resample

Without resampling, after a few measurements one particle has almost all the weight and the others waste computing time. This is **degeneracy**. The **effective sample size** measures it:

```math
N_{\text{eff}}=\frac1{\sum_i(w^{(i)})^2}.
```

With $N$ equal weights $1/N$ it is $N$, and if one particle has all the weight it is 1.

**Worked example.** Four particles have the weights 0.5, 0.25, 0.125 and 0.125. The sum of the squares is $0.25+0.0625+0.0156+0.0156=0.344$, so the effective size is 2.9 out of 4. A common rule is to resample when it falls below $N/2$, here 2, so we would wait.

Resampling at every step is also harmful. Each time, some particles vanish and others are doubled, by chance alone. After many rounds without useful measurements, all particles are copies of a few ancestors. This is **impoverishment**.

There is a careful way to resample. **Multinomial** resampling draws $N$ independent random numbers, which adds much unnecessary chance. **Systematic** resampling draws one random number $u$ between 0 and $1/N$ and uses the equally spaced points $u,u+1/N,u+2/N,\dots$ along the sum of the weights. In the example with $u=0.1$ the points are 0.1, 0.35, 0.6 and 0.85, and the running sums of the weights are 0.5, 0.75, 0.875 and 1. The points select the particles 1, 1, 2 and 3. A particle that deserves $Nw$ copies always gets that number rounded down or up, never more or less.

### Monte Carlo localisation in practice

The use of a particle filter to find a robot in a known map is called **Monte Carlo localisation** (Dellaert et al., 1999), and versions of it are standard in robot software. Four details decide whether it works.

Weights are kept as logarithms. A scan with 360 beams multiplies 360 small probabilities, and the product is smaller than the smallest number that a computer can store. One subtracts the largest logarithm before returning to ordinary numbers.

The measurement model is made softer than the theory says. Neighbouring beams hit the same wall, so their errors are related. Treating them as 360 independent witnesses makes the filter absurdly confident. The usual repairs are to use fewer beams, a larger noise, or a power below one of the likelihood. This is again the danger of counting the same information twice.

Some random particles are added when the measurements suddenly fit badly. Without them a robot that was carried to another room (the **kidnapped robot** problem) cannot recover, since no particle is near the new place. This variant is called augmented localisation.

The number of particles adapts. Many are needed while the robot is lost and few when it is found. **KLD-sampling** (Fox, 2003) chooses the number from how many cells of the space the particles occupy.

```python
beacons = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [3.0, 7.0]])
def mcl(n_particles, resampler, seed, steps=80, sr=0.3, ess_frac=0.5):
    r = np.random.default_rng(seed)
    xt = np.array([2.0, 2.0, 0.3])
    X = np.c_[r.uniform(0, 10, (n_particles, 2)), r.uniform(-math.pi, math.pi, n_particles)]   # global localisation
    logw = np.zeros(n_particles); n_res = 0
    for k in range(steps):
        v, w = 0.5, 0.15
        xt = xt + np.array([v * math.cos(xt[2]), v * math.sin(xt[2]), w]) + r.normal(0, [0.02, 0.02, 0.01])
        xt[:2] = np.clip(xt[:2], 0.5, 9.5)
        vn = v + r.normal(0, 0.05, n_particles); wn = w + r.normal(0, 0.03, n_particles)   # sample the motion model
        X = X + np.c_[vn * np.cos(X[:, 2]), vn * np.sin(X[:, 2]), wn]
        z = np.linalg.norm(beacons - xt[:2], axis=1) + r.normal(0, sr, len(beacons))
        d = np.linalg.norm(X[:, None, :2] - beacons[None], axis=2)
        logw += -0.5 * np.sum((d - z) ** 2, 1) / sr ** 2                    # weights in log space
        wn_ = np.exp(logw - logw.max()); wn_ /= wn_.sum()
        if 1.0 / np.sum(wn_ ** 2) < ess_frac * n_particles:                # resample when the ESS is low
            X = X[resampler(wn_, r)]; logw = np.zeros(n_particles); n_res += 1
    wn_ = np.exp(logw - logw.max()); wn_ /= wn_.sum()
    return np.linalg.norm(wn_ @ X[:, :2] - xt[:2]), n_res
def multinomial(w, r): return r.choice(len(w), len(w), p=w)
def systematic(w, r):
    u = (r.uniform() + np.arange(len(w))) / len(w); return np.minimum(np.searchsorted(np.cumsum(w), u), len(w) - 1)
for n in (100, 300, 2000):
    for name, fn in (("multinomial", multinomial), ("systematic", systematic)):
        res = [mcl(n, fn, s) for s in range(40)]; e = np.array([q[0] for q in res])
        print("%5d particles, %-11s: %2d/40 runs within 0.5 m, median error %.2f m" % (n, name, (e < 0.5).sum(), np.median(e)))
rv = np.random.default_rng(1561); wv = np.full(1000, 1.0); wv[0] = 2.5; wv /= wv.sum()
for name, fn in (("multinomial", multinomial), ("systematic", systematic)):
    c = [np.sum(fn(wv, rv) == 0) for _ in range(2000)]
    print("copies of a particle with expected count %.2f, %-11s: mean %.2f, variance %.2f" % (1000 * wv[0], name, np.mean(c), np.var(c)))
```

**What it shows.** A robot with an unknown pose in a 10 m room measures distances to five beacons. With 100 particles only 17 of 40 runs find it, with 300 particles 31, and with 2,000 all 40, with a median error near 0.1 m. For a particle that deserves 2.5 copies, the number of copies has the variance 2.49 with multinomial and 0.25 with systematic resampling. The better resampling does not change the success rate here, because the failures have another cause: with few particles, none starts near the truth.

The number of particles needed to cover a space grows exponentially with its dimension. If 20 values per direction are enough, three dimensions need 8,000 particles, and the fifteen dimensions of an inertial filter would need $20^{15}$, about $3\times10^{19}$. So particle filters are used for robots in a plane, and not for a complete inertial state.

*Likely follow-up: "Particle filter or Kalman filter?"* If there is one plausible answer with a moderate error, a Kalman filter is far cheaper and more precise. If there are several plausible answers, or the noise is strongly non-Gaussian, and the state has few dimensions, use particles. A common product uses both: particles until the robot knows where it is, then a Kalman filter.

## Building the map at the same time

### An EKF with known landmarks

We begin with a map that is known. A wheeled robot in the plane has the pose $(x,y,\theta)$ and sees a landmark at the offset $d_x=l_x-x$ and $d_y=l_y-y$. It measures the distance $r=\sqrt{d_x^2+d_y^2}$ and the **bearing**, the direction relative to its own heading, $\phi=\mathrm{atan2}(d_y,d_x)-\theta$.

For the EKF we need the derivatives. If the robot moves towards the landmark, the distance becomes shorter, so $\partial r/\partial x=-d_x/r$ and $\partial r/\partial y=-d_y/r$. Differentiating the angle gives $\partial\phi/\partial x=d_y/r^2$ and $\partial\phi/\partial y=-d_x/r^2$. Turning the robot reduces the bearing by the same angle. In a matrix,

```math
H=\begin{bmatrix}-d_x/r&-d_y/r&0\\d_y/r^2&-d_x/r^2&-1\end{bmatrix}.
```

**Worked example.** For $d=(3,4)$ we have $r=5$, and $H$ has the rows $(-0.6,-0.8,0)$ and $(0.16,-0.12,-1)$. A step of 10 cm along $x$ shortens the distance by 6 cm and changes the bearing by 0.016 rad, less than one degree. The effect on the bearing decreases with the distance, so far landmarks are good for the heading and near ones for the position.

Two details are necessary. The bearing innovation must be brought back into the range from $-\pi$ to $\pi$; otherwise 359° against 1° looks like an error of 358°. And measurements with a NIS above the 99.9 percent point of the chi-square distribution (13.8 for two numbers) are thrown away as probable mistakes.

```python
landmarks = np.array([[5.0, 5.0], [-5.0, 5.0], [0.0, -6.0], [8.0, -2.0]])
def motion(x, u, dt=0.1):
    v, w = u; th = x[2]
    return np.array([x[0] + v * math.cos(th) * dt, x[1] + v * math.sin(th) * dt, x[2] + w * dt])
def observe(x, lm):
    d = lm - x[:2]; r = math.hypot(*d)
    return np.array([r, math.atan2(d[1], d[0]) - x[2]])
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
x = np.zeros(3); xh = np.zeros(3); xd = np.zeros(3); P = np.eye(3) * 0.01
Qm = np.diag([0.02, 0.02, 0.005]) ** 2; Rm = np.diag([0.1, math.radians(2)]) ** 2
err_ekf, err_dr = [], []
for k in range(600):
    u = np.array([1.0, 0.25 * math.sin(k / 60)])
    x = motion(x, u) + rng.multivariate_normal(np.zeros(3), Qm)
    um = u + rng.normal(0, [0.05, 0.02])                  # noisy odometry
    xd = motion(xd, um)
    th = xh[2]; Fx = np.array([[1, 0, -um[0] * math.sin(th) * 0.1], [0, 1, um[0] * math.cos(th) * 0.1], [0, 0, 1]])
    xh = motion(xh, um); P = Fx @ P @ Fx.T + Qm + np.diag([0.005, 0.005, 0.002]) ** 2
    for lm in landmarks:
        z = observe(x, lm) + rng.multivariate_normal(np.zeros(2), Rm)
        d = lm - xh[:2]; q = d @ d; r = math.sqrt(q)
        Hx = np.array([[-d[0] / r, -d[1] / r, 0], [d[1] / q, -d[0] / q, -1]])
        innov = z - observe(xh, lm); innov[1] = wrap(innov[1])
        S = Hx @ P @ Hx.T + Rm
        if innov @ np.linalg.solve(S, innov) > 13.8: continue          # chi-square gate, 2 dof, 0.1%
        K = P @ Hx.T @ np.linalg.inv(S)
        xh = xh + K @ innov; xh[2] = wrap(xh[2]); P = (np.eye(3) - K @ Hx) @ P
    err_ekf.append(np.linalg.norm(x[:2] - xh[:2])); err_dr.append(np.linalg.norm(x[:2] - xd[:2]))
print("position error after 60 s: dead reckoning %.2f m, EKF with landmarks %.2f m (mean %.2f m)"
      % (err_dr[-1], err_ekf[-1], np.mean(err_ekf)))
```

**What it shows.** After 60 s the odometry alone is wrong by 1.07 m. The filter is wrong by 0.04 m, and by 0.06 m on average during the run.

### When the landmarks are unknown: EKF-SLAM

Now nobody gives us the map. To place a landmark, the robot needs its own pose, and to find its own pose it needs the landmarks. SLAM solves this circle by estimating both together. In **EKF-SLAM** the state contains the robot pose *and* all landmark positions.

The landmark errors become strongly correlated. If the robot was 20 cm too far to the left when it saw three new landmarks, all three are placed 20 cm too far to the left. This correlation is not a nuisance. It is what makes SLAM work: when the robot returns to an old, well-known landmark, the correction of its pose also moves every landmark that was placed with the wrong pose. Seeing a known place again after a long tour is called a **loop closure**, and the uncertainty of the whole map shrinks at that moment.

The price is a full covariance matrix. With 1,000 landmarks in the plane it has about 2,000 rows and 4 million entries, and every measurement changes all of them. The cost per update grows with the square of the number of landmarks. The tangents drawn at old, wrong estimates are also never corrected. Modern systems therefore keep only a window of recent poses, or they use the sparse optimisation of the later sections.

### FastSLAM: particles for the path, small filters for the map

There is a clever way to break the circle. If somebody told us the exact path of the robot, each landmark could be estimated alone, without its neighbours: the landmarks are independent *once the path is known*. **FastSLAM** (Montemerlo et al., 2002) lets each particle carry one guess of the complete path, together with one tiny Kalman filter per landmark. Particles handle the difficult, possibly multi-peaked part, and exact formulas handle the rest. This division of labour is called **Rao–Blackwellisation**. Each particle can also hold its own opinion about which landmark it saw.

The weakness is old history. Every resampling removes some paths. After a long loop, all surviving particles share the same early path, so nothing is left with which to correct it. For grid maps, GMapping (Grisetti, Stachniss and Burgard, 2007) reduces the problem by proposing particles from a laser scan match, which is much more precise than the wheels.

## Visual–inertial odometry

### Two sensors that repair each other

Walk through a building with a phone in your hand. The camera sees corners, posters and door frames. From the way they move in the image, the phone can work out its own motion, but only up to an unknown factor: a small step in a doll's house looks the same as a large step in a real one. If you shake the phone, the pictures blur. The IMU is the other way round. It is never blinded, it measures in metres, and it feels gravity, but after a minute it is lost.

**Visual–inertial odometry** (VIO) combines the two. It estimates position, velocity, orientation and the IMU biases from the pictures and the inertial signals. *Odometry* means that it reports the motion since the start, without a lasting map. SLAM adds the map and recognises places seen before.

Such a system has two parts. The **front end** works on images: it finds points, follows them from picture to picture and removes obvious mistakes. The **back end** is the estimator of this chapter: it turns the point tracks and the IMU samples into a state with an uncertainty.

### Loose and tight coupling

There are two ways to connect the sensors. In a **loosely coupled** system, the camera software first computes its own pose, and a filter then combines this pose with the IMU. This is simple and modular. But if only two points are visible, the camera software cannot compute a pose, and the two points are lost. The filter also receives a pose whose real uncertainty is hard to state.

In a **tightly coupled** system, every single point observation enters the estimator together with the IMU. Two visible points still help, because the IMU supplies what they do not determine. The biases and the visual data are estimated together, with their correlations. This is more accurate and more robust, and it needs more careful work. Most leading VIO systems are tightly coupled. The same two words describe satellite navigation: loose means fusing the receiver's position, tight means fusing the distance to each satellite, which is useful even with fewer than four of them.

### Filter or optimisation

The back end also comes in two families. A **filter** keeps only the present and perhaps a few old poses. It uses each measurement once. The leading example is the multi-state constraint Kalman filter, MSCKF (Mourikis and Roumeliotis, 2007). A **sliding-window optimiser** keeps the last several selected pictures, called **keyframes**, with all their measurements, and solves a least-squares problem again whenever a new one arrives (OKVIS, Leutenegger et al., 2015; VINS-Mono, Qin et al., 2018). States that leave the window are compressed into a prior.

| | Filter (MSCKF) | Sliding-window optimiser |
| --- | --- | --- |
| Tangents | drawn once per measurement | redrawn at better estimates |
| Cost | lower and predictable | higher and more variable |
| Bad starting values | more sensitive | more tolerant |
| Outliers | rejected by a gate before the update | can be given a small weight during the solution |
| Typical use | headsets, phones, small drones | mapping, larger computers |

The table shows tendencies, not laws: a well-made filter can beat a careless optimiser. Many products contain both, a filter for the fast output and an optimiser for the map.

### IMU preintegration

**The problem.** Between two keyframes, half a second apart, a 200 Hz IMU delivers 100 samples. To connect the two keyframes, one could integrate the samples starting from the first state. But an optimiser changes the first state in every iteration. It would have to integrate the same 100 samples again, for every pair of keyframes, many times.

**The idea.** Integrate the samples *as seen from the first keyframe*, and add the starting state afterwards. Let $i$ and $j$ be the two keyframes, let $T_{ij}$ be the time between them, and let the samples be $k=i,\dots,j-1$ with period $\Delta t$. Ignore noise for a moment, and write $\tilde a_k$ and $\tilde\omega_k$ for the measured force and rate. Step-by-step integration gives

```math
\begin{aligned}
R_j&=R_i\prod_k\exp\big([\tilde\omega_k-b_g]_\times\Delta t\big),\\
v_j&=v_i+gT_{ij}+\sum_kR_k(\tilde a_k-b_a)\Delta t,\\
p_j&=p_i+\sum_k\Big[v_k\Delta t+\tfrac12g\Delta t^2+\tfrac12R_k(\tilde a_k-b_a)\Delta t^2\Big].
\end{aligned}
```

The starting state enters in simple ways: the velocity $v_i$ contributes $v_iT_{ij}$ to the position, gravity contributes $\tfrac12gT_{ij}^2$, and the rotation $R_i$ stands in front of everything else. Move these parts to the left side:

```math
\begin{aligned}
\Delta R_{ij}&=R_i^\top R_j,\\
\Delta v_{ij}&=R_i^\top(v_j-v_i-gT_{ij}),\\
\Delta p_{ij}&=R_i^\top\big(p_j-p_i-v_iT_{ij}-\tfrac12gT_{ij}^2\big).
\end{aligned}
```

These three **increments** can be computed from the samples and the biases alone. Start with $\Delta R=I$ and $\Delta v=\Delta p=0$, and for each sample do, in this order,

```math
\begin{aligned}
\Delta p&\leftarrow\Delta p+\Delta v\thinspace\Delta t+\tfrac12\Delta R(\tilde a_k-b_a)\Delta t^2,\\
\Delta v&\leftarrow\Delta v+\Delta R(\tilde a_k-b_a)\Delta t,\\
\Delta R&\leftarrow\Delta R\exp\big([\tilde\omega_k-b_g]_\times\Delta t\big).
\end{aligned}
```

The position is updated first, because it needs the old velocity and the old rotation. This is **IMU preintegration** (Lupton and Sukkarieh, 2012; Forster et al., 2017). $\Delta v$ and $\Delta p$ are not the true changes of velocity and position. They are the changes that would be felt by someone who starts at rest and does not know about gravity.

**Worked example.** Take a motion in a horizontal plane, so that gravity plays no role, with two samples of 1 s each. Both measure the force $(1,0)$ m/s² in body axes and a turn of 90° per second. After the first sample, $\Delta p=(0.5,0)$, $\Delta v=(1,0)$ and $\Delta R$ is a turn of 90°. In the second, the same body force points along $y$ in the axes of the first keyframe. So $\Delta p=(0.5,0)+(1,0)+(0,0.5)=(1.5,0.5)$ and $\Delta v=(1,1)$. (With such a coarse step the turn within a step is ignored; real samples are milliseconds apart.)

Now suppose that the first keyframe has $p_i=0$, no rotation and the velocity $(2,0)$. The second position is $(2,0)\cdot2+(1.5,0.5)=(5.5,0.5)$. If the optimiser changes the first velocity to $(2.1,0)$, the answer is $(5.7,0.5)$: one multiplication and one addition, without touching the samples.

**Changing the biases.** The increments still depend on the biases. If the optimiser changes them by $\delta b_g$ and $\delta b_a$, we could integrate again. It is cheaper to compute, during the first integration, how sensitive the increments are, and then to correct them with a tangent:

```math
\Delta v(b+\delta b)\approx\Delta v+\frac{\partial\Delta v}{\partial b_g}\delta b_g+\frac{\partial\Delta v}{\partial b_a}\delta b_a,\qquad
\Delta R(b_g+\delta b_g)\approx\Delta R\exp\Big(\Big[\frac{\partial\Delta R}{\partial b_g}\delta b_g\Big]_\times\Big),
```

and the same for position. The sensitivities come from differentiating the three recursion lines. The easiest is $\partial\Delta v/\partial b_a$: each sample subtracts $\Delta R\thinspace\delta b_a\Delta t$, so this matrix is $-\sum\Delta R\thinspace\Delta t$. In the example it would be minus the identity minus a quarter turn. For the gyroscope bias, an early error turns all later forces, so the recursion for $\partial\Delta v/\partial b_g$ contains the current $\partial\Delta R/\partial b_g$. If the bias changes by a large amount, one integrates again, since the error of a tangent grows with the square of the change.

**Uncertainty.** The noise of the samples accumulates in the increments. Call the small errors $\delta\phi,\delta v,\delta p$ and the noise of one sample $\eta^g$ and $\eta^a$. For one sample, with $\hat a=\tilde a_k-b_a$, the rotation $\Delta R$ before the sample and the small rotation $\Delta R_k$ of the sample,

```math
\begin{aligned}
\delta p&\leftarrow\delta p+\delta v\thinspace\Delta t-\tfrac12\Delta R[\hat a]_\times\delta\phi\thinspace\Delta t^2+\tfrac12\Delta R\thinspace\eta^a\Delta t^2,\\
\delta v&\leftarrow\delta v-\Delta R[\hat a]_\times\delta\phi\thinspace\Delta t+\Delta R\thinspace\eta^a\Delta t,\\
\delta\phi&\leftarrow\Delta R_k^\top\delta\phi+J_r\thinspace\eta^g\Delta t,
\end{aligned}
```

where $J_r$ is the right Jacobian of the small rotation, almost the identity. These are the same terms as in the matrix $F$ of the error-state filter: an attitude error turns the force. In matrix form the covariance follows $\Sigma\leftarrow A\Sigma A^\top+B\Sigma_\eta B^\top$, and its inverse is the weight of the increments in the optimisation.

**The factor.** The optimiser compares the measured increments with the three expressions computed from its current states. For the velocity, for example, the residual is $R_i^\top(v_j-v_i-gT_{ij})-\Delta v_{ij}$. Gravity appears here and not in the integration, so the increments can be computed before the direction of gravity is known.

```python
rp = np.random.default_rng(1554)
dt_p, n_p = 0.005, 200                                          # one second between keyframes at 200 Hz
wm_p = np.array([[0.8 * math.sin(3 * k * dt_p), 0.5, -0.4 * math.cos(2 * k * dt_p)] for k in range(n_p)]) + rp.normal(0, 0.01, (n_p, 3))
am_p = np.array([[1.0 + math.sin(2 * k * dt_p), 0.3, 9.81 + 0.5 * math.cos(4 * k * dt_p)] for k in range(n_p)]) + rp.normal(0, 0.05, (n_p, 3))
def preintegrate(bg, ba, jac=False):
    dR, dv, dp = np.eye(3), np.zeros(3), np.zeros(3)
    dR_bg, dv_bg, dv_ba, dp_bg, dp_ba = (np.zeros((3, 3)) for _ in range(5))
    for w, a in zip(wm_p, am_p):
        wc, ac = w - bg, a - ba; dRk = so3_exp(wc * dt_p)
        if jac:                                                  # bias Jacobians (Forster et al. 2017, appendix)
            dp_ba += dv_ba * dt_p - 0.5 * dR * dt_p ** 2
            dp_bg += dv_bg * dt_p - 0.5 * dR @ hat(ac) @ dR_bg * dt_p ** 2
            dv_ba += -dR * dt_p
            dv_bg += -dR @ hat(ac) @ dR_bg * dt_p
            dR_bg = dRk.T @ dR_bg - Jr(wc * dt_p) * dt_p
        dp = dp + dv * dt_p + 0.5 * dR @ ac * dt_p ** 2; dv = dv + dR @ ac * dt_p; dR = dR @ dRk
    return (dR, dv, dp, (dR_bg, dv_bg, dv_ba, dp_bg, dp_ba)) if jac else (dR, dv, dp)
dR0, dv0, dp0, (dR_bg, dv_bg, dv_ba, dp_bg, dp_ba) = preintegrate(np.zeros(3), np.zeros(3), jac=True)
for s in (0.001, 0.01, 0.1):
    dbg = s * np.array([1.0, -0.5, 0.7]); dba = 10 * s * np.array([0.5, 1.0, -0.8])
    dR1, dv1, dp1 = preintegrate(dbg, dba)                      # exact re-integration
    dRc = dR0 @ so3_exp(dR_bg @ dbg); dvc = dv0 + dv_bg @ dbg + dv_ba @ dba; dpc = dp0 + dp_bg @ dbg + dp_ba @ dba
    rot_err = lambda Ra: math.degrees(np.linalg.norm(so3_log(Ra.T @ dR1)))
    print("bias change %.3f rad/s, %.2f m/s^2: first-order correction errs %.1e deg, %.1e m/s, %.1e m; ignoring it %.1e deg, %.1e m/s, %.1e m"
          % (s, 10 * s, rot_err(dRc), np.linalg.norm(dvc - dv1), np.linalg.norm(dpc - dp1), rot_err(dR0), np.linalg.norm(dv0 - dv1), np.linalg.norm(dp0 - dp1)))
sgd, sad = 0.01, 0.05                                            # per-sample noise standard deviations
def exp_batch(W):
    th = np.linalg.norm(W, axis=1)[:, None, None]; K = np.zeros((len(W), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -W[:, 2], W[:, 1], -W[:, 0]; K = K - K.transpose(0, 2, 1)
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K
M = 4000; mc = np.random.default_rng(1555)
dRb, dvb, dpb = np.tile(np.eye(3), (M, 1, 1)), np.zeros((M, 3)), np.zeros((M, 3))
dR, dv, dp = np.eye(3), np.zeros(3), np.zeros(3); Sig = np.zeros((9, 9))
for w, a in zip(wm_p, am_p):
    A = np.eye(9); B = np.zeros((9, 6)); dRk = so3_exp(w * dt_p)          # covariance recursion
    A[0:3, 0:3] = dRk.T; A[3:6, 0:3] = -dR @ hat(a) * dt_p; A[6:9, 0:3] = -0.5 * dR @ hat(a) * dt_p ** 2; A[6:9, 3:6] = np.eye(3) * dt_p
    B[0:3, 0:3] = Jr(w * dt_p) * dt_p; B[3:6, 3:6] = dR * dt_p; B[6:9, 3:6] = 0.5 * dR * dt_p ** 2
    Sig = A @ Sig @ A.T + B @ np.diag([sgd ** 2] * 3 + [sad ** 2] * 3) @ B.T
    wn = w + mc.normal(0, sgd, (M, 3)); an = a + mc.normal(0, sad, (M, 3))  # Monte Carlo re-integrations
    acc = np.einsum('mij,mj->mi', dRb, an)
    dpb = dpb + dvb * dt_p + 0.5 * acc * dt_p ** 2; dvb = dvb + acc * dt_p; dRb = dRb @ exp_batch(wn * dt_p)
    acc0 = dR @ a; dp = dp + dv * dt_p + 0.5 * acc0 * dt_p ** 2; dv = dv + acc0 * dt_p; dR = dR @ dRk
E = np.c_[np.array([so3_log(dR.T @ Rm) for Rm in dRb]), dvb - dv, dpb - dp]
ratio = np.sqrt(np.diag(np.cov(E.T))) / np.sqrt(np.diag(Sig))
print("Monte Carlo / propagated standard deviations: min %.3f, max %.3f" % (ratio.min(), ratio.max()))
```

**What it shows.** The program integrates one second of 200 Hz data. It then changes the gyroscope bias by 0.001, 0.01 and 0.1 rad/s. The tangent correction is wrong by $6.4\times10^{-6}$, $6.4\times10^{-4}$ and $6.4\times10^{-2}$ degrees: ten times the change gives a hundred times the error, as a tangent should. Ignoring the change would cost 0.07, 0.7 and 7.4 degrees. In 4,000 random repetitions, the nine standard deviations of the increments agree with the computed covariance within 2 percent.

### The multi-state constraint Kalman filter

**The problem.** A picture contains 200 points. Placing them all in the state would make the filter slow. But a point that was seen from five places does say something about these places: the five lines of sight must meet.

**The state.** The filter keeps the current IMU state and the poses of the last camera pictures, called **clones**. When a picture arrives, its pose is copied into the state. If $J$ is the derivative of the new clone with respect to the existing state, the covariance grows as

```math
P\leftarrow\begin{bmatrix}I\\J\end{bmatrix}P\begin{bmatrix}I&J^\top\end{bmatrix}.
```

A copy is perfectly correlated with its original at first. To remove an old clone, delete its rows and columns.

**Using a point without storing it.** When a track ends, the point's position is computed from the clones that saw it. The $m$ observations give $2m$ residuals. Their tangents depend on the error of the state and on the error of the point, $\delta p_f$:

```math
r=H_x\thinspace\delta x+H_f\thinspace\delta p_f+n .
```

We want a statement about $\delta x$ alone. Find a matrix $N$ with orthonormal columns that are all perpendicular to the columns of $H_f$, so $N^\top H_f=0$. Multiply:

```math
N^\top r=N^\top H_x\thinspace\delta x+N^\top n .
```

The point has disappeared. Since $H_f$ has three columns, $2m-3$ numbers remain. The new noise still has the covariance $\sigma^2I$, because the columns of $N$ are orthonormal. This goes into an ordinary Kalman update.

**Worked example.** Let two robots stand on a line at $x_1$ and $x_2$, and let both measure their distance to the same unknown post at $f$. The residuals are $r_1=\delta f-\delta x_1+n_1$ and $r_2=\delta f-\delta x_2+n_2$, so $H_f=(1,1)^\top$. A perpendicular unit vector is $N=(1,-1)^\top/\sqrt2$. The product is $(r_1-r_2)/\sqrt2=(\delta x_2-\delta x_1)/\sqrt2+\text{noise}$. The two measurements contain one statement about the post, which we do not need, and one about the distance between the robots, which we keep.

**Why this loses nothing.** Projecting gives exactly the same answer as adding the point to the state with no prior knowledge, updating, and removing it again. The information about $\delta x$ after removing the point is

```math
\frac1{\sigma^2}\Big(H_x^\top H_x-H_x^\top H_f(H_f^\top H_f)^{-1}H_f^\top H_x\Big)=\frac1{\sigma^2}H_x^\top NN^\top H_x ,
```

since $H_f(H_f^\top H_f)^{-1}H_f^\top$ projects onto the columns of $H_f$ and $NN^\top$ onto everything perpendicular to them, and the two projections add up to the identity.

The cost grows linearly with the number of points and with the cube of the number of clones. Points that stay visible for a long time are better kept in the state; OpenVINS (Geneva et al., 2020), an open implementation, supports both.

```python
rm_ = np.random.default_rng(1556)
m_obs, nx, sig_px = 5, 30, 1.0
Hx = rm_.normal(size=(2 * m_obs, nx)) * 0.5; Hf = rm_.normal(size=(2 * m_obs, 3)); Pc = np.diag(rm_.uniform(0.5, 2.0, nx))
Lxx, Lxf, Lff = Hx.T @ Hx / sig_px ** 2, Hx.T @ Hf / sig_px ** 2, Hf.T @ Hf / sig_px ** 2
info_marg = Lxx - Lxf @ np.linalg.solve(Lff, Lxf.T)                 # feature marginalised (flat prior)
Qfull, _ = np.linalg.qr(Hf, mode='complete'); Nn = Qfull[:, 3:]     # left null space of Hf
Ho = Nn.T @ Hx; info_proj = Ho.T @ Ho / sig_px ** 2
print("residual dimension %d, max |N^T Hf| %.0e, projection vs marginalisation %.0e"
      % (Nn.shape[1], np.abs(Nn.T @ Hf).max(), np.abs(info_proj - info_marg).max()))
nees_p, nees_n = [], []
for _ in range(4000):
    xs_ = rm_.multivariate_normal(np.zeros(nx), Pc); f = rm_.normal(size=3) * 3
    z = Hx @ xs_ + Hf @ f + rm_.normal(0, sig_px, 2 * m_obs)
    K = Pc @ Ho.T @ np.linalg.inv(Ho @ Pc @ Ho.T + sig_px ** 2 * np.eye(Nn.shape[1]))
    xp = K @ (Nn.T @ z); Pp = Pc - K @ Ho @ Pc
    fh = np.linalg.lstsq(Hf, z, rcond=None)[0]                      # triangulate at the prior mean, then pretend it is known
    K2 = Pc @ Hx.T @ np.linalg.inv(Hx @ Pc @ Hx.T + sig_px ** 2 * np.eye(2 * m_obs))
    xn = K2 @ (z - Hf @ fh); Pn = Pc - K2 @ Hx @ Pc
    nees_p.append((xs_ - xp) @ np.linalg.solve(Pp, xs_ - xp)); nees_n.append((xs_ - xn) @ np.linalg.solve(Pn, xs_ - xn))
print("mean NEES (expected %d): null-space projection %.1f, feature treated as known %.1f" % (nx, np.mean(nees_p), np.mean(nees_n)))
```

**What it shows.** Five clones see one point, so $10-3=7$ numbers remain. The projection agrees with the long way through the full state to about $10^{-15}$. The program then tries a tempting shortcut: treat the triangulated point as a known landmark. The mean NEES is 30.1 for the projection (expected 30) and 58.4 for the shortcut. The shortcut uses the measurements twice, once to place the point and once to correct the poses, and so becomes too confident.

### What a VIO system cannot know

Take a complete recording of camera and IMU. Move the building, with you inside, ten metres to the east. The recording is the same. Turn the building about the vertical, and it is again the same. So no estimator can find the global position or the yaw from this recording. These are four **unobservable** directions. Tilting the building would change the recording, because gravity would point differently in the IMU, so roll and pitch are observable. Scale is observable if the vehicle accelerates.

For a linear system there is a test. Stack the measurement matrices, each moved back to the initial time:

```math
\mathcal O=\begin{bmatrix}H_0\\H_1\Phi_0\\H_2\Phi_1\Phi_0\\\vdots\end{bmatrix}.
```

A direction $d$ with $\mathcal Od=0$ never changes any measurement. For two objects on a line, of which only the difference is measured, $H=(-1,1)$, and $(1,1)^\top$ is such a direction: move both together and nothing changes.

### How a filter invents information

An EKF can violate this. It draws its tangents at estimates, and the estimates change. Here is the smallest example.

A robot stands still and observes a landmark twice. Let $d$ be the offset from the robot to the landmark. With the robot's axes along the world axes, the measured offset depends on small changes as

```math
\delta z=\delta l-\delta p-\delta\theta\thinspace d^\perp,\qquad d^\perp=(-d_y,d_x),
```

because turning the robot by $\delta\theta$ makes everything appear to turn the other way. The first tangent is drawn at the estimate $d=(10,0)$, so $d^\perp=(0,10)$. After the first update the estimate has moved a little, and the second tangent is drawn at $d=(10,1)$, so $d^\perp=(-1,10)$. The filter now holds two equations for the *same* physical situation. Subtract them: $\delta l-\delta p$ cancels, and $\delta\theta\cdot(1,0)$ is left. The filter concludes that it has measured its absolute heading. Nothing in the world gave it this information. It came from using two different tangents for one quantity.

The consequence is a filter whose reported yaw uncertainty shrinks while the true yaw drifts. There are three repairs. **First-estimate Jacobians** (FEJ; Huang, Mourikis and Roumeliotis) always draw the tangents of a given quantity at its first estimate. In the example both tangents would use $(10,0)$ and the false equation disappears. The price is a slightly worse tangent. **Observability-constrained** filters (Hesch et al., 2014) change the matrices as little as possible so that the four directions stay unobservable. The **invariant** filter chooses its error so that the problem does not arise for the standard case. Sliding-window optimisers have the same disease in their marginalisation prior, and they use FEJ there.

```python
def C2(th): return np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
Jrot2 = np.array([[0, -1.0], [1, 0]])
def rel_meas(s): return C2(s[2]).T @ (s[3:5] - s[0:2])            # landmark position in the robot frame
def rel_H(s):
    C = C2(s[2]); d = s[3:5] - s[0:2]; return np.hstack([-C.T, (-C.T @ Jrot2 @ d)[:, None], C.T])
def motion_F(s_from, s_to):                                        # robot block uses the displacement between linearisation points
    F = np.eye(5); F[0, 2] = -(s_to[1] - s_from[1]); F[1, 2] = s_to[0] - s_from[0]; return F
def run_slam(seed, fej, steps=500, dt=0.5, Qv=0.1 ** 2, Qw=0.05 ** 2, Rz=0.2 ** 2):
    r = np.random.default_rng(seed)
    s = np.array([0, 0, 0, 4.0, 2.0]); sh = s.copy(); Ps = np.diag([1e-6, 1e-6, 1e-6, 1.0, 1.0])
    sh[3:5] = C2(sh[2]) @ (rel_meas(s) + r.normal(0, math.sqrt(Rz), 2)) + sh[0:2]   # landmark from first observation
    first_l, prev_prior, rows, Phi_acc = sh[3:5].copy(), sh.copy(), [], np.eye(5)
    for k in range(steps):
        v, w = 1.0, 0.25 + 0.1 * math.sin(0.2 * k)
        s = s + np.r_[v * dt * math.cos(s[2]), v * dt * math.sin(s[2]), w * dt, 0, 0]
        vm, wm = v + r.normal(0, math.sqrt(Qv)), w + r.normal(0, math.sqrt(Qw))
        post = sh.copy(); sh = sh + np.r_[vm * dt * math.cos(sh[2]), vm * dt * math.sin(sh[2]), wm * dt, 0, 0]
        F = motion_F(prev_prior if fej else post, sh)
        G = np.zeros((5, 2)); G[0, 0] = dt * math.cos(post[2]); G[1, 0] = dt * math.sin(post[2]); G[2, 1] = dt
        Ps = F @ Ps @ F.T + G @ np.diag([Qv, Qw]) @ G.T
        lin = sh.copy()
        if fej: lin[3:5] = first_l
        H = rel_H(lin); Phi_acc = F @ Phi_acc; rows.append(H @ Phi_acc); prev_prior = sh.copy()
        z = rel_meas(s) + r.normal(0, math.sqrt(Rz), 2)
        K = Ps @ H.T @ np.linalg.inv(H @ Ps @ H.T + Rz * np.eye(2)); sh = sh + K @ (z - rel_meas(sh)); Ps = (np.eye(5) - K @ H) @ Ps
    sv = np.linalg.svd(np.vstack(rows), compute_uv=False)
    e = s - sh; e[2] = (e[2] + math.pi) % (2 * math.pi) - math.pi
    return sv[-3] / sv[0], e @ np.linalg.solve(Ps, e), math.sqrt(Ps[2, 2]), e[2]
for fej in (False, True):
    res = [run_slam(sd, fej) for sd in range(100)]
    print("%-12s third-smallest singular value of O %.1e | mean NEES %.1f (expected 5) | heading: reported std %.3f, actual RMS %.3f rad" % (
        "FEJ-EKF:" if fej else "standard EKF:", res[0][0], np.mean([q[1] for q in res]), np.mean([q[2] for q in res]), math.sqrt(np.mean([q[3] ** 2 for q in res]))))
```

**What it shows.** A robot in the plane drives around one landmark for 500 steps. Three directions should be unobservable. In the ordinary EKF only two are: the third-smallest singular value of $\mathcal O$, relative to the largest, is 0.037 and not zero. Over 100 runs this filter reports a heading uncertainty of 0.128 rad, while the real error is 0.212 rad, and its NEES is 13.4 where 5 is expected. With first-estimate Jacobians the reported 0.191 rad agrees with the actual 0.186 rad. Its NEES is 7.9, still above 5, so FEJ removes the false heading information but not every error of the tangents.

### Starting the system

A tangent-based estimator needs a good starting point: the direction of gravity, the velocity, the gyroscope bias and, with one camera, the scale. The usual procedure is called **visual–inertial alignment** (Mur-Artal and Tardós, 2017; Qin, Li and Shen, 2018). First, use a few seconds of pictures alone to compute the camera rotations and the positions $\bar p_k$ up to the unknown scale $s$. Second, choose the gyroscope bias so that the integrated gyroscope rotations match the camera rotations. Third, with the rotations known, the remaining equations are *linear* in the scale, the velocities and gravity. For keyframes at the spacing $T$,

```math
\begin{aligned}
s\bar p_{k+1}&=s\bar p_k+v_kT+\tfrac12gT^2+R_k\Delta p_{k,k+1},\\
v_{k+1}&=v_k+gT+R_k\Delta v_{k,k+1}.
\end{aligned}
```

Solve them by least squares. Then impose the known length 9.81 m/s² of gravity, and refine everything together.

**Worked example.** Take motion along a horizontal line, with keyframes 1 s apart. The camera reports the positions 0, 1 and 2.4 in its own units. The IMU felt an acceleration of 1 m/s² all the time, so each interval has $\Delta p=0.5$ m and $\Delta v=1$ m/s. The equations are $s\cdot1=v_0+0.5$ and $s\cdot1.4=(v_0+1)+0.5$. Subtract the first from the second: $0.4s=1$, so $s=2.5$ metres per unit, and $v_0=2$ m/s.

Look at what determined the scale: the *difference* of the two steps, 0.4, which exists only because the vehicle accelerated. At constant velocity the camera would report equal steps and the IMU would report zero, and the subtraction gives $0\cdot s=0$. Every scale fits.

```python
def vio_align(excite, seed, K=10, dt=0.005, per=100, acc_noise=0.05, pos_noise=0.002, s_true=2.5):
    r = np.random.default_rng(seed)
    R, v, p = np.eye(3), np.array([0.5, 0, 0]), np.zeros(3); Rs, ps, pre = [R], [p], []
    for k in range(K - 1):
        dR, dv, dp = np.eye(3), np.zeros(3), np.zeros(3)
        for j in range(per):
            t = (k * per + j) * dt
            w = np.array([0.3 * math.sin(t), 0.2, 0.4 * math.cos(0.7 * t)])
            aw = excite * np.array([math.sin(2.3 * t), math.cos(1.7 * t), 0.5 * math.sin(3.1 * t)])
            f = R.T @ (aw - GRAV) + r.normal(0, acc_noise, 3)
            dp = dp + dv * dt + 0.5 * dR @ f * dt ** 2; dv = dv + dR @ f * dt; dR = dR @ so3_exp(w * dt)
            p = p + v * dt + 0.5 * aw * dt ** 2; v = v + aw * dt; R = R @ so3_exp(w * dt)
        Rs.append(R); ps.append(p); pre.append((dv, dp))
    pbar = [pk / s_true + r.normal(0, pos_noise, 3) for pk in ps]          # up-to-scale visual positions
    T = per * dt; n = 3 * K + 4; rows, rhs = [], []                        # unknowns: K velocities, gravity, scale
    for k, (dv, dp) in enumerate(pre):
        A = np.zeros((3, n)); A[:, 3 * k:3 * k + 3] = T * np.eye(3); A[:, 3 * K:3 * K + 3] = 0.5 * T ** 2 * np.eye(3)
        A[:, -1] = -(pbar[k + 1] - pbar[k]); rows.append(A); rhs.append(-Rs[k] @ dp)
        B = np.zeros((3, n)); B[:, 3 * k:3 * k + 3] = -np.eye(3); B[:, 3 * k + 3:3 * k + 6] = np.eye(3)
        B[:, 3 * K:3 * K + 3] = -T * np.eye(3); rows.append(B); rhs.append(Rs[k] @ dv)
    return np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0][-1]
for excite in (1.0, 0.2, 0.05, 0.0):
    sc = np.array([vio_align(excite, sd) for sd in range(50)])
    print("acceleration amplitude %.2f m/s^2: scale %.3f +- %.3f (true 2.5)" % (excite, sc.mean(), sc.std()))
```

**What it shows.** The true scale is 2.5. With accelerations of 1 m/s², fifty runs give $2.494\pm0.020$. With 0.2 m/s² they give $2.34\pm0.10$, with 0.05 m/s² $1.18\pm0.18$, and at constant velocity about 0. The weak cases are not only noisy. They are consistently too small. The reason is a general effect of least squares called **regression dilution**. The scale multiplies the visual positions, which contain noise. In the simplest form the estimate is $\sum xy/\sum x^2$ with a noisy $x$. The noise averages out in the numerator, but its square always adds to the denominator. So the ratio is pulled towards zero, and more so when the true signal is weak.

A careful system therefore checks before it starts: is there enough acceleration, and is the linear system well conditioned? If not, it waits. A stereo camera has a scale from the first picture, as long as the points are not too far away compared with the distance between its lenses.

## Factor graphs and nonlinear least squares

### Everything as springs

Imagine the poses of a robot as beads on a table. Each odometry measurement is a spring between two neighbouring beads that wants a certain distance. A precise measurement is a stiff spring. A loop closure is a spring between the last bead and the first. Let go, and the beads settle where the total tension is smallest. That arrangement is the estimate.

A **factor graph** is this picture made precise. The unknowns are nodes: poses, velocities, biases, landmarks. Each measurement is a **factor** connected to the few unknowns on which it depends. With Gaussian noise, the most probable arrangement minimises the sum of squared errors, each divided by its variance:

```math
x^*=\arg\min_x\sum_kr_k(x)^\top\Sigma_k^{-1}r_k(x).
```

Here $r_k$ is the residual of factor $k$ and $\Sigma_k$ its covariance.

**Worked example.** A robot moves along a line. Odometry says that the first step was 1.1 m and the second 1.1 m. A loop closure, equally precise, says that the total was 2.0 m. Fix the start at 0 and call the other positions $x_1$ and $x_2$. We minimise

```math
(x_1-1.1)^2+(x_2-x_1-1.1)^2+(x_2-2)^2 .
```

Setting the two derivatives to zero gives $2x_1-x_2=0$ and $-x_1+2x_2=3.1$. The solution is $x_1=1.033$ and $x_2=2.067$. The contradiction of 0.2 m was divided equally: each of the three springs gives way by 0.067 m. If the loop closure were a hundred times more precise, it would keep almost exactly 2.0, and the two odometry steps would each give up 0.1 m.

Why did we fix the start? All measurements are differences. Adding 5 m to every position changes nothing, so without an anchor there are infinitely many solutions and the matrix cannot be inverted. This freedom is called the **gauge freedom**. It is the unobservable direction of the previous section in another form.

### Gauss–Newton on rotations and poses

Real residuals are curved. **Gauss–Newton** repeats four steps: compute the residuals at the current guess; replace each by its tangent $r_k+J_k\delta$; solve the linear least-squares problem

```math
\Big(\sum_kJ_k^\top\Sigma_k^{-1}J_k\Big)\delta=-\sum_kJ_k^\top\Sigma_k^{-1}r_k ;
```

and move the guess by $\delta$, where rotations are moved by $`R\exp([\delta\theta]_\times)`$. The matrix on the left is called $H$ (for Hessian, not to be confused with the measurement matrix of the filter). It is also the information matrix of the estimate.

$H$ has a block for every pair of unknowns, and the block is zero unless some factor connects the two. In a long drive, each pose is connected to its neighbours and to a few loop closures. So almost all of the matrix is zero, and special **sparse** solvers use this. A problem with ten thousand poses can be solved in seconds or less. Common libraries are GTSAM, Ceres and g2o.

If only poses are unknown and the factors are relative poses, the problem is called **pose-graph optimisation**. It is the usual last step after a loop closure.

```python
def v2t(p):
    c, s = math.cos(p[2]), math.sin(p[2]); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1]])
def t2v(T): return np.array([T[0, 2], T[1, 2], math.atan2(T[1, 0], T[0, 0])])
true = []
p = np.zeros(3)
for side in range(4):
    for _ in range(5):
        true.append(p.copy()); p = t2v(v2t(p) @ v2t(np.array([1.0, 0, 0])))
    p = t2v(v2t(p) @ v2t(np.array([0, 0, math.pi / 2])))
true = np.array(true); N = len(true)
edges = []
for i in range(N - 1):
    meas = t2v(np.linalg.inv(v2t(true[i])) @ v2t(true[i + 1])) + rng.normal(0, [0.05, 0.05, 0.03])
    edges.append((i, i + 1, meas))
odo = [np.zeros(3)]
for i, j, m in edges: odo.append(t2v(v2t(odo[-1]) @ v2t(m)))
odo = np.array(odo)
edges.append((N - 1, 0, t2v(np.linalg.inv(v2t(true[N - 1])) @ v2t(true[0]))))   # loop closure (accurate)
def residual(xs, i, j, m):
    e = t2v(np.linalg.inv(v2t(m)) @ np.linalg.inv(v2t(xs[i])) @ v2t(xs[j])); e[2] = wrap(e[2]); return e
xs = odo.copy()
for it in range(10):
    Hm = np.zeros((3 * N, 3 * N)); bv = np.zeros(3 * N)
    for i, j, m in edges:
        e = residual(xs, i, j, m); Ji = np.zeros((3, 3)); Jj = np.zeros((3, 3))
        for k in range(3):                      # numerical Jacobians, adequate for a small graph
            dx = np.zeros(3); dx[k] = 1e-6
            xp = xs.copy(); xp[i] = xs[i] + dx; Ji[:, k] = (residual(xp, i, j, m) - e) / 1e-6
            xp = xs.copy(); xp[j] = xs[j] + dx; Jj[:, k] = (residual(xp, i, j, m) - e) / 1e-6
        for (a, Ja) in ((i, Ji), (j, Jj)):
            bv[3 * a:3 * a + 3] += Ja.T @ e
            for (b_, Jb) in ((i, Ji), (j, Jj)): Hm[3 * a:3 * a + 3, 3 * b_:3 * b_ + 3] += Ja.T @ Jb
    Hm[:3, :3] += np.eye(3) * 1e6                 # anchor the first pose (gauge freedom)
    xs = xs + np.linalg.solve(Hm, -bv).reshape(N, 3)
ate = lambda est: np.sqrt(np.mean(np.sum((est[:, :2] - true[:, :2]) ** 2, 1)))
print("trajectory RMSE: odometry %.3f m, after pose-graph optimisation %.3f m" % (ate(odo), ate(xs)))
```

**What it shows.** A robot drives a square of 20 poses. With noisy odometry alone the error is 0.284 m. One precise loop closure reduces it to 0.153 m. The error at the end of the loop almost disappears, and the poses in the middle improve less, because the correction is spread around the loop.

### Bundle adjustment and the Schur complement

**Bundle adjustment** optimises camera poses and three-dimensional points together, to make every point project where it was seen. A small reconstruction may have 100 cameras and 50,000 points: 600 camera unknowns and 150,000 point unknowns. Solving for all together looks hopeless, but the structure helps. No measurement connects two points directly. Each connects one camera with one point. So the part of $H$ that belongs to the points consists of separate 3×3 blocks along the diagonal.

Order the unknowns as cameras $c$ and landmarks $l$:

```math
\begin{bmatrix}H_{cc}&H_{cl}\\H_{lc}&H_{ll}\end{bmatrix}\begin{bmatrix}\delta_c\\\delta_l\end{bmatrix}=\begin{bmatrix}b_c\\b_l\end{bmatrix}.
```

Here $H_{lc}=H_{cl}^\top$, and $b_c,b_l$ are the right-hand sides. The second row says $\delta_l=H_{ll}^{-1}(b_l-H_{lc}\delta_c)$. Insert this into the first row:

```math
\big(H_{cc}-H_{cl}H_{ll}^{-1}H_{lc}\big)\delta_c=b_c-H_{cl}H_{ll}^{-1}b_l .
```

The matrix on the left is the **Schur complement**. It has only the size of the cameras. $H_{ll}^{-1}$ is cheap, since each small block is inverted alone. Solve for the cameras, then insert to get every point.

**Worked example.** One camera number and two point numbers: $H_{cc}=4$, $H_{cl}=(1,2)$, $H_{ll}=\mathrm{diag}(2,4)$, $b_c=5$ and $b_l=(2,4)$. The Schur complement is $4-\tfrac12-\tfrac44=2.5$. The right side is $5-\tfrac{1\cdot2}{2}-\tfrac{2\cdot4}{4}=2$. So $\delta_c=0.8$, and the points are $(2-0.8)/2=0.6$ and $(4-1.6)/4=0.6$. Check with the first row: $4\cdot0.8+0.6+1.2=5$.

```python
nc, nl = 6, 40
Hcc = np.zeros((nc, nc)); Hll = np.zeros(nl); Hcl = np.zeros((nc, nl))
for l in range(nl):
    for c in rng.choice(nc, 3, replace=False):
        a = rng.normal(); bb = rng.normal()
        Hcc[c, c] += a * a; Hll[l] += bb * bb; Hcl[c, l] += a * bb
Hcc += np.eye(nc); Hll += 1.0
bc, bl = rng.normal(size=nc), rng.normal(size=nl)
full = np.block([[Hcc, Hcl], [Hcl.T, np.diag(Hll)]])
sol = np.linalg.solve(full, np.r_[bc, bl])
Sch = Hcc - Hcl @ np.diag(1 / Hll) @ Hcl.T
xc = np.linalg.solve(Sch, bc - Hcl @ (bl / Hll))
xl = (bl - Hcl.T @ xc) / Hll
assert np.allclose(sol, np.r_[xc, xl])
print("Schur complement: %dx%d reduced system reproduces the %dx%d solve" % (nc, nc, nc + nl, nc + nl))
```

In the program, the reduced system of size 6 gives the same solution as the full system of size 46.

**Local bundle adjustment** optimises only the recent keyframes and the points they see, while older keyframes stay fixed. It runs continuously. **Global bundle adjustment** optimises everything, usually once after a loop closure, in the background.

*Likely follow-up: "Pose graph or bundle adjustment after a loop closure?"* Usually both, in this order. The pose graph is small and tolerates a large initial error, so it repairs the shape quickly. It has thrown away the image measurements, however, so bundle adjustment follows and recovers the precision.

### Keeping the solver safe

Gauss–Newton can jump too far if the tangents are poor. **Levenberg–Marquardt** solves $(H+\lambda D)\delta=-b$ instead, where $b=\sum J^\top\Sigma^{-1}r$ and $D$ is the identity or the diagonal of $H$. For $\lambda=0$ this is Gauss–Newton. For a large $\lambda$ it is a short step downhill. The rule is simple: if the step reduced the cost, accept it and make $\lambda$ smaller; otherwise reject it and make $\lambda$ larger. For the one-dimensional case $H=4$, $b=-8$ and $D=1$, the full step is 2, and $\lambda=4$ gives 1. The **dogleg** method combines the downhill direction and the Gauss–Newton step inside a region in which the tangents are trusted, and needs one factorisation for several trial steps.

None of these methods guarantees the best solution. They walk downhill from the starting point. Rotations make the landscape bumpy, and a bad start can end in a wrong valley, with a twisted map. A cheap and effective start is to estimate all rotations first, ignoring positions, and then the positions, which is a linear problem once the rotations are known. **SE-Sync** (Rosen et al., 2019) goes further. It solves a relaxed problem that is easy, and if the relaxed solution fulfils a certain condition, it is *proved* to be the best solution of the original. For moderate noise the condition usually holds.

### The order of elimination

A sparse solver removes the unknowns one after the other, exactly as we removed the points above. Removing an unknown connects all its neighbours with each other. These new connections are called **fill-in**, and they cost memory and time.

Consider a star: one camera that sees 1,000 points, and no other camera. Remove the points first: each has one neighbour, so no new connection arises. Remove the camera first: all 1,000 points become connected with each other, about half a million new pairs. The result is the same and the cost is completely different. Finding the best order is a hard problem (NP-hard), and solvers use good rules such as "always remove the unknown with the fewest neighbours".

### Updating instead of solving again

A robot adds a few measurements every tenth of a second. Solving the whole problem again wastes work, since most of the solution stays the same. **iSAM2** (Kaess et al., 2012) stores the elimination as a tree, the **Bayes tree**, with the newest unknowns near the root. A new odometry measurement touches only the branches near the root, and only these are computed again. Tangents are redrawn only for unknowns that moved noticeably. A loop closure, however, connects a recent pose with an old one deep in the tree, and a large part must be recomputed. That is why loop closures cause delays, and why they are usually processed outside the time-critical loop.

### Marginalisation: forgetting carefully

A sliding window must drop old states. Simply deleting them, with their measurements, throws away knowledge. **Marginalisation** removes the state but keeps what it said about the others. In the covariance this is trivial: delete rows and columns. In the information matrix it is again a Schur complement,

```math
\Lambda_{\text{new}}=\Lambda_{rr}-\Lambda_{rm}\Lambda_{mm}^{-1}\Lambda_{mr},
```

with $m$ for the states that leave and $r$ for those that remain. Two problems follow, and both are common interview questions.

The first is fill-in. A keyframe that saw 100 landmarks leaves behind a prior that connects all of them. The fast structure of bundle adjustment is destroyed. Systems therefore remove, together with the keyframe, the landmarks that it saw, or they give up some of its measurements on purpose.

The second is that the prior is a tangent drawn at the old estimate, and the original measurements are gone. The other factors draw new tangents as the estimate improves, and we have the two-tangents problem of the previous section. The usual repair is to use first estimates for all states connected with the prior.

For maps that must live for years, the dense prior can be replaced by a few simple factors that come as close to it as possible, which is called **sparsification** (Mazuran et al., 2016).

## The visual front end

The estimator is only as good as its measurements. This section explains how points are followed and matched, and how wrong matches are removed. Chapter 51 derives the geometry of two views in detail; here we use its results.

### Following a point with Lucas–Kanade tracking

**The one-dimensional idea.** Think of one row of an image, near an edge where the brightness rises by 10 units per pixel. In the next picture the same place is brighter by 5 units. If the brightness of the object did not change, the pattern must have moved by half a pixel. Brightness difference divided by slope gives motion.

**In two dimensions** one pixel is not enough, since it gives one equation for two unknowns. So we take a small patch and assume that all its pixels move by the same $d$. Let $T(x)$ be the patch in the old picture and $I$ the new picture. We minimise

```math
E(d)=\sum_x\big(I(x+d)-T(x)\big)^2 .
```

Near the current guess, $I(x+d+\delta)\approx I(x+d)+\nabla I^\top\delta$, where $\nabla I$ holds the two slopes. This is Gauss–Newton again:

```math
\Big(\sum_x\nabla I\nabla I^\top\Big)\delta=\sum_x\nabla I\thinspace\big(T(x)-I(x+d)\big).
```

This is **Kanade–Lucas–Tomasi tracking** (KLT). A faster version uses the slopes of the old patch, so that the matrix on the left is computed only once per point (the **inverse compositional** method; Baker and Matthews, 2004).

**Which points can be followed?** Look at the 2×2 matrix. If the patch shows a straight vertical edge, all slopes point sideways, for example $\nabla I=(10,0)$ everywhere. The matrix then has one zero eigenvalue. Motion along the edge cannot be seen. This is the **aperture problem**, and it is one more unobservable direction. A corner has slopes in several directions and two large eigenvalues. So detectors choose points whose *smaller* eigenvalue is large.

**Large motions.** The tangent is useful only if the pattern has moved by less than about the size of its details. There are two solutions. An **image pyramid** starts with a strongly reduced picture, in which 16 pixels have become 2, and refines the answer from level to level. Or the IMU predicts where the point will be. For a camera that turns by $R_{21}$ (from the old camera axes to the new), a distant point moves to $`u'\sim KR_{21}K^{-1}u`$, where $u=(u_x,u_y,1)$, $K$ is the camera matrix, and $\sim$ means equal after dividing by the third number.

A standard safety test follows the point forward and then back again. If it does not return to its start, it is dropped.

```python
from scipy.ndimage import map_coordinates, gaussian_filter
rk = np.random.default_rng(1558)
Hk = Wk = 128
img0 = gaussian_filter(rk.normal(size=(Hk, Wk)), 2.0); img0 /= img0.std()
true_shift = np.array([9.37, -6.62])                             # (dx, dy) in pixels
yy, xx = np.mgrid[0:Hk, 0:Wk].astype(float)
img1 = map_coordinates(img0, [yy - true_shift[1], xx - true_shift[0]], order=3, mode='reflect')   # img1(x) = img0(x - d)
def klt(I0, I1, c, d0, half=10, iters=30):
    """Inverse-compositional Lucas-Kanade for a translation."""
    py, px = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    T = map_coordinates(I0, [c[1] + py, c[0] + px], order=1)
    gy, gx = np.gradient(T); J = np.c_[gx.ravel(), gy.ravel()]; Hn = J.T @ J      # Hessian computed once
    d = d0.copy()
    for it in range(iters):
        Iw = map_coordinates(I1, [c[1] + py + d[1], c[0] + px + d[0]], order=1)
        step = np.linalg.solve(Hn, J.T @ (Iw - T).ravel()); d = d - step
        if np.linalg.norm(step) < 1e-4: break
    return d, it + 1
def pyramid_klt(I0, I1, c, levels=3):
    d = np.zeros(2)
    for L in reversed(range(levels)):
        s = 2 ** L
        A_, B_ = (gaussian_filter(I0, s / 2), gaussian_filter(I1, s / 2)) if L else (I0, I1)
        d, _ = klt(A_[::s, ::s], B_[::s, ::s], c / s, d / s); d = d * s
    return d
cpt = np.array([64.0, 64.0])
d, it = klt(img0, img1, cpt, np.zeros(2)); print("single level from zero: (%.3f, %.3f) after %d iterations; truth (9.37, -6.62)" % (*d, it))
print("three-level pyramid:    (%.3f, %.3f)" % tuple(pyramid_klt(img0, img1, cpt)))
d, it = klt(img0, img1, cpt, np.array([9.0, -6.0])); print("single level from an IMU-like prediction: (%.3f, %.3f) after %d iterations" % (*d, it))
def patch_hessian_eigs(I, c, half=10):
    py, px = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    gy, gx = np.gradient(map_coordinates(I, [c[1] + py, c[0] + px], order=1)); J = np.c_[gx.ravel(), gy.ravel()]
    return np.linalg.eigvalsh(J.T @ J)
print("Hessian eigenvalues: textured patch", patch_hessian_eigs(img0, cpt).round(1), "| straight edge", patch_hessian_eigs(np.tanh((xx - 64) / 3.0), cpt).round(3))
```

**What it shows.** A patch has moved by (9.37, −6.62) pixels. Starting from zero motion, plain tracking ends at the wrong place (−0.93, 3.58) even after 30 iterations. A pyramid with three levels finds (9.373, −6.609). Starting within 0.7 pixels of the truth, as an IMU could provide, four iterations on the full image give the same result. The remaining 0.01 pixel comes from interpolating between pixels. The eigenvalues are 63.5 and 76.2 for the textured patch, and 0 and 9.07 for a straight edge.

### Descriptors, and direct methods

Tracking works between neighbouring pictures. To recognise a point after a minute, from another side, we need a **descriptor**: a short code of the surroundings of a point that changes little with light and viewpoint. ORB makes 256 comparisons between pairs of pixels and stores 256 bits. Two codes are compared by counting different bits, the Hamming distance, which is very fast. Learned descriptors such as SuperPoint are vectors, and learned matchers such as LightGlue look at both pictures together before they decide.

Matching uses simple safety rules. **Mutual nearest neighbours**: A must be the best match of B, and B the best match of A. **Ratio test** (Lowe): the best match must be clearly better than the second best. If the distances are 40 and 42, the point is probably part of a repeated pattern, like one window among many, and is dropped.

The points should be spread over the image. A hundred points on one poster determine the rotation badly, since a small sideways motion and a small turn move them almost identically. Detectors therefore divide the image into cells and take a few points from each.

**Direct methods** do not use points with codes at all. They compare brightness values. Take a pixel with an estimated depth in one picture, project it into the other with the current pose, and compare. The difference is the **photometric error**, in contrast to the **reprojection error**, which is a distance in pixels between a predicted and a detected point. Poses and depths are chosen to minimise the sum of the photometric errors.

| | Feature-based (reprojection error) | Direct (photometric error) |
| --- | --- | --- |
| Uses | corners with descriptors | all pixels with a slope, including weak edges |
| Large motion between pictures | tolerates it | needs a good starting pose |
| Change of exposure or light | tolerates it well | must be modelled |
| Recognising old places | natural, by descriptors | needs an additional method |

Direct sparse odometry (DSO; Engel, Koltun and Cremers, 2018) models the camera's brightness carefully: its response curve, the darkening towards the corners, the exposure time, and two additional numbers per picture for remaining changes. Without such a model, automatic exposure looks like motion.

### From matches to a pose, and which method fails when

There are three common situations, and an interviewer expects the right tool for each.

**Two pictures, no map.** With calibrated cameras, matching points satisfy $x_2^\top Ex_1=0$ with the essential matrix $`E=[t]_\times R`$. Five matches are enough (Nistér, 2004), or eight with a simpler linear method. $E$ gives the rotation and the *direction* of the translation. Four combinations fit the equation; the correct one places the points in front of both cameras.

**A picture and a map.** With known 3D points, the pose follows from 2D–3D pairs: the perspective-$`n`$-point problem, PnP. Three pairs give up to four solutions and a fourth pair decides. Then the reprojection error is minimised. This gives the pose in the units of the map.

**A plane, or a pure turn.** If all points lie on one plane, the two pictures are related by a homography $`H\sim K(R+tn^\top/d)K^{-1}`$, where $n$ and $d$ describe the plane in the first camera ($n^\top X=d$) and $X_2=RX_1+t$.

The failures are often described wrongly, so they deserve care. If all points lie on a plane, the *fundamental* matrix is not determined, and the linear eight-point method fails. The *calibrated* five-point method still works, up to a possible second solution, because it knows the camera matrix. If the camera only turns, $t=0$ and both fail to give a translation, since there is none, and no depth can be triangulated. ORB-SLAM (Mur-Artal, Montiel and Tardós, 2015) starts by fitting both a homography and a fundamental matrix, and chooses the model that explains the matches better. In a pure turn it waits.

### RANSAC, in one paragraph and one table

Some matches are always wrong. **RANSAC** draws the smallest possible sample, computes a model from it, counts how many other matches agree, and repeats. If a fraction $w$ of the matches is right and the sample has $s$ matches, a sample is clean with probability $w^s$. All $N$ samples are dirty with probability $(1-w^s)^N$. For a probability $p$ of at least one clean sample,

```math
N=\frac{\log(1-p)}{\log(1-w^s)} .
```

For $p=0.99$:

| Method | sample size | 70% right | 50% right | 30% right |
| --- | --- | --- | --- | --- |
| Homography | 4 | 17 | 72 | 567 |
| Essential matrix | 5 | 26 | 146 | 1,893 |
| Fundamental matrix, linear | 8 | 78 | 1,177 | 70,188 |

The sample size matters greatly. If the IMU supplies the rotation, two matches are enough for the direction of the translation, and even at 30 percent only 49 samples are needed. The formula is optimistic, since a clean sample with noise may still give a poor model. Modern versions refine good models (LO-RANSAC), score by likelihood (MSAC, MAGSAC++), or try the most reliable matches first (PROSAC).

## SLAM systems

### What a complete system does

**Simultaneous localisation and mapping** builds a map and finds its own place in it. A feature-based system such as ORB-SLAM3 (Campos et al., 2021) divides the work into three parts that run in parallel.

**Tracking** handles every picture. It predicts the pose, finds the map points that should be visible, matches them, and computes the pose with PnP. It also decides whether this picture should become a **keyframe**, a picture that is stored. Typical reasons are that few old points remain visible, that the camera has moved by a certain fraction of the scene depth, or that much time has passed. Too many keyframes slow everything down. Too few leave gaps in the map.

**Local mapping** handles every keyframe. It creates new points by triangulation, removes points that were rarely found again, and runs local bundle adjustment. It needs to know which keyframes belong together. For this there is the **covisibility graph**: two keyframes are connected if they share many map points, for example at least 15, and the number of shared points is the weight of the connection. The neighbourhood in this graph, and not the neighbourhood in time, defines "local".

**Loop closing** asks for every keyframe whether this place was seen before. If so, it corrects the map.

### Recognising a place

Comparing a new picture with 10,000 old ones point by point would take too long. The classical shortcut comes from text search. Cluster many descriptors into, say, 100,000 groups, called **visual words**. A picture then becomes a list of word counts, a **bag of words**. A table that lists for each word the pictures that contain it (an inverted index) finds similar pictures in milliseconds.

Not every word is useful. Brick texture appears everywhere. The weight **TF-IDF** multiplies how often the word appears in this picture (its share of all words there) with $\log(N/n)$, where $N$ is the number of pictures and $n$ the number of those that contain the word. A word found in 10 of 1,000 pictures has $\log100=4.6$; a word found in all has $\log1=0$ and is ignored.

A bag of words counts. **VLAD** keeps more: for each of a few hundred words, it adds up the differences between the descriptors and the centre of their word. The result is one long vector per picture. NetVLAD learns the whole computation in a network, and AnyLoc (Keetha et al., 2023) applies such an aggregation to features of a large pretrained vision model. For lidar, **Scan Context** draws the scan as a table over distance and direction and compares two tables with all rotations.

Similar appearance is not proof. Two office floors can look the same (**perceptual aliasing**). So every candidate is checked geometrically: match the points, compute a relative pose with RANSAC, and demand enough agreeing matches, and often several candidates in a row. A false loop is much worse than a missed one. A missed loop leaves some drift; a false one bends the whole map.

### Loop closure, relocalisation and merging

These three use the same recognition step and are often confused. In a **loop closure** the system knows where it is, with drift, and returns to a known place; the *map* is corrected. In **relocalisation** tracking was lost, for example because a hand covered the camera; the system finds its *pose* in the unchanged map, with PnP and RANSAC. In **map merging** two separate maps are found to show the same place; one is moved onto the other, duplicate points are joined, and the seam is optimised.

There is a special feature of a single camera. Not only the position drifts, the *scale* drifts as well. A corridor that was mapped with 1.00 units per metre at the start may be continued with 1.08 at the end. A rigid correction cannot repair a room that is 8 percent too large. The loop closure must estimate a **similarity** transform, a rotation, a translation and a scale (7 numbers), and the pose graph must distribute the scale error too. With an IMU or a stereo camera, the scale is measured all the time and six numbers are enough; with a good IMU even four, position and yaw.

### When it breaks

White walls offer no points. Corridors, fences and rows of windows offer points that all look alike. People and cars move, so points on them contradict the rest; RANSAC removes a few, but a bus that fills the image wins the vote, and systems therefore mask known moving classes or trust the IMU. Fast motion blurs. A camera that reads its rows one after the other (rolling shutter) bends straight lines during a turn. Automatic exposure disturbs direct methods. In each case a good answer names the cause, the measurable sign (few tracks, few agreeing matches, a high NIS) and the reaction.

### Learned and foundation-model SLAM, 2021–2026

For a research role you should be able to place recent systems in a landscape. There are three groups.

**Learned parts in a classical system.** Learned points and matchers, learned place recognition, a learned monocular depth as an additional measurement, or learned inertial odometry, which estimates the displacement of a walking person from a window of IMU data together with its uncertainty and gives it to an EKF (TLIO; Liu et al., 2020). The estimator can still be analysed with the tools of this chapter. An example from 2026 is MDE-VIO, which adds learned depth to monocular VIO ([arXiv:2602.11323](https://arxiv.org/abs/2602.11323); known here only from its abstract).

**Learned updates inside an optimiser.** DROID-SLAM (Teed and Deng, 2021) uses a recurrent network that predicts corrections to dense matches, with a confidence for each. A bundle adjustment layer, through which gradients can flow, turns them into poses and depths, and the whole is trained together. DPVO and DPV-SLAM (2023, 2024) use sparse patches and are much cheaper. These systems survive difficult sequences on which classical ones fail, but they need a graphics processor, and they do not by themselves deliver a calibrated uncertainty.

**Geometric foundation models.** DUSt3R and MASt3R take two pictures and directly output a 3D point for every pixel, without knowing the camera. VGGT (Wang et al., 2025) does this for many pictures in one pass and also outputs the cameras. SLAM systems use such a network as the front end and keep a classical back end. MASt3R-SLAM (Murai, Dexheimer and Davison, 2025) adds matching, a pose graph with scale, and loop closure. VGGT-SLAM (Maggio, Lim and Carlone, 2025) joins submaps and found that a similarity transform is not enough when the camera is uncalibrated; it uses general projective transformations with 15 degrees of freedom. A second version ([arXiv:2601.19887](https://arxiv.org/abs/2601.19887), January 2026) reports less drift and real-time operation on an embedded graphics processor. Other systems, such as SplaTAM and MonoGS (2024), use Gaussian splats as the map, which gives realistic renderings at a higher cost. OKVIS2-X ([arXiv:2510.04612](https://arxiv.org/abs/2510.04612)) extends a classical visual–inertial system with dense depth, lidar and satellite positioning. Several of these claims are taken from abstracts and have not been reproduced here.

**What remains open.** The confidences of these networks are not probabilities, so combining them with an IMU needs calibration (Chapter 11 explains what that means). Pictures alone do not supply reliable metric scale or gravity. The computing power is large for small devices. There are few guarantees of consistency. And many systems are tested on the same few datasets, sometimes on data similar to their training data.

## Camera models and calibration

### From a point to a pixel, and back

The pinhole model divides by the depth, $x=X/Z$ and $y=Y/Z$, and then applies the focal length and the image centre, $u=f_xx+c_x$ and $v=f_yy+c_y$. Real lenses bend this. The usual correction moves points along the radius. With $r^2=x^2+y^2$,

```math
x_d=x\thinspace(1+k_1r^2+k_2r^4+\dots),\qquad y_d=y\thinspace(1+k_1r^2+k_2r^4+\dots),
```

plus two small **tangential** terms for a lens that is not parallel to the sensor. A negative $k_1$ pulls outer points inwards, and straight lines look like a barrel.

**Worked example.** With $k_1=-0.2$, the point $x=0.5$, $y=0$ goes to $0.5(1-0.2\cdot0.25)=0.475$. For a focal length of 800 pixels this is a shift of 20 pixels, so distortion cannot be ignored.

The other direction, from the distorted to the true point, has no simple formula. It is solved by repetition: guess $x=x_d$, compute the factor there, divide, and repeat. In the example: $0.475/(1-0.2\cdot0.2256)=0.4974$, then $0.4997$, then $0.49997$. Programs compute this once for every pixel and store a table.

This polynomial fails for very wide lenses. At 90° from the axis $Z=0$ and the division is impossible. Fisheye models therefore work with the *angle* $\theta$ between the ray and the axis. The simplest says that the image radius is $f\theta$, and the Kannala–Brandt model adds small corrections in odd powers of $\theta$.

```python
k1, k2 = -0.28, 0.07
def distort(xn): r2 = (xn ** 2).sum(-1, keepdims=True); return xn * (1 + k1 * r2 + k2 * r2 ** 2)
def undistort(xd, iters):
    x = xd.copy()
    for _ in range(iters): r2 = (x ** 2).sum(-1, keepdims=True); x = xd / (1 + k1 * r2 + k2 * r2 ** 2)
    return x
pts = rng.uniform(-0.6, 0.6, (1000, 2))
for iters in (1, 3, 10):
    err = np.abs(undistort(distort(pts), iters) - pts).max() * 800       # pixels at f = 800
    print("undistortion with %2d fixed-point iterations: max error %.3f px" % (iters, err))
```

The program uses a strongly bending lens and a focal length of 800. One repetition leaves an error of 22.3 pixels in the worst place, three leave 2.0, and ten less than 0.001.

### Finding the camera matrix: Zhang's method

Show the camera a flat chessboard from several sides. Put the coordinate system on the board, so that every corner has $Z=0$. Let $r_1,r_2,r_3$ be the columns of the board's rotation and $t$ its position. The projection loses the $r_3$ column:

```math
\begin{bmatrix}u\\v\\1\end{bmatrix}\sim K\begin{bmatrix}r_1&r_2&r_3&t\end{bmatrix}\begin{bmatrix}X\\Y\\0\\1\end{bmatrix}=K\begin{bmatrix}r_1&r_2&t\end{bmatrix}\begin{bmatrix}X\\Y\\1\end{bmatrix}.
```

So board and picture are related by a homography $H$, which can be computed from the corners, up to a factor. Write $H=(h_1,h_2,h_3)=\tfrac1\lambda K(r_1,r_2,t)$ with an unknown $\lambda$. Then $r_1=\lambda K^{-1}h_1$ and $r_2=\lambda K^{-1}h_2$.

We know two things about $r_1$ and $r_2$: they are perpendicular and have the same length. Let $\omega=K^{-\top}K^{-1}$. Then

```math
h_1^\top\omega h_2=0,\qquad h_1^\top\omega h_1=h_2^\top\omega h_2 .
```

Both are linear in the entries of $\omega$, and $\lambda$ has disappeared. A camera with zero skew has the four unknowns $f_x,f_y,c_x,c_y$, and $\omega$, known up to a factor, has as many. Each picture gives two equations, so two pictures in general position are the minimum. With skew there are five unknowns, and three pictures are needed. $K$ follows from $\omega$ by a Cholesky factorisation. Then $\lambda=1/\lVert K^{-1}h_1\rVert$, $r_3=r_1\times r_2$ and $t=\lambda K^{-1}h_3$ (Zhang, 2000).

This result ignores distortion and is only a start. The final values come from minimising the reprojection error over all parameters and board poses.

**Why must the board be tilted?** Suppose that the board is always parallel to the sensor and only turned in its plane, with the camera centre at 0. Then $r_1=(c,s,0)$ and $r_2=(-s,c,0)$, so $h_1\propto f(c,s,0)$ and $h_2\propto f(-s,c,0)$. Try a wrong focal length $f'$: the two equations become $0=0$ and $f^2/f'^2=f^2/f'^2$. Every focal length fits. A larger lens and a more distant board give the same picture. Only tilting, which makes one side of the board look smaller, separates the two.

A good calibration covers the whole image including the corners, uses strongly tilted views, and is tested on pictures that were not used. A small average error alone proves little, as question Q5 shows.

### Where are the sensors relative to each other?

**Extrinsic** calibration finds the fixed pose of one sensor relative to another. Two cameras see the same board, and the relative pose follows. For a camera and an IMU, one moves the pair quickly in front of a board, and a program such as Kalibr (Furgale, Rehder and Siegwart, 2013) finds the pose, the time offset and the biases that make both signals agree. The motion must contain rotation about at least two axes, for the same reason as in the next section.

### Hand–eye calibration

A camera is screwed onto the hand of a robot arm. It sees a cup 30 cm ahead. To grasp the cup, the robot must know where the *camera* sits relative to its *hand*. A ruler does not help, because the optical centre is inside the lens and a tilt of one degree already moves a point at 30 cm by 5 mm. Finding this pose $X$ is called **hand–eye calibration**.

**The equation.** Fix a chessboard somewhere on the table. Move the hand to several poses. In each, the robot reports the pose of its hand in the base frame, $T_{bh}$, and the camera computes the pose of the board in the camera frame, $T_{ct}$. The board does not move. Its pose in the base frame, computed over hand and camera, is the same at the times 1 and 2:

```math
T_{bh,1}\thinspace X\thinspace T_{ct,1}=T_{bh,2}\thinspace X\thinspace T_{ct,2}.
```

Multiply from the left by $T_{bh,1}^{-1}$ and from the right by $T_{ct,2}^{-1}$, and swap the sides:

```math
AX=XB,\qquad A=T_{bh,1}^{-1}T_{bh,2},\quad B=T_{ct,1}T_{ct,2}^{-1}.
```

$A$ is the motion of the hand and $B$ is the motion of the camera, each seen in its own axes. It is the same physical motion described from two places on one rigid body. The unknown board pose has disappeared.

**Rotation first.** Write each pose as a rotation and a translation. The rotation part of $AX=XB$ is $R_AR_X=R_XR_B$, so $R_A=R_XR_BR_X^\top$. Take logarithms. Turning the coordinate system turns the rotation axis and keeps the angle, so the rotation vectors $\alpha=\log R_A$ and $\beta=\log R_B$ satisfy

```math
\alpha=R_X\beta .
```

This is simple: hand and camera turn about the same physical axis, and $R_X$ translates the axis from camera coordinates into hand coordinates. With several motions we look for the rotation that best maps all $\beta_i$ to $\alpha_i$. This is the alignment of two sets of arrows, solved by one singular value decomposition, as in the registration algorithm of the lidar section (Park and Martin, 1994).

**Then the translation.** The translation part is $R_At_X+t_A=R_Xt_B+t_X$, or

```math
(R_A-I)\thinspace t_X=R_Xt_B-t_A .
```

With $R_X$ known, this is a linear least-squares problem for the three numbers $t_X$.

**Worked example.** Let the hand turn by 90° about its $y$ axis without moving its origin, so $t_A=0$. The rotation maps $(x,y,z)$ to $(z,y,-x)$. The camera reports a turn of 90° about its *own* $x$ axis. So $R_X$ maps the camera's $x$ axis to the hand's $y$ axis. After computing the complete $R_X$ from this and other motions, let the right side be $R_Xt_B=(-0.05,0,-0.15)$ m. The three rows of $(R_A-I)t_X$ are $z-x$, $0$ and $-x-z$. From $z-x=-0.05$ and $x+z=0.15$ follow $x=0.10$ m and $z=0.05$ m. The camera sits 10 cm to the side and 5 cm ahead.

And $y$? The middle row says $0=0$. A turn about the $y$ axis looks the same wherever the camera sits along that axis. A second motion about another axis is necessary.

**When is it solvable?** One motion fixes the rotation only up to a turn about the common axis, and the translation only up to a shift along it. **At least two motions with rotation axes that are not parallel** are needed. A robot that can only turn its hand about the vertical axis can never find the height of its camera in this way; that number must be measured otherwise. Pure translations help the rotation, since $R_A=I$ gives $t_A=R_Xt_B$, but they say nothing about $t_X$.

**Variants.** If the camera stands on a tripod and the board is held by the hand, the arrangement is called **eye-to-hand**. The same algebra gives $AX=XB$ with $A=T_{bh,2}T_{bh,1}^{-1}$ and $B=T_{ct,2}T_{ct,1}^{-1}$, and $X$ is now the pose of the camera in the robot base. If one also wants the pose of the board, one solves $AX=ZB$ for both unknowns. The same equation finds the offset between a camera and the reflecting markers of a motion-capture system, and it can start a camera–IMU or lidar–camera calibration.

Estimating the rotation first is easy, but its error then passes into the translation. Methods with dual quaternions (Daniilidis, 1999) or a nonlinear refinement (Horaud and Dornaika, 1995) solve for both together. The best final step minimises the reprojection error of all corners in all pictures, since that is where the noise arises.

### Laboratory: hand–eye calibration and its blind spot

The program places a camera at a known pose on a simulated hand. The hand visits several poses, and the camera sees a target with an error of 0.1° and 0.5 mm per axis. All pairs of poses are used as motions. Each setting is repeated 200 times.

```python
def he_exp(w):                                                     # rotation vector -> matrix (Rodrigues)
    a = np.linalg.norm(w)
    if a < 1e-12: return np.eye(3)
    k = w / a; K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
def he_log(R):                                                     # valid below a half turn
    a = math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / 2 if a < 1e-9 else a / (2 * math.sin(a)) * v
def he_pose(R, t): T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t; return T

def hand_eye(As, Bs):
    alpha = np.array([he_log(A[:3, :3]) for A in As]); beta = np.array([he_log(B[:3, :3]) for B in Bs])
    U, _, Vt = np.linalg.svd(beta.T @ alpha)                       # best rotation with alpha = R beta
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    M = np.vstack([A[:3, :3] - np.eye(3) for A in As])             # (R_A - I) t = R t_B - t_A
    y = np.concatenate([R @ B[:3, 3] - A[:3, 3] for A, B in zip(As, Bs)])
    return R, np.linalg.lstsq(M, y, rcond=None)[0], np.linalg.svd(M, compute_uv=False)

he_X = he_pose(he_exp(np.array([0.2, -0.4, 1.2])), np.array([0.05, -0.02, 0.10]))      # camera pose in the hand frame
he_target = he_pose(he_exp(np.array([3.0, 0.1, 0.2])), np.array([0.6, 0.1, 0.0]))      # target pose in the robot base frame
def he_trial(rng_he, n, max_deg, one_axis):
    hands, seen = [], []
    for _ in range(n):
        w = np.array([0, 0, 1.0]) if one_axis else rng_he.normal(size=3)
        w = w / np.linalg.norm(w) * math.radians(max_deg) * rng_he.uniform(-1, 1)
        H = he_pose(he_exp(w), np.array([0.5, 0, 0.5]) + rng_he.uniform(-0.1, 0.1, 3))
        S = np.linalg.inv(H @ he_X) @ he_target                    # target seen by the camera, then noise: 0.1 deg, 0.5 mm per axis
        S = S @ he_pose(he_exp(rng_he.normal(0, math.radians(0.1), 3)), np.zeros(3)); S[:3, 3] += rng_he.normal(0, 5e-4, 3)
        hands.append(H); seen.append(S)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    As = [np.linalg.inv(hands[i]) @ hands[j] for i, j in pairs]; Bs = [seen[i] @ np.linalg.inv(seen[j]) for i, j in pairs]
    R, t, sv = hand_eye(As, Bs)
    return math.degrees(np.linalg.norm(he_log(R.T @ he_X[:3, :3]))), 1000 * np.linalg.norm(t - he_X[:3, 3]), sv[-1] / sv[0]

for name, n, deg, one in (("3 poses, turns up to 40 deg", 3, 40, False), ("15 poses, turns up to 40 deg", 15, 40, False),
                          ("15 poses, turns up to 5 deg", 15, 5, False), ("15 poses, one axis only", 15, 40, True)):
    rng_he = np.random.default_rng(155)
    e = np.array([he_trial(rng_he, n, deg, one) for _ in range(200)])
    print("%-29s median error: rotation %6.2f deg, translation %7.1f mm | smallest/largest singular value %.4f" % (name, *np.median(e, axis=0)))
```

**What it shows.** With three poses the median errors are 0.52° and 5.9 mm; with fifteen, 0.13° and 1.3 mm. Fifteen poses with small turns, up to 5°, are worse than three with large turns: 0.99° and 14.1 mm. The camera's error does not depend on the size of the turn, so a large turn gives a clearer signal. If all turns are about one axis, the smallest singular value of the translation problem is zero, and the result is useless: 109° and 14 cm. The solver still returned a number without any complaint. Always look at the singular values, and test the result on poses that were not used.

*Likely follow-up: "Your robot misses every object by the same 8 mm. What do you check?"* A constant error in the hand frame suggests the hand–eye pose or the length of the tool. An error that changes with the position in the workspace suggests the robot's own geometry or the camera's focal length. To separate them, look at the same fixed point from many hand poses and compute its position in the base frame. With a perfect calibration, the answers agree.

### The time offset between camera and IMU

A picture is stamped with a time, but the light fell onto the sensor earlier, during the exposure. Reading and transferring take time too. If the stamp is late by $t_d$ while the device turns with $\omega$, the assumed orientation is wrong by $\omega t_d$. At 3 rad/s (172 degrees per second) and 12.3 ms this is 0.037 rad or 2.1°, which is 18 pixels at a focal length of 500. When the device stands still, there is no error at all. Errors that appear only during fast turns are therefore the typical sign.

The offset can be estimated while the system runs (Li and Mourikis, 2014). A point stamped at time $t$ was really seen at $t-t_d$. If the point moves through the image with velocity $\dot u$, its position at that time was about $u-\dot u\thinspace t_d$. So the derivative with respect to $t_d$ is simply the image velocity, and $t_d$ becomes one more number in the state.

It can also be found from a recording. The camera gives turning rates from its successive rotations, and so does the gyroscope. Shift one signal against the other until they agree best.

```python
rt_ = np.random.default_rng(1564)
td_true, f_imu, f_cam, T_rec = 0.0123, 200.0, 30.0, 60.0          # camera stamps lag the IMU clock by 12.3 ms
def omega_true(t): return np.c_[2.0 * np.sin(2.1 * t) * np.sin(0.37 * t), 1.5 * np.cos(1.3 * t + 0.4 * np.sin(0.9 * t)), 1.0 * np.sin(3.1 * t)]
t_imu = np.arange(0, T_rec, 1 / f_imu); gyro = omega_true(t_imu) + rt_.normal(0, 0.02, (len(t_imu), 3))
t_cam = np.arange(0, T_rec, 1 / f_cam)
cam_rate = omega_true(t_cam[:-1] + 0.5 / f_cam) + rt_.normal(0, 0.02, (len(t_cam) - 1, 3))   # from consecutive camera rotations
cam_stamp = t_cam[:-1] + 0.5 / f_cam + td_true
def offset_cost(td, gy):
    tq = cam_stamp - td; ok = (tq > 0) & (tq < T_rec - 0.01)
    g_ = np.c_[[np.interp(tq[ok], t_imu, gy[:, i]) for i in range(3)]].T
    return np.mean(np.sum((g_ - cam_rate[ok]) ** 2, 1))
from scipy.optimize import minimize_scalar
kern = np.ones(9) / 9                                               # centred 45 ms moving average: no phase shift
gyro_s = np.c_[[np.convolve(gyro[:, i], kern, mode='same') for i in range(3)]].T
for label, gy in (("raw gyro", gyro), ("smoothed gyro", gyro_s)):
    grid = np.arange(-0.05, 0.05, 0.001); i0 = np.argmin([offset_cost(x, gy) for x in grid])
    td = minimize_scalar(lambda x: offset_cost(x, gy), bounds=(grid[i0] - 0.002, grid[i0] + 0.002), method='bounded', options={'xatol': 1e-6}).x
    print("time offset estimated with the %-13s %.2f ms (true %.1f ms)" % (label + ":", 1e3 * td, 1e3 * td_true))
print("an uncorrected 12.3 ms offset at 3 rad/s: %.1f degrees, %.0f px at f = 500" % (math.degrees(3 * td_true), 500 * 3 * td_true))
```

**What it shows.** The true offset is 12.3 ms. The direct method finds 13.25 ms, and repeated runs with other random numbers also lie near 13.2 ms, so this is a systematic error of about 0.9 ms. Its cause is subtle. Between two IMU samples the program interpolates, and halfway between two noisy samples the average is less noisy than at a sample. The cost therefore has small waves, and the minimum is drawn to places where the noise is smaller. Smoothing the gyroscope signal with a symmetric average before interpolating removes the waves, and the result is 11.99 ms.

### Rolling shutter and continuous time

Most cheap cameras read the image row by row. If the first row is exposed at $t_0$ and each row takes $t_r$ longer, row $v$ sees the world at $t_0+vt_r$. A full picture takes perhaps 20 ms. While turning at 3 rad/s, the last row is exposed 0.06 rad (3.4°) later than the first. One picture no longer has one pose.

A simple repair assumes a constant velocity during the picture and gives each row its own pose. A more general solution describes the motion as a smooth *function* of time. One stores a few **control poses** and blends the four nearest ones with smooth weights, a **cubic B-spline** on rotations and translations (Lovegrove, Patron-Perez and Sibley, 2013; Sommer et al., 2020). Then every row, every lidar point and every IMU sample can be compared with the trajectory at its own time. Velocities and accelerations follow by differentiating the function. The distance between control poses must be chosen: too large, and quick motions are smoothed away; too small, and the noise is followed. A Gaussian process over the trajectory is a related method with a probabilistic basis (Barfoot, Tong and Särkkä, 2014).

### Event cameras

An event camera has no pictures. Each pixel works alone and reports, with a time precision of microseconds, when its logarithmic brightness has changed by a certain step $C$, up or down. The logarithm means that relative changes count: from 10 to 12 is the same as from 1,000 to 1,200. With a step of 0.2, a pixel whose brightness doubles reports $\log2/0.2=3.5$, so three events.

A moving edge produces events, and a still scene produces none. There is almost no motion blur, and sunlight and shadow can be seen together. On the other hand there is no absolute brightness, and there are no signals when nothing moves. One elegant way to use events is **contrast maximisation** (Gallego, Rebecq and Scaramuzza, 2018): guess a motion, move all events back along it to one moment, and add them up. If the guess is right, the events of an edge fall on one sharp line. So choose the motion that gives the sharpest picture.

## Surviving wrong measurements

### One bad number and the average

Four people measure a table: 9, 10, 11 and 50 cm. The last one read the wrong scale. The average is 20, a value that nobody measured and that fits nobody. Least squares gives exactly this average, because it squares the errors: one error of 30 costs as much as nine hundred errors of 1, so the solution moves towards the bad number.

A **robust loss** $\rho(r)$ grows more slowly for a large residual $r$. To see what it does, look at its slope $\rho'(r)$, called the **influence**: the force with which a measurement pulls at the solution. At the minimum all pulls add up to zero.

| Loss | $\rho(r)$ | Pull of a far outlier | One minimum? |
| --- | --- | --- | --- |
| Squares | $r^2/2$ | grows without limit | yes |
| Huber | $r^2/2$ up to $\delta$, then a straight line | stays at $\delta$ | yes |
| Cauchy | $\tfrac{c^2}2\log(1+r^2/c^2)$ | falls like $1/r$ | no |
| Truncated squares | $r^2/2$ up to $\bar c$, then constant | zero | no |

**Worked example.** Use Huber's loss with $\delta=1$ cm on the four numbers. Suppose the answer $x$ lies between 10 and 11. The value 9 is more than 1 away and pulls with $-1$. The value 50 pulls with $+1$. These cancel. The other two pull with $10-x$ and $11-x$. The sum is zero at $x=10.5$. The outlier still has some effect, but it does not matter whether it reads 50 or 5,000.

The truncated loss with $\bar c=3$ ignores the 50 completely and gives 10, *if* it starts near 10. If it starts at 50, then only the value 50 is within 3 cm, and it stays at 50. If it starts at the average 20, no value is within 3 cm, and nothing pulls at all. Better protection is paid for with a need for a good start.

### Solving by reweighting

How do we minimise such a loss with tools made for squares? Write the pull as $\rho'(r)=w(r)\thinspace r$ with a weight $w(r)=\rho'(r)/r$. For fixed weights, this is the pull of a weighted square. So we repeat two steps: compute the weights from the present residuals, and solve the weighted least-squares problem. This is **iteratively reweighted least squares** (IRLS). For Huber's loss, $w=1$ up to $\delta$ and $w=\delta/|r|$ beyond.

The threshold is stated in units of the normal noise. For a residual with three independent components of standard deviation $\sigma$, the squared length stays below $11.3\sigma^2$ in 99 percent of the cases (the chi-square value for three numbers), so $\bar c^2=11.3\sigma^2$ is a sensible choice.

```python
xsamp = rng.uniform(0, 10, 100); ysamp = 2 * xsamp + 1 + rng.normal(0, 0.2, 100)
ysamp[:15] += rng.uniform(5, 20, 15)                    # 15% gross outliers
A = np.c_[xsamp, np.ones(100)]
ls = np.linalg.lstsq(A, ysamp, rcond=None)[0]
w = np.ones(100); hub = ls
for _ in range(30):
    rres = ysamp - A @ hub; dlt = 0.5
    w = np.where(np.abs(rres) <= dlt, 1.0, dlt / np.abs(rres))
    hub = np.linalg.lstsq(A * np.sqrt(w)[:, None], ysamp * np.sqrt(w), rcond=None)[0]
print("slope/intercept: least squares %.2f/%.2f, Huber IRLS %.2f/%.2f (truth 2/1)" % (*ls, *hub))
```

**What it shows.** The true line has slope 2 and intercept 1. With 15 percent strong outliers, all shifted upwards, least squares gives 1.85 and 3.60. Huber gives 1.98 and 1.20. The slope is repaired, and a small part of the shift remains, as in the example above.

### Graduated non-convexity

Can we have the truncated loss without the need for a good start? **Graduated non-convexity** (GNC; Black and Rangarajan, 1996; Yang et al., 2020) begins with a soft version of the loss, which has a single minimum, and hardens it step by step. The solution follows slowly and is close to the right place when the loss becomes strict.

For truncated squares, a number $\mu$ controls the hardness. Small $\mu$ is soft, large $\mu$ is strict. After each weighted solution the weights are

```math
w(r)=\begin{cases}1&\text{if }r^2\le\frac{\mu}{\mu+1}\bar c^2,\\0&\text{if }r^2\ge\frac{\mu+1}{\mu}\bar c^2,\\\frac{\bar c}{|r|}\sqrt{\mu(\mu+1)}-\mu&\text{in between},\end{cases}
```

and then $\mu$ is multiplied by about 1.4. The start $\mu_0=\bar c^2/(2r_\text{max}^2-\bar c^2)$ is so small that even the largest residual $r_\text{max}$ still has a positive weight.

**The table again.** Start from the bad average 20, where the strict loss was stuck. The residuals are 11, 10, 9 and 30, so $\mu_0=9/(1800-9)=0.0050$. The weights are 0.0144, 0.0163, 0.0187 and 0.0021. The outlier counts about eight times less than the others, and the weighted average moves from 20 to 11.7. After more rounds, the weights become 1, 1, 1, 0 and the answer is 10.

GNC needs no starting value and no random samples, but it does need a solver for the weighted problem. It has no guarantee. **Certifiable** methods such as TEASER++ (Yang, Shi and Carlone, 2021) can also prove, for a particular data set, that the solution is the best one.

The laboratory compares four methods. Two sets of 200 matched 3D points must be aligned. The noise is 1 cm, and a growing part of the matches is random. RANSAC draws 1,000 samples of three matches. Every setting is repeated 20 times.

```python
def kabsch(A, B, w):
    """Weighted least-squares R, t minimising sum w_i |R a_i + t - b_i|^2 (Arun et al. / Umeyama, via SVD)."""
    w = w / w.sum(); ma, mb = w @ A, w @ B
    U, _, Vt = np.linalg.svd(((A - ma) * w[:, None]).T @ (B - mb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    return R, mb - R @ ma
def irls_register(A, B, weight_fn, iters=50):
    w = np.ones(len(A))
    for _ in range(iters):
        R, t = kabsch(A, B, w + 1e-12); w = weight_fn(np.linalg.norm(A @ R.T + t - B, axis=1))
    return R, t
def gnc_tls(A, B, cbar, factor=1.4, max_iter=100):
    R, t = kabsch(A, B, np.ones(len(A))); r2 = np.sum((A @ R.T + t - B) ** 2, 1)
    mu = cbar ** 2 / max(2 * r2.max() - cbar ** 2, 1e-9)
    for _ in range(max_iter):
        lo, hi = mu / (mu + 1) * cbar ** 2, (mu + 1) / mu * cbar ** 2
        w = np.where(r2 <= lo, 1.0, np.where(r2 >= hi, 0.0, cbar * np.sqrt(mu * (mu + 1) / np.maximum(r2, 1e-30)) - mu))
        R, t = kabsch(A, B, w + 1e-12); r2 = np.sum((A @ R.T + t - B) ** 2, 1)
        if np.all((w < 1e-6) | (w > 1 - 1e-6)) and mu > 1e3: break
        mu *= factor
    return R, t
def ransac_register(A, B, thr, iters, rs):
    best = (0, None)
    for _ in range(iters):
        idx = rs.choice(len(A), 3, replace=False); R, t = kabsch(A[idx], B[idx], np.ones(3))
        inl = np.linalg.norm(A @ R.T + t - B, axis=1) < thr
        if inl.sum() > best[0]: best = (inl.sum(), inl)
    return kabsch(A[best[1]], B[best[1]], np.ones(best[1].sum()))
rg = np.random.default_rng(1559); Nreg, sig_reg = 200, 0.01
for frac in (0.3, 0.7, 0.9, 0.95):
    errs = np.zeros((20, 4))
    for trial in range(20):
        Rt_, tt_ = so3_exp(rg.normal(size=3)), rg.normal(size=3)
        A_ = rg.uniform(-1, 1, (Nreg, 3)); B_ = A_ @ Rt_.T + tt_ + rg.normal(0, sig_reg, (Nreg, 3))
        k = int(frac * Nreg); B_[:k] = rg.uniform(-2, 2, (k, 3)) + tt_                # gross outliers
        sols = [kabsch(A_, B_, np.ones(Nreg)), irls_register(A_, B_, lambda r: np.minimum(1, 0.05 / np.maximum(r, 1e-12))),
                gnc_tls(A_, B_, cbar=5 * sig_reg * math.sqrt(3)), ransac_register(A_, B_, 5 * sig_reg * math.sqrt(3), 1000, rg)]
        errs[trial] = [math.degrees(np.linalg.norm(so3_log(R.T @ Rt_))) for R, _ in sols]
    print("%2d%% outliers, median rotation error (deg): LS %.2f | Huber %.2f | GNC-TLS %.3f | RANSAC %.3f; successes (<5 deg) GNC %d/20, RANSAC %d/20"
          % (100 * frac, *np.median(errs, 0), (errs[:, 2] < 5).sum(), (errs[:, 3] < 5).sum()))
```

**What it shows.** The table gives the median rotation error in degrees.

| Outliers | Least squares | Huber | GNC | RANSAC |
| --- | --- | --- | --- | --- |
| 30% | 7.60 | 0.22 | 0.089 | 0.089 |
| 70% | 28.6 | 0.73 | 0.143 | 0.143 |
| 90% | 97.0 | 24.7 | 0.323 | 71.2 |
| 95% | 104 | 84.6 | 82.2 | 86.7 |

At 90 percent, GNC succeeds in 13 of 20 trials and RANSAC in 9. This agrees with the sample formula: with $w=0.1$ and three matches, 4,603 samples would be needed for 99 percent, and 1,000 give only $1-(1-0.001)^{1000}=0.63$. At 95 percent GNC still succeeds in 9 trials and RANSAC in 1, which is not good enough to rely on. Then one needs better matches, or methods that first remove matches that contradict each other. Two correct matches must agree on the distance between their points, which is a cheap test.

### Which protection where?

Robustness has several layers, and good systems use them all. Obvious errors are removed when matching (ratio test, forward–backward check). RANSAC removes matches that do not fit a common motion. A chi-square test on the innovation protects a filter. A robust loss in the optimiser handles what is left. For loop closures one adds **switchable constraints**: each loop has an additional weight between 0 and 1, and the optimiser may switch the loop off at a price.

## Lidar odometry and other sensors

### Iterative closest point

A lidar returns a cloud of points. Between two scans, the robot has moved. If we knew which point belongs to which, the motion would follow from a formula. If we knew the motion, the pairs would be easy to find. **Iterative closest point** (ICP; Besl and McKay, 1992) alternates: pair every point with its nearest neighbour in the other scan, compute the best motion for these pairs, move the points, and repeat.

**The best motion for given pairs.** Let $s_i$ be the points of the new scan and $d_i$ their partners. We minimise $\sum\lVert Rs_i+t-d_i\rVert^2$. For any rotation, the best $t$ makes the two centres coincide: $t=\bar d-R\bar s$. Put this in and write $s_i'=s_i-\bar s$ and $d_i'=d_i-\bar d$. What remains is

```math
\sum\lVert Rs_i'-d_i'\rVert^2=\sum\lVert s_i'\rVert^2+\sum\lVert d_i'\rVert^2-2\sum d_i'^\top Rs_i' .
```

The rotation appears only in the last term, which must become as large as possible. Let $W=\sum s_i'd_i'^\top$. Then $\sum d_i'^\top Rs_i'=\mathrm{tr}(RW)$. Take the singular value decomposition $W=U\Sigma V^\top$. Then $\mathrm{tr}(RW)=\mathrm{tr}(V^\top RU\thinspace\Sigma)$. The matrix $V^\top RU$ is orthogonal, so its diagonal entries are at most 1, and the trace is at most the sum of the singular values. This is reached for $V^\top RU=I$, that is, $R=VU^\top$. If this matrix is a mirror image (determinant −1), the sign of the last column, which belongs to the smallest singular value, is changed. This is the **Kabsch** or Arun formula.

**In two dimensions** the answer is a single angle: $\tan\theta=\sum(s_x'd_y'-s_y'd_x')/\sum(s_x'd_x'+s_y'd_y')$. For the points $(1,0)$ and $(-1,0)$ and partners $(0,1)$ and $(0,-1)$, the numerator is 2 and the denominator 0, so the turn is 90°.

**Sliding along walls.** Think of a wall that is seen in both scans. The points do not hit the same spots of the wall. The nearest neighbour of a point is somewhere beside its true partner, and pairing points holds the scan back. A better residual measures only the distance *to the surface*, $(Rs_i+t-d_i)\cdot n_i$, where $n_i$ is the normal, the direction perpendicular to the wall. Sliding along the wall then costs nothing. This **point-to-plane** version has no closed formula. For a small additional rotation $\delta\theta$ and shift $\delta t$, and with $s_i'$ now meaning the point after the present motion, the residual changes by

```math
(\delta\theta\times s_i'+\delta t)\cdot n_i=(s_i'\times n_i)\cdot\delta\theta+n_i\cdot\delta t ,
```

so each pair gives one row $\big((s_i'\times n_i)^\top,\ n_i^\top\big)$ of a least-squares problem with six unknowns. The normals are found from the neighbours of each point: the direction in which the neighbours vary least. **Generalised ICP** (Segal, Haehnel and Thrun, 2009) treats both scans as small surface patches.

### When it is slow, and when it goes wrong

A search for the nearest neighbour among $n$ points would need $n$ comparisons. A **k-d tree** divides space by a median point, alternately in $x$, $y$ and $z$, and typically needs about $\log n$ steps in three dimensions. An **octree** divides a cube into eight equal cubes and those again. It is easy to extend and good for maps; the k-d tree adapts to the density of the points. **Voxel downsampling** replaces all points in a small cube by their average. This reduces the number, and it also prevents the many points near the sensor from outvoting the few distant ones.

ICP fails for four typical reasons. The start is too far away, so the nearest neighbours are wrong and it settles in a local minimum. The two scans overlap only partly, and points without a partner are forced to have one; a limit on the distance helps. Moving objects are matched. Or the surroundings do not determine the motion, as in the next paragraph. Without any starting pose, one matches geometric descriptors (such as FPFH) and uses RANSAC, GNC or TEASER++ first.

**Degeneracy.** In a long tunnel all normals are perpendicular to the direction of travel. A shift along the tunnel changes no point-to-plane residual. The $6\times6$ matrix $\sum J_i^\top J_i$, where $J_i$ is the row above, then has an eigenvalue that is almost zero, and its eigenvector is the undetermined direction. Zhang, Kaess and Singh (2016) examine the eigenvalues and use the scan only in the well-determined directions. In the others, the prediction from the IMU and wheels remains.

```python
from scipy.spatial import cKDTree
ric = np.random.default_rng(1560)
def box_scan(n, corridor=False):
    pts, nrm = [], []
    L = (40.0, 3.0, 3.0) if corridor else (8.0, 6.0, 3.0)
    faces = [(1, -1), (1, 1), (2, -1), (2, 1)] + ([] if corridor else [(0, -1), (0, 1)])
    for axis, sgn in faces:
        Pp = ric.uniform(-0.5, 0.5, (n, 3)) * L; Pp[:, axis] = sgn * L[axis] / 2
        nv = np.zeros(3); nv[axis] = -sgn; pts.append(Pp); nrm.append(np.tile(nv, (n, 1)))
    return np.vstack(pts), np.vstack(nrm)
def icp(src, dst, dst_n, plane, iters=30):
    tree = cKDTree(dst); R, t = np.eye(3), np.zeros(3); hist = []
    for _ in range(iters):
        S = src @ R.T + t; _, j = tree.query(S)
        if plane:                                       # linearised point-to-plane step over a small twist
            nn = dst_n[j]; J = np.c_[np.cross(S, nn), nn]; r = np.sum((S - dst[j]) * nn, 1)
            dx = np.linalg.solve(J.T @ J, -J.T @ r); dR = so3_exp(dx[:3]); R, t = dR @ R, dR @ t + dx[3:]
        else:                                           # closed-form point-to-point step
            Rk, tk = kabsch(S, dst[j], np.ones(len(S))); R, t = Rk @ R, Rk @ t + tk
        hist.append(t.copy())
    return hist
R_icp, t_icp = so3_exp(np.array([0.02, -0.03, 0.15])), np.array([0.4, -0.3, 0.1])
dst, dst_n = box_scan(1500)
src = (dst[ric.permutation(len(dst))[:3000]] - t_icp) @ R_icp + ric.normal(0, 0.01, (3000, 3))   # (R_icp, t_icp) maps src to dst
for plane in (False, True):
    err = [np.linalg.norm(t - t_icp) for t in icp(src, dst, dst_n, plane)]
    print("%-14s translation error after 1, 5, 30 iterations: %.3f, %.3f, %.4f m; below 1 cm from iteration %d"
          % ("point-to-plane" if plane else "point-to-point", err[0], err[4], err[-1], next(k + 1 for k, e in enumerate(err) if e < 0.01)))
for corr in (False, True):
    Pp, Nn_ = box_scan(1500, corridor=corr); J = np.c_[np.cross(Pp, Nn_), Nn_]; ev, V = np.linalg.eigh(J.T @ J)
    print("%-8s smallest/largest Hessian eigenvalue %.1e, weakest direction (rotation xyz, translation xyz) %s"
          % ("corridor" if corr else "room", ev[0] / ev[-1], np.round(np.abs(V[:, 0]), 2)))
```

**What it shows.** Two scans of a room are 0.51 m and 9° apart. After the first iteration, the position error of point-to-point ICP is still 37 cm, and after the fifth 10 cm. It falls below 1 cm in iteration 11. Point-to-plane has 8 cm after the first iteration and is below 1 cm in iteration 2. For the room, the smallest eigenvalue is 0.12 of the largest. For a corridor without end walls, it is zero up to rounding, and its eigenvector is a pure shift along the corridor.

### Systems you should be able to compare

A spinning lidar needs about 100 ms per turn. A car with 20 m/s moves 2 m in this time. So every point must first be moved to a common time with the motion during the turn, which is called **deskewing**. Without it, straight walls are bent, and ICP finds a wrong pose without a warning.

**LOAM** (Zhang and Singh, 2014) picks points on edges and on planes, by measuring the curvature along each scan line. It runs a fast, rough odometry and a slow, exact mapping in parallel. **LIO-SAM** (Shan et al., 2020) puts lidar odometry, preintegrated IMU data, satellite positions and loop closures into one factor graph and solves it with iSAM2. **FAST-LIO2** (Xu et al., 2022) is an iterated error-state Kalman filter. It uses the IMU to predict and deskew, and compares raw points with planes in the map, without choosing features. With thousands of residuals and a small state it uses the gain in the form $(H^\top R^{-1}H+P^{-1})^{-1}H^\top R^{-1}$, which inverts a matrix with the size of the state. The map is a k-d tree that allows adding and deleting. **KISS-ICP** (Vizzo et al., 2023) showed that simple point-to-point ICP is competitive if deskewing, downsampling and the distance limit are done carefully.

### Other sensors

**Wheel odometry** measures forward speed. It fails when a wheel slips, which is visible as a disagreement with the IMU.

**GNSS** (satellite positioning, such as GPS) gives a global position. In streets, signals reflected from buildings cause errors of tens of metres with a confident covariance, so gating is essential. *Loose* coupling uses the finished position. *Tight* coupling uses the distances to the individual satellites, and then even two or three satellites help. With correction data from a base station (RTK) the accuracy reaches centimetres. Does GNSS also give the heading? Not by itself, when standing still with one antenna. The heading becomes visible when the vehicle accelerates or moves, since the direction of motion can then be compared with the IMU, or with two antennas at a known distance.

**Magnetometers** give a heading but are disturbed by steel and motors.

**Radar** works in fog and dust and measures how fast a point approaches (the Doppler effect). If the sensor moves with velocity $v$ and sees a fixed point in direction $d$ (length 1), the measured rate of change of the distance is $-d\cdot v$. At 20 m/s, a point straight ahead gives $-20$ m/s, one at 60° to the side gives $-10$, and one exactly at the side gives 0. From several directions, $v$ follows by least squares, without comparing scans. Moving objects are the outliers.

**Ultra-wideband** radio measures distances to fixed stations to within a few decimetres.

## Maps

A map is built for a purpose, and the purpose decides its form.

| Map | Stores | Good for |
| --- | --- | --- |
| Landmarks | 3D points with descriptors | finding one's pose |
| Occupancy grid | probability that a cell is occupied | planning, exploring |
| Truncated signed distance (TSDF) | distance to the nearest surface, near surfaces | exact surfaces, meshes |
| Euclidean signed distance (ESDF) | distance to the nearest obstacle, everywhere | keeping a distance when planning |
| Surfels, Gaussian splats, neural fields | small discs, blobs or a network | dense or realistic views |

**Occupancy grids** use a trick (Elfes, 1989). Store not the probability $p$ but the **log-odds** $l=\log\frac p{1-p}$. If the measurements are independent given the state of the cell, Bayes' rule becomes an addition. A start with $p=0.5$ has $l=0$. A hit that says "occupied with 0.7" adds $\log(0.7/0.3)=0.85$. After three hits $l=2.54$, that is $p=0.93$. A ray passing through with "0.4" adds $\log(0.4/0.6)=-0.41$.

Now a car is parked in a cell for 500 scans and then drives away. The cell has collected $500\cdot0.847=424$ and needs $424/0.405$, about 1,045 free scans, before it changes. So maps **clamp** the value, for example to ±3.5. Then 9 scans suffice.

**Truncated signed distance fields** (Curless and Levoy, 1996; KinectFusion, Newcombe et al., 2011) store in each small cube the signed distance to the surface: positive in front, negative behind. "Truncated" means that it is limited to a small band. A new depth image is mixed in by a running average, $D\leftarrow(WD+d)/(W+1)$, where $W$ counts the measurements up to a limit. The surface lies where the value crosses zero.

**Worked example.** Along one ray, two measurements say that the surface is at 2.01 m and 1.99 m. The cube at 1.95 m receives 0.06 and 0.04, average 0.05. The cube at 2.02 m receives −0.01 and −0.03, average −0.02. Between the two, the value falls by 0.07 over 0.07 m, so zero is at $1.95+0.05=2.00$ m. The surface is found much more finely than the size of the cubes.

```python
rmp = np.random.default_rng(1562)
vox = np.arange(1.8, 2.2, 0.01); surf, trunc = 2.003, 0.05          # voxels every 1 cm along a ray
Dv = np.zeros_like(vox); Wv = np.zeros_like(vox)
def zero_crossing(D, W):
    ok = W > 0; i = np.where(ok[:-1] & ok[1:] & (D[:-1] > 0) & (D[1:] <= 0))[0][0]
    return vox[i] + 0.01 * D[i] / (D[i] - D[i + 1])                  # interpolated zero level
for k in range(1, 101):
    sdf = surf + rmp.normal(0, 0.01) - vox                           # projective signed distance
    m = sdf > -trunc                                                 # no update far behind the surface
    d = np.clip(sdf / trunc, -1, 1)
    Dv[m] = (Wv[m] * Dv[m] + d[m]) / (Wv[m] + 1); Wv[m] = np.minimum(Wv[m] + 1, 64)
    if k in (1, 10, 100): print("TSDF after %3d frames: surface at %.4f m (true %.3f)" % (k, zero_crossing(Dv * trunc, Wv), surf))
l_occ, l_free = math.log(0.7 / 0.3), math.log(0.4 / 0.6)
for clamp in (None, 3.5):
    L = 0.0
    for _ in range(500): L = L + l_occ if clamp is None else min(L + l_occ, clamp)
    n = 0
    while L > 0: L = L + l_free if clamp is None else max(L + l_free, -clamp); n += 1
    print("log-odds clamp %-4s: free observations needed after the car leaves: %d" % (clamp, n))
```

**What it shows.** One hundred depth values with 1 cm noise are merged. The error of the surface falls from 6.5 mm to 3.5 mm after ten and 2.1 mm after a hundred. This is one run. Exercise 155.12 computes the typical error for a limit of 64: about 0.9 mm. So 2.1 mm is a somewhat unlucky result, and not the expected one. The second part confirms 1,045 and 9 free scans.

Large maps save memory by storing only occupied regions, with hashing (Nießner et al., 2013) or an octree (OctoMap; Hornung et al., 2013). They are often divided into **submaps** that move as rigid pieces after a loop closure. Otherwise all old depth images would have to be merged again.

## Scale, once more

Take a film of a street, and a film of a perfect model of the street at one tenth of its size, with the camera moving one tenth as far. The two are identical. In formulas, a pixel depends only on $X/Z$ and $Y/Z$. If all points and all camera positions are multiplied by $s$, the ratios do not change.

```python
Kc = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1.0]])
X = rng.uniform([-2, -2, 4], [2, 2, 8], (50, 3)); tcam = np.array([0.3, 0.0, 0.1])
proj = lambda X, t: (lambda u: u[:, :2] / u[:, 2:])((X + t) @ Kc.T)
for s in (0.5, 3.0):
    assert np.allclose(proj(X, tcam), proj(s * X, s * tcam))
print("scaling points and translation by any s leaves projections identical: scale needs an IMU, stereo or a known size")
```

The program confirms that no pixel moves. So the metre must come from elsewhere: an accelerometer with enough motion, a second camera at a known distance, wheels, a depth sensor, an object of known size, or a learned depth with its own uncertainty.

The general lesson is the most important of this chapter. *Before you build an estimator, ask which quantities the sensors can determine, and for which motions.* An estimator returns a confident number for an undetermined quantity too, if its model lets it.

## Evaluating a trajectory

### Align first, but not too much

The estimate and the ground truth use different coordinate systems, since nobody told the headset where "north" is. So we first lay one over the other. We must remove what the system *cannot* know, and nothing else.

| System | What it cannot know | Alignment |
| --- | --- | --- |
| Monocular camera | position, orientation, scale | Sim(3), 7 numbers |
| Stereo or depth camera | position, orientation | SE(3), 6 numbers |
| Camera with IMU | position, yaw | 4 numbers |

The **absolute trajectory error** (ATE) is the root mean square of the remaining position errors. The alignment has a closed form (Umeyama, 1991), the Kabsch formula with an additional scale.

**Worked example.** The truth is 0, 1, 2 m and the estimate is 0, 2, 4. Without scale, the best shift matches the centres, 1 and 2. The remaining errors are −1, 0 and 1, and the ATE is $\sqrt{2/3}=0.82$ m. With scale, everything fits with $s=0.5$, and the ATE is 0. For a monocular system that is fair. For a system with an IMU, it would hide a scale error of a factor of 2.

```python
def umeyama(A, B, scale=False):
    """Least-squares s, R, t with B ~ s R A + t (Umeyama 1991)."""
    ma, mb = A.mean(0), B.mean(0); Ac, Bc = A - ma, B - mb
    U, S, Vt = np.linalg.svd(Bc.T @ Ac / len(A)); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt; s = np.trace(np.diag(S) @ D) / (Ac ** 2).sum(1).mean() if scale else 1.0
    return s, R, mb - s * R @ ma
def align_4dof(A, B):
    """Yaw and translation only: the unobservable directions of visual-inertial odometry."""
    ma, mb = A.mean(0), B.mean(0); Ac, Bc = A - ma, B - mb
    psi = math.atan2(np.sum(Ac[:, 0] * Bc[:, 1] - Ac[:, 1] * Bc[:, 0]), np.sum(Ac[:, 0] * Bc[:, 0] + Ac[:, 1] * Bc[:, 1]))
    R = so3_exp(np.array([0, 0, psi])); return 1.0, R, mb - R @ ma
ate_rmse = lambda A, B, s, R, t: math.sqrt(np.mean(np.sum((s * A @ R.T + t - B) ** 2, 1)))
re_ = np.random.default_rng(1563)
tt = np.linspace(0, 120, 1200)
truth_traj = np.c_[20 * np.cos(tt / 15), 12 * np.sin(tt / 10), 3 * np.sin(tt / 7) + tt / 40]
gauge = so3_exp(np.array([0, 0, 0.6])); shift = np.array([5.0, -3.0, 1.0])     # yaw and position: unobservable
tilt = so3_exp(np.array([math.radians(2.0), 0, 0]))                             # 2-degree roll error: a real error
drift = np.cumsum(re_.normal(0, 0.003, truth_traj.shape), 0)
est_traj = (truth_traj @ tilt.T) @ gauge.T + shift + drift
for name, fn in (("SE(3), 6-DoF", lambda A, B: umeyama(A, B)), ("yaw + translation, 4-DoF", align_4dof), ("Sim(3), 7-DoF", lambda A, B: umeyama(A, B, True))):
    print("ATE after %-24s alignment: %.3f m" % (name, ate_rmse(est_traj, truth_traj, *fn(est_traj, truth_traj))))
est_ok = truth_traj @ gauge.T + shift + drift
print("same drift without the roll error, 4-DoF alignment: %.3f m" % ate_rmse(est_ok, truth_traj, *align_4dof(est_ok, truth_traj)))
```

**What it shows.** The simulated VIO system has a wrong roll angle of 2°. With six numbers, the alignment turns this error away, and the ATE is 0.081 m. The same drift without any roll error gives 0.083 m. With the correct four numbers it is 0.303 m. For a drone the hidden error is serious, since it would lean and accelerate sideways.

### Relative errors, and honest reporting

ATE has another weakness. A robot turns wrongly by 1° at the start and then drives perfectly straight for 100 m. At the end it is $100\cdot\sin1°=1.75$ m beside the truth. One small mistake has spoiled all later positions. The **relative pose error** (RPE) compares only pieces of the path. With $Q_i$ the true and $P_i$ the estimated poses,

```math
E_i=(Q_i^{-1}Q_{i+\Delta})^{-1}\thinspace(P_i^{-1}P_{i+\Delta})
```

is the difference between the true and the estimated motion over a fixed piece $\Delta$, for example 10 m. In the example, only the pieces that contain the wrong turn have an error. RPE needs no alignment (apart from an unknown scale). It is often given as percent of the distance: 1 percent means 1 m after 100 m. ATE measures whether the whole map fits, and RPE measures the quality of the odometry.

Interviewers often ask how such numbers can mislead. The ground truth has its own delay and its own offset, and the markers of a motion-capture system are not at the camera centre, which is a hand–eye calibration problem. Programs with several threads and random samples give different results each time, so they must run several times. The most common trick, often unintended, is to average only over the sequences on which a system survived. Always report the success rate too. Known data sets are EuRoC and TUM-VI for camera and IMU, KITTI for cars, Newer College and Hilti for lidar, and TartanAir for difficult synthetic scenes.

## Engineering a real-time estimator

**Threads.** The IMU arrives hundreds of times per second, pictures 30 times, and a loop closure may take a second. The output must never wait for the slow parts. So IMU propagation runs in a fast thread, the front end in another, and optimisation and loop closing in the background. When a corrected state arrives, it belongs to a moment in the past. The fast thread starts from it and applies the stored IMU samples again.

**Memory.** Code in the fast path is usually C++ with matrices of fixed size, and buffers that are allocated at the start. Allocating memory during operation can take unpredictably long.

**Time.** Every measurement carries the time at which it was *taken*, not the time at which it arrived, and all clocks are synchronised or their offsets estimated. In practice many "algorithm problems" are time problems.

**Numbers.** Keep the covariance symmetric, or use square-root forms. Wrap angles into (−π, π]. Use double precision where large and small numbers meet.

### Finding a fault in a recording

You receive a log and the message "the position jumps". Go from the cheap to the expensive checks, and from the sensors to the algorithm.

First look at the time stamps. Do they increase, are there gaps or duplicates? Then look at the raw signals. Does the accelerometer reach its limit? Does its spectrum show the frequency of the propellers? Then look at the front end: how many points are followed, how many are rejected, and does the number fall just before the jump? Then look at the filter: is the NIS large, and for which sensor? Are the bias estimates calm, or do they jump? Only then suspect the mathematics, and replay the log with the old and the new version of the program. Finally, add the log to the collection that is replayed automatically after every change.

## Worked design: visual–inertial odometry for a small drone

**What is needed?** A drone flies up to 10 m/s, indoors and outdoors, without GPS indoors. The controller needs position, velocity and attitude 200 times per second, with a delay below 10 ms. In 10 ms the drone flies 10 cm. The processor is small and shared.

**Sensors.** An IMU with 1 kHz on rubber dampers, and two cameras with global shutter at 30 Hz, triggered by hardware. How far does the stereo pair help? With a focal length of 400 pixels, a distance of 10 cm between the cameras and a matching error of 0.25 pixels, the depth error is $Z^2\cdot0.25/(400\cdot0.1)$: 0.16 m at 5 m, but 2.5 m at 20 m. So stereo gives the scale at once near walls, and hardly at all high above a field. There the accelerometer must hold the scale, and a downward-looking distance sensor is a cheap addition.

**Estimator.** The IMU alone produces the fast output. A picture then corrects a state that is 30 to 40 ms old, and the stored samples are applied again. For the correction I would start with an MSCKF, because its computing time is small and predictable, and compare it with a sliding window of about ten keyframes on the real processor. The state holds pose, velocity, both biases and the time offset. The camera–IMU pose is calibrated in the factory and refined only when the motion is rich enough.

**Start.** The drone stands still for one second: this gives roll, pitch and the gyroscope bias. The accelerometer bias is only partly visible at rest, since a bias looks like a small tilt.

**When it goes wrong.** Point tracking uses the IMU prediction, so that fast turns do not lose the points. A monitor watches the number of points, the NIS and the size of the covariance. If they are bad, the controller flies slowly, then holds its height and attitude, and finally lands. It must not continue as if the position were known.

**How do I prove it?** In simulation, measure the consistency (NEES). In a hall with motion capture, measure RPE and ATE with four numbers, over several repeated runs, and the success rate. Include darkness, white walls, fast turns and a camera covered for two seconds. Measure the delay on the real processor under full load, and report the slowest percent, not the average.

## Three short design prompts

**"Localise a car in a parking garage."** There is no satellite signal, the levels look alike, and the floor is flat. Use a prepared map of lane markings, pillars and signs, with cameras, wheel odometry and IMU. At the entrance the position is known, so tracking starts well. The main danger is confusing two levels. Height is therefore a separate question: count the ramps with the pitch angle, or use an air-pressure sensor (about 12 Pa per metre, so a level of 3 m changes the pressure by 36 Pa). After a restart in the garage, keep several hypotheses alive until something unique, such as a pillar number, decides.

**"A robot in a factory with glass and polished steel."** A lidar beam passes through glass or is reflected like light on a mirror. The map then shows rooms that do not exist behind shiny walls. Reject points by intensity and by their agreement over several positions, mark glass walls in the map, and rely more on wheels, IMU and cameras. Reflecting markers at known places are a legitimate and inexpensive solution. Say so in the interview; the best solution is not always an algorithm.

**"Use six cameras around a car."** Treat them as one device: every camera has a fixed pose relative to the car, and a point seen by camera $k$ gives the usual residual with this pose inserted. The advantage is that some camera always sees texture, and that rotation and translation are easier to separate with views to several sides. The problems are the calibration of cameras that hardly share a view, different exposure times, and computing power. Overlapping views, or motion as in hand–eye calibration, solve the first. Choose the points over all cameras together, not a fixed number per camera.

## Interview questions with model answers

**"Explain a Kalman filter to someone without mathematics."** You walk through a dark room and count your steps. That is a prediction, and it gets less certain with every step. Now you touch a table. You compare where the table should be with where you feel it, and correct your belief. If your counting was poor, you trust the table more; if you only brushed something, you trust your counting more. The filter does this with numbers for the uncertainty.

**"Derive the Kalman gain."** The covariance after the correction with a gain $K$ is $(I-KH)P^-(I-KH)^\top+KRK^\top$. Its trace is the total squared error. Setting the derivative with respect to $K$ to zero gives $K(HP^-H^\top+R)=P^-H^\top$, so $K=P^-H^\top(HP^-H^\top+R)^{-1}$.

**"How do you know that your filter is honest?"** In simulation the truth is known, and the average NEES should equal the number of states. On real data, the NIS should be about the number of measured values, and successive innovations should be uncorrelated. Values that are too high mean overconfidence.

**"EKF or UKF?"** Both keep one Gaussian. The EKF uses a tangent and needs Jacobians. The UKF sends chosen points through the function and catches part of the curvature without derivatives. For mild curvature they are equally good. Neither can represent two separate hypotheses; that needs a particle filter or several filters.

**"Filter or optimisation for VIO?"** A filter such as MSCKF is cheap and has a predictable delay. A sliding window can correct its linearisation later and is usually more accurate, but costs more.

**"What does IMU preintegration buy?"** The samples between two keyframes are added up once, relative to the first keyframe. When the optimiser changes that keyframe's pose, velocity or bias, the sum need not be computed again. For a bias change, a first-order correction is enough.

**"What can VIO not observe?"** Global position and rotation about gravity, always. With special motions, also other quantities: the scale at constant velocity, and depth in a pure turn.

**"What is the Schur complement trick?"** In bundle adjustment every point depends only on cameras, not on other points. So the points can be eliminated cheaply one by one. A small problem for the cameras remains, and then every point follows by itself.

**"What is the difference between odometry, localisation and SLAM?"** Odometry adds up motions and drifts. Localisation finds the pose in a given map. SLAM builds the map while using it, and corrects drift when it recognises a place.

**"How do you find the pose of a camera on a robot hand?"** Look at a fixed target from several hand poses and solve $AX=XB$, first the rotation from the axes of the motions, then the translation by least squares. The motions must turn about at least two axes that are not parallel.

## Hard interview questions with worked answers

**Q1 (drift). "A headset lies still, and its yaw drifts slowly and steadily. What is happening?"** Some drift is normal, since neither camera nor IMU sees the absolute yaw. But a camera that looks at a still, textured room should hold the yaw relative to that room. A *steady* drift suggests a wrong gyroscope bias together with too little influence of the camera. Check whether points are still tracked and accepted, whether the bias estimate settles, and whether the filter believes that the yaw is already certain, which can come from inconsistent linearisation. Compare with a run using first-estimate Jacobians. If the headset is still, a zero-velocity update stops the drift. If the application needs true north, add another sensor.

**Q2 (time offset). "Errors appear only during fast turns. What do you suspect?"** Something that multiplies with the turning rate: a time offset ($\omega t_d$), rolling shutter, a scale error of the gyroscope, or motion blur. To separate them, plot the error against the rate. A time offset gives an error proportional to the *rate*. A gyroscope scale error gives an error proportional to the *angle* turned, and it remains after stopping. Rolling shutter gives errors that depend on the image row. Blur reduces the number of points.

**Q3 (recording). "After a software update, a drone's position sometimes jumps. You have the logs."** Follow the order given in the engineering section: time stamps, raw signals, front end, NIS, biases. Then replay the same log through the old and the new version. If only the new one jumps, search between the versions by halving the list of changes. If both jump, the cause is in the data, and the update may have changed the time stamps or the settings of a sensor. Add the log to the regression tests.

**Q4 (loop closure). "One wrong loop bent the whole map. How do you prevent it?"** Use several independent checks. The candidate must have enough geometrically agreeing matches, spread over the image. Several successive pictures must confirm it. The implied correction must be plausible given the estimated drift: a loop that demands 20 m after a drive with 1 m of expected drift is suspicious. Loops must agree with each other. In the optimiser, use a robust loss or switchable constraints. After adding a loop, check whether the other residuals have grown, and be able to remove it.

**Q5 (calibration). "The average reprojection error is 0.2 pixels, but stereo depth is wrong by 3 percent at 5 m. Why?"** Compute what 3 percent means. With $f=600$ and a baseline of 0.1 m, the disparity at 5 m is $600\cdot0.1/5=12$ pixels, and 3 percent of it is 0.36 pixels. An error of 0.36/600 = 0.6 milliradians (0.034°) in the angle between the cameras is enough. If the calibration board was only seen near by and parallel to the camera, such an angle can hide behind a slightly wrong focal length or distortion without raising the average error. So cover all distances and the whole image, tilt the board, test on known distances, and look at the *bias* and not only the size of the residuals. A change of temperature or a knock after calibration can also cause it.

**Q6 (Jacobian). "Derive the Jacobian of a reprojection error with respect to the pose. What changes with left perturbations?"** State the convention first. Here $(R,t)$ is the pose of the camera in the world, $p_c=R^\top(p_w-t)$, and the correction is on the right: $`R\exp([\delta\theta]_\times)`$, $t+R\delta\rho$. Then

```math
\frac{\partial p_c}{\partial(\delta\rho,\delta\theta)}=\big[-I\quad[p_c]_\times\big],
```

and the Jacobian of the predicted pixel is the projection Jacobian times this. The residual (measured minus predicted) has the opposite sign. With the correction on the left, $`\exp([\delta\theta]_\times)R`$ and $t+\delta\rho$, we have $`p_c'\approx R^\top(I-[\delta\theta]_\times)(p_w-t)-R^\top\delta\rho`$. The derivatives are $-R^\top$ for $\delta\rho$ and $`R^\top[p_w-t]_\times`$ for $\delta\theta$. The information is the same, expressed along the world axes. End with the test: change each of the six numbers by a small amount *with the update function of the library* and compare. This finds wrong conventions, which a check on paper does not.

**Q7 (consistency). "In simulation, the NEES of your VIO is three times the number of states. What do you check?"** First, are the simulated noise and the assumed noise the same, including units? Densities per $`\sqrt{\text{Hz}}`$ are often used as values per sample. Second, does the error sit in particular states? If it sits in the yaw, and the yaw covariance shrinks although nothing measures yaw, the linearisation creates false information; try first-estimate Jacobians or an invariant filter. Third, is information used twice, for example the same point as a map point and again as a track? Fourth, do propagation and correction use the same convention, and is the reset after the correction right? Fifth, is the time step too coarse for the approximation of $\Phi$ and $Q$? Sixth, do outliers pass the gate? Do not begin by raising the noise until the number fits. That hides the cause.

**Q8 (tunnel). "Lidar–inertial odometry drifts by metres in a long tunnel and nowhere else."** All walls are parallel to the motion. A shift along the tunnel changes no point-to-plane residual, so the smallest eigenvalue is near zero, and noise and the IMU decide. The IMU's error grows with the square of time or faster. Watch the eigenvalues, and do not let the scan change the undetermined direction. Add a sensor that measures forward speed: wheels or radar. Use what breaks the symmetry, such as lamps, doors and the reflectivity of the walls. And report the larger uncertainty along the tunnel.

**Q9 (choice). "When would you choose an MSCKF, and when a sliding window?"** MSCKF for a small processor, a strict deadline and good starting values. Its cost grows linearly with the number of points, for a fixed number of stored poses. A sliding window when accuracy matters more, when the start is poor or the motion violent, since it can linearise again and weight outliers repeatedly. Its prior from marginalisation also needs care for consistency. Many products use both: a filter for the fast output, and an optimiser for the map. I would measure both on the target processor instead of quoting numbers from papers.

**Q10 (start). "Monocular VIO sometimes starts with a wrong scale and does not recover."** The scale is visible only through acceleration. If the user holds the phone still, the equations for the start hardly depend on it. Noise in the regressor then pulls the estimated scale towards zero, as we saw in the section on starting. A wrong scale can also be hidden by a wrong accelerometer bias, so both errors support each other. Demand enough acceleration and a well-conditioned system before starting. Refine all quantities together with the known size of gravity. Keep checking the scale afterwards. If the product cannot demand motion, add stereo or a depth sensor.

**Q11 (particles). "Your robot sometimes believes that it is in the wrong one of two identical rooms."** The measurements really fit both rooms, so more particles alone do not help. Keep both groups alive: resample only when $`N_{\text{eff}}`$ is low, use systematic resampling, and avoid too narrow measurement models. Report a pose only when one group clearly wins. Add information that differs between the rooms: the way travelled, a door sign, radio signals. Add a few random particles when the measurements fit badly, so that a wrong decision can be corrected.

**Q12 (clocks). "The image of a headset trembles when the head shakes. Camera and IMU sit on different chips."** Ask where each time stamp is made: during the exposure, or when the data arrive? Arrival times vary with the load. Ask whether both chips share a clock. Two quartz clocks may differ by 20 parts per million, which is 72 ms after an hour. Ask whether the stamp refers to the *middle* of the exposure; automatic exposure moves the middle. Ask about rolling shutter. Then record a shaking motion, estimate the offset in short windows and plot it over time. A constant is easy to correct, a slope means clock drift, and scatter means that the stamps are made in the wrong place.

**Q13 (research). "Would you replace your VIO front end with a geometric foundation model?"** Not as a whole. It would help with weak texture, large changes of view, dense maps and finding lost poses. But it needs a strong processor, its confidences are not probabilities, and it does not measure gravity. So I would run it at a low rate for the map and for relocalisation, and keep the classical estimator for the fast output. I would test on new places that cannot be in its training data, and compare the success rate and the worst cases, not only the average error.

**Q14 (marginalisation). "Why does removing old states make the system dense, and what can be done?"** Eliminating a variable connects all its neighbours, as if a hub were removed and all its cities were joined directly. An old keyframe has seen many points, so all these points become connected. Remedies: eliminate the points first that only this keyframe and older ones saw, drop some of the remaining measurements and accept the loss, or remove a recent keyframe that shows almost the same as its neighbour. VINS-Mono chooses between the last two by the amount of parallax.

**Q15 (hand–eye). "Your hand–eye calibration reports a tiny residual, but the robot misses in height by 2 cm. Explain."** Probably all calibration poses turned the hand about the vertical axis. A shift of the camera along this axis then does not change any equation, so the residual is small for every height, and the solver returned an arbitrary one, often the smallest. Compute the singular values of the stacked matrix $R_A-I$: one is almost zero. Record new poses that tilt the hand about two horizontal axes by 30° or more, and test on poses that were not used. A second possible cause is the wrong length of the gripper, which is not part of $X$ at all.

## Exercises

**Exercise 155.1.** Show that for a scalar random walk observed with noise, the steady-state Kalman gain depends only on the ratio $Q/R$.

*Solution.* Let $P$ be the variance before a measurement, once it has settled. The measurement reduces it to $PR/(P+R)$, and the next step adds $Q$. In the settled state we are back at $P$, so $P=PR/(P+R)+Q$. Divide by $R$ and write $p=P/R$ and $q=Q/R$:

```math
p=\frac{p}{p+1}+q\quad\Longrightarrow\quad p^2-qp-q=0\quad\Longrightarrow\quad p=\frac{q+\sqrt{q^2+4q}}{2}.
```

The second form comes from multiplying by $p+1$. The gain is $K=P/(P+R)=p/(p+1)$, and $p$ contains only $q$. For $q=1$, $p=1.618$ and $K=0.618$. For $q=0.01$, $p=0.105$ and $K=0.095$: a quantity that hardly moves is averaged over many measurements. In practice this means that multiplying both $Q$ and $R$ by 10 leaves the estimates unchanged and only changes the reported uncertainty.

**Exercise 155.2.** Derive the $\tfrac16gb_gt^3$ position error from a gyroscope bias.

*Solution.* The tilt error grows as $b_gt$; the horizontal acceleration error is $g\sin(b_gt)\approx gb_gt$; integrating twice gives $\tfrac16gb_gt^3$.

**Exercise 155.3.** Why must the first pose (or a prior) be fixed in pose-graph optimisation?

*Solution.* Relative measurements are unchanged by applying the same rigid transform to every pose, so the normal-equation matrix has a null space (three dimensions in $SE(2)$, six in $`SE(3)`$) and is singular. Anchoring one pose removes the gauge freedom.

**Exercise 155.4.** Write the information-form update for a linear measurement and explain when it is preferable.

*Solution.* Store the inverse covariance $\Lambda=P^{-1}$ (the information) and the vector $\eta=\Lambda\hat x$. A measurement $z=Hx+\text{noise}$ with covariance $R$ adds $H^\top R^{-1}H$ to $\Lambda$ and $H^\top R^{-1}z$ to $\eta$. The estimate is recovered by solving $\Lambda\hat x=\eta$.

For example, a prediction of 10 with variance 9 has $\Lambda=1/9$ and $\eta=10/9$. A measurement of 14 with variance 1 adds 1 and 14. Then $\Lambda=10/9$ and $\eta=136/9$, so $\hat x=136/10=13.6$ and the variance is $9/10$.

This form is preferable when many measurements arrive at once, since each is a simple addition, and when nothing is known at the start, since "no information" is $\Lambda=0$, while the covariance would be infinite. Factor-graph solvers use it. Its weakness is the prediction step, which is easy with $P$ and needs a matrix inversion with $\Lambda$.

**Exercise 155.5.** A stereo camera has baseline 10 cm and focal length 600 pixels. Estimate the depth error at 5 m for a disparity error of 0.25 pixels.

*Solution.* $Z=fb/d$, so $\partial Z/\partial d=-Z^2/(fb)$; $|\delta Z|=25\cdot0.25/(600\cdot0.1)\approx0.10$ m, two percent of the depth.

**Exercise 155.6.** Design a test that would detect an inconsistent VIO filter before deployment.

*Solution.* Monte Carlo simulation with realistic sensor noise, biases, calibration errors and trajectories that include degenerate segments; compute NEES over time against chi-square bounds for each run; check unobservable directions for spurious information gain (covariance shrinking in yaw or global position without absolute measurements); and repeat on replayed real logs with ground truth using NIS and trajectory errors.

**Exercise 155.7.** Show that $`J_l(\phi)[\phi]_\times=\exp([\phi]_\times)-I`$ and use it to show that the invariant error's velocity component evolves linearly in logarithmic coordinates.

*Solution.* Both functions are power series: $`\exp([\phi]_\times)=\sum_{n\ge0}[\phi]_\times^n/n!`$ and $`J_l(\phi)=\sum_{n\ge0}[\phi]_\times^n/(n+1)!`$. Multiplying the second by $`[\phi]_\times`$ raises every power by one, and gives $`\sum_{n\ge0}[\phi]_\times^{n+1}/(n+1)!`$. This is the first series without its term for $n=0$, which is $I$. So $`J_l(\phi)[\phi]_\times=\exp([\phi]_\times)-I`$.

Now the error of an ideal IMU without bias. The rotation error $`\eta_R=\exp([\xi_R]_\times)`$ stays constant, and the velocity error obeys $\dot\eta_v=(I-\eta_R)g$. In logarithmic coordinates the velocity part is $\xi_v$ with $\eta_v=J_l(\xi_R)\xi_v$. Since $\xi_R$ is constant, so is $J_l(\xi_R)$, and

```math
J_l(\xi_R)\dot\xi_v=(I-\eta_R)g=-J_l(\xi_R)[\xi_R]_\times g .
```

The last step used the first result. Cancel $J_l(\xi_R)$ on both sides: $`\dot\xi_v=-[\xi_R]_\times g`$. Swapping the factors of a cross product changes its sign, so $`\dot\xi_v=[g]_\times\xi_R`$. This is linear with a constant matrix, and it is exact, also for large errors.

**Exercise 155.8.** In the ESKF, why does an attitude error $\delta\theta$ produce a horizontal velocity error even when the vehicle is not accelerating, and how large is it?

*Solution.* The accelerometer of a vehicle at rest measures the push of the ground, $f=-R^\top g$, which has length 9.81 and points up. To find the acceleration, the filter turns this into the world and adds gravity: $\hat a=\hat Rf+g$. With the right rotation $R$ the two cancel exactly. With a tilted estimate they do not.

Let the true rotation be $`R=\hat R\exp([\delta\theta]_\times)`$, so $`\hat R\approx R(I-[\delta\theta]_\times)`$. Then

```math
\hat a\approx Rf+g-R[\delta\theta]_\times f=-R(\delta\theta\times f).
```

A cross product with the vertical $f$ keeps only the horizontal part of $\delta\theta$, so the size is $g$ times the tilt error. An error in yaw has no effect. A tilt of 1 milliradian (0.057°) gives 0.0098 m/s² of acceleration that does not exist. After a minute this is 0.6 m/s of velocity and about 18 m of position.

The state error is defined as truth minus estimate, so its derivative is the opposite, $`+R(\delta\theta\times f)=-R[f]_\times\delta\theta`$, which is the block of $F$ in the text. The same coupling is useful: because tilt creates a velocity error, a position or velocity measurement can correct the tilt.

**Exercise 155.9.** A feature is observed in $m$ clones. How many scalar constraints does the MSCKF extract from it, and why can a feature seen twice with a pure-rotation motion give none?

*Solution.* $2m-3$: the $2m$ reprojection residuals minus the three dimensions of the feature position removed by the null-space projection. With two observations, one constraint remains, the epipolar constraint. Under pure rotation the feature's depth is unconstrained and the triangulation is singular ($H_f$ loses rank), and the epipolar constraint carries no information about translation; implementations reject features with insufficient parallax before triangulating.

**Exercise 155.10.** Derive the RANSAC iteration count and compute it for $p=0.999$, $w=0.5$, $s=8$ and $s=5$.

*Solution.* A sample is all-inlier with probability $w^s$; $N$ independent samples all fail with probability $(1-w^s)^N$, which must be at most $1-p$, so $N=\log(1-p)/\log(1-w^s)$. For $s=8$: $\log(0.001)/\log(1-1/256)=1{,}765$; for $s=5$: $\log(0.001)/\log(1-1/32)=218$.

**Exercise 155.11.** Show that for point-to-plane ICP, translation along a direction $u$ is unobservable if every normal is orthogonal to $u$, and state the corresponding eigenvector of the Hessian.

*Solution.* The residual is $(Rs_i+t-d_i)\cdot n_i$; adding $\alpha u$ to $t$ changes it by $\alpha\thinspace u\cdot n_i=0$ for all $i$. The Jacobian rows are $((s_i\times n_i)^\top,n_i^\top)$, and $(0,u)$ is orthogonal to all of them, so $(0,u)$ is in the null space of $J^\top J$.

**Exercise 155.12.** A TSDF uses a weight cap $W_\text{max}=64$ and depth noise of 1 cm. What is the steady-state standard deviation of the surface estimate, and how quickly does it follow a surface that moves by 5 cm?

*Solution.* Once the weight has reached 64, each new depth gets the weight $\alpha=1/65$ and the old value $1-\alpha$. The variance $V$ then settles where $V=(1-\alpha)^2V+\alpha^2\sigma^2$. Since $1-(1-\alpha)^2=\alpha(2-\alpha)$, this gives $V=\sigma^2\alpha/(2-\alpha)$. With $\alpha=1/65$ the factor is $1/129$, and the standard deviation is $1\text{ cm}\cdot\sqrt{1/129}=0.88$ mm.

If the surface moves by 5 cm (and stays inside the truncation band), the remaining error is multiplied by $64/65$ with every picture. After 65 pictures it is $5\cdot0.365=1.8$ cm, and it takes about 150 pictures, 5 s at 30 Hz, to get below 5 mm. A high limit means little noise and slow reaction. Scenes with moving objects need a lower limit, or a separate test for changes.

**Exercise 155.13.** Why must a VIO estimate be aligned to ground truth with 4 degrees of freedom rather than 6, and what error would 6-DoF alignment hide?

*Solution.* Roll and pitch are observable in VIO through gravity, so they are part of the estimate's accuracy; only yaw and position are gauge freedoms. A 6-DoF alignment rotates the estimate to best fit the ground truth, absorbing a constant tilt error, which the laboratory shows reduces ATE from 0.30 to 0.08 m.

**Exercise 155.14.** Compute the discrete process-noise variance per step for a gyroscope with angle random walk 0.2 deg/$`\sqrt{\text{h}}`$ sampled at 400 Hz, and the attitude standard deviation after 10 minutes of pure integration.

*Solution.* $0.2\text{ deg}/\sqrt{\text h}=0.2\times(\pi/180)/60\ \text{rad}/\sqrt{\text s}=5.8\times10^{-5}$ rad/$`\sqrt{\text s}`$. Per step, the variance is $\sigma_g^2\Delta t=(5.8\times10^{-5})^2\times0.0025=8.5\times10^{-12}$ rad²; the sampling rate does not change the growth. After 600 s, the standard deviation is $5.8\times10^{-5}\sqrt{600}=1.4\times10^{-3}$ rad, 0.08 degrees, consistent with $0.2\sqrt{1/6}$ deg.

## More practice, from easy to hard

Several of these exercises are modelled on subjects that appear in public lists and reports: a [list of 100 SLAM questions](https://changh95.github.io/20231128-slam-interview-questions-100-eng/), a [collection for autonomous systems](https://gist.github.com/sunsided/b76260626cefb7512a9b3579f1c9660e), and anonymous candidate reports for [Aptiv](https://www.glassdoor.ca/Interview/Aptiv-Interview-E1891089-RVW31815561.htm) (Kalman filter in detail), [Parkopedia](https://www.glassdoor.com/Interview/Parkopedia-Interview-E1765569-RVW36317212.htm) (what SLAM is, how ORB-SLAM works), [Motor AI](https://www.glassdoor.ie/Interview/Motor-Ai-Interview-E3186319-RVW79781962.htm) (particle filter) and [Bear Robotics](https://www.glassdoor.com/Interview/Bear-Robotics-Interview-E2855021-RVW54578589.htm) (EKF, turning radius). The candidate reports were seen only as summaries in search results. We cannot confirm where or how often they were asked. The wording and the numbers here are our own. Try each one before you read the solution.

### Warm-up

**Exercise 155.15.** A filter predicts 5 m with variance 4. A sensor reports 8 m with variance 2. Compute the gain, the new estimate and the new variance.

*Solution.* $K=4/(4+2)=2/3$. The estimate is $5+\tfrac23\cdot3=7$ m. The variance is $(1-\tfrac23)\cdot4=4/3$, smaller than both.

**Exercise 155.16.** An IMU has a gyroscope bias of 0.1°/s and an accelerometer bias of 0.02 m/s². It is held level by other means. How large are the heading error after one minute and the position error from the accelerometer after 30 s?

*Solution.* The heading error grows linearly: $0.1\cdot60=6°$. The position error is $\tfrac12\cdot0.02\cdot30^2=9$ m.

**Exercise 155.17.** A predicted distance has variance 1, and the sensor has variance 1.25. The innovation is 3 m. Compute the NIS. Is the measurement accepted at a 95 percent gate (3.84)? At 99 percent (6.63)?

*Solution.* $S=2.25$ and the NIS is $9/2.25=4$. It is rejected at 95 percent and accepted at 99 percent. A 95 percent gate throws away one of twenty good measurements, so 99 percent is the usual choice when measurements are rare.

**Exercise 155.18.** Four particles have the weights 0.4, 0.3, 0.2 and 0.1. How many particles is this worth?

*Solution.* $`N_{\text{eff}}=1/(0.16+0.09+0.04+0.01)=3.3`$. This is above half of four, so by the usual rule we do not resample.

**Exercise 155.19.** A robot vacuum cleaner is carried to another room. Which words fit: odometry, localisation, loop closure, relocalisation? What must it do?

*Solution.* Odometry fails, since the wheels did not turn. A loop closure would assume that the earlier pose estimate is still valid apart from drift. The right word is relocalisation, or global localisation: search the whole known map for the new pose. With a particle filter, this means spreading particles over the whole map again.

**Exercise 155.20.** Of all matches, 60 percent are right. How many samples of four does RANSAC need for 99 percent safety?

*Solution.* $0.6^4=0.1296$. $N=\log0.01/\log0.8704=33.2$, so 34.

**Exercise 155.21.** A camera stamp is 5 ms late. The head turns at 4 rad/s, and the focal length is 450 pixels. How large is the error in the image? How large is it if the head only moves sideways with 1 m/s and looks at a wall 3 m away?

*Solution.* Turning: $4\cdot0.005=0.02$ rad, or 9 pixels. Moving: 5 mm at 3 m is $450\cdot0.005/3=0.75$ pixels. Turning is the critical case.

### Standard

**Exercise 155.22.** Show that the two forms of the Kalman gain are equal: $P^-H^\top(HP^-H^\top+R)^{-1}=(H^\top R^{-1}H+(P^-)^{-1})^{-1}H^\top R^{-1}$. When is each better?

*Solution.* Write $P$ for $P^-$. Start with a product that can be read in two ways:

```math
(H^\top R^{-1}H+P^{-1})\thinspace PH^\top=H^\top R^{-1}HPH^\top+H^\top=H^\top R^{-1}(HPH^\top+R).
```

Multiply from the left by the inverse of the first bracket, and from the right by the inverse of the last. This gives the claim. The left form inverts a matrix with the size of the measurement, the right form one with the size of the state. With 15 states and 2 measured numbers use the left form. With 15 states and 10,000 lidar residuals use the right one, where $R$ is diagonal and easy to invert.

**Exercise 155.23 (coding).** Write a Kalman filter for position and velocity in one dimension, with position measurements and a gate. A measurement that fails the gate must be skipped. What if the filter itself is wrong?

*Solution.* For the noise we assume a random acceleration with variance $q$ that is constant during each step. If five measurements in a row fail the gate, the fault is more likely in the filter than in the sensor, so it starts again.

```python
import numpy as np

def track_1d(zs, dt, q, r, gate=6.63, restart=5):
    P0 = np.diag([r, 100.0])                               # velocity is unknown at the start
    F = np.array([[1, dt], [0, 1]]); G = np.array([dt * dt / 2, dt])
    H = np.array([1.0, 0.0])
    x, P, misses = np.array([zs[0], 0.0]), P0, 0
    out, rejected = [x.copy()], 0
    for z in zs[1:]:
        x, P = F @ x, F @ P @ F.T + q * np.outer(G, G)
        nu, S = z - H @ x, H @ P @ H + r
        if nu * nu / S <= gate:
            K = P @ H / S
            A = np.eye(2) - np.outer(K, H)
            x, P = x + K * nu, A @ P @ A.T + r * np.outer(K, K); misses = 0
        else:
            rejected += 1; misses += 1
            if misses == restart:
                x, P, misses = np.array([z, 0.0]), P0, 0
        out.append(x.copy())
    return np.array(out), rejected

g_ = np.random.default_rng(3)
true_pos = 2.0 * np.arange(60) * 0.1
meas = true_pos + g_.normal(0, 0.1, 60); meas[30] += 5.0   # one gross error
est_, rejected_ = track_1d(meas, 0.1, 0.1, 0.01)
locked = track_1d(meas, 0.1, 0.1, 0.01, restart=None)[1]
print("final velocity %.2f (true 2), rejected %d; without the restart rule %d of 59" % (est_[-1, 1], rejected_, locked))
assert rejected_ >= 1 and abs(est_[30, 0] - true_pos[30]) < 0.2 and abs(est_[-1, 1] - 2) < 0.3
```

The restart rule is not decoration. In this run the first two measurements happen to be wrong by +20 cm and −26 cm. From them the filter computes a first velocity of −2.55 m/s, although the true one is +2. After that every correct measurement looks like an outlier. Without the rule the filter rejects 58 of 59 measurements and never recovers. With it, it rejects 7, one of which is the real gross error, and ends at 1.98 m/s.

An interviewer will often ask what happens if the object really jumps. The answer is the same: the measurements disagree with the filter again and again, and after five misses the filter believes them. The price is a delay of five steps, and five wrong measurements in a row would fool it. More careful programs start a second filter next to the first and keep the one that fits better.

**Exercise 155.24.** A robot drives with speed $v$ and heading $\theta$: $x'=x+v\Delta t\cos\theta$, $y'=y+v\Delta t\sin\theta$. Derive the Jacobian with respect to $(x,y,\theta)$. Evaluate it for $v=2$ m/s, $\Delta t=0.5$ s and $\theta=90°$. The heading has variance 0.01, and the position is certain. What is the uncertainty after the step?

*Solution.* The derivative of $x'$ with respect to $\theta$ is $-v\Delta t\sin\theta=-1$, and of $y'$ it is $v\Delta t\cos\theta=0$. So

```math
F=\begin{bmatrix}1&0&-1\\0&1&0\\0&0&1\end{bmatrix}.
```

In $FPF^\top$ the $x$ entry becomes $(-1)^2\cdot0.01=0.01$, a standard deviation of 10 cm. The robot drives along $y$, and the heading error moves it *sideways*. The covariance between $x$ and $\theta$ is $-0.01$. Because of this link, a later measurement of $x$ also corrects the heading.

**Exercise 155.25.** Derive the turning radius of a car from the wheelbase $L$ and the steering angle $\delta$. Compute it for $L=2.5$ m and $\delta=10°$, and the yaw rate at 10 m/s. How could an estimator use this?

*Solution.* Replace both front wheels by one in the middle, and the same at the back. If no wheel slides sideways, each moves perpendicular to the line to the centre of the turn. The centre lies on the line through the rear axle and on the perpendicular of the front wheel. This gives a right triangle with the side $L$ opposite the angle $\delta$ and the side $R$ next to it. So $\tan\delta=L/R$ and $R=L/\tan\delta=2.5/0.1763=14.2$ m. The yaw rate is $v/R=0.71$ rad/s. An estimator can compare it with the gyroscope: a steady difference suggests a gyroscope bias or a wrong steering offset, and a sudden one means sliding.

**Exercise 155.26.** The predicted heading is 179° and the measured one −179°. The gain is 0.5. What does a filter without care compute? What is right?

*Solution.* Without care the innovation is $-179-179=-358°$, and the estimate becomes $179-179=0°$, the opposite direction. The real difference is $+2°$. Wrap the innovation into (−180°, 180°], which gives 2, and the estimate is 180°. For three-dimensional rotations, the logarithm of $\hat R^\top R$ does this.

**Exercise 155.27.** A hand turns by 90° about its $z$ axis with $t_A=0$. The computation gives $R_Xt_B=(-0.08,0.04,0)$ m. Find what can be found of the camera position $t_X=(x,y,z)$.

*Solution.* The rotation maps $(x,y,z)$ to $(-y,x,z)$. So $(R_A-I)t_X=(-y-x,\ x-y,\ 0)$. From $x+y=0.08$ and $x-y=0.04$ follow $x=0.06$ and $y=0.02$ m. The coordinate $z$ does not appear. A turn about another axis is needed.

**Exercise 155.28.** Among 1,000 pictures, word A appears in 5, word B in 500 and word C in all. A new picture has ten words: 2 times A, 3 times B and 5 times C. Compute the TF-IDF weights. What decides the search?

*Solution.* A: $0.2\cdot\log200=1.06$. B: $0.3\cdot\log2=0.21$. C: $0.5\cdot\log1=0$. The rare word A decides, although it is the least frequent in the picture.

**Exercise 155.29 (coding).** Write (a) the best rotation and shift between two sets of matched points in the plane, without a matrix decomposition, and (b) voxel downsampling without a loop over the points.

*Solution.*

```python
import numpy as np

def align_2d(S, D):
    s, d = S - S.mean(0), D - D.mean(0)
    ang = np.arctan2((s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]).sum(), (s * d).sum())
    c_, s_ = np.cos(ang), np.sin(ang)
    Rot = np.array([[c_, -s_], [s_, c_]])
    return Rot, D.mean(0) - Rot @ S.mean(0)

def voxel_downsample(P, size):
    keys = np.floor(P / size).astype(int)                   # floor, so that -0.1 and 0.1 differ
    _, idx, n = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    out = np.zeros((len(n), P.shape[1]))
    np.add.at(out, idx.reshape(-1), P)
    return out / n[:, None]

pts = np.random.default_rng(0).normal(size=(50, 2))
rot_true = np.array([[0.8, -0.6], [0.6, 0.8]])
rot_hat, t_hat = align_2d(pts, pts @ rot_true.T + [1, 2])
assert np.allclose(rot_hat, rot_true) and np.allclose(t_hat, [1, 2])
small_cloud = voxel_downsample(np.array([[0.1, 0.1], [0.3, 0.1], [-0.1, 0.1]]), 1.0)
assert np.allclose(small_cloud, [[-0.1, 0.1], [0.2, 0.1]])
print("2-D alignment and voxel downsampling: correct")
```

The alignment needs matched points. For two scans without matches, call it repeatedly after a nearest-neighbour search; that is ICP.

**Exercise 155.30.** Explain in two minutes how ORB-SLAM works, for an interviewer who knows cameras but not SLAM.

*Solution.* "It has three parts that run at the same time. The first follows the camera: it finds corners in each picture, predicts where the known map points should appear, matches them, and computes the pose with a small optimisation. Sometimes it stores the picture as a keyframe. The second improves the map near the camera: it creates new points from pairs of keyframes, removes doubtful ones, and optimises the nearby keyframes and points together. The third looks for known places with a bag of visual words. If it finds one and the geometry agrees, it closes the loop: it corrects the drift over all keyframes with a pose graph, and with one camera also the drift of the scale. The same recognition finds the pose again after tracking is lost." Then offer details, for example the covisibility graph or the choice of keyframes.

### Harder

**Exercise 155.31.** A cart moves randomly with $Q=1$ m² per step, and a sensor has $R=2$ m². Find the steady gain. Show that the filter is then an exponential average, and say how long it remembers.

*Solution.* In the steady state, the variance before the measurement satisfies $P=\frac{PR}{P+R}+Q$. Multiply out: $P^2-QP-QR=0$, or $P^2-P-2=0$, so $P=2$. The gain is $2/(2+2)=0.5$. The filter is $\hat x_k=0.5\hat x_{k-1}+0.5z_k$. A measurement from $n$ steps ago has the weight $0.5^{n+1}$. After four steps, a measurement has only 1/16 of its first weight. A quieter cart would give a smaller gain and a longer memory.

**Exercise 155.32.** The true attitude is $`R=\hat R\exp([\delta\theta]_\times)`$. The true rate is $\omega$, and the filter uses $\hat\omega=\omega_m-\hat b$, where $\omega_m=\omega+b+n$. Derive $`\dot{\delta\theta}\approx-[\hat\omega]_\times\delta\theta-\delta b-n`$ with $\delta b=b-\hat b$, to first order.

*Solution.* Attitudes change by $`\dot R=R[\omega]_\times`$ and $`\dot{\hat R}=\hat R[\hat\omega]_\times`$. To first order $`R=\hat R(I+[\delta\theta]_\times)`$. Differentiate this with the product rule:

```math
\dot R=\hat R[\hat\omega]_\times(I+[\delta\theta]_\times)+\hat R[\dot{\delta\theta}]_\times .
```

The same derivative is $`R[\omega]_\times=\hat R(I+[\delta\theta]_\times)[\omega]_\times`$. Set them equal and remove $\hat R$:

```math
[\dot{\delta\theta}]_\times=[\omega]_\times-[\hat\omega]_\times+[\delta\theta]_\times[\omega]_\times-[\hat\omega]_\times[\delta\theta]_\times .
```

Since $\omega-\hat\omega=-\delta b-n$ is itself small, we may write $\hat\omega$ for $\omega$ in the third term. The error is of second order. For two vectors, $`[a]_\times[b]_\times-[b]_\times[a]_\times=[a\times b]_\times`$. So the last two terms are $`[\delta\theta\times\hat\omega]_\times=[-\hat\omega\times\delta\theta]_\times`$. Removing the brackets gives $`\dot{\delta\theta}=-[\hat\omega]_\times\delta\theta-\delta b-n`$. The first term says only that the axes in which we describe the error turn with the device.

**Exercise 155.33.** Two robots exchange their estimates of the same object, each with variance 1. Robot 1 sends its estimate to robot 2, which fuses it and sends the result back, and robot 1 fuses again. What goes wrong? What does covariance intersection do?

*Solution.* After the first fusion, robot 2 has a variance of 1/2, which is right if the two estimates were independent. Robot 1 now fuses this with its own estimate and computes $1/(1+2)=1/3$. But no new measurement was made, so 1/2 is right. Its own information has been counted twice. After many rounds the robots are certain of a wrong value. One solution is to keep a list of which measurements are contained. **Covariance intersection** avoids the list: $P^{-1}=wP_1^{-1}+(1-w)P_2^{-1}$ with $0\le w\le1$. The result is never overconfident, whatever the dependence, if both inputs are honest. The price is caution: for two scalars with variance 1 it stays at 1.

**Exercise 155.34.** A radar on a car sees four points in the directions $(1,0)$, $(0.6,0.8)$, $(0,1)$ and $(0.8,-0.6)$. The measured rates of the distances are −10, −7.6, −2 and −1 m/s. Find the car's velocity and the moving object.

*Solution.* For a fixed point the rate is $-d\cdot v$. The first gives $v_x=10$, the third $v_y=2$. The second should then be $-(6+1.6)=-7.6$, which fits. The fourth should be $-(8-1.2)=-6.8$, but $-1$ was measured. So this point moves away from the car with 5.8 m/s along the line of sight. With real data, one would find the largest agreeing group with RANSAC, using two directions per sample.

**Exercise 155.35.** A map has 200 cameras with six unknowns each and 50,000 points with three. Compare the memory for the full matrix, stored densely in double precision, and for the reduced camera matrix after the Schur complement.

*Solution.* The full system has $1{,}200+150{,}000=151{,}200$ unknowns. Dense storage needs $151{,}200^2\cdot8=183$ GB. The camera matrix has $1{,}200^2\cdot8=11.5$ MB. In addition we store the small 3×3 blocks of the points, $50{,}000\cdot9\cdot8=3.6$ MB, and the camera–point blocks that are not zero. If only neighbouring cameras share points, the camera matrix is itself mostly empty, and sparse methods save even more.

**Exercise 155.36.** In a monocular system, each keyframe is by accident 0.1 percent larger in scale than the one before. How large is the error after 80 keyframes? How should a loop closure distribute it?

*Solution.* $1.001^{80}=1.083$, so 8.3 percent. Scales multiply, and therefore their *logarithms* are distributed evenly. The logarithm of the error is 0.080, so each of the 80 connections takes 0.001. A pose graph on Sim(3) does this, together with the rotation and the translation.

**Exercise 155.37.** A car's estimate, based on satellite positions, is 1 m behind the truth when driving at 20 m/s, 0.5 m at 10 m/s, and correct when parked. What is wrong, and how do you prove it?

*Solution.* The error divided by the speed is always 0.05 s. The positions arrive 50 ms late and are treated as new. A wrong antenna position would give an offset that also exists when parked, and a wrong wheel size an error that grows with the distance. To prove it, drive the same road in both directions: the error must change its sign relative to the road. Repair it by using the time of measurement and correcting the past state.

### Challenge

**Exercise 155.38.** A phone with a camera and an IMU moves without turning. Show that the scale cannot be determined at constant velocity. What happens with a constant acceleration $a$, first if gravity is unknown, then if its size is known, and finally if the accelerometer has an unknown bias?

*Solution.* Take the world axes parallel to the phone. The accelerometer measures $f=a-g$, plus a bias. Multiply all positions, velocities and points by $s$. The pictures stay the same, and the acceleration becomes $sa$.

*Constant velocity.* Here $a=0$, so $sa=0$ and the accelerometer reads the same. Every $s$ fits.

*Constant acceleration, unknown gravity.* The scaled world fits with a different gravity $g'$ if $sa-g'=a-g$, that is $g'=g+(s-1)a$. So every $s$ still fits.

*Known size of gravity.* Now $\lVert g'\rVert=\lVert g\rVert$ is required: $2(s-1)a\cdot g+(s-1)^2\lVert a\rVert^2=0$. Either $s=1$, or $s=1-2a\cdot g/\lVert a\rVert^2$. If $a$ is horizontal, both are 1, so the scale is determined there, but the condition is only quadratic near the solution, and noise makes it weak. If $a$ is not horizontal there may be a second positive solution.

*Unknown bias.* A bias $b'=b+(1-s)a$ explains the difference completely, again for every $s$. So a constant acceleration without turning is not enough. The acceleration must change, or the phone must turn, so that the bias turns with it and gravity does not. That is why the phone asks you to move it around.

**Exercise 155.39.** Prove that two hand–eye motions with rotation axes that are not parallel determine $X$ completely. Assume exact data, and that both angles are strictly between 0 and 180°.

*Solution.* *Rotation.* Suppose $R_X$ and $R_X'$ both satisfy $\alpha_i=R_X\beta_i=R_X'\beta_i$ for $i=1,2$. Then $D=R_X^\top R_X'$ satisfies $D\beta_1=\beta_1$ and $D\beta_2=\beta_2$. A rotation other than the identity leaves only the vectors on its axis unchanged, and they are all parallel. But $\beta_1$ and $\beta_2$ are not parallel, because $\alpha_1$ and $\alpha_2$ are not and a rotation keeps angles. So $D=I$.

*Translation.* The difference $u$ of two solutions satisfies $(R_{A_1}-I)u=0$ and $(R_{A_2}-I)u=0$. So both rotations leave $u$ unchanged, and $u$ is parallel to both axes. Only $u=0$ is.

With nearly parallel axes, the solution is unique in theory and useless in practice, since the smallest singular value is small and noise is divided by it.

**Exercise 155.40.** Point-to-point ICP runs in an endless, smooth tunnel. The matrix of its final step has no small eigenvalue in the direction of travel. Yet the motion along the tunnel is not determined. Explain this contradiction, and say what it means for a covariance computed from this matrix.

*Solution.* For $n$ fixed pairs, the second derivative of $\sum\lVert Rs_i+t-d_i\rVert^2$ with respect to $t$ is $2n$ times the identity. It is large in every direction, because for *fixed* pairs the shift is indeed determined. But the pairs are chosen by the nearest neighbour. If the scan is shifted along the tunnel, each point receives a new partner directly beside it, and the residuals are as small as before. The matrix does not know that the pairs would change. A covariance computed from it is much too small along the tunnel, and a filter that uses it becomes overconfident in exactly the direction in which it knows nothing. Point-to-plane residuals do not have this problem here: all normals are perpendicular to the tunnel, and the eigenvalue is zero.

**Exercise 155.41.** Design the localisation of 50 robots in a warehouse where shelves are moved every week. Name the main decisions, one number that you would compute, and the first experiment.

*Solution.* *Separate the permanent from the changing.* Walls and pillars go into a permanent map layer, shelves into a layer that is renewed. A robot localises with lidar in both, with a robust loss, so that a moved shelf acts as an outlier and does not pull the pose. *Fast estimate:* wheels and IMU at 100 Hz, scan matching at 10 Hz, and an error-state filter with a gate. *Global estimate:* a particle filter only at the start and after a failure, since aisles look alike. *Shared updates:* a change enters the common map only when several robots have reported it on different days, because one badly localised robot could otherwise spoil the map for all.

*A number.* Wheel odometry with 1 percent drift reaches an error of 0.2 m after 20 m. If the matching with the map must begin within 0.2 m to avoid choosing the wrong of two similar shelf posts, a robot may drive at most about 20 m without a successful match. Then it must slow down and search globally.

*First experiment.* Take recordings from one week and localise in the map of the week before. Report the success rate and the worst errors for each age of the map. This shows whether the layers are needed at all, before anything complicated is built.

## Check the hand calculations

The small examples in this chapter are meant to be done on paper. This script recomputes them, so that a printed number can be trusted.

```python
import math
import numpy as np

def same(a, b, tol=6e-3):
    assert np.allclose(a, b, rtol=0, atol=tol), (a, b)

def rotz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def ransac_n(p, w, s):
    return math.ceil(math.log(1 - p) / math.log(1 - w ** s))

def check_filters():
    same(4 / 6, 2 / 3); same(5 + 2 / 3 * 3, 7); same(9 / 2.25, 4)
    same(1 / sum(w * w for w in (.4, .3, .2, .1)), 3.33)
    F = np.array([[1, 0, -1], [0, 1, 0], [0, 0, 1.]]); P = F @ np.diag([0, 0, .01]) @ F.T
    same([P[0, 0], P[0, 2]], [.01, -.01], 1e-9)
    assert 2 * 2 / (2 + 2) + 1 == 2                              # steady state of exercise 155.31
    for q, k in ((1, .618), (.01, .095)):                        # exercise 155.1
        p = (q + math.sqrt(q * q + 4 * q)) / 2; same(p / (p + 1), k, 6e-4)
    same([(10 / 9 + 14) / (1 / 9 + 1), 1 / (1 / 9 + 1)], [13.6, .9], 1e-9)
    same([.00981 * 60, .00981 * 60 ** 2 / 2, 5 * (64 / 65) ** 65], [.59, 17.7, 1.83], .05)
    g = np.random.default_rng(1); H = g.normal(size=(2, 4)); L = g.normal(size=(4, 4))
    P, R = L @ L.T + np.eye(4), np.diag([1., 2.])
    same(P @ H.T @ np.linalg.inv(H @ P @ H.T + R),
         np.linalg.solve(H.T @ np.linalg.inv(R) @ H + np.linalg.inv(P), H.T @ np.linalg.inv(R)), 1e-9)

def check_preintegration():
    step = lambda R, v, p, a, w: (R @ rotz(w), v + R @ a, p + v + R @ a / 2)
    R, v, p = np.eye(3), np.zeros(3), np.zeros(3)
    for _ in range(2):
        R, v, p = step(R, v, p, np.array([1., 0, 0]), 90)        # two samples of one second
    same(p[:2], [1.5, .5]); same(v[:2], [1, 1])

def check_front_end():
    for w, rows in {.7: (17, 26, 78), .5: (72, 146, 1177), .3: (567, 1893, 70188)}.items():
        assert tuple(ransac_n(.99, w, s) for s in (4, 5, 8)) == rows
    assert ransac_n(.99, .3, 2) == 49 and ransac_n(.99, .1, 3) == 4603 and ransac_n(.99, .6, 4) == 34
    assert ransac_n(.999, .5, 8) == 1765 and ransac_n(.999, .5, 5) == 218
    same(1 - .999 ** 1000, .63)
    same([math.log(100), .2 * math.log(200), .3 * math.log(2)], [4.6, 1.06, .21], 6e-3)

def check_calibration():
    same(.5 * (1 - .2 * .25), .475); x = .475; seen = []
    for _ in range(3):
        x = .475 / (1 - .2 * x * x); seen.append(x)
    same(seen, [.4974, .4997, .49997], 6e-5)
    K = np.diag([800., 800, 1])                                  # boards parallel to the sensor
    for f in (400., 800, 1600):                                  # every focal length satisfies both equations
        om = np.diag([1 / f ** 2, 1 / f ** 2, 1])
        for a in (10, 50):
            h1, h2 = (K @ rotz(a))[:, 0], (K @ rotz(a))[:, 1]
            same([h1 @ om @ h2, h1 @ om @ h1 - h2 @ om @ h2], [0, 0], 1e-9)
    Ry = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0.]])
    same((Ry - np.eye(3)) @ [.1, 7, .05], [-.05, 0, -.15], 1e-9)   # the middle number is free
    same((rotz(90) - np.eye(3)) @ [.06, .02, 9], [-.08, .04, 0], 1e-9)
    same([3 * .0123, math.degrees(3 * .0123), 500 * 3 * .0123], [.037, 2.1, 18.45], .02)
    same([20e-6 * 3600 * 1000, math.log(2) / .2], [72, 3.47])

def check_robust():
    d = np.array([9., 10, 11, 50])
    same(np.clip(d - 10.5, -1, 1).sum(), 0, 1e-12); same(d.mean(), 20)
    c, x = 3., d.mean(); mu = c * c / (2 * 30 ** 2 - c * c)
    for k in range(40):
        r = np.abs(d - x) + 1e-12
        w = np.where(r * r <= mu / (mu + 1) * c * c, 1,
                     np.where(r * r >= (mu + 1) / mu * c * c, 0, c / r * math.sqrt(mu * (mu + 1)) - mu))
        x = w @ d / w.sum()
        if k == 0:
            same(w, [.0144, .0163, .0187, .0021], 6e-5); same(x, 11.7)
        mu *= 1.4
    same(x, 10, 1e-9)

def check_lidar_and_maps():
    hit, free = math.log(.7 / .3), math.log(.6 / .4)
    same([hit, free, 3 * hit, 1 / (1 + math.exp(-3 * hit))], [.85, .41, 2.54, .93])
    assert math.ceil(500 * hit / free) == 1045 and math.ceil(3.5 / free) == 9
    same(1.95 + .07 * .05 / .07, 2.0, 1e-9); same(10 * math.sqrt(1 / 129), .88)
    dirs = np.array([[1, 0], [.6, .8], [0, 1], [.8, -.6]])
    same(-dirs @ [10, 2], [-10, -7.6, -2, -6.8], 1e-9)
    s = np.array([[1., 0], [-1, 0]]); q = np.array([[0., 1], [0, -1]])
    same(math.degrees(math.atan2((s[:, 0] * q[:, 1] - s[:, 1] * q[:, 0]).sum(), (s * q).sum())), 90)

def check_evaluation_and_design():
    t, e = np.array([0., 1, 2]), np.array([0., 2, 4])
    same(np.sqrt(np.mean((e - e.mean() - t + t.mean()) ** 2)), .816)
    same(100 * math.sin(math.radians(1)), 1.75)
    same([25 * .25 / 40, 400 * .25 / 40], [.156, 2.5]); same([600 * .1 / 5, .03 * 12], [12, .36])
    same([2.5 / math.tan(math.radians(10)), 10 * math.tan(math.radians(10)) / 2.5], [14.18, .705])
    same([1.001 ** 80, 80 * math.log(1.001)], [1.083, .080])
    same([151200 ** 2 * 8 / 1e9, 1200 ** 2 * 8 / 1e6], [182.9, 11.52], .02)
    a, g = np.array([1., 0, 2]), np.array([0, 0, -9.81])         # exercise 155.38, both solutions
    for s in (1, 1 - 2 * a @ g / (a @ a)):
        same(np.linalg.norm(g + (s - 1) * a), 9.81, 1e-9)

for check in (check_filters, check_preintegration, check_front_end, check_calibration,
              check_robust, check_lidar_and_maps, check_evaluation_and_design):
    check()
print("small examples: all hand calculations confirmed")
```

## Fundamentals and follow-up

### Kalman updates and uncertainty

**Fundamentals.** A scalar prediction is 10 and a measurement is 14. With gain $K=1/4$, update by adding $K$ times measurement minus prediction. What is the new estimate?

**Follow-up.** With independent, unbiased scalar errors, the prediction variance is 9 and the measurement variance is 1. Find the variance-minimizing weight on the measurement and justify its direction.

### Worked solutions

**Fundamentals.** The innovation is $14-10=4$. The estimate becomes $10+(1/4)4=11$.

**Follow-up.** Let $K$ weight the measurement and $1-K$ weight the prediction. Independence makes the combined error variance $9(1-K)^2+K^2$. The derivative is $-18(1-K)+2K$, which is zero at $K=0.9$. The second derivative is positive. The measurement gets more weight because its error variance is smaller.

## Further reading

Rudolf Kalman, "A new approach to linear filtering and prediction problems" (1960); Yaakov Bar-Shalom, X. Rong Li and Thiagalingam Kirubarajan, *Estimation with Applications to Tracking and Navigation* (2001), for NEES, NIS and consistency; Sebastian Thrun, Wolfram Burgard and Dieter Fox, *Probabilistic Robotics* (2005); Timothy Barfoot, *State Estimation for Robotics* (2017; 2nd edition 2024); Joan Solà, Jérémie Deray and Dinesh Atchuthan, "A micro Lie theory for state estimation in robotics" (2018); Simon Julier and Jeffrey Uhlmann, "A new extension of the Kalman filter to nonlinear systems" (1997); Anastasios Mourikis and Stergios Roumeliotis, "A multi-state constraint Kalman filter for vision-aided inertial navigation" (ICRA 2007); Joel Hesch et al., "Consistency analysis and improvement of vision-aided inertial navigation" (IEEE T-RO 2014); Todd Lupton and Salah Sukkarieh, "Visual-inertial-aided navigation for high-dynamic motion in built environments without initial conditions" (IEEE T-RO 2012); Christian Forster et al., "On-manifold preintegration for real-time visual-inertial odometry" (IEEE T-RO 2017); Stefan Leutenegger et al., "Keyframe-based visual-inertial odometry using nonlinear optimization" (OKVIS, IJRR 2015); Tong Qin, Peiliang Li and Shaojie Shen, "VINS-Mono" (IEEE T-RO 2018); Carlos Campos et al., "ORB-SLAM3" (IEEE T-RO 2021); Frank Dellaert and Michael Kaess, "Factor graphs for robot perception" (2017); Michael Kaess et al., "iSAM2" (IJRR 2012); Bill Triggs et al., "Bundle adjustment — a modern synthesis" (1999); Zachary Teed and Jia Deng, "DROID-SLAM" (NeurIPS 2021); Jakob Engel, Vladlen Koltun and Daniel Cremers, "Direct sparse odometry" (TPAMI 2018); Dorian Gálvez-López and Juan Tardós, "Bags of binary words for fast place recognition in image sequences" (IEEE T-RO 2012); Zhengyou Zhang, "A flexible new technique for camera calibration" (TPAMI 2000); Roger Tsai and Reimar Lenz, "A new technique for fully autonomous and efficient 3D robotics hand/eye calibration" (IEEE T-RA 1989); Frank Park and Bryan Martin, "Robot sensor calibration: solving AX = XB on the Euclidean group" (IEEE T-RA 1994); Radu Horaud and Fadi Dornaika, "Hand-eye calibration" (IJRR 1995; [arXiv:2311.12655](https://arxiv.org/abs/2311.12655)); Konstantinos Daniilidis, "Hand-eye calibration using dual quaternions" (IJRR 1999); Paul Furgale, Joern Rehder and Roland Siegwart, "Unified temporal and spatial calibration for multi-sensor systems" (IROS 2013); Richard Hartley and Andrew Zisserman, *Multiple View Geometry in Computer Vision* (2nd edition, 2004). Chapters 51, 94, 154 and 156 develop related topics. Additional sources for the expanded sections: Joan Solà, "Quaternion kinematics for the error-state Kalman filter" (arXiv:1711.02508, 2017); Axel Barrau and Silvère Bonnabel, "The invariant extended Kalman filter as a stable observer" (IEEE TAC 2017); Ross Hartley et al., "Contact-aided invariant extended Kalman filtering for robot state estimation" (IJRR 2020); Kanzhi Wu et al., "An invariant-EKF VINS algorithm for improving consistency" (IROS 2017); Pieter van Goor, Tarek Hamel and Robert Mahony, "Equivariant filter (EqF)" (IEEE TAC 2023); Bradley Bell and Frederick Cathey, "The iterated Kalman filter update as a Gauss–Newton method" (IEEE TAC 1993); Brian Odelson, Murali Rajamani and James Rawlings, "A new autocovariance least-squares method for estimating noise covariances" (Automatica 2006); Frank Dellaert, Dieter Fox, Wolfram Burgard and Sebastian Thrun, "Monte Carlo localization for mobile robots" (ICRA 1999); Dieter Fox, "Adapting the sample size in particle filters through KLD-sampling" (IJRR 2003); Michael Montemerlo et al., "FastSLAM" (AAAI 2002); Giorgio Grisetti, Cyrill Stachniss and Wolfram Burgard, "Improved techniques for grid mapping with Rao-Blackwellized particle filters" (IEEE T-RO 2007); Guoquan Huang, Anastasios Mourikis and Stergios Roumeliotis, "Observability-based rules for designing consistent EKF SLAM estimators" (IJRR 2010); Patrick Geneva et al., "OpenVINS: a research platform for visual-inertial estimation" (ICRA 2020); Raúl Mur-Artal and Juan Tardós, "Visual-inertial monocular SLAM with map reuse" (RA-L 2017); Mladen Mazuran et al., "Nonlinear factor recovery for long-term SLAM" (IJRR 2016); David Rosen et al., "SE-Sync" (IJRR 2019); Simon Baker and Iain Matthews, "Lucas-Kanade 20 years on: a unifying framework" (IJCV 2004); David Nistér, "An efficient solution to the five-point relative pose problem" (TPAMI 2004); Ezio Malis and Manuel Vargas, "Deeper understanding of the homography decomposition for vision-based control" (INRIA RR-6303, 2007); Michael Black and Anand Rangarajan, "On the unification of line processes, outlier rejection, and robust statistics" (IJCV 1996); Heng Yang et al., "Graduated non-convexity for robust spatial perception" (RA-L 2020); Heng Yang, Jingnan Shi and Luca Carlone, "TEASER: fast and certifiable point cloud registration" (IEEE T-RO 2021); Mingyang Li and Anastasios Mourikis, "Online temporal calibration for camera-IMU systems" (IJRR 2014); Steven Lovegrove, Alonso Patron-Perez and Gabe Sibley, "Spline fusion" (BMVC 2013); Christiane Sommer et al., "Efficient derivative computation for cumulative B-splines on Lie groups" (CVPR 2020); Timothy Barfoot, Chi Hay Tong and Simo Särkkä, "Batch continuous-time trajectory estimation as exactly sparse Gaussian process regression" (RSS 2014); Guillermo Gallego, Henri Rebecq and Davide Scaramuzza, "A unifying contrast maximization framework for event cameras" (CVPR 2018); Paul Besl and Neil McKay, "A method for registration of 3-D shapes" (TPAMI 1992); K. S. Arun, T. S. Huang and S. D. Blostein, "Least-squares fitting of two 3-D point sets" (TPAMI 1987); Aleksandr Segal, Dirk Haehnel and Sebastian Thrun, "Generalized-ICP" (RSS 2009); Ji Zhang and Sanjiv Singh, "LOAM: lidar odometry and mapping in real-time" (RSS 2014); Ji Zhang, Michael Kaess and Sanjiv Singh, "On degeneracy of optimization-based state estimation problems" (ICRA 2016); Tixiao Shan et al., "LIO-SAM" (IROS 2020); Wei Xu et al., "FAST-LIO2" (IEEE T-RO 2022); Ignacio Vizzo et al., "KISS-ICP" (RA-L 2023); Alberto Elfes, "Using occupancy grids for mobile robot perception and navigation" (Computer 1989); Armin Hornung et al., "OctoMap" (Autonomous Robots 2013); Brian Curless and Marc Levoy, "A volumetric method for building complex models from range images" (SIGGRAPH 1996); Richard Newcombe et al., "KinectFusion" (ISMAR 2011); Matthias Nießner et al., "Real-time 3D reconstruction at scale using voxel hashing" (SIGGRAPH Asia 2013); Helen Oleynikova et al., "Voxblox" (IROS 2017); Shinji Umeyama, "Least-squares estimation of transformation parameters between two point patterns" (TPAMI 1991); Jürgen Sturm et al., "A benchmark for the evaluation of RGB-D SLAM systems" (IROS 2012); Zichao Zhang and Davide Scaramuzza, "A tutorial on quantitative trajectory evaluation for visual(-inertial) odometry" (IROS 2018); Wenxin Liu et al., "TLIO: tight learned inertial odometry" (RA-L 2020); Nikhil Keetha et al., "AnyLoc" (RA-L 2023); Zachary Teed, Lahav Lipson and Jia Deng, "Deep patch visual odometry" (NeurIPS 2023); Lahav Lipson, Zachary Teed and Jia Deng, "Deep patch visual SLAM" (ECCV 2024); Jianyuan Wang et al., "VGGT: visual geometry grounded transformer" (CVPR 2025); Riku Murai, Eric Dexheimer and Andrew Davison, "MASt3R-SLAM" (CVPR 2025); Dominic Maggio, Hyungtae Lim and Luca Carlone, "VGGT-SLAM: dense RGB SLAM optimized on the SL(4) manifold" ([arXiv:2505.12549](https://arxiv.org/abs/2505.12549), checked); "VGGT-SLAM 2.0" ([arXiv:2601.19887](https://arxiv.org/abs/2601.19887), checked, January 2026); "OKVIS2-X" ([arXiv:2510.04612](https://arxiv.org/abs/2510.04612), checked); "MDE-VIO" ([arXiv:2602.11323](https://arxiv.org/abs/2602.11323), checked); Keetha et al., "SplaTAM" (CVPR 2024); Hidenobu Matsuki et al., "Gaussian splatting SLAM" (CVPR 2024).
