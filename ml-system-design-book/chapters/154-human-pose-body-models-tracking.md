# Human pose, parametric body models and physically plausible tracking

A video shows a person who picks up a cup. An animator wants to copy the movement to a cartoon figure. A physiotherapist wants to know how far the knee bends. A robot should learn to pick up the cup in the same way. All three start from the same pixels, but they need different answers. The animator needs a skin that bends without tearing. The physiotherapist needs angles that do not jump from one picture to the next. The robot needs to know, in metres, where the hand and the feet were, even if the person who filmed was walking.

This chapter builds these answers one after another. A body is a set of stiff bones connected by joints, so we first need a way to write down how a joint is turned. Then we connect the joints to a skeleton, put a skin on it, and learn typical body shapes from scans. With this model of a body in hand, we turn to the pictures: find the joints in an image, follow several people through a video, and recover the third dimension that the image has lost. At the end we ask whether the result is physically possible, how to measure its quality, and how a robot can use it.

The reader needs matrices and least squares (Chapter 1), derivatives (Chapter 2) and Gaussian distributions (Chapter 3). Three words appear from the start. The **pose** is how the joints are turned. The **shape** is what stays the same when a person moves: height, limb lengths, build. The **global motion** is where the whole body is in the room, and which way it faces.

| Part | The question it answers |
|---|---|
| Rotations | How do I write down, compare, average and predict a turn? |
| Skeleton and skin | Where do the hand and the skin go when a joint turns? |
| Body models | How do I describe any body with a few numbers? |
| Inverse kinematics | Which joint angles put the hand *there*? |
| Keypoints and tracking | Where are the joints in the image, and who is who? |
| From 2D to 3D | What does one image not tell, and what fills the gap? |
| World motion, more cameras, body sensors | How do I get metres and a stable path? |
| Physics and motion priors | Could a real body have done this? |
| Evaluation, data, robots | Is it good, and good for what? |

The first code block defines two small tools that all laboratories use. The next section explains them.

```python
import math
import numpy as np
from scipy.linalg import expm

def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
def rodrigues(w):
    th = np.linalg.norm(w)
    if th < 1e-12: return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K
rng = np.random.default_rng(154)
```

## Rotations: how a joint is turned

### A rotation matrix moves three arrows

Fix three arrows of length one to your forearm: one along the bone, one towards the thumb, one out of the back of the hand. When the elbow turns, the three arrows turn together. They keep their length, and they stay at right angles to each other.

A **rotation matrix** $R$ stores where the arrows end up. Its first column is the new direction of the first arrow, and so on. For a quarter turn to the left about the $z$ axis, the $x$ arrow moves to $y$, the $y$ arrow moves to $-x$, and the $z$ arrow stays:

```math
R=\begin{bmatrix}0&-1&0\\1&0&0\\0&0&1\end{bmatrix}.
```

To turn any vector $v=(v_1,v_2,v_3)$, take $v_1$ of the first column, $v_2$ of the second and $v_3$ of the third. That is exactly the product $Rv$.

"Length one and at right angles" can be written as $R^\top R=I$: the entry in row $i$ and column $j$ of $R^\top R$ is the dot product of columns $i$ and $j$, which is 1 for a column with itself and 0 for two different columns. A mirror image would also satisfy this. It turns a right hand into a left hand, which no joint can do. We exclude it with the condition $\det R=1$; a reflection has determinant $-1$. The set of all matrices with both properties is called $SO(3)$, the *special orthogonal group* in three dimensions.

A matrix has nine numbers, but the conditions remove six of them (three lengths and three right angles). A rotation has only **three degrees of freedom**. The rest of this section is about the different ways to store these three, and the price of each.

### Axis and angle

Every rotation in space is a turn about one fixed axis. So we can store it as an arrow $\omega$: the direction $a=\omega/\theta$ is the axis, and the length $\theta=\Vert\omega\Vert$ is the angle in radians. This is the **axis–angle vector**, and it has exactly three numbers.

How do we get the matrix? Look at what the turn does to a vector $v$. Split $v$ into two parts. The part along the axis is $v_\parallel=(a^\top v)a$, and it does not move. The rest, $v_\perp=v-v_\parallel$, lies in the plane at right angles to the axis, and it moves on a circle in this plane.

To describe a circle we need two arrows at right angles. One is $v_\perp$. The other is $a\times v_\perp$, the cross product, which lies in the same plane, has the same length, and is a quarter turn ahead. After an angle $\theta$, the point on the circle is $\cos\theta\thinspace v_\perp+\sin\theta\thinspace(a\times v_\perp)$. Together:

```math
Rv=v_\parallel+\cos\theta\,v_\perp+\sin\theta\,(a\times v_\perp).
```

*An example.* Turn $v=(1,0,2)$ by 90° about $z$. The part along the axis is $(0,0,2)$ and stays. The rest is $(1,0,0)$, and a quarter turn moves it to $(0,1,0)$. The result is $(0,1,2)$.

We can write the same formula with matrices only. The cross product with a fixed vector $a=(a_1,a_2,a_3)$ is a linear map, so there is a matrix $K$ with $Kv=a\times v$:

```math
K=[a]_\times=\begin{bmatrix}0&-a_3&a_2\\a_3&0&-a_1\\-a_2&a_1&0\end{bmatrix}.
```

It satisfies $K^\top=-K$ and is called a **skew-symmetric** matrix. Applying it to $v$ removes the part along the axis and turns the rest by a quarter. Applying it twice turns the rest by half a turn, so $K^2v=-v_\perp$. Now replace the pieces: $v_\parallel=v-v_\perp=v+K^2v$, then $\cos\theta\thinspace v_\perp=-\cos\theta\thinspace K^2v$, and $a\times v_\perp=Kv$. The sum is **Rodrigues' formula**:

```math
R=I+\sin\theta\,K+(1-\cos\theta)\,K^2 .
```

*The matrix exponential.* Papers write the same thing as $`R=\exp([\omega]_\times)`$. The exponential of a matrix $A$ is the usual series, $I+A+A^2/2!+A^3/3!+\cdots$. There is a good reason for it to appear here. Turning by $\theta$ is the same as making $n$ tiny turns of $\theta/n$. A tiny turn changes $v$ by about $(\theta/n)Kv$, so it is about $I+\tfrac{\theta}{n}K$, and $n$ of them give $(I+\tfrac{\theta}{n}K)^n$. For large $n$ this product approaches $\exp(\theta K)$, just as $(1+x/n)^n$ approaches $e^x$ for numbers. The series is easy to add up, because four quarter turns bring us back: $K^3=-K$, $K^4=-K^2$, $K^5=K$. The odd powers collect into $\sin\theta\thinspace K$ and the even ones into $(1-\cos\theta)K^2$ (Exercise 154.1). The opposite direction, from the matrix to the vector, is the **logarithm**, $`[\omega]_\times=\log R`$. Chapter 155 derives it and shows why it is delicate near a half turn.

```python
for _ in range(5):
    w = rng.normal(size=3) * 1.5
    R = rodrigues(w)
    assert np.allclose(R, expm(skew(w))) and np.allclose(R.T @ R, np.eye(3)) and abs(np.linalg.det(R) - 1) < 1e-9
print("Rodrigues = exp(skew(w)); rotations are orthonormal with det 1")
```

### Euler angles, and how they lock

Aircraft pilots use three separate turns: yaw (turn left or right), pitch (nose up or down) and roll (lean sideways). Such triples are called **Euler angles**. They are easy to read, but they have two traps.

First, the *order* matters. Hold a book in front of you. Turn it by 90° about the vertical axis and then by 90° about the axis that points to your right. Start again and do it in the other order. The book ends up differently. There are twelve common orders, and two programs that use different ones will exchange wrong poses without any error message.

Second, at some poses one degree of freedom is lost. Take $R=R_z(\psi)R_y(\theta)R_x(\phi)$ with yaw $\psi$, pitch $\theta$ and roll $\phi$. At a pitch of 90°, multiplying the three matrices gives

```math
R=\begin{bmatrix}0&\sin(\phi-\psi)&\cos(\phi-\psi)\\0&\cos(\phi-\psi)&-\sin(\phi-\psi)\\-1&0&0\end{bmatrix}.
```

Only the *difference* $\phi-\psi$ appears. A yaw of 30° with roll 0° and a yaw of 0° with roll $-30$° give the same matrix. The axes of the first and the last turn have become parallel, so two knobs do the same thing and nothing turns the object in the third direction. This is **gimbal lock**. Near it, a tiny real motion can require a large change of the angles. A shoulder passes through such poses all the time.

### Unit quaternions

A **quaternion** stores a rotation by the angle $\theta$ about the unit axis $u$ in four numbers:

```math
q=\left(\cos\tfrac\theta2,\ \sin\tfrac\theta2\,u\right),\qquad \lVert q\rVert=1.
```

A quarter turn about $z$ is $(0.707,0,0,0.707)$. Two rotations are combined with a fixed rule, the **Hamilton product**. For $q=(w,\vec u)$ and $q'=(w',\vec u\thinspace')$,

```math
q\,q'=\left(ww'-\vec u\cdot\vec u',\ \ w\vec u'+w'\vec u+\vec u\times\vec u'\right).
```

Multiply the quarter turn by itself: the first number is $0.5-0.5=0$, the last is $0.5+0.5=1$. The result is $(0,0,0,1)$, which is $\cos90°$ and $\sin90°$, hence a turn by 180°, as it should be. The product takes 16 multiplications, against 27 for two $3\times3$ matrices. After many products, rounding errors are repaired by dividing by the length, which is much simpler than repairing a matrix.

Why the *half* angle? A vector $v$ is turned with $q\thinspace(0,v)\thinspace q^\ast$, where $q^\ast=(w,-\vec u)$ is the inverse. The quaternion acts from both sides, and each side contributes half of the turn.

The half angle has one consequence that everybody must know. A turn by $\theta$ and a turn by $\theta+360$° are the same rotation, but half of the angle differs by 180°, so all four numbers change sign. **The quaternions $q$ and $-q$ are the same rotation.** Two files can contain the same pose with opposite signs.

*Likely follow-up: "Which one would you use?"* Matrices to turn many points, since a matrix–vector product is the cheapest step. Quaternions to store, to combine long chains and to interpolate. Axis–angle vectors for small corrections inside an optimiser. Euler angles only to talk to people, or for a joint that really has separate axes, such as a robot wrist. For the output of a network, none of the short ones, as we now see.

### What a network should predict

A network is a continuous function: a small change of the image changes the output a little. So the target should also change only a little when the pose changes a little.

Axis–angle vectors break this rule. Turn a head slowly about $z$. At 179° the vector is $(0,0,3.124)$. Two degrees later, at 181°, the shortest description is a turn by 179° to the other side: $(0,0,-3.124)$. The two poses are almost equal, and the two targets are as far apart as possible. A network trained with a squared error on images near this pose will learn the average of the two targets, $(0,0,0)$. That means "not turned at all", which is the worst possible answer.

Quaternions have the same problem in another place. To get one target per rotation, we choose the sign so that $w\ge0$. At a half turn $w$ passes through zero and the sign jumps.

**Can a cleverer choice of three or four numbers avoid the jump? No.** This is a theorem of topology and not a lack of ideas. If each rotation had its own point in $\mathbb R^3$ or $\mathbb R^4$, without jumps, then the space of all rotations would fit into $\mathbb R^3$ or $\mathbb R^4$ without cutting it. The space of rotations is the sphere of unit quaternions with opposite points glued together (*real projective space*, $\mathbb{RP}^3$), and it is known that this space does not fit into $\mathbb R^4$. It does fit into $\mathbb R^5$. A simpler case shows the idea: the directions on a circle cannot be stored in *one* number without a jump, since 359° and 0° are neighbours, but they can be stored in two, $(\cos\theta,\sin\theta)$.

A practical answer uses six numbers ([Zhou et al., 2019](https://arxiv.org/abs/1812.07035)): **the first two columns of the matrix**. They change smoothly with the pose. The third column is not needed, since it is the cross product of the first two. A network will not output two perfect columns, so its six numbers $(a_1,a_2)$ are repaired in three steps, the **Gram–Schmidt** method of Chapter 1.

First, make the first arrow one unit long: $b_1=a_1/\Vert a_1\Vert$. Second, remove from $a_2$ the part along $b_1$, and normalise the rest: $c=a_2-(b_1^\top a_2)b_1$ and $b_2=c/\Vert c\Vert$. Third, complete the frame: $b_3=b_1\times b_2$.

*By hand.* Let the network say $a_1=(3,4,0)$ and $a_2=(0,2,1)$. Then $b_1=(0.6,0.8,0)$. The part of $a_2$ along $b_1$ is $0.8\cdot2=1.6$ long, so $c=(0,2,1)-1.6\cdot(0.6,0.8,0)=(-0.96,0.72,1)$, with length 1.562. Hence $b_2=(-0.615,0.461,0.640)$ and $b_3=(0.512,-0.384,0.768)$. The three columns have length one and right angles, whatever the network says.

The method fails only if $a_1$ is zero or if both arrows point along the same line, because then there is no direction left for $b_2$. Close to this case the result is very sensitive. The code rejects such input instead of returning noise.

```python
def rot6d_to_matrix(x):
    x = np.asarray(x, dtype=float)
    if x.shape != (6,) or not np.isfinite(x).all():
        raise ValueError("expected six finite rotation coordinates")
    a1, a2 = x[:3], x[3:]
    scale1, scale2 = np.max(np.abs(a1)), np.max(np.abs(a2))
    if scale1 == 0 or scale2 == 0:
        raise ValueError("the direction vectors must be nonzero")
    a1, a2 = a1 / scale1, a2 / scale2
    b1 = a1 / np.linalg.norm(a1)
    direction2 = a2 / np.linalg.norm(a2)
    perpendicular = direction2 - (b1 @ direction2) * b1
    norm_perpendicular = np.linalg.norm(perpendicular)
    if norm_perpendicular <= 1e-12:
        raise ValueError("the direction vectors must be independent")
    b2 = perpendicular / norm_perpendicular
    return np.stack([b1, b2, np.cross(b1, b2)], axis=1)

R6 = rot6d_to_matrix(rng.normal(size=6))
assert np.allclose(R6.T @ R6, np.eye(3)) and abs(np.linalg.det(R6) - 1) < 1e-9
assert np.allclose(rot6d_to_matrix([2, 0, 0, 1, 3, 0]), np.eye(3))
assert np.allclose(rot6d_to_matrix([1e-300, 0, 0, 1e300, 1e300, 0]), np.eye(3))
for degenerate in ([0, 0, 0, 1, 0, 0], [1, 1, 0, 2, 2, 0], [1, 0, 0, 1, 1e-14, 0]):
    try:
        rot6d_to_matrix(degenerate)
    except ValueError:
        pass
    else:
        raise AssertionError("degenerate rotation coordinates")
print("independent input directions give an orthonormal rotation with determinant 1")
```

Six numbers are not the only solution. A network can predict all nine entries of a matrix $M$, and we take the nearest rotation, which the singular value decomposition delivers (the formula follows below under averaging). [Levinson et al. (2020)](https://arxiv.org/abs/2006.14616) compare the options and find this one good as well. It treats all three columns alike, while Gram–Schmidt trusts the first more than the second.

*Likely follow-up: "Then why does SMPL store axis–angle?"* A stored pose is not a prediction. The jump only hurts a network that must learn the map from images to numbers. Most mesh regressors therefore predict six numbers per joint, compute the matrices, and compare matrices in the loss.

For an *optimiser* that already has a rotation $R$ and wants to improve it, there is a simpler way. It looks for a small correction with three numbers $\delta$ and applies it as $`R\leftarrow R\exp([\delta]_\times)`$. The correction is always near zero, far from any jump, and the product of two rotations is again a rotation.

### How far apart are two rotations?

A loss and an error measure need a distance. The natural one is the angle of the turn that leads from $R_1$ to $R_2$. This turn is $R_1^\top R_2$. Its angle can be read from the **trace**, the sum of the diagonal. In Rodrigues' formula, $I$ has trace 3, $K$ has trace 0, and $K^2$ has trace $-2$ (its diagonal entries are $a_i^2-1$, and the $a_i^2$ sum to 1). So the trace of a rotation is $3-2(1-\cos\theta)=1+2\cos\theta$, and

```math
d(R_1,R_2)=\arccos\frac{\mathrm{tr}(R_1^\top R_2)-1}{2}\in[0,\pi].
```

This is the **geodesic distance**. (A geodesic is the shortest path on a curved surface.) For a quarter turn about $z$, the trace is 1, the fraction is 0, and the angle is 90°.

As a loss, this formula has a problem at the best place: when the prediction is perfect. The derivative of $\arccos(c)$ is $-1/\sqrt{1-c^2}$, which is infinite at $c=1$. Automatic differentiation then multiplies infinity by zero and returns "not a number". Programs limit the argument to a little below 1, or they use the **chordal distance** instead. It subtracts the matrices entry by entry, and it is linked to the angle by

```math
\lVert R_1-R_2\rVert_F=2\sqrt2\,\sin(d/2)
```

(Exercise 154.7). Its square is smooth everywhere. Its weakness is at the other end: near 180° the sine is flat, so a completely wrong prediction gets almost no push.

For quaternions, a plain difference $\Vert q-q'\Vert$ is wrong, because $q$ and $-q$ are the same rotation and have distance 2. Use $1-|\langle q,q'\rangle|$, where $\langle q,q'\rangle$ is the dot product. The absolute value removes the sign.

### Interpolation

Between two key poses an animation needs the poses in the middle. The turn should follow the shortest path at constant speed. **Spherical linear interpolation**, or *slerp*, does this for quaternions. Let $\Omega$ be the angle between them, $\cos\Omega=\langle q_0,q_1\rangle$, and let $t$ run from 0 to 1:

```math
\mathrm{slerp}(q_0,q_1,t)=\frac{\sin((1-t)\Omega)}{\sin\Omega}q_0+\frac{\sin(t\Omega)}{\sin\Omega}q_1 .
```

If the dot product is negative, change the sign of $q_1$ first. Otherwise the motion takes the long way round.

*By hand.* From no turn, $(1,0,0,0)$, to a quarter turn about $z$, $(0.707,0,0,0.707)$, at $t=\tfrac13$. The angle between the quaternions is $\Omega=45$° (half of 90°). The two weights are $\sin30°/\sin45°=0.707$ and $\sin15°/\sin45°=0.366$. The first entry is $0.707+0.366\cdot0.707=0.966$ and the last is $0.366\cdot0.707=0.259$. These are $\cos15°$ and $\sin15°$, so the result is a turn by 30°: one third of the way.

A cheaper way averages the four numbers directly and normalises the result (*nlerp*). It passes through the same poses, but faster in the middle, because a straight line cuts through the sphere. For a turn of 2.6 radians in ten steps, slerp makes steps of 0.260 radians, and nlerp makes steps between 0.207 and 0.302. For small angles the two agree.

### Averaging

Four cameras give four slightly different estimates of the same head direction. What is their mean? There are three common answers. A case with angles in a plane shows how they differ. Nine estimates say 0° and one, which is wrong, says 120°.

The **chordal mean** averages the matrices entry by entry and then takes the nearest rotation. In the plane this means adding ten arrows. The sum is $(9+\cos120°,\ \sin120°)=(8.5,0.866)$, which points to 5.8°. In space, the nearest rotation to a matrix $M=\sum_iR_i$ comes from its singular value decomposition $M=U\Sigma V^\top$:

```math
\bar R=U\,\mathrm{diag}\left(1,1,\det(UV^\top)\right)V^\top .
```

The factor $\det(UV^\top)$ is $+1$ or $-1$. It changes the sign of the weakest direction if the result would otherwise be a mirror image.

The **Karcher mean** minimises the sum of *squared* angles. In the plane it is the ordinary mean, $120°/10=12$°. In space it is found in rounds: express all rotations relative to the current guess with the logarithm, average these small vectors, apply the average, and repeat.

The **geodesic median** minimises the sum of the angles *without* squaring. Its answer here is 0°. One bad estimate pulls with the same force wherever it lies, and it cannot win against nine. It is computed with the same rounds, but each vector gets the weight $1/d_i$, where $d_i$ is its distance (*Weiszfeld's algorithm*).

The laboratory repeats this in three dimensions, with 40 estimates that scatter by 0.15 radians and four outliers at 2.8 radians. The errors are 0.273 radians for the Karcher mean, 0.068 for the chordal mean and 0.055 for the median. The chordal mean does well because its distance flattens for large angles, so an outlier at 170° pulls much less than one at 90°. The Karcher mean suffers most, since squared angles give the largest weight to the worst estimate.

```python
def geodesic(R1, R2):
    return math.acos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1))
def mat_to_quat(R):
    w = math.sqrt(max(0, 1 + np.trace(R))) / 2
    if w > 1e-6: return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    i = np.argmax(np.diag(R)); q = np.zeros(4); q[i + 1] = math.sqrt(1 + 2 * R[i, i] - np.trace(R)) / 2
    j, k = (i + 1) % 3, (i + 2) % 3
    q[0] = (R[k, j] - R[j, k]) / (4 * q[i + 1]); q[j + 1] = (R[j, i] + R[i, j]) / (4 * q[i + 1]); q[k + 1] = (R[k, i] + R[i, k]) / (4 * q[i + 1])
    return q
def quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
ra = np.random.default_rng(1541)
Ra = rodrigues(np.array([0.3, -1.2, 2.0])); qa = mat_to_quat(Ra)
print("q and -q: same rotation %s; naive L2 quaternion loss %.2f, sign-invariant loss 1-|<q,q'>| %.2f, geodesic %.2f rad"
      % (np.allclose(quat_to_mat(qa), quat_to_mat(-qa)), np.linalg.norm(qa - (-qa)), 1 - abs(qa @ -qa), geodesic(quat_to_mat(qa), quat_to_mat(-qa))))
R0 = np.eye(3); R1 = rodrigues(np.array([0, 0, 2.6]))
q0, q1 = mat_to_quat(R0), mat_to_quat(R1); Om = math.acos(q0 @ q1)
ts = np.linspace(0, 1, 11)
slerp = [quat_to_mat((math.sin((1 - t) * Om) * q0 + math.sin(t * Om) * q1) / math.sin(Om)) for t in ts]
nlerp = [quat_to_mat((1 - t) * q0 + t * q1) for t in ts]
steps_s = [geodesic(slerp[i], slerp[i + 1]) for i in range(10)]; steps_n = [geodesic(nlerp[i], nlerp[i + 1]) for i in range(10)]
print("interpolating 2.6 rad in 10 steps: slerp step %.3f-%.3f rad, normalised lerp step %.3f-%.3f rad"
      % (min(steps_s), max(steps_s), min(steps_n), max(steps_n)))
def project_so3(M):
    U, _, Vt = np.linalg.svd(M); D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); return U @ D @ Vt
def so3_log(R):
    th = geodesic(np.eye(3), R)
    if th < 1e-9: return np.zeros(3)
    return th / (2 * math.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
Rc = rodrigues(np.array([0.4, 0.2, -0.3]))
samples = [Rc @ rodrigues(ra.normal(size=3) * 0.15) for _ in range(40)] + [Rc @ rodrigues(np.array([0, 2.8, 0])) for _ in range(4)]
chordal = project_so3(sum(samples))
kar = samples[0]
for _ in range(50): kar = kar @ rodrigues(np.mean([so3_log(kar.T @ S) for S in samples], 0))
med = samples[0]
for _ in range(200):                                                  # Weiszfeld-style geodesic median
    logs = [so3_log(med.T @ S) for S in samples]; w = [1 / max(np.linalg.norm(l), 1e-6) for l in logs]
    med = med @ rodrigues(sum(wi * l for wi, l in zip(w, logs)) / sum(w))
print("rotation averaging, 40 inliers + 4 outliers at 2.8 rad: error vs true centre: chordal %.3f, Karcher mean %.3f, geodesic median %.3f rad"
      % (geodesic(chordal, Rc), geodesic(kar, Rc), geodesic(med, Rc)))
```

One more fact is needed later. If a rotation gets a small correction, $`R\exp([\delta]_\times)`$, then the turned vector $Rv$ changes by $R(\delta\times v)$, because a tiny turn $\delta$ moves $v$ by $\delta\times v$. Swapping the factors of a cross product changes its sign, so this is $`-R[v]_\times\delta`$, and the matrix of derivatives with respect to $\delta$ is $`-R[v]_\times`$. This is the only derivative of rotations that we need in this chapter.

## The skeleton and its skin

### Forward kinematics: from angles to positions

A skeleton is a tree. The **root**, usually the pelvis, has no parent. Every other joint $j$ has one parent $p(j)$, and between them lies a bone of fixed length. We store the bone as an **offset** $t_j$: the position of joint $j$ in the frame of its parent, when nothing is turned. The pose adds one rotation $R_j$ per joint. **Forward kinematics** computes from these where every joint is.

*A flat example.* A shoulder sits at the origin. The upper arm is 0.30 m long and is turned by 30°. The forearm is 0.25 m long and is turned by another 45° at the elbow. The elbow is at $0.30\cdot(\cos30°,\sin30°)=(0.260,0.150)$. The forearm points in the direction $30°+45°=75$°, because the elbow turns *with* the upper arm. The wrist is at $(0.260,0.150)+0.25\cdot(\cos75°,\sin75°)=(0.325,0.391)$.

The rule is: walk from the root to the joint, and add up turns and bones on the way. In three dimensions, turns do not add as numbers, and we multiply matrices instead. A turn and a shift fit into one $4\times4$ matrix, a **rigid transform**, that acts on a point with a 1 appended:

```math
T_j=\begin{bmatrix}R_j&t_j\\0&1\end{bmatrix},\qquad T_j\begin{bmatrix}x\\1\end{bmatrix}=\begin{bmatrix}R_jx+t_j\\1\end{bmatrix}.
```

This says: a point that has the coordinates $x$ in the frame of joint $j$ has the coordinates $R_jx+t_j$ in the frame of the parent. Applying the same step again and again up to the root gives the **world transform** of the joint,

```math
G_j=G_{p(j)}\,T_j ,\qquad G_{\text{root}}=T_{\text{root}} .
```

The position of the joint is the last column of $G_j$. One pass from the root outward computes all of them. The formula also explains a practical problem. The position of a hand contains every rotation on the way from the pelvis. An error of 2° in the spine moves a hand that is 0.8 m away by about $0.8\cdot0.035=2.8$ cm.

### Laboratory: the order of two turns

A root sits at $(2,0,0)$ and turns by 90° about the world $z$ axis. Its child joint is one unit along the root's own $x$ axis, and turns by 90° about its own $x$ axis. A marker sits at $(0,1,0)$ in the frame of the child. Where is the marker in the world?

Work from the inside out. The child's turn about $x$ moves the direction $y$ to $z$, so the marker is at $(0,0,1)$ relative to the child joint. The root's turn about $z$ leaves this direction alone. The offset of the child, $(1,0,0)$, is turned by the root to $(0,1,0)$, so the child joint is at $(2,1,0)$. The marker is at $(2,1,1)$.

What if a program multiplies the two rotations in the wrong order? Then the marker direction $(0,1,0)$ is first turned about $z$ to $(-1,0,0)$, and the turn about $x$ leaves it there. The result is $(1,1,0)$. This bug is easy to miss: if all test poses turn about the same axis, both orders agree. A good test uses two different axes. The code contains it.

### The skin: linear blend skinning

A body model needs a surface, a **mesh** of points (**vertices**) joined by triangles. How does a vertex move when the bones move? For a vertex in the middle of the thigh the answer is clear: it moves as if glued to the thigh bone. Near the knee it should follow both bones a little.

Let $\bar G_j$ be the world transform of joint $j$ in the **rest pose**, the pose in which the mesh was modelled, often with arms stretched to the sides. To glue a vertex $v$ to joint $j$, first express it in the frame of the joint, $\bar G_j^{-1}v$. Then put it back into the world with the *posed* transform. The vertex moves to

```math
A_jv\quad\text{with}\quad A_j=G_j\bar G_j^{-1}.
```

In **linear blend skinning** (LBS), every vertex has a weight $w_j\ge0$ for each joint, the weights add up to 1, and the final position is the weighted average of the glued positions:

```math
v'=\sum_jw_jA_jv .
```

It is simple, it can be differentiated, and graphics cards compute it in no time. It also has a well-known fault.

*By hand.* Twist a wrist by an angle $\phi$ while the elbow stays. Look along the forearm, at a point of the skin at distance $r$ from the bone, halfway between elbow and wrist, with weights ½ and ½. Glued to the elbow, it stays at $(r,0)$. Glued to the wrist, it moves to $(r\cos\phi,r\sin\phi)$. The average lies in the middle of the straight line between the two, *inside* the circle. Its distance from the bone is $r\cos(\phi/2)$. For a twist of 90° this is $0.71r$. For 180° it is zero: the arm shrinks to a point, like the paper of a wrapped sweet. This is the **candy-wrapper effect**. The cause is that the average of two rotation matrices is not a rotation matrix.

The laboratory measures exactly these radii for a ring of 16 points: 0.100, 0.071 and 0.000 m for twists of 0°, 90° and 180°.

```python
def forward_kinematics(parents, offsets, local_rots):
    G = [None] * len(parents)
    for j, p in enumerate(parents):
        T = np.eye(4); T[:3, :3] = local_rots[j]; T[:3, 3] = offsets[j]
        G[j] = T if p < 0 else G[p] @ T
    return G
parents = [-1, 0]                                     # a forearm: elbow joint (0) and wrist joint (1)
offsets = [np.zeros(3), np.array([1.0, 0, 0])]
rest = forward_kinematics(parents, offsets, [np.eye(3), np.eye(3)])
ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
verts = np.stack([np.full(16, 0.5), 0.1 * np.cos(ang), 0.1 * np.sin(ang)], 1)
def lbs(verts, weights, G_rest, G_posed):
    out = np.zeros_like(verts)
    for j in range(len(G_rest)):
        A = G_posed[j] @ np.linalg.inv(G_rest[j])       # rest-to-posed transform of joint j
        vh = np.c_[verts, np.ones(len(verts))] @ A.T
        out += weights[:, j:j + 1] * vh[:, :3]
    return out
weights = np.full((16, 2), 0.5)
for twist_deg in (0, 90, 180):
    twist = rodrigues(np.array([math.radians(twist_deg), 0, 0]))
    posed = forward_kinematics(parents, offsets, [np.eye(3), twist])
    v = lbs(verts, weights, rest, posed)
    radius = np.linalg.norm(v[:, 1:], axis=1).mean()
    print("wrist twist %3d deg: mean skin radius at mid-forearm %.3f (rest 0.100)" % (twist_deg, radius))
rigid = lbs(verts, np.c_[np.ones(16), np.zeros(16)], rest, forward_kinematics(parents, offsets, [rodrigues(np.array([0, 0, 0.7])), np.eye(3)]))
assert np.allclose(np.linalg.norm(rigid - rigid.mean(0), axis=1), np.linalg.norm(verts - verts.mean(0), axis=1))
```

This is the check for the marker from the previous section, with the right and the wrong order:

```python
root_turn = rodrigues(np.array([0.0, 0.0, math.pi / 2]))
child_turn = rodrigues(np.array([math.pi / 2, 0.0, 0.0]))
joint_transforms = forward_kinematics(
    [-1, 0],
    [np.array([2.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])],
    [root_turn, child_turn],
)
marker = np.array([0.0, 1.0, 0.0, 1.0])
assert np.allclose(joint_transforms[1] @ marker, [2.0, 1.0, 1.0, 1.0])
wrong = joint_transforms[1][:3, 3] + child_turn @ root_turn @ marker[:3]
assert np.allclose(wrong, [1.0, 1.0, 0.0])
```

### Three ways to repair the skin

**More bones.** Animators split the forearm into several *twist bones*, each of which takes a part of the turn. The angle between neighbours is then small, and $\cos(\phi/2)$ is close to 1.

**A better average.** **Dual-quaternion skinning** ([Kavan et al., 2007](https://doi.org/10.1145/1230100.1230107)) averages rigid motions in a form whose average is again a rigid motion. For a pure rotation we already know such a form: average the quaternions and normalise. To include a shift $t$, a second quaternion is carried along. A dual quaternion is written $\hat q=q_r+\varepsilon q_d$, with the rotation $q_r$ and

```math
q_d=\tfrac12\,(0,t)\,q_r .
```

The symbol $\varepsilon$ behaves like a very small number: products with $\varepsilon^2$ are dropped, $\varepsilon^2=0$. With this rule, multiplying two dual quaternions combines the two rigid motions correctly. Skinning then takes four steps. Turn each joint's $A_j$ into $\hat q_j$. If the rotation part of $\hat q_j$ has a negative dot product with that of the first joint, flip the sign of the whole $\hat q_j$, since both signs mean the same motion. Add them up with the weights, $\hat b=\sum_jw_j\hat q_j$, and divide by the length of the rotation part $b_r$. Finally apply the rotation $b_r$ and the shift $t=2b_db_r^\ast$.

In the laboratory the ring keeps its radius of 0.100 at 90° and at 180°. The method has its own faults. The outside of a bent joint bulges. And if two bones differ by more than half a turn, the choice of the sign flips, and the skin jumps.

**Learned corrections.** Keep LBS and add small offsets to the rest shape that depend on the pose and cancel the error. This is the way of SMPL, the subject of the next section.

### How the skin reacts to a joint: the derivative

To fit a body to a picture, an optimiser must know how each vertex moves when a joint turns a little. Automatic differentiation delivers this, but the formula is short and explains where the cost comes from.

Give joint $k$ a tiny extra turn $\delta$ in its own frame. In world directions the same turn is $R^w_k\delta$, where $R^w_k$ is the rotation part of $G_k$. Everything that hangs on joint $k$ turns with it, about the point $o_k$ where the joint sits. A point $p$ on this part moves by the cross product of the turn and the lever from the joint to the point, $(R^w_k\delta)\times(p-o_k)$. Nothing else moves.

A skin vertex is an average of glued points $p_j=A_jv$. Add up the movements of those that hang on joint $k$. Written $\mathrm{sub}(k)$, these are joint $k$ itself and all joints further out:

```math
\frac{\partial v'}{\partial\delta_k}=-\sum_{j\in\mathrm{sub}(k)}w_j\,[p_j-o_k]_\times R^w_k .
```

The minus sign comes from swapping the factors of the cross product. Read the formula from the outside in. A vertex on the finger depends on finger, wrist, elbow, shoulder and spine, but not on the legs. So most blocks of the full derivative matrix are zero, and a good solver uses that. The laboratory compares the formula with finite differences for a chain of three joints and 50 vertices. The largest relative difference is $4.8\times10^{-7}$, about what a finite-difference step of $10^{-6}$ allows.

```python
def fk(parents, offsets, rots):
    G = []
    for j, p in enumerate(parents):
        T = np.eye(4); T[:3, :3] = rots[j]; T[:3, 3] = offsets[j]; G.append(T if p < 0 else G[p] @ T)
    return G
parents = [-1, 0, 1]; offsets = [np.zeros(3), np.array([1.0, 0, 0]), np.array([0.8, 0, 0])]
rest = fk(parents, offsets, [np.eye(3)] * 3)
rb = np.random.default_rng(1542)
verts = rb.uniform([0, -0.1, -0.1], [1.8, 0.1, 0.1], (50, 3))
W = np.stack([np.clip(1 - np.abs(verts[:, 0] - c) / 0.9, 0, None) for c in (0.0, 0.9, 1.8)], 1); W /= W.sum(1, keepdims=True)
thetas = [rb.normal(size=3) * 0.5 for _ in range(3)]
def skin(th):
    G = fk(parents, offsets, [rodrigues(t) for t in th])
    vh = np.c_[verts, np.ones(len(verts))]
    return sum(W[:, j:j + 1] * (vh @ (G[j] @ np.linalg.inv(rest[j])).T)[:, :3] for j in range(3)), G
def skin_jacobian(th):
    # d v / d delta_k for a right perturbation R_k <- R_k exp([delta]_x): point p moves by rotating about joint k's origin
    v, G = skin(th); Jac = np.zeros((len(verts), 3, 9))
    vh = np.c_[verts, np.ones(len(verts))]
    for j in range(3):
        pj = (vh @ (G[j] @ np.linalg.inv(rest[j])).T)[:, :3]            # vertex as carried rigidly by joint j
        k = j
        while k >= 0:                                                   # every ancestor (and j itself) moves it
            Rw, o = G[k][:3, :3], G[k][:3, 3]
            for n in range(len(verts)):
                Jac[n, :, 3 * k:3 * k + 3] += W[n, j] * (-skew(pj[n] - o) @ Rw)
            k = parents[k]
    return Jac
Jan = skin_jacobian(thetas); Jfd = np.zeros_like(Jan); eps = 1e-6; base, _ = skin(thetas)
for k in range(3):
    for a in range(3):
        th2 = [t.copy() for t in thetas]
        th2[k] = so3_log(rodrigues(thetas[k]) @ rodrigues(np.eye(3)[a] * eps))
        Jfd[:, :, 3 * k + a] = (skin(th2)[0] - base) / eps
print("LBS Jacobian, analytic vs finite differences: max relative error %.1e" % (np.abs(Jan - Jfd).max() / np.abs(Jfd).max()))
def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
def dq_from_T(T):
    q = mat_to_quat(T[:3, :3]); return q, 0.5 * qmul(np.r_[0, T[:3, 3]], q)
def dqs_point(Ts, w, p):
    q0r, _ = dq_from_T(Ts[0]); br, bd = np.zeros(4), np.zeros(4)
    for T, wi in zip(Ts, w):
        qr, qd = dq_from_T(T)
        if qr @ q0r < 0: qr, qd = -qr, -qd                                  # hemisphere consistency
        br += wi * qr; bd += wi * qd
    nrm = np.linalg.norm(br); br, bd = br / nrm, bd / nrm
    t = 2 * qmul(bd, br * np.array([1, -1, -1, -1]))[1:]
    return quat_to_mat(br) @ p + t
ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
ring = np.stack([np.full(16, 0.5), 0.1 * np.cos(ang), 0.1 * np.sin(ang)], 1)
p2, o2 = [-1, 0], [np.zeros(3), np.array([1.0, 0, 0])]
rest2 = fk(p2, o2, [np.eye(3)] * 2)
for tw in (90, 180):
    G2 = fk(p2, o2, [np.eye(3), rodrigues(np.array([math.radians(tw), 0, 0]))])
    Ts = [G2[j] @ np.linalg.inv(rest2[j]) for j in range(2)]
    lbs_r = np.mean([np.linalg.norm((0.5 * (Ts[0] @ np.r_[p, 1]) + 0.5 * (Ts[1] @ np.r_[p, 1]))[1:3]) for p in ring])
    dqs_r = np.mean([np.linalg.norm(dqs_point(Ts, [0.5, 0.5], p)[1:]) for p in ring])
    print("twist %3d deg: mean ring radius LBS %.3f, dual-quaternion %.3f (rest 0.100)" % (tw, lbs_r, dqs_r))
```

## Parametric body models

### One formula for every body

People differ in height, build and proportions, but not without rules. Someone with long legs usually has long arms. If we had the surfaces of thousands of people, all described by the same list of vertices, we could learn these rules. A **parametric body model** is the result. Put in a few numbers for the shape and the joint rotations for the pose, and it returns a complete mesh.

The most used one is **SMPL** ([Loper et al., 2015](https://doi.org/10.1145/2816795.2818013)). Its mesh has 6,890 vertices and its skeleton has 24 joints: a root and 23 others. The input has two parts. The pose $\theta$ is an axis–angle vector for each joint, $24\cdot3=72$ numbers. The shape $\beta$ usually has 10 numbers. Each measures how far a person is from the average in one typical direction of variation, in units of its standard deviation. The first direction is mostly size.

The model works in four steps, and each step repairs or extends the one before.

**Step 1: shape.** Start with the average body $\bar T$ and add a multiple of each learned direction $S_k$:

```math
T_{\text{shape}}=\bar T+B_S(\beta),\qquad B_S(\beta)=\sum_{k=1}^{10}\beta_kS_k .
```

Each $S_k$ is a list of 6,890 small arrows, one for every vertex.

**Step 2: joints.** The joints lie inside the body, so they must move when the shape changes. A taller person's knee is higher. Each joint is a weighted average of nearby vertices of the shaped mesh, $J(\beta)=\mathcal J\thinspace T_{\text{shape}}$, with a learned matrix $\mathcal J$, the **joint regressor**.

**Step 3: corrections for the pose.** Add offsets $B_P(\theta)$ that cancel the errors that skinning is about to make: the collapse at a twisted wrist, the missing bulge at a bent elbow. They are linear in the numbers $R_j(\theta)-I$, for the 23 joints without the root. That makes $23\cdot9=207$ inputs.

**Step 4: skinning.** Pose the result with linear blend skinning, written $W$, and learned weights $\mathcal W$. In one line:

```math
M(\beta,\theta)=W\left(\bar T+B_S(\beta)+B_P(\theta),\ J(\beta),\ \theta,\ \mathcal W\right).
```

Everything before the skinning is addition and multiplication by fixed matrices. The model is therefore fast and has simple derivatives, and it plugs into any graphics program. The laboratory checks one part of the claim, that the joints depend on $\beta$ in a linear way (plus a constant).

```python
V, J, B = 300, 5, 10
template = rng.normal(size=(V, 3)); S = rng.normal(size=(V, 3, B)) * 0.05
Jreg = rng.random((J, V)); Jreg /= Jreg.sum(1, keepdims=True)
shaped = lambda beta: template + S @ beta
joints = lambda beta: Jreg @ shaped(beta)
b1, b2 = rng.normal(size=B), rng.normal(size=B)
assert np.allclose(joints(b1 + b2) - joints(np.zeros(B)), (joints(b1) - joints(np.zeros(B))) + (joints(b2) - joints(np.zeros(B))))
print("rest joints are affine in beta: J(beta) = J_reg (T + S beta)")
```

*Why does step 3 not use the angles themselves?* There are three reasons to use $R-I$ instead. In the rest pose $R=I$, so the correction is exactly zero and the average body stays as it is. The entries of a rotation matrix change smoothly with the pose, while an axis–angle vector jumps near a half turn. And the map stays a single matrix multiplication. Its size is $6{,}890\cdot3\cdot207\approx4.3$ million numbers, by far the largest part of the model.

### How the numbers are learned

**First, one list of vertices for all.** A body scanner returns a cloud of points, in a different order for every scan, with holes under the arms. Before anything can be learned, a template mesh must be bent until it covers each scan, so that vertex 3,000 is, say, the tip of the left elbow in *every* scan. This is **registration**. SMPL uses a method in which registrations and body model improve each other in turns: the model fills the holes in the scans, and the better registrations improve the model ([Hirshberg et al., 2012](https://doi.org/10.1007/978-3-642-33783-3_18)).

**Then pose and shape are separated**, with two kinds of data. In the first set, a few people take many poses. The differences between scans of one person can only come from the pose, so this set determines the skinning weights, the pose corrections and the joint regressor. In the second set, thousands of people stand in the same pose. Each scan is first moved back exactly to the rest pose with the model just learned. What still differs is shape. **Principal component analysis** (Chapter 10) of these meshes gives the average body and the directions $S_k$, sorted by how much variation each explains.

The laboratory does both on small synthetic examples. In the first, the "scans" show a forearm whose skin turns by half of the wrist angle without shrinking. A linear map from the nine numbers of $R-I$ to offsets is fitted on 200 twists of up to 1.6 radians. On new twists the largest coordinate error is 0.0090 with plain skinning and 0.0013 with the corrections, for a ring of radius 0.1. The correction is not perfect, since the true one is not linear. In the second, 300 "bodies" are made from six hidden directions plus noise. The share of the variance explained by 1, 3, 6 and 10 components is 0.551, 0.848, 0.893 and 0.896. After six components the curve is flat. That is how one sees how many directions are worth keeping.

```python
rc = np.random.default_rng(1543)
def target_twist(theta_x):          # a "scan": the ring twisted by half the wrist angle, radius preserved
    return ring @ rodrigues(np.array([theta_x / 2, 0, 0])).T
def skin_params(th):                # the LBS blend at the ring: average of the elbow's and the wrist's transforms
    G2 = fk(p2, o2, [np.eye(3), rodrigues(np.array([th, 0, 0]))]); Ts = [G2[j] @ np.linalg.inv(rest2[j]) for j in range(2)]
    return 0.5 * Ts[0][:3, :3] + 0.5 * Ts[1][:3, :3], 0.5 * Ts[0][:3, 3] + 0.5 * Ts[1][:3, 3]
def lbs_twist(th):
    M, tv = skin_params(th); return ring @ M.T + tv
def feats(th): return (rodrigues(np.array([th, 0, 0])) - np.eye(3)).ravel()
def rest_offset_needed(th):         # the rest-pose offset that, after skinning, reproduces the scan
    M, tv = skin_params(th)
    return (np.linalg.lstsq(M, (target_twist(th) - tv).T, rcond=None)[0].T - ring).ravel()
train_th = rc.uniform(-1.6, 1.6, 200); test_th = rc.uniform(-1.6, 1.6, 50)
Y = np.array([rest_offset_needed(t) for t in train_th]); X = np.array([feats(t) for t in train_th])
A = np.linalg.lstsq(X, Y, rcond=None)[0]                                       # correctives linear in (R - I)
def corrected(th):
    M, tv = skin_params(th); return (ring + (feats(th) @ A).reshape(16, 3)) @ M.T + tv
err_lbs = np.mean([np.abs(lbs_twist(t) - target_twist(t)).max() for t in test_th])
err_cor = np.mean([np.abs(corrected(t) - target_twist(t)).max() for t in test_th])
print("held-out twists: LBS max vertex error %.4f, with linear pose correctives in (R - I) %.4f (corrective at rest: %.1e)"
      % (err_lbs, err_cor, np.abs(feats(0.0) @ A).max()))
Vn, n_scans = 400, 300
basis = np.linalg.qr(rc.normal(size=(Vn * 3, 6)))[0]; sd_true = np.array([8, 5, 3, 2, 1, 0.5]) * 0.01
scans = rc.normal(size=(n_scans, 6)) * sd_true @ basis.T + 0.001 * rc.normal(size=(n_scans, Vn * 3))
mean_shape = scans.mean(0); U_, Sv, Vt_ = np.linalg.svd(scans - mean_shape, full_matrices=False)
expl = np.cumsum(Sv ** 2) / np.sum(Sv ** 2)
print("PCA shape space: variance explained by 1, 3, 6, 10 components %.3f %.3f %.3f %.3f" % (expl[0], expl[2], expl[5], expl[9]))
```

*Likely follow-up: "What can SMPL not represent?"* Clothes and hair. Muscles that bulge from effort, since the corrections depend on the pose and not on force. Fat that keeps swinging after a jump. Bodies far from the scanned population: small children, pregnant people, people without a limb. And because every joint may influence every vertex, the learned corrections contain accidental long-distance effects, such as a bent elbow that slightly changes the other arm. **STAR** ([Osman et al., 2020](https://arxiv.org/abs/2008.08535)) allows each joint only a small region, and lets the correction depend on the body shape too.

### Hands, faces and other models

The same recipe has been applied to parts of the body. **MANO** (Romero et al., 2017) is a hand with 778 vertices and 16 joints: the wrist, and three for each finger. Its 45 pose numbers are often replaced by the first 6 to 12 principal components of typical hand poses. That makes fitting more stable and excludes unusual finger positions. **FLAME** (Li et al., 2017) is a head with 5,023 vertices, joints for neck, jaw and eyeballs, up to 300 shape numbers and 100 for the facial expression. **SMPL-X** (Pavlakos et al., 2019) joins body, hands and face into one mesh with 10,475 vertices and 54 joints. **GHUM** (Xu et al., 2020) replaces the linear directions with small networks.

Hands are harder than bodies. Fingers hide each other, they touch objects most of the time, and a finger bent towards the camera looks like a short one. Useful extra knowledge is that a hand does not pass through the object (tested with the distance to its surface) and that a grasping hand touches it. Large transformers trained on many datasets, such as HaMeR (Pavlakos et al., 2024), have become a common starting point. For faces the main difficulty is to separate the *expression* from the *person*. One picture cannot tell whether someone smiles or has a wide mouth.

Newer models change how things are divided up and keep the principle. In SMPL the bones follow from the surface. Meta's **Momentum Human Rig** (MHR, [arXiv:2511.15586](https://arxiv.org/abs/2511.15586)) separates the two, so that bone lengths can be set without changing the soft tissue, which helps animation and robotics. SAM 3D Body ([arXiv:2602.15989](https://arxiv.org/abs/2602.15989)) recovers this model from one image and accepts hints such as keypoints or a mask. We know both from their abstracts.

**Converting between models.** Two models have different vertices. One first finds, once and for all, where each vertex of model A lies on the surface of model B (in which triangle, and where inside it). Then the parameters of A are optimised until the two surfaces match. The remaining error in millimetres should be reported, since every network trained on converted labels inherits it.

**Licences.** Many body models are free for research only. A product needs a commercial licence or another model. An interviewer from industry may well ask about it.

### Clothes and appearance

The models above describe a body almost without clothes. For an avatar one also needs what a camera sees. Tight clothes can be stored as an extra offset per vertex. Loose clothes, such as a skirt, do not follow the bones and need cloth simulation or a separate learned surface. A recent approach attaches many small coloured blobs, **3D Gaussians** (Chapter 51), to the triangles of a body or face model ([GaussianAvatars, Qian et al., 2024](https://arxiv.org/abs/2312.02069)). The model moves the blobs, the renderer turns them into an image, and the difference to the real video trains their colours and positions. The parametric model supplies control, and the blobs supply the look.

## Inverse kinematics: from positions to angles

### Two bones, solved with a triangle

Forward kinematics turns angles into positions. **Inverse kinematics** (IK) asks the opposite: which angles put the hand at a given place? It is used to fit a skeleton to measured joints, to copy a motion to another body, and to control a robot arm.

For two bones in a plane, school geometry is enough. Take the arm from before, 0.30 m and 0.25 m, and the target $(0.30,0.30)$. The distance from the shoulder to the target is $d$ with $d^2=0.09+0.09=0.18$. Shoulder, elbow and hand form a triangle with three known sides. The law of cosines gives the elbow angle $q_2$ (zero means a straight arm):

```math
\cos q_2=\frac{d^2-l_1^2-l_2^2}{2l_1l_2}=\frac{0.18-0.09-0.0625}{0.15}=0.183,\qquad q_2=\pm79.4° .
```

There are **two solutions**, elbow on one side or on the other. For $q_2=+79.4$°, the direction to the target is 45°, and the triangle has an angle of 35.4° at the shoulder, so $q_1=45°-35.4°=9.6$°. If the fraction were larger than 1, the target would be too far away, and there would be no solution at all.

This small case shows everything that makes IK interesting. There can be no solution, one, several, or, with more joints than needed, infinitely many. A human arm has seven degrees of freedom, and a hand pose has six. That is why you can hold a cup still and move your elbow.

### Many joints: follow the tangent

For longer chains there is usually no formula, and we improve a guess step by step. Let $f(q)$ be the hand position for the joint angles $q$, and let $e$ be the missing piece, target minus $f(q)$. For small changes,

```math
f(q+\Delta q)\approx f(q)+J\,\Delta q .
```

$J$ is the **Jacobian**, the matrix of derivatives. Column $i$ says how the hand moves when only joint $i$ turns. This needs no calculus. A turn about the axis $a_i$ through the joint position $o_i$ moves the hand at $x$ by the cross product $a_i\times(x-o_i)$: at right angles to the line from the joint to the hand, and faster when the hand is far away.

*By hand*, for the arm at $q=(30°,45°)$. We found the wrist at $(0.325,0.391)$ and the elbow at $(0.260,0.150)$. In the plane, a turn moves a lever $(a,b)$ in the direction $(-b,a)$. The lever from the shoulder is $(0.325,0.391)$, so the first column is $(-0.391,0.325)$. The lever from the elbow is $(0.065,0.241)$, so the second is $(-0.241,0.065)$.

Now we want $J\Delta q=e$. If the chain has more joints than the target has coordinates, there are many solutions, and we take the smallest change. Chapter 1 derived it: $\Delta q=J^\top(JJ^\top)^{-1}e$. Repeat until the hand is there.

### When the arm is stretched: damping

Stretch the arm completely and try to pull the hand back along the arm. No joint can do that at first: every turn moves the hand sideways. All columns of $J$ are parallel, $JJ^\top$ has no inverse, and the pose is a **singularity**. Slightly before it, the inverse exists but is huge. A robot that uses it will make a violent move.

The **singular values** of $J$ make this precise (Chapter 1). Along one direction, turning the joints by one unit moves the hand by $\sigma$. To move the hand by $e$ the plain solution needs $e/\sigma$. With $\sigma=0.01$, a correction of 1 cm costs a turn of 1 radian.

**Damped least squares** asks for less. It balances the remaining error against the size of the step and minimises $\Vert J\Delta q-e\Vert^2+\lambda^2\Vert\Delta q\Vert^2$. The solution (Exercise 154.3) is

```math
\Delta q=J^\top\left(JJ^\top+\lambda^2I\right)^{-1}e .
```

Along a direction with singular value $\sigma$ it moves by $\dfrac{\sigma}{\sigma^2+\lambda^2}e$ instead of $e/\sigma$. If $\sigma$ is much larger than $\lambda$, the two agree. If $\sigma$ is tiny, the step goes to zero instead of infinity. The factor is never larger than $1/(2\lambda)$, reached at $\sigma=\lambda$. With $\sigma=0.01$ and $\lambda=0.1$ the factor is 0.99 instead of 100.

The laboratory uses three bones with a total length of 2.4. For a target within reach both versions arrive, but the largest step is 2.59 radians without damping and 1.19 with it. For a target at distance 2.63, the undamped version makes steps of up to 17 radians, almost three full turns, and stops at an error of 0.29. The damped one stays calm (0.37 radians at most) and ends with the arm stretched towards the target. Its error of 0.23 is exactly the missing length.

```python
L_links = np.array([1.0, 0.8, 0.6])
def fk2(q):
    c = np.cumsum(q); return np.array([np.sum(L_links * np.cos(c)), np.sum(L_links * np.sin(c))])
def jac(q):
    c = np.cumsum(q); Jm = np.zeros((2, 3))
    for i in range(3):
        Jm[0, i] = -np.sum(L_links[i:] * np.sin(c[i:])); Jm[1, i] = np.sum(L_links[i:] * np.cos(c[i:]))
    return Jm
def ik(target, lam, iters=200):
    q = np.array([0.3, 0.3, 0.3]); max_step = 0
    for _ in range(iters):
        e = target - fk2(q); Jm = jac(q)
        dq = Jm.T @ np.linalg.solve(Jm @ Jm.T + lam ** 2 * np.eye(2), e)
        max_step = max(max_step, np.linalg.norm(dq)); q = q + dq
    return np.linalg.norm(target - fk2(q)), max_step
for name, target in (("reachable", np.array([1.2, 1.1])), ("out of reach", np.array([2.6, 0.4]))):
    for lam in (1e-6, 0.3):
        err, step = ik(target, lam)
        print("%-12s lambda=%-6g final error %.4f, largest joint step %.2f rad" % (name, lam, err, step))
```

### What a full-body solver adds

**Spare freedom.** When there are more joints than needed, some changes of the angles do not move the hand at all. They form the null space of $J$ (Chapter 1). With $J^+=J^\top(JJ^\top)^{-1}$, the matrix $I-J^+J$ keeps only such changes. So a second wish $z$, such as "keep the elbow low", can be added without disturbing the hand:

```math
\Delta q=J^+e+(I-J^+J)\,z .
```

**Limits.** A knee does not bend forward. Limits are treated as hard bounds in a constrained solver, or, more simply, by clipping, which can stop short of the best solution.

**Several targets.** Feet, hands and head each add rows to $J$ and to $e$, with weights that say what matters most.

**Methods without a Jacobian.** *Cyclic coordinate descent* turns one joint at a time so that the hand points at the target, starting at the last joint. *FABRIK* moves the joints as points, forwards and backwards along the chain, and restores the bone lengths on the way (Aristidou and Lasenby, 2011). Both are common in games. They are fast and simple, but offer less control over which solution comes out.

**Learned IK.** A headset knows the pose of the head and of two hand controllers, and must guess the rest of the body. The legs are not measured at all. No solver can *find* the right answer; it can only choose a likely one. So these systems use learned knowledge about human motion, a **motion prior**. We return to it at the end of the chapter.

*Likely follow-up: "How do you choose the damping?"* A fixed small value costs accuracy everywhere. Better solvers make it depend on the distance to a singularity: zero when the smallest singular value is large, growing when it falls below a limit. Or they adjust it by success, as in the Levenberg–Marquardt method: a step that reduces the error makes $\lambda$ smaller, and a step that fails makes it larger.

## Finding joints in an image

### What the network predicts

We now go from the model of a body to a photograph of one. The first step is usually **two-dimensional pose estimation**: find the pixel position of each joint. The joints, together with points such as the eyes and the ears, are called **keypoints**. A common list has 17 of them.

The direct idea is **regression**: the network outputs two numbers per joint. It fails in an instructive way. Suppose a left wrist could be at $x=10$ or at $x=50$, because both wrists are visible and look alike, and each is right half of the time. A squared error is smallest at the average, $x=30$. There is no wrist at all at this place.

The common alternative is a **heatmap**. The network outputs a small image for each joint, in which every cell says how likely it is that the joint lies there. Two candidates give two peaks. The training target is an image with one bright blob, a Gaussian around the labelled position $\mu$:

```math
H(p)=\exp\left(-\frac{\lVert p-\mu\rVert^2}{2\sigma^2}\right),
```

where $p$ runs over the cells and $\sigma$ is about 2 cells. The loss is the squared difference to the predicted map. One must watch the balance. A map of 64 by 48 cells has 3,072 cells, and the blob is brighter than 0.1 in about 58 of them, 2%. A network that outputs zero everywhere already has a small loss. The usual remedies are a larger weight on the blob, and a loss only on joints that are labelled.

The position of a cell is coarse, since a typical map is four times smaller than its input. Networks that keep a high resolution all the way through, such as HRNet (Sun et al., 2019), help. So do plain vision transformers (Chapter 14) such as ViTPose (Xu et al., 2022).

*Likely follow-up: "Is regression dead?"* No. It is small and fast, and its error is not tied to a grid. Its problem was the loss. A squared error secretly assumes that all errors come from a Gaussian of fixed width. Let the network also output a width $\sigma$, and use the negative logarithm of a Laplace density, $\log(2\sigma)+|e|/\sigma$. Then an uncertain joint can say so: for an error of size $|e|$, the best width is $\sigma=|e|$. **Residual log-likelihood estimation** ([Li et al., 2021](https://arxiv.org/abs/2107.11291)) goes one step further and learns the *form* of the error distribution with a normalizing flow (Chapter 23) during training. The flow is thrown away afterwards, so the running time stays that of plain regression.

### From the map to a position

The network has produced a map. Where exactly is the joint? This step is called **decoding**, and careless decoding wastes accuracy that the network already has.

**Take the brightest cell.** Each cell covers $s\times s$ pixels of the input, where $s$ is the **stride**, usually 4. The true position can be anywhere in the cell. The average distance from the centre of a square with side 1 to a random point in it is 0.383, so the average error is $0.383\cdot4=1.53$ pixels, even for a perfect network.

**Move a quarter of a cell** towards the brighter neighbour. This old trick halves the error, to 0.77 pixels.

**Fit the peak.** The logarithm of a Gaussian is a parabola, and three points determine a parabola. *By hand in one dimension:* the logarithms in cells 4, 5 and 6 are $-0.211$, $-0.011$ and $-0.061$. Cell 5 is the brightest. The slope there is $(-0.061+0.211)/2=0.075$. The curvature is $-0.061-0.211+2\cdot0.011=-0.25$. The top of the parabola lies at $5-0.075/(-0.25)=5.3$, and this is where we had put the Gaussian. In two dimensions, with the gradient $\nabla$ and the matrix of second derivatives $\nabla^2$ at the brightest cell $m$,

```math
\hat\mu=m-(\nabla^2\log H)^{-1}\,\nabla\log H .
```

This is the method **DARK** (Zhang et al., 2020). For a clean Gaussian it is exact. Real maps are smoothed first.

**Take the average.** *Soft-argmax* turns the map into probabilities with a softmax and computes the mean position (Sun et al., 2018). It can be differentiated, so the position itself can be supervised. It averages over many cells, which removes noise. But every cell of the background has a little probability too, and that pulls the answer towards the centre of the map. With two peaks it gives their average, the old problem of regression.

**Do not use a map at all.** SimCC (Li et al., 2022) treats $x$ and $y$ as two separate classification problems with bins finer than a pixel. That is cheap, and popular on small devices.

The laboratory compares four decoders, first on clean maps and then on maps with noise. The numbers are mean errors in input pixels.

| Decoder | Clean map | Noisy map |
|---|---|---|
| Brightest cell | 1.53 | 2.05 |
| Quarter shift | 0.77 | 1.31 |
| Parabola (DARK, without smoothing) | 0.00 | 1.05 |
| Soft-argmax | 0.17 | 0.90 |

The parabola is best on clean maps and loses its lead with noise, because it looks at only nine cells.

A second source of error is easy to overlook: the coordinates themselves. If the target blob is centred on the rounded position, if one program puts pixel centres at 0 and another at 0.5, or if a mirrored image is not shifted back by the right amount, then all keypoints are off by a constant. The keyword is *unbiased data processing* (Huang et al., 2020).

```python
def heatmap(mu, H=64, Wd=48, sigma=2.0):
    ys, xs = np.mgrid[0:H, 0:Wd]; return np.exp(-((xs - mu[0]) ** 2 + (ys - mu[1]) ** 2) / (2 * sigma ** 2))
def decode(hm, method):
    y, x = np.unravel_index(np.argmax(hm), hm.shape)
    if method == "argmax": return np.array([x, y], float)
    if method == "quarter":
        dx = 0.25 * np.sign(hm[y, x + 1] - hm[y, x - 1]); dy = 0.25 * np.sign(hm[y + 1, x] - hm[y - 1, x]); return np.array([x + dx, y + dy])
    if method == "DARK":
        L = np.log(np.maximum(hm, 1e-10))
        g = np.array([(L[y, x + 1] - L[y, x - 1]) / 2, (L[y + 1, x] - L[y - 1, x]) / 2])
        Hs = np.array([[L[y, x + 1] - 2 * L[y, x] + L[y, x - 1], (L[y + 1, x + 1] - L[y + 1, x - 1] - L[y - 1, x + 1] + L[y - 1, x - 1]) / 4],
                       [0, L[y + 1, x] - 2 * L[y, x] + L[y - 1, x]]]); Hs[1, 0] = Hs[0, 1]
        return np.array([x, y]) - np.linalg.solve(Hs, g)
    if method == "soft-argmax":
        p = np.exp(20 * hm); p /= p.sum(); ys, xs = np.mgrid[0:hm.shape[0], 0:hm.shape[1]]
        return np.array([(p * xs).sum(), (p * ys).sum()])
rd = np.random.default_rng(1544); stride = 4
for noise in (0.0, 0.05):
    errs = {m: [] for m in ("argmax", "quarter", "DARK", "soft-argmax")}
    for _ in range(400):
        mu = rd.uniform([10, 10], [20, 54])                                # true location (heatmap cells), left part of the map
        hm = heatmap(mu) + noise * rd.normal(size=(64, 48))
        for m in errs: errs[m].append(np.linalg.norm(decode(hm, m) - mu) * stride)
    print("heatmap noise %.2f: mean error in input pixels (stride 4): " % noise + ", ".join("%s %.2f" % (m, np.mean(v)) for m, v in errs.items()))
```

### Is the keypoint good enough? OKS

An error of 10 pixels is large for an eye in a small figure and small for a hip in a large one. **Object keypoint similarity** (OKS), the measure of the COCO benchmark, takes both into account. For each labelled keypoint $i$ with error $d_i$ it computes a value between 0 and 1, and then takes the average:

```math
\mathrm{OKS}=\frac{1}{n}\sum_{i=1}^{n}\exp\left(-\frac{d_i^2}{2A\,k_i^2}\right).
```

$A$ is the area of the person in the image, in square pixels, and $n$ is the number of labelled keypoints. The constant $k_i$ says how precisely people agree on this keypoint. It is twice the standard deviation measured between annotators, relative to $\sqrt A$. For an eye it is 0.050, for a wrist 0.124, for a hip 0.214.

*By hand.* A person covers $A=10{,}000$ square pixels, and three keypoints are each wrong by 10 pixels. The hip gets $\exp(-100/(20{,}000\cdot0.0458))=0.90$, the wrist 0.72 and the eye 0.14. The OKS is 0.58.

OKS now plays the role that box overlap plays in object detection (Chapter 50). A predicted person counts as correct if the OKS is above a threshold. The reported **average precision** is the mean over the thresholds $0.50, 0.55,\ldots,0.95$. Our person counts at 0.50 and 0.55 and not above.

### Many people in one picture

With several people, each joint must also be given to the right person.

**Top-down** methods first detect the people as boxes and then estimate one pose per box. This is accurate, since every person is seen at a good size. The cost grows with the number of people, and a person whom the detector misses is lost. If a detector takes 10 ms and a pose takes 4 ms, three people cost 22 ms and thirty cost 130 ms.

**Bottom-up** methods find all joints of all people at once and group them afterwards. The cost hardly depends on the crowd. The question is which elbow belongs to which shoulder. OpenPose (Cao et al., 2017) answers it with **part affinity fields**. For each kind of limb, the network also predicts a small arrow at every pixel. On a limb, the arrow has length one and points along it. Elsewhere it is zero. To test a pair, walk along the straight line from shoulder $a$ to elbow $b$ and average how well the arrows $v$ agree with the direction of the line:

```math
\text{score}(a,b)=\frac1n\sum_{k=1}^{n}v(p_k)^\top\frac{b-a}{\lVert b-a\rVert}.
```

A true pair gives values near 1. For a line that crosses from one person to another, most samples lie on the background, and the score is near 0. The pairs are then chosen with a matching, as in the next section.

**One-stage** methods predict a box together with its keypoints in one pass. Real-time systems often use them. What fails in all three families is similar: hidden joints, motion blur, unusual poses and dense crowds. Training images in which body parts are covered, blurred or pasted together on purpose help with all four.

*Whole-body* estimation adds feet, face and hands, 133 points in COCO-WholeBody. A hand often covers only 20 pixels of the image, so good systems cut it out and look at it again in higher resolution. Large backbones pretrained on images of people, such as Sapiens (Khirodkar et al., 2024), have become a strong starting point.

## Following people through a video

### Prediction, matching, bookkeeping

To smooth a person's motion, or to fit one body shape to a whole video, we must know which pose in the next picture belongs to the same person. The standard answer is **tracking by detection**, with four steps per frame. Chapter 50 introduces it for boxes.

*Predict.* Each known person has a **track** with a position and a velocity. A Kalman filter (Chapter 155) says where the person should be now. *Compare.* We compute a cost for every pair of a track and a new detection. It can be a distance, one minus the box overlap, or the difference between two descriptions of appearance. *Assign.* We choose pairs so that each track and each detection is used at most once, and reject pairs whose cost is too high (*gating*). *Update.* Matched tracks move to their detection. Unmatched detections start new tracks. A track without a match is kept alive for some time, say 15 frames, and then deleted.

*Assignment by hand.* Track A has costs 1 and 2 to the detections 1 and 2. Track B has costs 2 and 10. A **greedy** method takes the cheapest pair first: A with 1. Then B must take 2, and the total is 11. The best choice is A with 2 and B with 1, total 4. The **Hungarian algorithm** always finds the assignment with the smallest total, in a time that grows with the cube of the number of people.

**Appearance.** A **re-identification** network turns the picture of a person into a vector such that pictures of the same person give similar vectors. It helps after someone was hidden for long, when the predicted position is worthless. It does not help with a team in equal shirts.

**Do not throw away weak detections.** Detectors attach a score to each box, and people used to keep only the good ones. But a person who is half hidden behind another gets a *low* score. **ByteTrack** (Zhang et al., 2022) matches in two rounds. In the first round, the strong detections are matched. In the second, the tracks that are still without a match are compared with the weak detections. Only strong detections may start new tracks. The idea is that a weak detection in exactly the place where a person was expected is probably that person, and a weak detection elsewhere is probably nothing.

### Three measures, by hand

One person is visible for 100 frames, and the tracker finds this person in each of them. But after frame 60 it gives a new number: identity 1 for 60 frames, identity 2 for 40.

**MOTA** counts mistakes. With misses FN, false alarms FP and identity switches IDSW, divided by the number of true positions GT:

```math
\mathrm{MOTA}=1-\frac{\mathrm{FN}+\mathrm{FP}+\mathrm{IDSW}}{\mathrm{GT}}=1-\frac{0+0+1}{100}=0.99 .
```

This looks almost perfect. MOTA mainly measures detection.

**IDF1** asks for how long the identity was right. Each true person is paired with *one* predicted identity over the whole video, in the best possible way. Here this is identity 1, right for 60 frames. The other 40 positions are both wrongly numbered and missing under the right number:

```math
\mathrm{IDF1}=\frac{2\,\mathrm{IDTP}}{2\,\mathrm{IDTP}+\mathrm{IDFP}+\mathrm{IDFN}}=\frac{120}{120+40+40}=0.60 .
```

**HOTA** (Luiten et al., 2021) computes one score for detection and one for association, and takes the square root of their product. The detection score DetA is 1 here. For the association, look at each correctly found position and ask: over the whole video, what share do its predicted identity and its true person have in common? For the first 60 frames this is $60/100$, for the other 40 it is $40/100$. The average is $0.6\cdot0.6+0.4\cdot0.4=0.52$, and $\mathrm{HOTA}=\sqrt{1\cdot0.52}=0.72$. The full measure also averages over thresholds for how exact a position must be.

### Laboratory: what helps a tracker?

Eight simulated people move for 200 frames, once in a large area and once in a small one. One quarter of the detections have a low score, 5% are missing, and there is some clutter. The table shows averages over five scenes.

| Scene | Method | MOTA | IDF1 | Switches | Misses |
|---|---|---|---|---|---|
| Sparse | greedy | 0.717 | 0.752 | 7.2 | 446 |
| Sparse | Hungarian | 0.717 | 0.749 | 6.2 | 446 |
| Sparse | Hungarian, two rounds | 0.941 | 0.886 | 6.2 | 88 |
| Crowded | greedy | 0.698 | 0.724 | 14.8 | 468 |
| Crowded | Hungarian | 0.698 | 0.727 | 15.0 | 468 |
| Crowded | Hungarian, two rounds | 0.937 | 0.905 | 10.8 | 88 |

Greedy and Hungarian matching hardly differ, since the predictions are good compared with the distance between people. The second round changes much more, because the missing evidence was there all the time. With one round, a crowd doubles the number of switches. This is a simulation in which low scores mean "hidden" by construction, so the size of the gain says nothing about a real video. In the authors' follow-up paper, adding the second round to a simple tracker raised MOTA from 74.6 to 76.6 and IDF1 from 76.9 to 79.3 on MOT17, and reduced the switches from 291 to 159 ([ByteTrackV2](https://arxiv.org/pdf/2303.15334)).

```python
from scipy.optimize import linear_sum_assignment
def make_scene(rt, n_p, n_frames, area):
    start = rt.uniform(0, area, (n_p, 2)); vel = rt.normal(0, 0.08, (n_p, 2))
    gt = np.array([[start[i] + vel[i] * t + 0.6 * np.array([math.sin(t / 20 + i), math.cos(t / 25 + 2 * i)])
                    for i in range(n_p)] for t in range(n_frames)])
    dets = []
    for t in range(n_frames):
        frame = []
        for i in range(n_p):
            if rt.random() < 0.05: continue                                           # missed entirely
            conf = rt.uniform(0.6, 1.0) if rt.random() > 0.25 else rt.uniform(0.15, 0.45)   # partly occluded: low score
            frame.append((gt[t, i] + rt.normal(0, 0.15, 2), conf, i))
        for _ in range(rt.poisson(0.5)): frame.append((rt.uniform(0, area, 2), rt.uniform(0.15, 0.45), -1))   # clutter
        dets.append(frame)
    return gt, dets
def associate(C, method, gate):
    if C.size == 0: return []
    if method == "hungarian":
        r_, c_ = linear_sum_assignment(C); return [(r, c) for r, c in zip(r_, c_) if C[r, c] < gate]
    pairs, used_r, used_c = [], set(), set()
    for r, c in sorted(np.ndindex(C.shape), key=lambda rc_: C[rc_]):          # greedy: closest pair first
        if r not in used_r and c not in used_c and C[r, c] < gate: pairs.append((r, c)); used_r.add(r); used_c.add(c)
    return pairs
def track(dets, method, second_stage, gate=1.0, max_miss=15):
    tracks, out, next_id = {}, [], 0
    for t, frame in enumerate(dets):
        ids = list(tracks); pred = np.array([tracks[k]["x"] + tracks[k]["v"] for k in ids]).reshape(-1, 2)
        high = [d for d in frame if d[1] >= 0.5]; low = [d for d in frame if d[1] < 0.5]
        free = list(range(len(ids))); matched = {}; unmatched_high = list(range(len(high)))
        for si, pool in enumerate([high, low] if second_stage else [high]):
            if not free or not pool: continue
            C = np.array([[np.linalg.norm(pred[i] - d[0]) for d in pool] for i in free])
            for r, c in associate(C, method, gate):
                matched[ids[free[r]]] = pool[c]
                if si == 0: unmatched_high.remove(c)
            free = [i for i in free if ids[i] not in matched]
        for k, d in matched.items():
            tracks[k]["v"] = 0.7 * tracks[k]["v"] + 0.3 * (d[0] - tracks[k]["x"]); tracks[k]["x"] = d[0]; tracks[k]["miss"] = 0
            out.append((t, k, d[2]))
        for i in free:
            k = ids[i]; tracks[k]["x"] = pred[i]; tracks[k]["miss"] += 1
            if tracks[k]["miss"] > max_miss: del tracks[k]
        for c in unmatched_high:                                                       # only confident detections start tracks
            tracks[next_id] = {"x": high[c][0], "v": np.zeros(2), "miss": 0}; out.append((t, next_id, high[c][2])); next_id += 1
    return out
def mot_metrics(out, n_p, n_frames):
    n_gt = n_p * n_frames
    tp = [(t, k, g) for t, k, g in out if g >= 0]; fp = len(out) - len(tp)
    fn = n_gt - len({(t, g) for t, k, g in tp})
    last, idsw = {}, 0
    for t, k, g in sorted(tp):
        if g in last and last[g] != k: idsw += 1
        last[g] = k
    ids = sorted({k for _, k, _ in out}); M = np.zeros((len(ids), n_p))
    for t, k, g in tp: M[ids.index(k), g] += 1
    r_, c_ = linear_sum_assignment(-M)                                           # best identity mapping, for IDF1
    return 1 - (fn + fp + idsw) / n_gt, 2 * M[r_, c_].sum() / (len(out) + n_gt), idsw, fn, fp
rt = np.random.default_rng(1545)
for area, label in ((20.0, "sparse"), (6.0, "crowded")):
    agg = {}
    for rep in range(5):
        gt, dets = make_scene(rt, 8, 200, area)
        for name, meth, ss in (("greedy", "greedy", False), ("Hungarian", "hungarian", False), ("Hungarian + low-score stage", "hungarian", True)):
            agg.setdefault(name, []).append(mot_metrics(track(dets, meth, ss), 8, 200))
    for name, v in agg.items():
        v = np.array(v).mean(0)
        print("%-7s %-28s MOTA %.3f, IDF1 %.3f, ID switches %5.1f, misses %5.0f, false positives %4.1f" % ((label, name) + tuple(v)))
```

### Tracking any point

Keypoint detectors know the joints they were trained on. What if we want to follow a button on a shirt, or a scratch on a tool? **Tracking any point** takes a video and one marked position in one frame, and returns the position in every other frame, together with a statement whether the point is visible.

Optical flow (Chapter 50) gives the motion between two neighbouring pictures. Adding up these steps has two faults. Small errors accumulate, and once the point is hidden, the chain follows whatever covers it. Point trackers therefore look at many frames at once. They compare a description of the marked point with all places near the current guess in each frame, and a network improves the whole path in several rounds. A path that is visible before and after a gap can so be completed across it. **CoTracker** ([Karaev et al., 2023](https://arxiv.org/abs/2307.07635)) tracks many points together, because points on the same object move alike. The benchmark **TAP-Vid** ([Doersch et al., 2022](https://arxiv.org/abs/2211.03726)) reports the share of visible points within 1, 2, 4, 8 and 16 pixels at a resolution of 256 by 256, averaged over the five thresholds. A path with errors of 0.5, 3 and 20 pixels in three frames is right at the threshold of 1 pixel in 1/3 of the frames, at 2 in 1/3, and at 4, 8 and 16 in 2/3 each, so it scores $(1/3+1/3+2/3+2/3+2/3)/5=0.53$.

## From two dimensions to three

### What one picture cannot tell

Hold a pencil at arm's length and tilt its tip towards you. Then tilt it away by the same amount. With one eye, the two look almost the same. This is the basic problem of 3D pose from one image.

*In numbers.* A forearm of 0.25 m points along $(0.12,0.16,0.15)$ from the elbow, where the third number is the depth. Its length is right: $0.0144+0.0256+0.0225=0.0625=0.25^2$. Now change the sign of the depth. The length is the same. If the camera is far away, the picture is the same too. But the wrist is 30 cm away from where it was.

Every bone has these two choices, and the choices are independent. A skeleton with $B$ bones therefore has $2^B$ poses with the same picture and the same bone lengths. For 16 bones that is 65,536. In the laboratory, random flips move the joints by 188 mm on average.

A real camera has **perspective**: near things look larger. Does this settle the question? Only barely. Let the elbow lie on the optical axis at 5 m and let the focal length be 1,000 pixels. The horizontal position of the wrist is $1000\cdot0.12/5.15=23.3$ pixels if it is further away and $1000\cdot0.12/4.85=24.7$ if it is closer. The difference of 1.4 pixels is no larger than the error of the keypoint detector. For whole flipped skeletons, the laboratory finds a median of 7.0 pixels for the *worst* joint.

So the picture must be combined with other knowledge: knees do not bend forward, some poses are common and others are not, the motion before and after must fit, and shading or an arm that covers the body shows what is in front.

```python
rf = np.random.default_rng(1546)
parents17 = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 9, 8, 11, 12, 8, 14, 15]
bones = rf.normal(size=(17, 3)); bones /= np.linalg.norm(bones, axis=1, keepdims=True); bones *= 0.25; bones[0] = 0
def assemble(b):
    X = np.zeros((17, 3))
    for j in range(1, 17): X[j] = X[parents17[j]] + b[j]
    return X
X0 = assemble(bones) + np.array([0, 0, 5.0])
flip_err, persp = [], []
proj = lambda X: 1000 * X[:, :2] / X[:, 2:]                                    # perspective, focal 1000 px
for _ in range(2000):
    s = rf.random(17) < 0.5; b2 = bones.copy(); b2[s, 2] *= -1
    X2 = assemble(b2) + np.array([0, 0, 5.0]); X2 += np.array([0, 0, X0[:, 2].mean() - X2[:, 2].mean()])  # same mean depth
    flip_err.append(1000 * np.linalg.norm(X2 - X0, axis=1).mean())
    persp.append(np.abs(proj(X2) - proj(X0)).max())
print("16 bones: 2^16 = %d poses with identical orthographic projection and bone lengths" % 2 ** 16)
print("random flips: mean MPJPE between flipped and true pose %.0f mm; perspective reprojection difference at 5 m: median %.1f px, max %.1f px"
      % (np.mean(flip_err), np.median(persp), np.max(persp)))
print("  (the person is about %.0f px tall at 5 m)" % (1000 * 1.7 / 5.0))
```

### Lifting: from 2D joints to 3D joints

The simplest method feeds the detected 2D joints to a network and asks for 3D joints. Martinez et al. (2017) showed that a small fully connected network does this surprisingly well when the 2D joints are good. Later networks take many frames: VideoPose3D (Pavllo et al., 2019) uses temporal convolutions over up to 243 frames, and MotionBERT (Zhu et al., 2023) a transformer that is first trained to repair damaged 2D sequences.

Lifting is cheap, it does not care about clothes and lighting, and it can be trained on motion capture without any images: take a 3D pose, project it with a virtual camera, and learn the way back. Its limit is what it never sees. The image shows which arm is in front, but the list of 2D joints does not.

A plain squared error brings back the problem of the average. If a leg may point forward or backward, the average leg is short and lies in the image plane. Methods that output *several* poses, or a distribution, avoid this and let a later step decide.

### Fitting a body model to a picture

With a body model, we can turn the task around. Choose pose, shape and camera so that the *projected* model agrees with the image. This is **SMPLify** (Bogo et al., 2016). It minimises

```math
E=\underbrace{\sum_jc_j\,\rho\left(\Pi(J_j(\theta,\beta)+t)-x_j\right)}_{\text{fit the picture}}+\underbrace{\lambda_\theta E_\theta(\theta)+\lambda_aE_a(\theta)+\lambda_\beta\lVert\beta\rVert^2+\lambda_{s}E_{s}(\theta,\beta)}_{\text{look like a human}} .
```

Read it from left to right. The model places joint $j$ at $J_j(\theta,\beta)$. We shift the body by $t$ in front of the camera, project it with $\Pi$, and compare with the detected keypoint $x_j$. The confidence $c_j$ of the detector gives uncertain joints less weight. The function $\rho$ is a **robust** penalty: $\rho(e)=\Vert e\Vert^2/(\Vert e\Vert^2+\sigma^2)$ behaves like a square for small errors and never exceeds 1, so one wrong keypoint cannot tear the body apart. (The constant $\sigma$ says from where on an error is suspicious.)

The other terms are the **priors**. $E_\theta$ is large for unusual poses. $E_a$ punishes knees and elbows that bend the wrong way. $\Vert\beta\Vert^2$ keeps the shape near the average. $E_s$ punishes body parts that pass through each other. The factors $\lambda$ set the balance.

The problem has many local minima. So one first finds the camera and the torso, then releases all joints, starts with strong priors and weakens them, and tries several initial orientations.

### Laboratory: fitting in miniature

The smallest case that shows the difficulty is an arm with two bones, 0.30 and 0.25 m long, 3 m in front of a camera. Both bones point towards the camera. The input is two keypoints with 2 pixels of noise. We start from four guesses, one for each combination of "towards" and "away", once without and once with a prior that expects arms to point forwards a little.

| Start (upper arm, forearm) | No prior: objective | No prior: 3D error | Prior: objective | Prior: 3D error |
|---|---|---|---|---|
| towards, towards | 0.00 | 17 mm | 0.52 | 17 mm |
| towards, away | 0.00 | 99 mm | 2.20 | 97 mm |
| away, towards | 0.00 | 341 mm | 3.10 | 324 mm |
| away, away | 0.00 | 341 mm | 3.10 | 324 mm |

Without the prior, every solution fits the picture perfectly, and nothing in the objective says that the last one is wrong by 34 cm. With the prior, the right one has the lowest value. But each start still ends in its own minimum. (The last two starts end in the same one.) So we need both: a prior to *rank* the solutions, and several starts to *find* them. And if the person does something unusual, the prior will choose the usual pose, and will be wrong.

```python
import math, numpy as np
from scipy.optimize import least_squares

def fitting_in_miniature():
    # an arm of two bones (0.30 m and 0.25 m); the shoulder is 3 m in front of the camera
    lengths, shoulder, focal = (0.30, 0.25), np.array([0.0, 0.0, 3.0]), 1000.0
    def arm(q):                                   # per bone: angle in the image plane, angle towards the camera
        X, out = shoulder, [shoulder]
        for i, l in enumerate(lengths):
            a, b = q[2 * i], q[2 * i + 1]
            X = X + l * np.array([math.cos(a) * math.cos(b), math.sin(a) * math.cos(b), -math.sin(b)]); out.append(X)
        return np.array(out)
    pixels = lambda q: focal * arm(q)[:, :2] / arm(q)[:, 2:]
    q_true = np.array([0.2, 0.6, 0.9, 0.5])       # both bones point towards the camera
    g = np.random.default_rng(1551); seen = pixels(q_true) + g.normal(0, 2.0, (3, 2))
    prior_mean, prior_sd = np.array([0.0, 0.4, 0.0, 0.4]), np.array([2.0, 0.5, 2.0, 0.5])
    def fit(start, weight):
        res = lambda q: np.r_[(pixels(q) - seen)[1:].ravel() / 2.0, weight * (q - prior_mean) / prior_sd]
        s = least_squares(res, start); r = res(s.x)
        return s.x, np.sqrt(np.mean((pixels(s.x) - seen)[1:] ** 2)), 1000 * np.linalg.norm(arm(s.x) - arm(q_true), axis=1)[1:].mean(), r @ r
    for weight in (0.0, 1.0):
        print("prior weight %.0f" % weight)
        for s1 in (1, -1):
            for s2 in (1, -1):
                q, px, mm, cost = fit(np.array([0.0, 0.5 * s1, 0.5, 0.5 * s2]), weight)
                print("  start %+d%+d: depth angles %+.2f %+.2f, pixel error %.2f, 3D error %4.0f mm, objective %.2f" % (s1, s2, q[1], q[3], px, mm, cost))
fitting_in_miniature()
```

### Regression, and the two together

A network can predict $\theta$, $\beta$ and a camera directly from the image. Its loss uses whatever labels a picture has. With complete labels, it adds the errors of the rotation matrices, of the shape numbers, of the 3D joints and of the projected joints. A picture from the internet has only 2D keypoints, so only the last term is active. **HMR** (Kanazawa et al., 2018) was trained mainly with 2D keypoints. Because of the ambiguity this would allow monsters that project correctly. So a second network, a discriminator as in Chapter 23, learned to tell predicted bodies from real motion capture, and punished the unnatural ones.

Regression takes milliseconds and rarely fails badly, but the result is often a few pixels off. Fitting takes seconds and follows the pixels closely, but can end in a wrong minimum. The two complete each other. **SPIN** (Kolotouros et al., 2019) starts the fit from the network's guess and uses the result as the label for the next training step. Better guesses give better fits, and better fits give better labels. HMR 2.0 (Goel et al., 2023) follows the same idea with a large transformer and much more data.

Two other kinds of evidence are used. **DensePose** predicts for each pixel of the person which point of the body surface it shows, which gives thousands of correspondences instead of 17. A **silhouette** says where the body ends. To use it, one must compare the outline of the projected mesh with the outline in the image and know how to change the pose. An ordinary renderer gives no useful derivative, because a pixel is inside or outside. A **differentiable renderer** makes the edge soft: a pixel near the outline gets a value between 0 and 1 that depends on the distance to it. Silhouettes help with body shape, but with loose clothes they measure the coat and not the body.

### The camera that hides in a regressor

A regressor usually sees a square cut out around the person. What camera does it assume? Let a body stand at the depth $t_z$, and let a point on it have the depth $t_z+z$, where $z$ is at most some decimetres. The exact projection is $x=fX/(t_z+z)$. If the body is far away, we may drop $z$:

```math
x\approx\frac{f}{t_z}X .
```

All points are now scaled by the same number. This is the **weak-perspective camera**. In a crop of $b$ pixels whose coordinates run from $-1$ to 1, one unit is $b/2$ pixels. So the network predicts a scale $s=2f/(b\thinspace t_z)$ and two shifts. From $s$ we get back the depth:

```math
t_z=\frac{2f}{b\,s}.
```

*By hand.* With $b=224$, $s=0.9$ and the focal length of 5,000 pixels that HMR assumed, the person is 49.6 m away. With a more realistic 1,000 pixels for the same crop, the distance is 9.9 m. The network cannot tell which is right. For the picture it does not matter; for a robot it does. Three errors follow.

**The crop hides where the person stands in the image.** A person at the right edge is seen from the side, even if they face straight ahead. At 300 pixels from the centre and $f=1{,}000$, the line of sight is turned by $\arctan0.3=16.7$°, at 600 pixels by 31.0°. A network that sees only the crop blames this on the body and predicts a wrong orientation by the same angle. **CLIFF** (Li et al., 2022) also tells the network where the crop was, and computes the loss in the full image.

**A close body is not flat.** In the laboratory a body with a depth of 0.50 m is projected with the exact and the simplified camera. The largest difference is 36.9 pixels at 2 m, 5.8 at 5 m and 1.4 at 10 m. In a selfie, the network bends the pose to explain what is really perspective.

**The focal length is unknown.** A wrong value turns into a wrong distance, or into a wrong body size. CameraHMR (Patel and Black, 2025) first estimates the field of view with a separate network.

```python
f_px = 1000.0
for off in (0, 300, 600):
    print("person %3d px from image centre, crop treated as centred: global orientation error %.1f deg" % (off, math.degrees(math.atan(off / f_px))))
rg_cam = np.random.default_rng(1550)
body = rg_cam.normal(size=(17, 3)) * np.array([0.2, 0.5, 0.15])
for dist in (2.0, 5.0, 10.0):
    X = body + np.array([0, 0, dist]); x_p = f_px * X[:, :2] / X[:, 2:]
    s = f_px / X[:, 2].mean(); x_w = s * X[:, :2]                               # weak perspective at the mean depth
    print("distance %4.1f m: weak-perspective reprojection error max %.1f px (body depth extent %.2f m)" % (dist, np.abs(x_p - x_w).max(), np.ptp(X[:, 2])))
```

### Where the training data come from

3D labels need a studio, and studios look alike. So training mixes three sources. **Motion capture** is accurate and shows few people and places. **Synthetic images** are rendered from body models with simulated clothes. All labels are exact, including the camera, but the pictures look slightly artificial. The authors of BEDLAM (Black et al., 2023) report that training on synthetic images alone reaches or beats training on real ones on standard tests. **Pseudo-labels** are fits to pictures from the internet. They are diverse, and sometimes wrong.

Wrong labels are handled in four ways. *Filter*: drop fits with a large pixel error, an unlikely pose or parts that pass through each other. *Weight*: let uncertain labels count less. *Repeat*: fit again with the improved network as the start. *Limit*: use a robust loss, so that no single label dominates. The danger of repeating is that the network confirms its own habits. If the fit always chooses the bent leg when a leg points at the camera, the network learns this with great confidence, and so do its labels.

## A stable path through time

### Smoothing costs delay

If each picture is treated alone, the skeleton trembles. The easy cure is an average with the past. The **exponential moving average** takes a share $\alpha$ of the new value and keeps the rest of the old one, $y_t=\alpha x_t+(1-\alpha)y_{t-1}$. With $\alpha=0.2$ the noise is much smaller. But when a hand jumps by 30 cm, the output has covered only 20% after the first picture, 36% after the second, and reaches 90% after ten steps, a third of a second at 30 pictures per second. The first laboratory measures the exchange: from $\alpha=1$ to 0.5 to 0.2, the trembling falls from 16.5 to 6.1 to 2.1 m/s², and the delay rises from 0 to 100 to 333 ms.

The **One-Euro filter** ([Casiez et al., 2012](https://doi.org/10.1145/2207676.2208639)) uses an observation about people. Trembling is disturbing when the hand is still. Delay is disturbing when the hand moves. So it smooths strongly at low speed and weakly at high speed. The strength is given as a **cutoff frequency** $f_c$: changes slower than this pass, faster ones are damped. It rises with the speed $v$,

```math
f_c=f_{\min}+\beta\,|v|,\qquad \alpha=\frac{1}{1+r/(2\pi f_c)},
```

where $r$ is the number of pictures per second. (The second formula is the usual translation of a cutoff into a share: the averaging time is $1/(2\pi f_c)$, and $\alpha$ is one picture's duration divided by the sum of this duration and the averaging time.) The speed is estimated from the smoothed signal itself.

*By hand* with $r=30$, $f_{\min}=1$ Hz and $\beta=10$ per metre: at rest, $\alpha=1/(1+30/6.28)=0.17$. At 1 m/s the cutoff is 11 Hz, and $\alpha=1/(1+30/69.1)=0.70$.

A hand is still, moves by 30 cm in 0.3 s, and is still again. The measurements have 10 mm of noise.

| Method | Error while still | Trembling while still | Largest error while moving |
|---|---|---|---|
| No filter | 11.3 mm | 20.8 m/s² | 21 mm |
| Exponential, $\alpha=0.17$ | 3.2 mm | 2.2 m/s² | 134 mm |
| Exponential, $\alpha=0.5$ | 6.4 mm | 7.8 m/s² | 46 mm |
| One-Euro | 4.7 mm | 3.5 m/s² | 31 mm |
| Offline, nine pictures | 5.3 mm | 3.3 m/s² | 18 mm |

The One-Euro filter is not free either: noise looks like a small speed, so it smooths a still hand a little less than it could. The last row is allowed to use four *future* pictures. It fits a parabola to nine neighbouring values and has almost no delay. If the video is recorded, always look at the future too.

```python
t = np.arange(0, 4, 1 / 30); truth = np.where(t < 2, 0.0, 0.3)             # a 30 cm step at t = 2 s
noisy = truth + rng.normal(0, 0.01, t.size)
def ema(x, a):
    y = np.zeros_like(x); y[0] = x[0]
    for i in range(1, x.size): y[i] = a * x[i] + (1 - a) * y[i - 1]
    return y
for a in (1.0, 0.5, 0.2):
    y = ema(noisy, a)
    jitter = np.abs(np.diff(y[:55], 2)).mean() * 30 ** 2                 # mean |acceleration| while static, m/s^2
    lag = (np.argmax(y > 0.27) - np.argmax(truth > 0.27)) / 30             # time to reach 90% of the step
    print("EMA alpha %.1f: static jitter %.2f m/s^2, lag to 90%% of step %.0f ms" % (a, jitter, 1000 * lag))
```

```python
def one_euro(x, rate, fc_min=1.0, beta=0.0, fc_d=1.0):
    alpha = lambda fc: 1 / (1 + rate / (2 * math.pi * fc))
    y, dy, out = x[0], 0.0, [x[0]]
    for xi in x[1:]:
        dy += alpha(fc_d) * ((xi - y) * rate - dy)            # smoothed speed
        y += alpha(fc_min + beta * abs(dy)) * (xi - y)        # faster motion, higher cutoff, less smoothing
        out.append(y)
    return np.array(out)
def smoothing_lab():
    rate, g = 30, np.random.default_rng(1552); time = np.arange(0, 6, 1 / rate)
    truth_ = 0.3 * np.clip((time - 3) / 0.3, 0, 1)           # still, then 30 cm in 0.3 s, then still
    x = truth_ + g.normal(0, 0.01, time.size)
    def exp_avg(a):
        y = [x[0]]
        for xi in x[1:]: y.append(y[-1] + a * (xi - y[-1]))
        return np.array(y)
    from scipy.signal import savgol_filter
    rows = {"no filter": x, "exponential, alpha 0.17": exp_avg(1 / (1 + rate / (2 * math.pi * 1.0))), "exponential, alpha 0.5": exp_avg(0.5),
            "One-Euro, beta 10": one_euro(x, rate, 1.0, 10.0), "offline, 9 frames": savgol_filter(x, 9, 2)}
    for name, y in rows.items():
        still = y[20:85]; move = slice(90, 105)
        print("%-24s error while still %.1f mm, jitter %5.2f m/s^2, largest error while moving %3.0f mm"
              % (name, 1000 * np.std(still), np.abs(np.diff(still, 2)).mean() * rate ** 2, 1000 * np.abs(y - truth_)[move].max()))
smoothing_lab()
```

*Likely follow-up: "Can I filter joint angles in the same way?"* Not number by number. Euler angles jump at 360°, and quaternions change their sign. Express the new rotation relative to the old one, take the small axis–angle vector, multiply it by $\alpha$ and apply it. That is slerp with $t=\alpha$. Networks that read many frames do the smoothing themselves: VIBE (Kocabas et al., 2020) uses a recurrent network and a discriminator for whole motions.

### Who moved, the person or the camera?

A friend films you while walking next to you. In the video you stay in the middle. Your legs move, but you never get anywhere. To recover the path in the room, called **world-grounded** motion, one needs the motion of the camera.

SLAM (Chapter 155) recovers the camera path from the background, but with one camera only up to an unknown scale: a small room filmed with small steps gives the same pictures as a large room with large steps. The person can supply the missing metre. We know how large people are. And there is a more precise source: **a foot on the ground does not move**.

Let $\hat c_t$ be the camera position from SLAM in its own units, $s$ the unknown number of metres per unit, and $p_t$ the vector from the camera to the foot, in metres and along the axes of the world. The foot is at $s\hat c_t+p_t$. While it stands, this must stay constant, so $s\Delta\hat c_t+\Delta p_t=0$, where $\Delta$ is the change from one picture to the next.

*By hand.* The camera moves 0.10 units forward, and in the same time the foot moves 0.25 m backward relative to the camera. Then $s=0.25/0.10=2.5$ m per unit.

Many noisy pictures give many such equations for one unknown. Least squares yields

```math
\hat s=-\frac{\sum_t\Delta\hat c_t\cdot\Delta p_t}{\sum_t\lVert\Delta\hat c_t\rVert^2}.
```

The laboratory recovers 2.510 from 176 pictures, for a true value of 2.5. The denominator shows when this fails. If the camera only turns, $\Delta\hat c_t=0$, and the feet say nothing about the scale.

A full system puts everything into one optimisation over the whole video. The unknowns are one shape, all poses, the path of the body, the camera path with its scale, and the height of the floor. The objective is a sum, and each term says one sentence. *The projected joints lie on the detected ones.* *The motion looks human.* *A foot that is probably on the ground does not move:* $`\sum p_{t,f}\Vert\dot X_{t,f}\Vert^2`$, with the contact probability $p_{t,f}$ and the velocity $\dot X_{t,f}$ of foot $f$. *No foot is below the floor.* *The camera moves smoothly.*

SLAHMR (Ye et al., 2023) optimises in this way. WHAM (Shin et al., 2024) trains a network that reads the 2D joints and the camera's turning speed, and corrects the path with contacts. TRAM (Wang et al., 2024) takes the scale from a network for metric depth. GVHMR (Shen et al., 2024) predicts each pose in axes given by gravity and the direction of view. Since "down" is measured anew in every picture, errors in the tilt cannot add up.

### How to measure a path

The error of a path depends on how it is laid over the truth before measuring. Say the estimate is right at the start and drifts away steadily, by 1 m at the end. Aligned at the *start*, the average error is 0.50 m. If the *whole* path may be shifted, half of the drift is hidden: the error is 0.5 m at both ends and zero in the middle, 0.25 m on average. Allowing a rotation as well can hide more.

Usual conventions cut the video into pieces of 100 frames. **W-MPJPE** aligns each piece by its first two frames, so the drift counts. **WA-MPJPE** aligns the whole piece. **RTE** is the error of the root path after alignment, as a percentage of the distance walked. In the laboratory, the same drifting path has an error of 850 mm in the first way and 484 mm in the second. A robot that replays the motion feels the first one.

```python
rh = np.random.default_rng(1547); T = 300; dt = 1 / 30
tt = np.arange(T) * dt
cam_true = np.stack([1.2 * tt, 0.3 * np.sin(tt), np.zeros(T)], 1)            # a following camera
s_true = 2.5; cam_slam = cam_true / s_true                                    # monocular SLAM: right shape, unknown scale
phase = (tt % 1.0) < 0.6                                                      # a foot planted 60% of each second
foot_world = np.zeros((T, 3)); xpos = 0.0
for i in range(1, T):
    xpos += 0.0 if phase[i] else 1.2 * dt / 0.4; foot_world[i] = [xpos, 0.2, 0]
foot_cam = foot_world - cam_true + rh.normal(0, 0.01, (T, 3))                 # foot relative to camera, metric from body size
idx = np.where(phase[1:] & phase[:-1])[0] + 1
dc = cam_slam[idx] - cam_slam[idx - 1]; dp = foot_cam[idx] - foot_cam[idx - 1]
s_hat = -(dc * dp).sum() / (dc * dc).sum()                                    # contact: s*dc + dp = 0 in world
print("scale from foot contacts: estimated %.3f (true %.1f) from %d contact frames" % (s_hat, s_true, len(idx)))
def align_rigid(P, G):
    mp, mg = P.mean(0), G.mean(0); U, _, Vt = np.linalg.svd((P - mp).T @ (G - mg))
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt)); Rm = (U @ D @ Vt).T
    return (P - mp) @ Rm.T + mg
drift = np.stack([0.002 * np.arange(T) ** 1.2, np.zeros(T), np.zeros(T)], 1)  # an estimate drifting over time
traj_pred = foot_world + drift + rh.normal(0, 0.02, (T, 3)); traj_gt = foot_world
w_err = 1000 * np.linalg.norm((traj_pred - traj_pred[0] + traj_gt[0]) - traj_gt, axis=1).mean()   # aligned at the first frame
wa_err = 1000 * np.linalg.norm(align_rigid(traj_pred, traj_gt) - traj_gt, axis=1).mean()          # aligned over the sequence
rte = np.linalg.norm(align_rigid(traj_pred, traj_gt)[-1] - traj_gt[-1]) / np.linalg.norm(traj_gt[-1] - traj_gt[0])
print("drifting trajectory: first-frame-aligned error %.0f mm, whole-sequence-aligned error %.0f mm, end-point error after alignment %.1f%% of distance"
      % (w_err, wa_err, 100 * rte))
```

## More cameras, and sensors on the body

### Several cameras

A second camera removes the ambiguity. Each camera says: the joint lies somewhere on this ray. Two rays from different places meet in one point. Chapter 51 derives the **triangulation**: a camera with the $3\times4$ matrix $P$ whose rows are $P_1,P_2,P_3$ maps the point $X$ (with a 1 appended) to $x=P_1X/P_3X$. Multiplying by the denominator gives an equation that is linear in $X$, $x\thinspace P_3X-P_1X=0$, and another one for $y$. All cameras together give a linear system, which the singular value decomposition solves. A few steps that minimise the pixel error improve the result.

How accurate is this? The depth error is about $Z^2\sigma/(fB)$ for the distance $Z$, the focal length $f$ and the **baseline** $B$, the distance between the cameras (Chapter 51). Here $\sigma$ is the error of the *difference* between the two image positions. Two independent errors of 2 pixels give $\sqrt{2^2+2^2}=2.83$ pixels. At 4 m, with $f=800$ and $B=0.9$ m, the depth error is $16\cdot2.83/(800\cdot0.9)=63$ mm. This is a standard deviation. The laboratory, which measures the mean distance in all three dimensions, finds 61.2 mm with two neighbouring cameras, 19.9 mm with four and 8.8 mm with eight, which also cover a wider angle.

```python
def project(P, X): x = P @ np.append(X, 1); return x[:2] / x[2]
def triangulate(Ps, xs):
    A = []
    for P, x in zip(Ps, xs): A += [x[0] * P[2] - P[0], x[1] * P[2] - P[1]]
    X = np.linalg.svd(np.array(A))[2][-1]; return X[:3] / X[3]
Kc = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1.0]])
def camera(yaw):
    Rc = rodrigues(np.array([0, yaw, 0])); C = Rc.T @ np.array([0, 0, -4.0])
    return Kc @ np.c_[Rc, -Rc @ C]
cams = [camera(y) for y in np.linspace(-0.8, 0.8, 8)]
X_true = np.array([0.2, -0.1, 0.3])
for nv in (2, 4, 8):
    errs = []
    for _ in range(300):
        xs = [project(P, X_true) + rng.normal(0, 2.0, 2) for P in cams[:nv]]
        errs.append(np.linalg.norm(triangulate(cams[:nv], xs) - X_true))
    print("%d views, 2 px noise: 3D error %.1f mm" % (nv, 1000 * np.mean(errs)))
```

The weak point is one bad view. If the wrist is hidden from one camera, its detector may put it on the wrong arm, with an error of 60 pixels. Ordinary least squares believes everyone equally. The cure is to multiply the equations of each camera by a weight. The laboratory has six cameras, one of them wrong: the error is 114.7 mm with equal weights and 11.5 mm if the bad camera has the weight 0.1. The weight enters the squared error as its square, so this camera counts as one hundredth of another. *Learnable triangulation* (Iskakov et al., 2019) lets a network predict these weights and trains it through the triangulation, so it learns to say "I cannot see this joint". Without learning, RANSAC (Chapter 51) does a similar job: triangulate from pairs of cameras, and keep the solution that most cameras support.

Another way is to combine *before* deciding. Each camera's image features are projected into a grid of small cubes in the room, the grids are added, and a 3D network finds the joints there (*volumetric triangulation*; VoxelPose, Tu et al., 2020, for several people). A joint that is unclear in each image may be clear in the sum. The price is memory: half the cube size means eight times as many cubes.

```python
def triangulate_w(Ps, xs, w):
    A = []
    for P, xx, wi in zip(Ps, xs, w): A += [xx[0] * P[2] - P[0], xx[1] * P[2] - P[1]]
    A = np.array(A); A /= np.linalg.norm(A, axis=1, keepdims=True)              # equalise row scales, then weight
    A *= np.repeat(w, 2)[:, None]
    Xh = np.linalg.svd(A)[2][-1]; return Xh[:3] / Xh[3]
cams6 = [camera(y) for y in np.linspace(-0.8, 0.8, 6)]; ri = np.random.default_rng(1548)
e_plain, e_w = [], []
for _ in range(300):
    xs = [project(P, X_true) + ri.normal(0, 2.0, 2) for P in cams6]; conf = np.ones(6)
    bad = ri.integers(6); xs[bad] = xs[bad] + ri.normal(0, 60, 2); conf[bad] = 0.1     # occluded view: wrong and low confidence
    e_plain.append(np.linalg.norm(triangulate_w(cams6, xs, np.ones(6)) - X_true)); e_w.append(np.linalg.norm(triangulate_w(cams6, xs, conf) - X_true))
print("6 views, one occluded (60 px error): DLT error %.1f mm, confidence-weighted %.1f mm" % (1000 * np.mean(e_plain), 1000 * np.mean(e_w)))
```

### Sensors on the body

An **inertial measurement unit** (IMU) measures its turning speed and its acceleration. After fusion (Chapter 155) it reports its orientation. No camera is needed, so it works outdoors, behind a wall and in the dark. A suit with a sensor on each body part gives the orientation of every bone directly.

People do not like to wear suits, so the interesting case is about six sensors: wrists, lower legs, head and pelvis. Then something is missing. A lower leg is vertical when a person stands and also when they sit on a chair. The pelvis is upright in both cases. At rest, the six readings are almost equal, and only the *memory* of the movement in between separates the two. The methods therefore learn from motion capture, from which sensor readings can be simulated: DIP (Huang et al., 2018), TransPose (Yi et al., 2021) and PIP (Yi et al., 2022), which adds physics.

Three errors are typical. The sensor is not aligned with the bone, which is calibrated with a known pose at the start and changes when a strap slips. Magnetic fields indoors disturb the compass. And the position drifts, because it comes from integrating twice. The foot on the ground helps here as well.

### Seen from the head

Glasses with cameras see the wearer's hands, sometimes the feet, and little else. The pose of the body is then guessed from the exact motion of the head, the visible hands and a motion prior. The legs are mostly invented. That may be good enough for an avatar and is not good enough for a medical measurement. Data sets such as Ego-Exo4D (Grauman et al., 2024) film the same person from outside to provide the truth.

## Losses, contact and physics

### The terms of a loss, and what each one catches

The same terms appear in training losses and in fitting. It helps to sort them by the mistake that each one catches.

**Data terms** catch a pose that does not fit the evidence: the distance between projected joints and detected keypoints, between 3D joints, between vertices, or between outlines. **Priors** catch poses and shapes that no human has. **Body terms** catch a body that changes: over a video, one person has one shape, and a forearm that is 24 cm long in one picture and 27 cm in the next is a mistake. The left and right limbs should be about equally long, and no joint should bend beyond its limit. **Time terms** punish large accelerations, because real joints do not tremble. **Contact terms** catch feet below the floor, and feet that slide.

A foot that slides while it should stand is called **foot skating**. To measure it, take the frames in which the foot is below a certain height, and add up how far it moves horizontally. In the laboratory a foot that should stand slides 11.3 cm. The human eye notices this at once, although the error per picture is only millimetres.

How do we know that a foot stands? Simple rules use its height and speed, and fail on stairs. Learned classifiers fail on unusual shoes and floors. Physics can check that the ground only pushes, but needs the body mass. Since each source can be wrong, a system should predict a *probability* of contact and use it as a weight. A hard rule with a wrong contact nails a moving foot to the floor.

The laboratory measures the sliding foot, and tests whether the centre of mass of a standing person is above the feet. It also compares two error measures for poses, which the section on evaluation explains.

```python
def procrustes_align(P, G):
    mp, mg = P.mean(0), G.mean(0); P0, G0 = P - mp, G - mg
    U, Sg, Vt = np.linalg.svd(P0.T @ G0)
    D = np.eye(3); D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    Rm = (U @ D @ Vt).T; s = np.trace(np.diag(Sg) @ D) / (P0 ** 2).sum()
    return s * P0 @ Rm.T + mg
gt = rng.normal(size=(17, 3)) * 0.3
pred = 1.1 * gt @ rodrigues(np.array([0, 0.4, 0])).T + np.array([0.05, 0, 0]) + rng.normal(0, 0.01, (17, 3))
mpjpe = 1000 * np.linalg.norm(pred - gt, axis=1).mean()
pa = 1000 * np.linalg.norm(procrustes_align(pred, gt) - gt, axis=1).mean()
print("MPJPE %.1f mm, PA-MPJPE %.1f mm (prediction rotated 23 deg, scaled 1.1, shifted 5 cm)" % (mpjpe, pa))

foot_h = np.r_[np.full(30, 0.02), np.linspace(0.02, 0.15, 10), np.full(20, 0.15)]
foot_x = np.r_[np.linspace(0, 0.06, 30), np.linspace(0.06, 0.3, 10), np.full(20, 0.3)]
contact = foot_h < 0.05
skate = np.abs(np.diff(foot_x))[contact[1:]].sum()
print("foot slides %.1f cm while in contact (should be ~0)" % (100 * skate))
def inside_support(com_xy, polygon):
    n = len(polygon); sign = None
    for i in range(n):
        a, b = polygon[i], polygon[(i + 1) % n]
        cross = (b[0] - a[0]) * (com_xy[1] - a[1]) - (b[1] - a[1]) * (com_xy[0] - a[0])
        if sign is None: sign = cross > 0
        elif (cross > 0) != sign: return False
    return True
feet = [np.array(p) for p in [(-0.1, -0.15), (0.15, -0.15), (0.15, 0.15), (-0.1, 0.15)]]
for com in ((0.02, 0.0), (0.25, 0.0)):
    print("CoM projection", com, "statically balanced:", inside_support(np.array(com), feet))
```

### Which forces would make this motion?

There is a stricter test for a motion. Ask which forces would be needed to produce it. This is **inverse dynamics**. If the answer is impossible for a human, the motion is wrong.

*One joint by hand.* A forearm with a hand has the mass $m=1.5$ kg, and its centre of mass is $r=0.15$ m from the elbow. To hold it horizontal, the elbow must balance the turning effect of the weight. The **torque** is force times lever arm: $mgr=1.5\cdot9.81\cdot0.15=2.21$ N m. Now the forearm is also accelerated upwards, with an angular acceleration of $\ddot q=10$ rad/s². How hard this is depends on the **moment of inertia**, which measures how much mass sits how far from the axis. About the centre of mass let it be $I_c=0.01$ kg m². About the elbow it is $I=I_c+mr^2=0.01+0.034=0.044$ kg m². The extra torque is $I\ddot q=0.44$ N m, and the total is 2.65 N m. A healthy elbow can deliver many times as much. If the calculation had given 500 N m, we would not believe the motion.

**A chain of limbs.** With several limbs, the acceleration of the hand depends on the shoulder, and the load on the shoulder depends on the hand. The **recursive Newton–Euler algorithm** (Featherstone, 2008) handles this by walking along the chain twice.

*Outwards: accelerations.* Start at the base and go to the tip. In a plane, let limb $i$ point along the unit vector $u_i$, let $u_i^\perp$ be the direction perpendicular to it, and let the limb turn with the speed $\omega_i$ and the acceleration $\alpha_i$. A point at the distance $r$ from the joint has the acceleration of the joint, plus $\alpha_ir\thinspace u_i^\perp$ because the limb turns faster and faster, minus $\omega_i^2r\thinspace u_i$ because a point on a circle is always pulled towards the centre. There is a neat trick for gravity: pretend that the base accelerates upwards with $g$. In a lift that starts upwards one feels heavier, and the equations cannot tell the difference.

*Inwards: forces.* Start at the tip and go back. Let $a_{c,i}$ be the acceleration of the centre of mass of limb $i$. The force $f_i$ at joint $i$ must accelerate this limb and carry everything beyond it: $f_i=m_ia_{c,i}+f_{i+1}$. The torque collects four parts:

```math
\tau_i=\underbrace{I_i\alpha_i}_{\text{turn this limb}}+\underbrace{\tau_{i+1}}_{\text{next joint}}+\underbrace{r_{c,i}\times m_ia_{c,i}}_{\text{move its centre of mass}}+\underbrace{r_{i,i+1}\times f_{i+1}}_{\text{carry the next limb}} ,
```

where $I_i$ is the moment of inertia about the centre of mass, and $r_{c,i}$ and $r_{i,i+1}$ point from joint $i$ to the centre of mass and to the next joint. For a single limb this gives back the example above: $I_c\alpha$, plus $mr$ times the acceleration $\alpha r+g$. The work grows only in proportion to the number of limbs. The laboratory compares the two passes with the closed formula for a leg of two limbs. Over 100 random states, they agree to about $10^{-14}$ N m.

**The test at the pelvis.** A robot arm is screwed to a table. A human is not. Muscles move the limbs relative to each other, but nothing inside the body can lift the pelvis. It is a **floating base**. Only gravity and the contacts can move the body as a whole. So compute the total force that the motion requires, and ask whether the contacts can supply it.

*By hand.* A person of 70 kg jumps. In the air, the only force is gravity, so the body must accelerate downwards with 9.81 m/s². Suppose the estimated motion says 4 m/s², because it was smoothed. The missing force is $70\cdot(9.81-4)=407$ N, as if someone held the person on a rope. This **residual force** is a direct measure of how impossible the estimate is.

On the ground there are two more limits. The ground cannot pull, so the vertical force $f_n$ is at least zero. And friction is limited: the sideways force can be at most $\mu f_n$, where $\mu$ is the friction coefficient. Both together form the **friction cone**.

### Will the person tip over?

Someone who stands still stays upright if the centre of mass is above the area between and under the feet, the **support polygon**. In motion this is not enough. When a bus brakes, you must lean although your feet stay in place.

The dynamic version uses one point on the ground, the **zero-moment point** (ZMP): the point about which gravity and the inertial forces have no turning effect. For one mass at the height $z_c$ above the ground and at the horizontal position $x$, take the moments about a ground point $p$. The weight has the lever arm $x-p$ and turns the body with $mg(x-p)$. A forward acceleration $\ddot x$ acts like a backward push $m\ddot x$ at the height $z_c$. The two cancel if $mg(x-p)=m\ddot xz_c$, so

```math
p=x-\frac{z_c}{g}\ddot x .
```

With $z_c=1$ m, an acceleration of 2 m/s² moves the point back by 0.20 m. A sprinter must therefore lean far forward. For several masses $m_i$, the moments are added, and the vertical accelerations count as extra weight:

```math
p=\frac{\sum_im_i\left[(\ddot z_i+g)x_i-\ddot x_iz_i\right]}{\sum_im_i(\ddot z_i+g)} .
```

(This neglects the rotation of the limbs themselves.) The ground supports the body by pushing somewhere under the feet. So if the ZMP lies outside the support polygon, the body starts to tip. The laboratory uses three masses and a foot that reaches from $-0.10$ to $+0.15$ m. At rest, the ZMP is at 0.022 m. At an acceleration of 1 m/s² it is at $-0.058$ m, still inside. At 2 m/s² it is at $-0.138$ m: the person falls backward. The point is defined for flat ground. If a hand holds a rail, or on stairs, one asks directly whether forces inside all the friction cones can add up to the required force and torque.

```python
def two_link_closed(q, qd, qdd, m=(3.0, 2.0), l=(0.45, 0.42), g=9.81):
    m1, m2 = m; l1, l2 = l; lc1, lc2 = l1 / 2, l2 / 2; I1, I2 = m1 * l1 ** 2 / 12, m2 * l2 ** 2 / 12
    c2 = math.cos(q[1]); s2 = math.sin(q[1])
    M = np.array([[I1 + I2 + m1 * lc1 ** 2 + m2 * (l1 ** 2 + lc2 ** 2 + 2 * l1 * lc2 * c2), I2 + m2 * (lc2 ** 2 + l1 * lc2 * c2)],
                  [I2 + m2 * (lc2 ** 2 + l1 * lc2 * c2), I2 + m2 * lc2 ** 2]])
    h = m2 * l1 * lc2 * s2
    C = np.array([-h * (2 * qd[0] * qd[1] + qd[1] ** 2), h * qd[0] ** 2])
    Gv = np.array([(m1 * lc1 + m2 * l1) * g * math.cos(q[0]) + m2 * lc2 * g * math.cos(q[0] + q[1]), m2 * lc2 * g * math.cos(q[0] + q[1])])
    return M @ qdd + C + Gv
def rnea_planar(q, qd, qdd, m=(3.0, 2.0), l=(0.45, 0.42), g=9.81):
    # forward pass: accelerations of each link's centre of mass; backward pass: forces and torques
    n = 2; th = np.cumsum(q); w = np.cumsum(qd); al = np.cumsum(qdd)
    acc_joint = np.array([0.0, g]); com_acc = []                      # gravity as an upward base acceleration
    for i in range(n):
        u = np.array([math.cos(th[i]), math.sin(th[i])]); un = np.array([-u[1], u[0]])
        com_acc.append(acc_joint + al[i] * (l[i] / 2) * un - w[i] ** 2 * (l[i] / 2) * u)
        acc_joint = acc_joint + al[i] * l[i] * un - w[i] ** 2 * l[i] * u
    cross = lambda a, b: a[0] * b[1] - a[1] * b[0]
    tau = np.zeros(n); f_next = np.zeros(2); t_next = 0.0
    for i in reversed(range(n)):
        u = np.array([math.cos(th[i]), math.sin(th[i])]); I = m[i] * l[i] ** 2 / 12
        f = m[i] * com_acc[i] + f_next                                    # force from the parent on link i
        t = I * al[i] + t_next + cross((l[i] / 2) * u, m[i] * com_acc[i]) + cross(l[i] * u, f_next)
        tau[i] = t; f_next, t_next = f, t
    return tau
rj = np.random.default_rng(1549); worst = 0.0
for _ in range(100):
    q, qd, qdd = rj.normal(size=2), rj.normal(size=2) * 2, rj.normal(size=2) * 5
    worst = max(worst, np.abs(rnea_planar(q, qd, qdd) - two_link_closed(q, qd, qdd)).max())
print("recursive Newton-Euler vs closed-form two-link dynamics: max torque difference %.1e N m" % worst)
def zmp_x(xs, zs, xdd, zdd, ms, g=9.81):
    return np.sum(ms * ((zdd + g) * xs - xdd * zs)) / np.sum(ms * (zdd + g))
ms = np.array([40.0, 15, 15]); zs = np.array([1.0, 0.5, 0.5]); xs = np.array([0.02, 0.0, 0.05])
for acc in (0.0, 1.0, 2.0, 3.0):
    zx = zmp_x(xs, zs, np.full(3, acc), np.zeros(3), ms)
    print("whole-body forward acceleration %.1f m/s^2: ZMP at x = %.3f m (support from -0.10 to +0.15 m): %s"
          % (acc, zx, "inside" if -0.10 <= zx <= 0.15 else "OUTSIDE - the feet would roll"))
```

### Let a simulated body follow the video

Instead of punishing impossible motion, one can make it impossible. Put a simulated body with muscles or motors into a physics simulator and let it imitate the estimated motion. Whatever it does obeys physics.

Each joint gets a spring and a damper, a **PD controller**: $\tau=k_p(q^\star-q)-k_d\dot q$. The spring pulls the angle $q$ to a target $q^\star$, and the damper brakes the speed. A spring alone is not enough, since the body also has to balance. So a policy, trained with reinforcement learning (Chapter 29), chooses the targets.

**DeepMimic** (Peng et al., 2018) rewards similarity to the reference with a sum of four terms: 0.65 for the pose, 0.10 for the speeds, 0.15 for the hands and feet, 0.10 for the centre of mass. Each has the form $\exp(-k\cdot\text{error}^2)$, which is 1 for a perfect match and falls to 0. Two tricks made it work. Episodes start at random moments of the motion, so the policy practises the landing of a backflip before it can do the jump. And an episode ends when the body falls, so no time is lost on wriggling on the floor.

**AMP** (Peng et al., 2021) replaces the frame-by-frame comparison by a discriminator that judges whether a movement looks like the data set. The policy can then follow another goal, such as walking to a place, in a natural style. **PHC** (Luo et al., 2023) trains one policy for most of a large motion-capture collection, including getting up after a fall.

The price is the simulation and the risk of failure. If the video shows something impossible because the estimate is wrong, the simulated body deviates or falls. This is useful too: the tracking error says how plausible the estimate was. Some systems give the policy a helping hand, an artificial force at the pelvis (Yuan and Kitani, 2020). The size of that force should always be reported.

## What movements look like: motion priors

A prior answers the question: how likely is this pose, or this movement, before looking at the image? It has two uses. It helps where the image is unclear, and it can invent new movements.

**A mixture of Gaussians** (Chapter 10) on the joint angles was the first choice. SMPLify uses the negative logarithm of its density as the term $E_\theta$: near a common pose the value is small, far away it is large.

**A latent space.** VPoser (Pavlakos et al., 2019) is a variational autoencoder (Chapter 22) for single poses. It describes a pose with 32 numbers $z$, distributed roughly like a standard Gaussian. Instead of 63 joint angles, the fit searches for $z$, with the penalty $\Vert z\Vert^2$. The decoder turns every moderate $z$ into a reasonable pose, so the search hardly ever leaves the world of humans. The other side of the coin is that rare poses, such as those of a gymnast, are pulled towards common ones.

**A model of change.** HuMoR (Rempe et al., 2021) describes how likely the next pose is, given the present one. Over a sequence, the logarithms of all these probabilities are added. A single strange pose may pass a pose prior, but a jump between two good poses does not pass this test.

**Models of whole movements** produce motion from a sentence such as "a person walks in a circle and sits down". *MDM* (Tevet et al., 2023) uses diffusion (Chapter 24) with a transformer. It predicts the clean motion and not the noise, so that losses on joint positions and foot contact can be applied directly. *T2M-GPT* (Zhang et al., 2023) turns motion into a sequence of discrete tokens and predicts them one after another like words. *MoMask* (Guo et al., 2024) fills in masked tokens, which needs fewer steps.

**How good is generated motion?** There is no single right answer to compare with. The **Fréchet distance** compares the distribution of real and generated motions, after a network has turned each motion into a feature vector (Chapter 157). **R-precision** tests the fit to the text: can the right sentence be picked out from many wrong ones? Diversity is measured separately, because a model that always produces the same perfect walk is not useful. All these depend on the feature network and on the number of samples. They may miss a sliding foot, so one adds the physical measures of the previous section and asks people.

## Evaluation

### Which errors should count?

The basic measure is the **mean per-joint position error** (MPJPE): the average distance between predicted and true joints, in millimetres. The question is what to forgive before measuring. Usually the position of the pelvis is subtracted from both, since a single camera cannot know the distance well.

**PA-MPJPE** forgives more. It first moves, turns *and scales* the prediction so that it fits the truth as well as possible. This is **Procrustes alignment**. What remains is the error of the pose alone.

*By hand in two dimensions.* The true joints are $(1,0)$ and $(-1,0)$. The predicted ones are $(0,2)$ and $(0,-2)$. The person is predicted in the wrong direction and twice too large. Each joint is wrong by $\sqrt{1+4}=2.24$. Now turn the prediction by 90° clockwise and divide it by two. It fits exactly. The MPJPE is 2.24 and the PA-MPJPE is zero.

*How is the best alignment found?* We look for the scale $s$, the rotation $R$ and the shift $t$ that minimise $\sum_i\Vert sRp_i+t-g_i\Vert^2$, for predicted joints $p_i$ and true joints $g_i$. The best shift puts the two centres on top of each other. So subtract the mean from both sets and forget $t$. Expanding the square gives

```math
s^2\sum_i\lVert p_i\rVert^2-2s\sum_ig_i^\top Rp_i+\sum_i\lVert g_i\rVert^2 .
```

(Rotating $p_i$ does not change its length.) $R$ appears only in the middle term, so for any positive $s$ the best $R$ makes $\sum_ig_i^\top Rp_i$ as large as possible. Chapter 155 solves this problem: with the singular value decomposition $\sum_ip_ig_i^\top=U\Sigma V^\top$, the answer is $R=VDU^\top$, where $D$ is the identity, except that its last entry is $-1$ if the result would otherwise be a mirror image. The maximum is $\mathrm{tr}(\Sigma D)$. What is left is a parabola in $s$, and setting its derivative to zero gives

```math
s=\frac{\mathrm{tr}(\Sigma D)}{\sum_i\lVert p_i\rVert^2}.
```

In the example, the middle sum is $1\cdot2+(-1)\cdot(-2)=4$ after the best rotation, and $\sum_i\Vert p_i\Vert^2=8$, so $s=0.5$, as expected.

In the laboratory of the section on losses, a pose that is right except for a turn of 23°, a scale of 1.1 and a shift of 5 cm has an MPJPE of 170 mm and a PA-MPJPE of 13 mm. (The first number is computed there without subtracting the pelvis.) A single number cannot say which of the two is "the" error. For recognising a gesture, the second may be right. A robot that copies a person with a wrong lean falls over.

| Measure | What is aligned first | What it shows | What it hides |
|---|---|---|---|
| OKS average precision | nothing | 2D keypoints relative to body size | depth |
| PCK | nothing | share of joints within a threshold, such as half the head size | how wrong the others are |
| MPJPE | pelvis position | pose and global orientation | position in the room |
| PA-MPJPE | position, rotation, scale | pose alone | lean, size |
| PVE | pelvis position | the surface, and so also shape and twist | position in the room |
| W-MPJPE | first two frames | drift | which part of the system causes it |
| Acceleration error | nothing | trembling | constant offsets |
| Foot sliding, floor penetration | nothing | physical plausibility | a wrong but plausible pose |

*Why PVE?* It is the error per vertex. A forearm that is twisted about its own axis has the elbow and the wrist in the right places. Joint errors do not see it. The skin does.

Common test sets are Human3.6M (a studio), 3DPW (outdoors, truth from body sensors and a camera), EMDB (outdoors, with electromagnetic sensors and paths in the world), and PROX, RICH and BEHAVE for contact with scenes and objects.

### Before believing a comparison

Definitions differ without warning. Is the root the pelvis joint or the middle of the hips? Is the alignment done per frame or per sequence? An alignment per frame also removes a body size that changes from frame to frame. How long are the pieces for the world measures? Are the 14 joints of one paper the 17 of another? Were the boxes around the people given or detected? Compare only numbers for which all of this agrees.

An average also hides what matters in use. Report results separately for hidden joints, crowds, unusual poses, camera motion, and for groups of people that differ in body shape, clothing or skin tone. And remember that the truth has errors too: the constants $k_i$ of OKS come from people who marked the same images twice, and at the hip they disagreed about four times as much as at the eye.

## Data at scale

**Where the truth comes from.** Marker-based motion capture is accurate to a few millimetres. AMASS (Mahmood et al., 2019) has brought many such collections into the common form of SMPL. Studios with many cameras triangulate, without markers. Synthetic data and pseudo-labels, discussed above, add variety.

**How much is it?** Ten thousand hours of video at 5 megabits per second are $10^4\cdot3600\cdot5\cdot10^6/8$ bytes, or 22.5 terabytes. Unpacked into small pictures of 256 by 256 pixels with three bytes each, at 30 per second, the same video is 212 terabytes. So one keeps it compressed and decodes it while training. Then decoding is often the slowest step, and it is moved to the graphics card. Millions of small files are slow to open, so clips are packed into large files (*shards*) that are read from start to end.

**What to throw away.** Broken files, near copies (found by comparing embeddings), clips without people, and fits with a large pixel error or impossible physics. Information about each clip, such as camera, quality and licence, is stored next to it, so that a subset can be chosen without opening the video.

**What to balance.** People mostly stand and walk. If 95% of all frames look like this, the network rarely sees someone crawl. Group the poses into clusters and draw more often from the small ones. But keep the *test* set natural as well, or report both.

**How to split.** Two neighbouring frames are almost the same picture. If one is used for training and the other for testing, the test measures memory. Split by person and by recording session. And people have rights: consent, licence and requests for deletion must be tracked for each clip.

## From human video to a robot

A humanoid robot has two arms and two legs. Could it learn from videos of people? This is one of the main reasons why companies build motion capture without markers today. Three steps are needed.

**Retargeting** transfers the pose to another body. A robot has shorter legs, fewer joints and narrower limits, so copying the angles does not work. If a person of 1.80 m touches a table, a robot of 1.30 m with the same angles touches the air below it. Instead, one solves an inverse kinematics problem for each frame, or for a window of frames:

```math
\min_q\ \sum_kw_k\lVert p_k(q)-s_k\thinspace p_k^{\text{human}}\rVert^2+\lambda\lVert q-q_{\text{prev}}\rVert^2\quad\text{with}\quad q_{\min}\le q\le q_{\max}.
```

$p_k(q)$ is the position of robot point $k$ (a hand, a foot, the head), $s_k$ scales the human position to the robot's size, and $w_k$ says how important this point is: feet for walking, hands for work. The second term prevents jumps.

**Contacts need a rule of their own.** If all points are scaled by the same factor, the steps become shorter but the speed of the body may not fit, and a standing foot slides. So a foot that stood for the human must stand for the robot, as a constraint. The authors of GMR ([Araujo et al., 2025](https://arxiv.org/abs/2510.02252)) argue that sliding feet and other faults of retargeting are often left in the data and make the learned policies worse. Their method scales different parts of the body differently before solving in two stages.

**Tracking in simulation** makes the motion possible. As in DeepMimic, a policy learns to follow the reference without falling, within the limits of the motors. Motions that no policy can follow are removed.

VideoMimic ([Allshire et al., 2025](https://arxiv.org/abs/2505.03729)) shows the whole way: from ordinary videos it reconstructs the person *and* the surroundings, retargets, trains in simulation with the reconstructed stairs and chairs, and runs the policy on a real humanoid. The abstract mentions climbing stairs and sitting down.

Errors travel through such a chain. If the estimated trunk leans 5° too far forward, the centre of the upper body, 0.5 m above the hips, is displaced by $0.5\cdot\sin5°=4.4$ cm. That is a large part of the distance between the ankle and the toes of a small robot. This is why measures in the world frame matter here, and PA-MPJPE does not.

## Two worked designs

### A motion-capture engine for robot learning

**The task.** From thousands of hours of household videos, produce motion in metres, in a fixed world frame, with labels for contact, to train humanoid policies.

**First, clarify.** Which robot, and which tasks? Walking needs feet, cooking needs fingers. Are there several cameras? Must it run live? Here we assume mostly one moving camera and processing offline, so future frames may be used.

**The pipeline.** Detect and track the people, and cut tracks where the identity is doubtful. For each frame, estimate 2D keypoints and a body mesh with a strong regressor. For each video, estimate the camera path with visual SLAM, with the people masked out, since SLAM assumes a rigid world. Get the scale from feet, body size and metric depth together. Then optimise the whole track: one body shape, smooth motion, feet that stand, no body part below the floor, small pixel errors. Estimate the contacts of the hands from their distance and speed relative to objects. Retarget, and let a simulated robot follow.

**Quality control.** Every stage reports a number: pixel error, scale disagreement between the three sources, sliding of the feet, residual force, tracking error in simulation. Clips that fail are dropped or fitted again. One should look at a sample of the dropped clips. If all clips with cooking are dropped because hands are often hidden, the filter has changed the task.

**Evaluation.** A small set is recorded at the same time with several synchronised cameras. It shows which stage loses how much. The final measure is the success of the robot. A comparison that would be convincing: policies trained on engine data, on studio data of the same length, and on both.

**Risks.** Systematic errors for certain clothes or body shapes; a wrong scale for children; contacts that the video does not show; and privacy, since these are people's homes.

### Pose estimation live on a phone

**The task.** A fitness app shows a skeleton over the camera image at 30 pictures per second and counts squats. One person, no network connection. A public list of interview questions contains "Explain how you would implement real-time pose estimation?" ([Index.dev](https://www.index.dev/interview-questions/computer-vision-engineer)).

**The budget.** There are 33 ms per picture. Suppose that the person detector takes 15 ms, the keypoint network 8 ms, and camera, drawing and app logic 12 ms. Together 35 ms, which is too much, and a phone that runs at its limit becomes hot and slows down.

**The main idea** is not to detect in every picture. A person moves little in 33 ms. So the region for the next picture is computed from the present keypoints, with a margin. The detector runs only at the start, or when the keypoint network reports that it has lost the person. The usual cost is then 20 ms. BlazePose ([Bazarevsky et al., 2020](https://arxiv.org/abs/2006.10204)) works in this way.

**The model.** A small convolutional network with 8-bit weights, which reads a crop of about 256 by 256 pixels. For the output, use regression or SimCC, not large heatmaps. Heatmaps can be used during training only, to help the features, and be removed afterwards. Train with cut-off legs and strange angles, because phones lean against bottles.

**After the network.** Convert the coordinates back from the crop to the image. A One-Euro filter removes the trembling. For counting squats, compute the knee angle from hip, knee and ankle, and use *two* thresholds: "down" below 100°, "up" above 150°. With a single threshold, noise near it would count several squats. If the hips or knees are uncertain, stop counting and tell the user to step back. A camera that sees the person from the front measures the knee angle badly, since the bend is along the line of sight. The app should ask for a side view or use a 3D output.

**Evaluation.** Not only average precision: the error of the count per set, the delay between movement and picture, the time per picture after ten minutes on an old phone, and all of this for different bodies, clothes and lighting.

## Interview questions with model answers

**"Explain SMPL."** SMPL is a function. The input is a pose, given by one rotation per joint, and a shape, given by ten numbers. The output is a mesh with 6,890 vertices. It works in four steps. The shape numbers add offsets to an average body. The pose adds small corrections, which are linear in the entries of the rotation matrices. The joints are computed from the shaped mesh. Finally, linear blend skinning moves the vertices with the bones. All steps can be differentiated, so SMPL can be fitted to images or used as the last layer of a network. It has no clothes, hair or moving fingers.

**"Why do networks predict six numbers for a rotation, and not three or four?"** With three or four numbers, some rotations that are almost equal have very different numbers. With axis–angle, turns of 179° and 181° about the same axis have the vectors $+179°$ and $-179°$. A network is a continuous function and must rush through all values in between. Two vectors of three numbers, made perpendicular and of length one, avoid the jump. The price is six outputs for three degrees of freedom.

**"What is the candy-wrapper effect?"** Skinning averages matrices. If a wrist is turned by 180° and a vertex belongs half to each side, the average of a point and its opposite point lies on the bone, and the skin collapses. At 90°, the radius is 0.71 of the right one. Remedies are dual quaternions, extra twist bones, or learned corrections as in SMPL.

**"Why do we damp inverse kinematics?"** When an arm is stretched, no small joint movement moves the hand further out. The undamped solution divides by a number near zero and asks for enormous joint steps. Damping replaces the factor $1/\sigma$ by $\sigma/(\sigma^2+\lambda^2)$, which is never larger than $1/(2\lambda)$. The steps stay bounded, and convergence near such positions is slower.

**"MPJPE or PA-MPJPE?"** They answer different questions. MPJPE removes only the pelvis position. PA-MPJPE also removes global rotation and size, and measures the pose alone. A large difference between them points to a wrong orientation or scale. For robots I would report errors in the world frame as well.

**"How do you detect and reduce foot skating?"** Detect it by measuring how fast a foot moves horizontally while it is close to the ground. Reduce it by predicting the probability of contact and punishing the foot's speed in the *world* frame with this weight. In the camera frame this would be wrong as soon as the camera moves. A final correction with inverse kinematics can hold the foot in place, and a physics simulation is the strongest remedy.

**"How would you build training data for a mesh regressor?"** Combine rendered bodies, for exact labels; studio captures, for real appearance; and filtered fits to internet videos, for variety. Balance the poses, split by person and session, and record licences. I would then test which source helps, by training without each of them in turn.

**"How do you handle occlusion in a crowded scene?"** During estimation: train with covered bodies, output a confidence for each joint, and let a prior fill in what is hidden. Over time: keep a track alive while a person is hidden, predict with a Kalman filter, match weak detections in a second round, and compare appearance when the person comes back. And measure separately on hidden joints, since an average over all joints hides the problem.

**"Why does a Kalman filter fail when a person turns quickly?"** The usual filter assumes a constant velocity. In a turn, the prediction runs straight on, and the detection lies elsewhere. Increase the process noise, so that the filter trusts its prediction less; use a model with acceleration or with several motion types; or run at a higher frame rate, so that every step is nearly straight.

## Hard interview questions with worked answers

**Q1 (ambiguity). "A mesh regressor has a low PA-MPJPE, but robots trained on its output fall over. Why?"** PA-MPJPE forgives exactly what the robot needs: the direction, the size, the position and the smoothness in time. A trunk that always leans 5° too far forward is invisible in PA-MPJPE, and moves the centre of the upper body by 4.4 cm. I would first measure the angle to gravity, the path in the world, the sliding of the feet and the acceleration. Then I would repair the cause: estimate the direction of gravity and the camera, use several frames, add contact constraints, and test each motion in simulation.

**Q2 (crowds). "Accuracy drops sharply in crowded scenes. Find out why and fix it."** First find the stage that fails. Give the pose network the *true* boxes. If the result recovers, the detector merges or misses people. Train it on crowds and change its suppression of overlapping boxes. If it does not recover, look at the errors. Joints that jump to the neighbour call for training pictures with several people in the crop, and for a signal that marks the intended person. Hidden joints at invented positions call for training with artificial covers and for an honest confidence. If only the video result is bad, the identities are the problem. Report the results by degree of overlap.

**Q3 (blur). "In fast sports, limbs are blurred and keypoints are poor. What do you try?"** The simplest remedy is the camera: a shorter exposure. A hand at 10 m/s moves 10 cm in 1/100 s and 1 cm in 1/1000 s. This needs more light. In training, add blur along the direction of motion, best by averaging frames of high-speed video. In the model, use the neighbouring frames, where the limb may be sharper. In the fit, give blurred joints less weight. Ask also what the label should be: a blurred hand has no single position. One can take the middle of the exposure time.

**Q4 (loss design). "Propose a loss for physical plausibility and say how it fails."** Let $p_{t,f}$ be the probability that foot $f$ stands at time $t$, $h$ its height above the floor, $v$ its horizontal velocity, and $F_{\text{res}}$ the force at the pelvis that no contact explains:

```math
L=\sum_{t,f}p_{t,f}\lVert v_{t,f}\rVert^2+\lambda_1\sum_{t,f}\max(0,-h_{t,f})^2+\lambda_2\sum_t\lVert F_{\text{res},t}\rVert^2 .
```

The first term fails if contact is predicted wrongly: a skater's foot stands *and* slides. The second fails if the floor is estimated 5 cm too high. The third uses second derivatives, so noise dominates it; without care it flattens real jumps. A trap: if the network predicts $p$ and is trained by this loss, it can set $p=0$ everywhere and pay nothing. So $p$ needs its own labels, or its gradient must be stopped.

**Q5 (scale). "You train on 500 TB of video, and the GPUs work only 30% of the time. What do you do?"** Measure first. Feed the same batch from memory again and again. If the GPUs now work 95% of the time, the input is too slow. Then time each stage: reading, decoding, cropping, moving to the GPU. If reading is slow, pack clips into large files and read them in order. If decoding is slow, note that a clip can only be decoded from a *keyframe*: to get one random frame, one may have to decode a hundred. Take several samples from each decoded clip, store clips with more keyframes at the training resolution, or decode on the GPU. Prefetch, so that loading and computing overlap. Taking many samples from one clip makes the batches less varied, so mix clips from many files in a buffer.

**Q6 (decoding). "On small faces, your keypoints are all shifted a little towards the top left. What do you check?"** Noise has no preferred direction, so this is a systematic error. Four places can cause it. The decoder: does it take the corner of a cell instead of its centre? At stride 4 that is 2 pixels. The training target: was the position rounded down before the Gaussian was drawn? The resizing: does one library put pixel centres at 0 and another at 0.5? The test with a mirrored image: a mirrored map must be aligned before averaging. I would draw a synthetic dot at a known position and send it through the whole chain. Every step can then be checked without the network.

**Q7 (tracking). "Identity switches double when people cross. Would the Hungarian algorithm help instead of greedy matching?"** Usually little. If the predictions are good compared with the distance between people, both find the same pairs, as in the laboratory. During a crossing, the *costs* are bad: two people are predicted in nearly the same place, and one of them is not detected. Better evidence helps: weak detections in a second round, appearance, a gate that takes the uncertainty of the prediction into account, and a longer memory. Measure it with IDF1 or the association part of HOTA. MOTA hardly notices a switch.

**Q8 (camera). "In wide-angle images your regressor is good in the centre, and at the edges all bodies look tilted. Why?"** The network sees a crop and assumes that it looks straight at the person. At 600 pixels from the centre with a focal length of 1,000 pixels, the line of sight is turned by 31°. The network cannot know this and turns the body instead. Give it the position and the size of the crop and the focal length, compute the loss in the full image, and plot the orientation error against the position in the image. If the lens also has distortion, correct it first.

**Q9 (scale). "The paths have the right form but are 40% too long. Where does the scale come from, and why is it wrong?"** With one camera, SLAM gives the path only up to a factor. The factor can come from standing feet, from body size, from a network for metric depth, or from an IMU. Each fails in its own way. The feet: if a slowly swinging foot counts as standing, its motion enters the equation. And if the camera mostly turns, the denominator is nearly zero. The body: a child of 1.25 m who is treated as an adult of 1.75 m gives a path that is $1.75/1.25=1.4$ times too long, exactly our 40%. So I would first ask who was filmed. Then I would compare the sources with each other, and combine them according to their uncertainty.

**Q10 (physics). "During the flight of a jump, inverse dynamics finds a large upward force at the pelvis. What does it mean?"** In the air there is only gravity. The centre of mass must follow a parabola with the acceleration $-g$. An upward force says that the estimated body falls too slowly. Smoothing flattens jumps, and a wrong scale has the same effect: a jump shown at 80% of its size has only 80% of $g$. So fit a parabola to the flight phase. Its curvature should be 9.81 m/s². If it is not, the ratio tells us the scale. This is a source of metric scale that needs no floor contact.

**Q11 (sensors). "A suit with six IMUs confuses sitting and standing. Why, and what helps?"** The sensors sit on the lower legs, wrists, head and pelvis. In both postures the lower legs and the pelvis are upright. The thigh makes the difference, and it has no sensor. While sitting down, the pelvis accelerates down, but at rest nothing remains of this. So the system must remember the transition, and must have seen it. A sensor on the thigh solves the problem directly. For the test, use long recordings that contain hours of sitting, not short clips.

**Q12 (retargeting). "The human motion looks clean. On the robot, the feet slide and it falls. Where is the problem?"** Compare the motions before and after retargeting. If the sliding appears there, look at the scaling. Say the human's leg is 0.90 m and the robot's 0.60 m, and the body path is copied without scaling while the leg motion is scaled by 2/3. In each step the body moves 0.75 m, while the feet reach only 0.50 m. The missing 0.25 m appear as sliding. Scale the path as well, and demand that standing feet stand. If the reference is good and the robot still falls, the motion may need more torque or speed than its motors have. Then slow the motion down, or remove it. A walking robot of another size also has another natural rhythm, so copying the timing exactly is not always right.

## Exercises

**Exercise 154.1.** Derive Rodrigues' formula from the series of $\exp(\theta K)$ using $K^3=-K$ for a unit-axis skew matrix.

*Solution.* The exponential of a matrix is the series $\exp(\theta K)=I+\theta K+\frac{\theta^2}{2!}K^2+\frac{\theta^3}{3!}K^3+\dots$ We are given $K^3=-K$. Multiply by $K$ again: $K^4=-K^2$, then $K^5=-K^3=K$, and so on. So every power is $K$ or $K^2$ with some sign. Collect the odd and the even powers:

```math
\exp(\theta K)=I+\left(\theta-\frac{\theta^3}{3!}+\frac{\theta^5}{5!}-\dots\right)K+\left(\frac{\theta^2}{2!}-\frac{\theta^4}{4!}+\dots\right)K^2 .
```

The first bracket is the series of $\sin\theta$. The cosine has the series $1-\theta^2/2!+\theta^4/4!-\dots$, so the second bracket is $1-\cos\theta$. The result is $I+\sin\theta\thinspace K+(1-\cos\theta)K^2$. Why is $K^3=-K$? For a vector perpendicular to the axis, $K$ turns it by 90°. Three such turns are the opposite of one. Along the axis, both sides give zero.

**Exercise 154.2.** Show that linear blend skinning of a vertex weighted equally between two joints whose relative rotation is 180 degrees about the bone axis maps a point at distance $r$ from the axis onto the axis.

*Solution.* Let the bone be the z-axis and the point be $(r,0,h)$. The first joint leaves it where it is. The second turns it by 180° about the z-axis, to $(-r,0,h)$. The average with the weights one half is $(0,0,h)$, which lies on the bone. This holds for every point of the ring, so the whole ring shrinks to one point. For a general angle $\varphi$, the two positions lie on a circle, and the middle of the line between them has the distance $r\cos(\varphi/2)$ from the centre.

**Exercise 154.3.** For damped least squares, show that $\Delta q=J^\top(JJ^\top+\lambda^2I)^{-1}e$ minimises $\lVert J\Delta q-e\rVert^2+\lambda^2\lVert\Delta q\rVert^2$.

*Solution.* Write the objective as $`(J\Delta q-e)^\top(J\Delta q-e)+\lambda^2\Delta q^\top\Delta q`$. Its gradient is $2J^\top(J\Delta q-e)+2\lambda^2\Delta q$. Setting it to zero gives $(J^\top J+\lambda^2I)\Delta q=J^\top e$. The matrix on the left can always be inverted for $\lambda>0$, since $J^\top J$ has no negative eigenvalues and $\lambda^2$ is added to each. So $\Delta q=(J^\top J+\lambda^2I)^{-1}J^\top e$.

This is not yet the stated form. Multiply out both sides to see that $J^\top(JJ^\top+\lambda^2I)=(J^\top J+\lambda^2I)J^\top$, since both are $J^\top JJ^\top+\lambda^2J^\top$. Now multiply by $(J^\top J+\lambda^2I)^{-1}$ from the left and by $(JJ^\top+\lambda^2I)^{-1}$ from the right:

```math
(J^\top J+\lambda^2I)^{-1}J^\top=J^\top(JJ^\top+\lambda^2I)^{-1}.
```

The right form is cheaper for an arm. With 3 target coordinates and 30 joints, one inverts a 3 by 3 matrix instead of a 30 by 30 matrix.

**Exercise 154.4.** Why does Procrustes alignment need the determinant correction $D$?

*Solution.* The singular value decomposition finds the best *orthogonal* matrix. Orthogonal matrices keep all lengths and angles, but they include mirror images, with determinant $-1$. A mirror image turns a left hand into a right hand, which no movement can do. $D$ changes the sign in the direction with the smallest singular value, where the change costs least, and so gives the best true rotation. This matters in practice when the joints are nearly in one plane, or when the prediction has left and right exchanged. Without the correction, a mirrored pose would receive an error of zero.

**Exercise 154.5.** A subject's bone lengths vary by 4 percent across frames in a monocular estimate. Propose two ways to fix this and their trade-offs.

*Solution.* *One shape for the whole video.* Estimate a single vector $\beta$ for each person and use it in all frames. The lengths are then constant by construction, and the shape is estimated from much more evidence. It needs correct identities: if the tracker exchanges two people, both get a mixture.

*A penalty.* Compute each bone length in every frame and add its variance over time to the loss. This also works with networks that output joints and not a body model, and it tolerates a wrong frame. But the length is only nearly constant, and one more weight must be chosen. A penalty also does not say *which* length is right: all frames can agree on a wrong one.

A quick repair afterwards is also possible: take the median length of each bone and rebuild the skeleton with the estimated directions. This moves the hands and feet, so contacts must be checked again.

**Exercise 154.6.** Design a held-out split for a mesh-regression dataset built from 2,000 capture sessions of 400 subjects.

*Solution.* Split by *person*: no one appears in both training and test. With 400 people one could take 320 for training, 40 for validation and 40 for the final test, and all sessions of a person go with the person. Draw them such that all three parts contain similar shares of body shapes, ages, clothes and studios.

Next ask what the test should show. If the product will be used in new places, also hold out complete locations and cameras, as a second and harder test. If two people were recorded together, they must be in the same part. Never split by frame: neighbouring frames are almost copies. Finally, the uncertainty depends on 40 test *people*, not on a million test frames. So compute confidence intervals by drawing people at random with replacement, not frames.

**Exercise 154.7.** Show that the chordal distance between two rotations is $2\sqrt2\sin(d/2)$, where $d$ is their geodesic distance.

*Solution.* The squared Frobenius norm is the sum of all squared entries, $\lVert A\rVert_F^2=\mathrm{tr}(A^\top A)$. With $A=R_1-R_2$,

```math
\lVert R_1-R_2\rVert_F^2=\mathrm{tr}(R_1^\top R_1)+\mathrm{tr}(R_2^\top R_2)-2\thinspace\mathrm{tr}(R_1^\top R_2)=3+3-2(1+2\cos d)=4(1-\cos d).
```

Here $R^\top R=I$ has the trace 3, and the rotation $R_1^\top R_2$ by the angle $d$ has the trace $1+2\cos d$. The half-angle formula $1-\cos d=2\sin^2(d/2)$ gives $8\sin^2(d/2)$, and the root is $2\sqrt2\sin(d/2)$. For small $d$ this is about $\sqrt2\thinspace d$. At 180° it is $2\sqrt2=2.83$, the largest possible value. There the curve is flat: the gradient with respect to the angle vanishes exactly where the error is largest.

**Exercise 154.8.** Derive the expected argmax decoding error for a heatmap at stride $s$ when the true location is uniformly distributed within a cell.

*Solution.* Measure in cells and put the origin at the centre. The offsets $u$ and $v$ are uniform between $-\frac12$ and $\frac12$, and we need the mean of $\sqrt{u^2+v^2}$. By symmetry, take one quarter of the square, and there only the triangle $0\le v\le u\le\frac12$, which is one eighth of the square. So the mean is 8 times the integral over this triangle.

In polar coordinates, with the angle $\varphi$ from 0 to 45°, the radius runs up to the line $u=\frac12$, which is $\frac{1}{2\cos\varphi}$. The integrand is $\rho$, and the area element is $\rho\thinspace d\rho\thinspace d\varphi$:

```math
8\int_0^{\pi/4}\int_0^{1/(2\cos\varphi)}\rho^2\thinspace d\rho\thinspace d\varphi=\frac13\int_0^{\pi/4}\frac{d\varphi}{\cos^3\varphi}=\frac{\sqrt2+\ln(1+\sqrt2)}{6}\approx0.383 .
```

The last integral is a standard one, $\frac12\left(\sqrt2+\ln(1+\sqrt2)\right)$. At stride 4 the error is $4\cdot0.383=1.53$ pixels, the value of the laboratory.

**Exercise 154.9.** For a planar point-mass body, derive the zero-moment point and show that for constant height $z_c$ it reduces to $p=x-(z_c/g)\ddot x$.

*Solution.* Give each mass the inertial force $-m_i\ddot x_i$ in the horizontal and $-m_i\ddot z_i$ in the vertical direction, in addition to its weight. Then the body can be treated as if it were at rest. Relative to the ground point $p$, mass $i$ has the horizontal distance $x_i-p$ and the height $z_i$. The vertical forces turn the body with $m_i(\ddot z_i+g)(x_i-p)$, and the horizontal ones turn it the other way with $m_i\ddot x_iz_i$. At the zero-moment point the sum vanishes:

```math
\sum_im_i\left[(x_i-p)(\ddot z_i+g)-z_i\ddot x_i\right]=0 .
```

$p$ does not depend on $i$. Collect the terms with $p$ on one side and divide by $\sum_im_i(\ddot z_i+g)$ to get the formula of the text. With one mass at constant height, $\ddot z=0$, the mass cancels, and $p=(gx-\ddot xz_c)/g=x-z_c\ddot x/g$. In free fall $\ddot z=-g$, the denominator is zero, and the point does not exist: there is no contact.

**Exercise 154.10.** Show that for a tree of $B$ bones with nonzero depth components and no joint-limit constraints, orthographic projection cannot distinguish $2^B$ poses, and explain why perspective projection does so only weakly at a distance.

*Solution.* Without perspective, the picture of a bone $(d_x,d_y,d_z)$ is $(d_x,d_y)$, and its length is $\sqrt{d_x^2+d_y^2+d_z^2}$. Neither changes if $d_z$ becomes $-d_z$. Each of the $B$ bones can be flipped independently, which gives $2^B$ poses with the same picture and the same lengths.

With perspective, a point at the depth $Z$ is drawn at $fX/Z$. Flipping one bone changes the depth of its end, and of everything attached to it, by $2|d_z|$. The position in the image then changes by about the fraction $2|d_z|/Z$. With $|d_z|=0.15$ m and $Z=5$ m this is 6%. For a joint 30 pixels from the principal point, that is 1.8 pixels, as small as the error of a detector. For a joint 500 pixels away it is 30 pixels. So perspective helps for close people and at the edge of the image, and hardly for a distant person in the middle.

**Exercise 154.11.** A person is 450 pixels to the right of the principal point of a camera with $f=900$ pixels. A crop-based regressor assumes a centred crop. What error in global yaw do you expect, and in which direction?

*Solution.* The line of sight to the person is turned by $\arctan(450/900)=26.6°$ about the vertical axis. The regressor sees only the crop. It believes that this line is the optical axis, and so it reports the orientation relative to the line of sight and not to the camera.

*Direction.* Let the person look straight against the viewing direction of the camera. The camera sees this person from the side, by 26.6°. In the crop, the body looks turned, and the network reports a turn of 26.6° that does not exist in camera coordinates. To repair it, multiply the predicted orientation by the rotation that takes the optical axis to the line of sight. For a person at the same place who faces the *camera*, the crop looks frontal, and the network reports 0° where the truth is 26.6°. The difference is the same in both cases.

**Exercise 154.12.** Why is MOTA insensitive to identity switches, and what metric would you use to evaluate a tracker for fitting one body shape per person?

*Solution.* MOTA adds up misses, false alarms and switches. Misses and false alarms are counted in every frame, a switch only once. Take 10 people over 1,000 frames, with 1,000 misses and 20 switches: MOTA is $1-1{,}020/10{,}000=0.898$. If a better tracker removes *all* switches, MOTA rises to 0.900.

For one body shape per person we need long tracks that contain only that person. IDF1 measures how many positions carry the right number under the best one-to-one pairing, and the association part of HOTA measures how well tracks and people overlap. For our purpose the two kinds of mistakes also cost differently. A track cut into two gives two estimates of the same shape, which is a small loss. A track that mixes two people gives a wrong shape. So also report the *purity*, the share of the most frequent person in each track, and prefer a tracker that cuts when it is in doubt.

### More practice, from easy to hard

The first exercises check single ideas and need only a few lines. The later ones combine several. Exercises 154.17, 154.19 and 154.25 are built on topics that appear in public collections of interview questions for computer vision engineers ([Index.dev](https://www.index.dev/interview-questions/computer-vision-engineer), [Hirist](https://www.hirist.tech/blog/top-25-computer-vision-interview-questions-and-answers/), [Teal](https://www.tealhq.com/career-paths/computer-vision-engineer-interview-questions/)): real-time pose, tracking with a Kalman filter, and occlusion in crowds. These collections do not say who asked the questions, so take them as a sign of typical topics only.

**Exercise 154.13 (easy).** A planar arm has an upper arm of 0.3 m and a forearm of 0.2 m. The shoulder angle is 90° from the x-axis, and the elbow is bent by $-90°$ relative to the upper arm. Where are the elbow and the hand?

*Solution.* The elbow is at $(0.3\cos90°,0.3\sin90°)=(0,0.3)$. The forearm has the absolute angle $90°-90°=0°$, so the hand is at $(0+0.2,\thinspace0.3+0)=(0.2,0.3)$. Angles add along the chain. The usual mistake is to use $-90°$ as the absolute direction of the forearm.

**Exercise 154.14 (easy).** A person covers 40,000 square pixels, and the wrist ($k=0.124$) is wrong by 20 pixels. What is its OKS term? What would it be for a person who covers 10,000 square pixels?

*Solution.* $\exp(-400/(2\cdot40{,}000\cdot0.01538))=\exp(-0.325)=0.72$. With one quarter of the area, the exponent is four times as large: $\exp(-1.30)=0.27$. The first person is twice as large in each direction as the one in the text, and the error is twice as large, so the value is the same. OKS does not change when an image is enlarged.

**Exercise 154.15 (easy).** Give the axis–angle vector, the unit quaternion $(w,x,y,z)$ and the trace of the matrix for a turn of 60° about the z-axis.

*Solution.* The vector is $(0,0,1.047)$, since 60° is $\pi/3$ radians. The quaternion uses half the angle: $(\cos30°,0,0,\sin30°)=(0.866,0,0,0.5)$. The trace is $1+2\cos60°=2$.

**Exercise 154.16 (easy).** An exponential filter with $\alpha=0.3$ runs at 30 pictures per second. After a jump, how long does the output need to cover 90% of the way? What if the camera runs at 60 pictures per second with the same $\alpha$?

*Solution.* After $n$ steps the remaining share is $0.7^n$. $0.7^n\le0.1$ needs $n\ge\ln0.1/\ln0.7=6.5$, so 7 pictures, or 233 ms. At 60 pictures per second it is still 7 pictures, now 117 ms. The same $\alpha$ is a weaker filter in seconds. This is why a filter should be defined by a cutoff frequency.

**Exercise 154.17 (medium; matching).** Three tracks and three detections have the following costs. Find the greedy result and the best one.

| | D1 | D2 | D3 |
|---|---|---|---|
| T1 | 1 | 2 | 6 |
| T2 | 2 | 6 | 7 |
| T3 | 5 | 4 | 5 |

*Solution.* Greedy takes T1–D1 (1). Of the rest, T3–D2 (4) is the cheapest, and T2–D3 (7) remains. The total is 12. The six possible assignments, written as the detections of T1, T2, T3, cost: 123: $1+6+5=12$; 132: $1+7+4=12$; 213: $2+2+5=9$; 231: $2+7+5=14$; 312: $6+2+4=12$; 321: $6+6+5=17$. The best is T1–D2, T2–D1, T3–D3 with 9. For $n$ people there are $n!$ assignments, so listing them ends at about ten people. The Hungarian algorithm needs a time proportional to $n^3$.

**Exercise 154.18 (medium; measures).** Two people are visible for 50 frames each. A tracker finds both in all frames, but after frame 30 it exchanges their numbers and keeps them exchanged. Compute MOTA, IDF1 and, with perfect detection, HOTA.

*Solution.* There are 100 true positions and two switches, so MOTA is $1-2/100=0.98$. For IDF1, pair person A with number 1 and B with number 2, right for 30 frames each: IDTP is 60, IDFP and IDFN are 40 each, and $\mathrm{IDF1}=120/200=0.60$. For HOTA, consider a position of A with number 1. Number 1 and A share 30 frames. A has 50 frames and number 1 has 50, so the union is $50+50-30=70$, and the share is $30/70=0.429$. For the 20 frames after the exchange it is $20/(50+50-20)=0.25$. The average is $0.6\cdot0.429+0.4\cdot0.25=0.357$, and $\mathrm{HOTA}=\sqrt{0.357}=0.60$. In the example of the text the wrong number belonged to nobody else. Here the exchange damages two people, and HOTA is lower than 0.72.

**Exercise 154.19 (medium; design under a budget).** Your phone app detects people (15 ms) and then estimates one pose per person (6 ms each). It has to run at 30 pictures per second, for up to four people. The remaining work takes 5 ms. Does it fit? If not, change the design.

*Solution.* Four people cost $15+4\cdot6+5=44$ ms, more than 33. If the detector runs only in every tenth picture and the boxes in between come from the previous keypoints, the average is $1.5+24+5=30.5$ ms. But the tenth picture still takes 44 ms, and the image stutters. So run the detector in the background and use its result one or two pictures later, or skip the pose of two people in that picture. Processing the four crops as one batch is often faster than four single runs, which must be measured. If the number of people is not limited, a one-stage method with constant cost is the better choice. The price of rare detection is that a new person is noticed up to 0.33 s late.

**Exercise 154.20 (medium; triangulation).** Two cameras look in the same direction, 0.5 m apart, each with $f=1{,}000$ pixels. A wrist is 4 m away. The keypoints have an error of 2 pixels (one standard deviation) in each image, independently. What is the standard deviation of the depth? How far apart must the cameras be for 2 cm?

*Solution.* The depth follows from the difference $d$ of the two positions, $Z=fB/d$, so $|dZ|=Z^2/(fB)\cdot|dd|$. The difference of two independent errors has the standard deviation $2\sqrt2=2.83$ pixels. This gives $16\cdot2.83/(1000\cdot0.5)=0.091$ m. For 0.02 m, the baseline must be $16\cdot2.83/(1000\cdot0.02)=2.3$ m. With such a distance, it is better to turn the cameras towards the person and to add a third one, because an arm is often hidden from one side.

**Exercise 154.21 (medium; coding).** A colleague averages the rotations of a joint over five frames by averaging the quaternions and normalising. Sometimes the arm flips to a strange pose. Why? Give the correction in a few lines.

*Solution.* $q$ and $-q$ are the same rotation. If one of the five has the opposite sign, it cancels one of the others, and with two or three the average is nearly zero and its direction is noise. Turn all signs to agree with the first one before averaging.

```python
import numpy as np

def average_quaternions(Q):
    Q = np.array(Q, float)
    Q = np.where((Q @ Q[0])[:, None] < 0, -Q, Q)     # same half of the sphere as the first
    m = Q.mean(axis=0)
    return m / np.linalg.norm(m)

qz = lambda deg: np.array([np.cos(np.radians(deg) / 2), 0, 0, np.sin(np.radians(deg) / 2)])
Q5 = [qz(20), -qz(22), qz(24), -qz(26), qz(28)]
naive = np.mean(Q5, axis=0); naive /= np.linalg.norm(naive)
angle = lambda q: np.degrees(2 * np.arctan2(q[3], q[0]))
print("naive %.1f degrees, corrected %.1f degrees" % (angle(naive), angle(average_quaternions(Q5))))
assert abs(angle(average_quaternions(Q5)) - 24) < 1e-6
```

This is good for rotations that are close together, as in neighbouring frames. For widely spread rotations, use the largest eigenvector of $\sum_iq_iq_i^\top$, where the sign does not matter at all.

**Exercise 154.22 (medium; gradient).** For an uncertain joint, a network outputs a position with the error $e$ and a width $\sigma$, and pays $L=\log(2\sigma)+|e|/\sigma$. Which $\sigma$ is best for a fixed $e$? What happens with an error of zero? Compare the gradient with respect to the position for a joint with $\sigma=1$ and one with $\sigma=10$.

*Solution.* $\partial L/\partial\sigma=1/\sigma-|e|/\sigma^2=0$ gives $\sigma=|e|$: the best width is the typical error. For $e=0$ the loss falls without limit as $\sigma\to0$, so in practice $\sigma$ gets a lower bound, or the network outputs $\log\sigma$ within limits. The gradient with respect to the position has the size $1/\sigma$, so 1 and 0.1. Uncertain joints pull ten times less. This is intended, but it has a risk: a hard joint can escape learning by declaring itself uncertain.

**Exercise 154.23 (hard; inverse kinematics).** An arm with the lengths 0.30 and 0.25 m is stretched along the x-axis, $q=(0,0)$. The hand should move 1 cm *inwards*, to $(0.54,0)$. What do undamped and damped least squares do? What would you do?

*Solution.* The Jacobian at $(0,0)$ has the columns $(0,0.55)$ and $(0,0.25)$. Its first row is zero: to first order, no joint movement changes $x$. For the error $e=(-0.01,0)$, $J^\top e=0$, so *both* methods return the step zero and stay there for ever, although the target is easy to reach. Damping protects against large steps. It does not help to leave a singular position. The closed form shows the solution: $\cos q_2=(0.54^2-0.30^2-0.25^2)/(2\cdot0.30\cdot0.25)=0.927$, so $q_2=\pm22.0°$. One centimetre of the hand needs 22° at the elbow, since the change is of second order. In practice, start from a slightly bent elbow, for example with a preferred pose in the null space, or use the closed form.

**Exercise 154.24 (hard; monocular scale).** A video shows a person jumping, filmed by a fixed camera. The reconstruction is in unknown units. Fitting a parabola to the height of the centre of mass gives an acceleration of $-6.5$ units per second squared. The video has 30 pictures per second. How many metres is one unit? Later you learn that the video was slowed down to half speed. What changes?

*Solution.* In flight the acceleration is $-9.81$ m/s², so one unit is $9.81/6.5=1.51$ m. If the video plays at half speed, then the real time is half of what we assumed. An acceleration has the time squared in the denominator, so the real value is $4\cdot6.5=26$ units per second squared, and one unit is $9.81/26=0.377$ m. The error is a factor of four. The method is elegant, needs only the flight phase, and depends strongly on the time base. Check it against the body height.

**Exercise 154.25 (hard; diagnosis).** In a crowded station, a system shows good poses in single pictures. In the video, however, bodies grow and shrink, and sometimes a person's skeleton jumps to a neighbour. The body shape is averaged for each track. Find a single cause that explains both, and a test for it.

*Solution.* Identity switches explain both. When the tracks of A and B are exchanged, the average shape of each track mixes two people. The shape is then wrong for both, and it drifts as more frames of the other person enter. The jump of the skeleton is the switch itself. *Test:* compute the shape per frame without averaging, and plot it along each track. A switch shows as a step; ordinary noise has no step. *Repair:* cut a track where shape or appearance changes suddenly, connect the pieces by appearance and shape (which are now useful features), use the median instead of the mean, and handle weak detections in a second round. If there are no steps, the cause is another one, for example crops that contain two people.

**Exercise 154.26 (hard; what does the prior do?).** A foot is seen exactly from the front, and its depth relative to the hip can only be guessed from the bone length: $z=+0.4$ or $z=-0.4$ m. The prior says that 80% of such legs point forward. (a) Which estimate minimises the expected squared error? (b) Which the expected absolute error? (c) What should a system for a robot output?

*Solution.* (a) The mean, $0.8\cdot0.4-0.2\cdot0.4=0.24$ m. No leg of this length can be there. The expected squared error is $0.8\cdot0.16^2+0.2\cdot0.64^2=0.102$ m². (b) The median, $+0.4$ m, with the expected error $0.2\cdot0.8=0.16$ m. For the mean it is $0.8\cdot0.16+0.2\cdot0.64=0.256$ m. (c) Both possibilities with their probabilities. One more observation, such as the next picture, a shadow or the contact with the floor, can then decide. A system that has already averaged has lost this information. A benchmark with squared errors rewards (a), although it is never right.

### Check the small calculations of this chapter

The following script repeats the hand calculations. It stops with an error if one of them is wrong.

```python
import numpy as np
from itertools import permutations

def check_hand_numbers():
    ok = lambda a, b, tol: np.testing.assert_allclose(a, b, atol=tol)
    rad = np.radians
    # rotations and skeletons
    b1 = np.array([3, 4, 0]) / 5; c = np.array([0, 2, 1]) - b1 @ np.array([0, 2, 1]) * b1
    ok(c, [-.96, .72, 1], 1e-9); ok(np.linalg.norm(c), 1.562, 1e-3)
    ok(np.cross(b1, c / np.linalg.norm(c)), [.512, -.384, .768], 1e-3)
    elbow = .3 * np.array([np.cos(rad(30)), np.sin(rad(30))])
    ok(elbow + .25 * np.array([np.cos(rad(75)), np.sin(rad(75))]), [.325, .391], 1e-3)
    cq = (.3 ** 2 * 2 - .3 ** 2 - .25 ** 2) / (2 * .3 * .25); ok(cq, .183, 1e-3); ok(np.degrees(np.arccos(cq)), 79.4, .1)
    # keypoints
    yy, xx = np.mgrid[:64, :48]; blob = np.exp(-((xx - 24.3) ** 2 + (yy - 32.4) ** 2) / 8)
    ok((blob > .1).sum(), 58, 2)
    l = -(np.array([4, 5, 6]) - 5.3) ** 2 / 8
    ok(5 - ((l[2] - l[0]) / 2) / (l[2] + l[0] - 2 * l[1]), 5.3, 1e-9)
    oks = lambda d, A, k: np.exp(-d ** 2 / (2 * A * k ** 2))
    ok([oks(10, 1e4, k) for k in (.214, .124, .05)], [.90, .72, .14], .006)
    ok(np.mean([oks(10, 1e4, k) for k in (.214, .124, .05)]), .585, .001)
    ok([oks(20, 4e4, .124), oks(20, 1e4, .124)], [.72, .27], .006)
    # tracking
    ok(np.sqrt(.6 * .6 + .4 * .4), .72, .002); ok(np.sqrt(.6 * 30 / 70 + .4 * 20 / 80), .60, .003)
    M = np.array([[1, 2, 6], [2, 6, 7], [5, 4, 5]])
    assert min(sum(M[i, p[i]] for i in range(3)) for p in permutations(range(3))) == 9
    ok(np.mean([np.mean(np.array([.5, 3, 20]) <= t) for t in (1, 2, 4, 8, 16)]), .53, .004)
    # camera and depth
    ok(np.linalg.norm([.12, .16, .15]), .25, 1e-9); ok([120 / 5.15, 120 / 4.85], [23.3, 24.7], .05)
    ok([2 * 5000 / (224 * .9), 2 * 1000 / (224 * .9)], [49.6, 9.9], .05)
    ok(np.degrees(np.arctan([.3, .6, .5])), [16.7, 31.0, 26.6], .05)
    ok(16 * 2 * np.sqrt(2) / (800 * .9), .063, .001); ok(16 * 2 * np.sqrt(2) / 500, .091, .001); ok(16 * 2 * np.sqrt(2) / 20, 2.3, .05)
    # filters
    al = lambda fc: 1 / (1 + 30 / (2 * np.pi * fc)); ok([al(1), al(11)], [.17, .70], .005)
    ok(1 - .8 ** np.array([1, 2]), [.2, .36], 1e-9); assert 1 - .8 ** 10 < .9 < 1 - .8 ** 11 and .7 ** 7 < .1 < .7 ** 6
    t = np.linspace(0, 1, 100001); ok([t.mean(), abs(t - .5).mean()], [.5, .25], 1e-4)
    # physics
    ok([1.5 * 9.81 * .15, 10 * (.01 + 1.5 * .15 ** 2)], [2.21, .44], .005)
    ok([70 * 5.81, 2 / 9.81, .5 * np.sin(rad(5))], [406.7, .204, .0436], .05); ok(.5 * np.sin(rad(5)), .044, .001)
    # alignment: truth (1,0), (-1,0); prediction (0,2), (0,-2)
    P, G = np.array([[0, 2.], [0, -2]]), np.array([[1., 0], [-1, 0]])
    U, S, Vt = np.linalg.svd(P.T @ G); D = np.diag([1, np.linalg.det(Vt.T @ U.T)]); Rot = Vt.T @ D @ U.T
    s = np.trace(np.diag(S) @ D) / (P ** 2).sum(); ok(s, .5, 1e-9); ok(s * P @ Rot.T, G, 1e-9)
    ok(np.linalg.norm(P - G, axis=1), 2.236, .001)
    # data, inverse kinematics near a stretched arm, scale from a jump, mean against median
    ok([1e4 * 3600 * 5e6 / 8 / 1e12, 1e4 * 3600 * 30 * 256 * 256 * 3 / 1e12], [22.5, 212], .4)
    ok(np.degrees(np.arccos((.54 ** 2 - .3 ** 2 - .25 ** 2) / .15)), 22.0, .1)
    ok([9.81 / 6.5, 9.81 / 26], [1.51, .377], .001)
    ok([.8 * .16 ** 2 + .2 * .64 ** 2, .8 * .16 + .2 * .64], [.102, .256], .001)
    print("small examples: all hand calculations confirmed")

check_hand_numbers()
```

## Fundamentals and follow-up

### Pose tracking and ambiguity

**Fundamentals.** An average position error uses per-joint distances 1, 2 and 3 cm. What is the mean?

**Follow-up.** Compare joint position error with and without root alignment. What distinct mistakes can these measurements reveal?

### Worked solutions

**Fundamentals.** The mean is $(1+2+3)/3=2$ cm. It weights each of the three joints equally.

**Follow-up.** An absolute coordinate error includes global position and local articulation. Subtract the root joint separately from prediction and target before measuring landmark error to remove global translation, since every joint is shifted by the same root displacement. Report both quantities to expose overall positioning and root-relative pose quality.

## Further reading

Matthew Loper et al., "SMPL: a skinned multi-person linear model" (SIGGRAPH Asia 2015); Georgios Pavlakos et al., "Expressive body capture: 3D hands, face, and body from a single image" (SMPL-X, CVPR 2019); Javier Romero et al., "Embodied hands" (MANO, SIGGRAPH Asia 2017); Hongyi Xu et al., "GHUM and GHUML" (CVPR 2020); Ladislav Kavan et al., "Skinning with dual quaternions" (I3D 2007); Yi Zhou et al., "On the continuity of rotation representations in neural networks" (CVPR 2019); Federica Bogo et al., "Keep it SMPL" (ECCV 2016); Angjoo Kanazawa et al., "End-to-end recovery of human shape and pose" (CVPR 2018); Nikos Kolotouros et al., "Learning to reconstruct 3D human pose and shape via model-fitting in the loop" (ICCV 2019); Shubham Goel et al., "Humans in 4D" (ICCV 2023); Muhammed Kocabas et al., "VIBE" (CVPR 2020); Davis Rempe et al., "HuMoR" (ICCV 2021); Vickie Ye et al., "Decoupling human and camera motion from videos in the wild" (SLAHMR, CVPR 2023); Soyong Shin et al., "WHAM" (CVPR 2024); Ke Sun et al., "Deep high-resolution representation learning" (HRNet, CVPR 2019); Yufei Xu et al., "ViTPose" (NeurIPS 2022); Zhe Cao et al., "Realtime multi-person 2D pose estimation using part affinity fields" (CVPR 2017); Naureen Mahmood et al., "AMASS" (ICCV 2019); Michael Black et al., "BEDLAM" (CVPR 2023); Catalin Ionescu et al., "Human3.6M" (TPAMI 2014); Timo von Marcard et al., "Recovering accurate 3D human pose in the wild using IMUs and a moving camera" (3DPW, ECCV 2018); Manuel Kaufmann et al., "EMDB" (ICCV 2023); Mohamed Hassan et al., "PROX" (ICCV 2019); Chun-Hao Huang et al., "RICH" (CVPR 2022); Bharat Bhatnagar et al., "BEHAVE" (CVPR 2022); Kristen Grauman et al., "Ego-Exo4D" (CVPR 2024); Xue Bin Peng et al., "DeepMimic" (SIGGRAPH 2018); Zhengyi Luo et al., "Perpetual humanoid control for real-time simulated avatars" (ICCV 2023); Roy Featherstone, *Rigid Body Dynamics Algorithms* (2008), for inverse dynamics. On rotations: Richard Hartley et al., "Rotation averaging" (IJCV 2013); Ken Shoemake, "Animating rotation with quaternion curves" (SIGGRAPH 1985), for slerp; Jake Levinson et al., "An analysis of SVD for deep rotation estimation" ([arXiv:2006.14616](https://arxiv.org/abs/2006.14616)). On body models: David Hirshberg et al., "Coregistration" (ECCV 2012); Tianye Li et al., "Learning a model of facial shape and expression from 4D scans" (FLAME, SIGGRAPH Asia 2017); Ahmed Osman, Timo Bolkart and Michael Black, "STAR: sparse trained articulated human body regressor" (ECCV 2020); "MHR: Momentum Human Rig" (Meta, arXiv:2511.15586, 2025) and "SAM 3D Body: robust full-body human mesh recovery" (arXiv:2602.15989, 2026), both read from their abstracts; Georgios Pavlakos et al., "Reconstructing hands in 3D with transformers" (HaMeR, CVPR 2024); Omid Taheri et al., "GRAB" (ECCV 2020). On keypoints and tracking: Feng Zhang et al., "Distribution-aware coordinate representation for human pose estimation" (DARK, CVPR 2020); Xiao Sun et al., "Integral human pose regression" (ECCV 2018); Yanjie Li et al., "SimCC" (ECCV 2022); Jiefeng Li et al., "Human pose regression with residual log-likelihood estimation" (ICCV 2021, [arXiv:2107.11291](https://arxiv.org/abs/2107.11291)); Valentin Bazarevsky et al., "BlazePose" ([arXiv:2006.10204](https://arxiv.org/abs/2006.10204)); Carl Doersch et al., "TAP-Vid" ([arXiv:2211.03726](https://arxiv.org/abs/2211.03726)); Nikita Karaev et al., "CoTracker" ([arXiv:2307.07635](https://arxiv.org/abs/2307.07635)); Géry Casiez et al., "1€ filter" (CHI 2012); Junjie Huang et al., "The devil is in the details: delving into unbiased data processing for human pose estimation" (CVPR 2020); Rawal Khirodkar et al., "Sapiens: foundation for human vision models" (ECCV 2024); Yifu Zhang et al., "ByteTrack" (ECCV 2022); Jonathon Luiten et al., "HOTA" (IJCV 2021); Ergys Ristani et al., "Performance measures and a data set for multi-target, multi-camera tracking" (IDF1, ECCV Workshops 2016). On lifting and cameras: Julieta Martinez et al., "A simple yet effective baseline for 3D human pose estimation" (ICCV 2017); Dario Pavllo et al., "3D human pose estimation in video with temporal convolutions and semi-supervised training" (CVPR 2019); Wentao Zhu et al., "MotionBERT" (ICCV 2023); Zhihao Li et al., "CLIFF: carrying location information in full frames into human pose and shape estimation" (ECCV 2022); Priyanka Patel and Michael Black, "CameraHMR: aligning people with perspective" (arXiv:2411.08128, 2025). On world-grounded motion: Yufu Wang et al., "TRAM" (ECCV 2024); Zehong Shen et al., "World-grounded human motion recovery via gravity-view coordinates" (GVHMR, arXiv:2409.06662, 2024). On multi-view and inertial capture: Karim Iskakov et al., "Learnable triangulation of human pose" (ICCV 2019); Hanyue Tu et al., "VoxelPose" (ECCV 2020); Timo von Marcard et al., "Sparse inertial poser" (2017); Yinghao Huang et al., "Deep inertial poser" (SIGGRAPH Asia 2018); Xinyu Yi et al., "TransPose" (SIGGRAPH 2021) and "Physical inertial poser" (CVPR 2022). On physics and generation: Ye Yuan and Kris Kitani, "Residual force control for agile human behavior imitation" (NeurIPS 2020); Xue Bin Peng et al., "AMP: adversarial motion priors" (SIGGRAPH 2021); Guy Tevet et al., "Human motion diffusion model" (ICLR 2023); Jianrong Zhang et al., "T2M-GPT" (CVPR 2023); Chuan Guo et al., "Generating diverse and natural 3D human motions from text" (HumanML3D, CVPR 2022) and "MoMask" (CVPR 2024). On retargeting to robots: "Retargeting matters: general motion retargeting for humanoid motion tracking" (GMR, arXiv:2510.02252, 2025); Arthur Allshire et al., "Visual imitation enables contextual humanoid control" (VideoMimic, arXiv:2505.03729, 2025), both read from their abstracts. Chapters 22–24, 50, 51, 94, 152, 155, 157 and 159 develop related topics.
