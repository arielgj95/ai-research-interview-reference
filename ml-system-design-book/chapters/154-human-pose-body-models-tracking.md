# Human pose, parametric body models and physically plausible tracking

A camera sees how joints project into an image. An application may need much more. An avatar must turn its forearm without collapsing the mesh. A motion study must keep a person's bone lengths stable across frames. A robot learning from a demonstration may need to know where a hand moved in world coordinates, even though the camera also moved.

We start with a single joint and work out how to represent its orientation. When those joints are connected in a skeleton, a small change at the shoulder moves everything downstream, including the wrist. From there we can ask which parts of the pose an image actually determines, how other views or inertial measurements help, and how to keep the surface and motion plausible when observations are missing. Pose estimates, body shapes, surface meshes and whole-person trajectories answer different questions, so the worked examples check them separately.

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

## Rotations: the geometry of a joint

Think of a joint rotation as a rule for moving the three unit axes of a local frame. With column vectors, the columns of the rotation matrix $R$ are the directions of those axes after the rotation. The axes remain unit length and perpendicular, so $R^\top R=I$. Requiring $\det R=1$ also keeps the frame right-handed. The name $SO(3)$ refers to the set of all such matrices and to their composition by matrix multiplication.

An **axis–angle vector** $\omega$ stores an angle $\theta=\Vert\omega\Vert$ and, for nonzero angles, a unit axis $a=\omega/\theta$. For any vector $v$, split it into $v_\parallel=(a^\top v)a$ and $v_\perp=v-v_\parallel$. The parallel part stays fixed. The perpendicular part rotates in its plane into $\cos\theta\thinspace v_\perp+\sin\theta\thinspace(a\times v_\perp)$. Let $K$ be the skew-symmetric matrix that implements $Kv=a\times v$. Applying that cross product twice gives $K^2v=a(a^\top v)-v=-v_\perp$. Substitution gives Rodrigues' formula:

```math
Rv=v+\sin\theta\,Kv+(1-\cos\theta)K^2v,\qquad
R=\exp([\omega]_\times)=I+\sin\theta\,K+(1-\cos\theta)K^2.
```

At zero angle the map returns the identity. The matrix exponential gives the same formula because $K^3=-K$ and the odd and even powers group into sine and cosine series. Euler angles store three successive turns about specified axes. The order matters, and two axes can align at some poses, causing gimbal lock. A unit quaternion stores four numbers with unit norm. Two opposite quaternions describe the same rotation, which matters when comparing or interpolating their coordinates.

```python
for _ in range(5):
    w = rng.normal(size=3) * 1.5
    R = rodrigues(w)
    assert np.allclose(R, expm(skew(w))) and np.allclose(R.T @ R, np.eye(3)) and abs(np.linalg.det(R) - 1) < 1e-9
print("Rodrigues = exp(skew(w)); rotations are orthonormal with det 1")
```

Training a network to predict one numerical target per rotation raises a continuity problem. Nearby rotations can require far-apart coordinates, as happens when a chosen axis–angle target wraps at $\pi$. One useful target takes the first two columns of the rotation matrix and asks the network to predict their six entries. A predicted pair $(a_1,a_2)$ will rarely be orthonormal by itself. Recover the first direction as $b_1=a_1/\Vert a_1\Vert$. The projection of $a_2$ onto that direction is $(b_1^\top a_2)b_1$. Subtract it to get the perpendicular part and divide by its length to get $b_2$. In code we can normalize $a_2$ first, since its magnitude has no effect on the direction after subtraction. The third column is $b_1\times b_2$. It has unit length and completes the frame with determinant $+1$. [Zhou et al., On the Continuity of Rotation Representations in Neural Networks](https://arxiv.org/abs/1812.07035)

If either input is zero, or if both inputs point along the same line, the perpendicular direction is undefined. Near-collinearity is a numerical problem too. A small change in the input can change the tiny perpendicular component by a large fraction. The implementation normalizes each direction after dividing by its largest component in magnitude to avoid overflow or underflow in the norm. It rejects a perpendicular component below its stated tolerance.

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

Why three or four numbers cannot work is a topological fact, not an engineering accident. $SO(3)$ is homeomorphic to real projective space $\mathbb{RP}^3$, the three-sphere of unit quaternions with antipodal points identified, and $\mathbb{RP}^3$ cannot be embedded in $\mathbb{R}^3$ or $\mathbb{R}^4$; it can be embedded in $\mathbb{R}^5$. Any unique encoding of every rotation in three or four Euclidean coordinates, with a matching decoder, must therefore have a discontinuity somewhere: unit quaternions with the sign fixed ($w\ge0$) jump at 180-degree rotations, axis–angle wraps at $\pi$, and Euler angles are singular at gimbal lock. The six-dimensional representation is the first two columns of $R$, a continuous injective map into $\mathbb{R}^6$ whose inverse on network outputs (Gram–Schmidt) is continuous wherever the two vectors are independent; Zhou et al. also give a five-dimensional one. For local optimization it is often simpler to take a small three-number update $\delta$, turn it into the rotation $`\exp([\delta]_\times)`$ and compose it on the right, $`R\leftarrow R\exp([\delta]_\times)`$. Matrix multiplication keeps the result in $SO(3)$ even though the update was specified in an ordinary vector space.

### Distances, interpolation and averaging on rotations

Losses and metrics need a distance between rotations. The **geodesic distance** is the angle of the relative rotation,

```math
d(R_1,R_2)=\lVert\log(R_1^\top R_2)\rVert=\arccos\frac{\mathrm{tr}(R_1^\top R_2)-1}{2}\in[0,\pi],
```

and the **chordal distance** $\lVert R_1-R_2\rVert_F=2\sqrt2\sin(d/2)$ is a monotone function of it. As losses they differ numerically: the derivative of $\arccos$ is infinite at 1, so a geodesic loss evaluated by this formula has an undefined gradient exactly at the target (implementations clamp the argument or use the chordal form near zero), while the chordal loss is smooth everywhere but flattens near $\pi$. **Quaternions** $q=(\cos\frac\theta2,\sin\frac\theta2u)$ cover each rotation twice ($q$ and $-q$), so a naive $\lVert q-q'\rVert^2$ loss can be large for identical rotations: the laboratory finds a loss of 2.00 between $q$ and $-q$, while the sign-invariant $1-|\langle q,q'\rangle|$ and the geodesic distance are both 0. Composition is the Hamilton product, which costs 16 multiplications against 27 for 3 by 3 matrices.

**Interpolation** between keyframes or for temporal upsampling should follow the geodesic at constant angular speed. Spherical linear interpolation,

```math
\mathrm{slerp}(q_0,q_1,t)=\frac{\sin((1-t)\Omega)}{\sin\Omega}q_0+\frac{\sin(t\Omega)}{\sin\Omega}q_1,\qquad\cos\Omega=\langle q_0,q_1\rangle,
```

after flipping $q_1$ if $\langle q_0,q_1\rangle<0$ so that the shorter arc is taken, does so exactly. Linearly interpolating quaternions and renormalising ("nlerp") follows the same path at non-uniform speed: interpolating a 2.6-radian rotation in ten steps, slerp takes ten steps of 0.260 radians, nlerp steps from 0.207 to 0.302. For small angles the difference vanishes, which is why nlerp is used inside skinning, where speed does not matter.

**Averaging** rotations, needed to fuse estimates from several views or frames, has three standard answers. The **chordal mean** projects the arithmetic mean of the matrices back onto $SO(3)$ by the singular value decomposition, $\bar R=U\mathrm{diag}(1,1,\det(UV^\top))V^\top$ for $\sum_iR_i=U\Sigma V^\top$, in closed form. The **Karcher mean** minimises the sum of squared geodesic distances and is found by iterating $\bar R\leftarrow\bar R\exp\left(\frac1n\sum_i\log(\bar R^\top R_i)\right)$. The **geodesic median** minimises the sum of distances, by the same iteration with weights $1/d_i$ (Weiszfeld's algorithm). With 40 rotations scattered by 0.15 radians around a true centre and four outliers 2.8 radians away, the laboratory finds errors of 0.068 radians for the chordal mean, 0.273 for the Karcher mean and 0.055 for the median. The Karcher mean is the most sensitive because an outlier's pull grows with its geodesic distance, up to $\pi$; the chordal mean is more robust than its simplicity suggests because the chordal distance saturates (2.79 at 2.8 radians against 2.8), and the median bounds each sample's influence. Gradients for fitting use the perturbation $`R\exp([\delta]_\times)`$ introduced above, with $`\partial(R\exp([\delta]_\times)v)/\partial\delta=-R[v]_\times`$ at $\delta=0$; Chapter 155 derives the full Jacobian calculus on $SO(3)$.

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

## Kinematic trees and skinning

A skeleton is a tree of joints. Each joint $j$ has a parent $p(j)$, a rest-pose offset $t_j$ from its parent, and a local rotation $R_j$. **Forward kinematics** composes rigid transforms from the root: the world transform of joint $j$ is $`G_j=G_{p(j)}\begin{bmatrix}R_j&t_j\cr 0&1\end{bmatrix}`$, so a joint's world position depends on all rotations along the path to the root, which is why errors at the pelvis or spine propagate to the hands and feet.

A surface mesh follows the skeleton by **linear blend skinning** (LBS): each vertex $v$ has weights $w_j\ge0$ summing to 1 over joints, and its posed position is

```math
v'=\sum_jw_jG_j\bar G_j^{-1}v,
```

where $\bar G_j$ is the joint's rest-pose transform, so $G_j\bar G_j^{-1}$ moves a point rigidly with joint $j$. When all weight is on one joint, the vertex moves rigidly, which the laboratory checks. When weights are split, LBS averages rotation matrices, and the average of rotations is not a rotation: around a twisting joint the skin collapses toward the bone. In the laboratory, a ring of skin around a forearm weighted equally to elbow and wrist keeps its radius of 0.1 at no twist, shrinks to 0.071 at a 90-degree wrist twist, and collapses to zero at 180 degrees, the "candy-wrapper" artefact. Remedies include dual-quaternion skinning (Kavan et al., 2007), which blends rigid transforms without volume loss, additional twist bones, and the **pose-dependent corrective blend shapes** that SMPL learns from scans.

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

### Trace a two-joint pose with noncommuting rotations

A root sits at $(2,0,0)$ and turns by 90 degrees about the world $z$ axis. Its child joint is one unit along the root's local $x$ axis. The child turns 90 degrees about its local $x$ axis. A marker sits at offset $(0,1,0)$ in the child's frame. Where is the marker in the world?

**Worked answer.** The root turn carries the child's rest offset $(1,0,0)$ to $(0,1,0)$, so the child origin is $(2,1,0)$. The marker starts at one unit along the child's $y$ axis. The child rotation sends that direction to $(0,0,1)$. Applying the root rotation next leaves it there since that rotation is about $z$. Add the marker offset to the child origin to get $(2,1,1)$. This uses the order $R_zR_x$, acting on a column from right to left. If only the two rotations are reversed, then the root turn sends the original marker direction to $(-1,0,0)$, which the $x$ turn leaves fixed. Adding that wrong offset to the same origin gives $(1,1,0)$. A straight skeleton with rotations all about the same axis would miss this bug because those rotations commute.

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

### Derivatives of the skinned mesh

Fitting a body model to images or scans needs the derivative of every posed vertex with respect to every joint rotation. Automatic differentiation provides it, but the analytic form explains the cost and the structure. Write $A_j=G_j\bar G_j^{-1}$, so that $v'=\sum_jw_jA_jv$ and $p_j=A_jv$ is the vertex as carried rigidly by joint $j$. Perturb joint $k$'s local rotation on the right, $`R_k\leftarrow R_k\exp([\delta]_\times)`$. Every joint $j$ in the subtree of $k$ (including $k$) has its world transform premultiplied by a rotation about joint $k$'s world origin $o_k$ through the world-frame angle $R^w_k\delta$, where $R^w_k$ is the rotation part of $G_k$; joints outside the subtree are unaffected. To first order a point $p$ carried by such a joint moves by $(R^w_k\delta)\times(p-o_k)$, so

```math
\frac{\partial v'}{\partial\delta_k}=-\sum_{j\in\mathrm{sub}(k)}w_j\left[p_j-o_k\right]_\times R^w_k .
```

The Jacobian is sparse: a vertex depends only on the joints that carry it and their ancestors, which for SMPL's skinning weights is a handful of joints per vertex, and the derivatives with respect to the pelvis involve every vertex. The laboratory implements this formula for a three-joint chain with 50 vertices and smoothly varying weights and compares it with finite differences: the largest relative discrepancy is $4.8\times10^{-7}$, consistent with first-order finite-difference error.

### Dual-quaternion skinning

The candy-wrapper collapse comes from averaging matrices. **Dual-quaternion skinning** (Kavan et al., 2007) averages rigid transforms in a representation where the normalised average is again rigid. A rigid transform with rotation quaternion $q_r$ and translation $t$ is the unit dual quaternion $\hat q=q_r+\varepsilon q_d$ with $q_d=\frac12tq_r$ (treating $t$ as a pure quaternion) and $\varepsilon^2=0$. Skinning blends $\hat b=\sum_jw_j\hat q_j$, after flipping each $\hat q_j$ to the same hemisphere as the first (since $\hat q$ and $-\hat q$ are the same transform), divides by the norm of $b_r$, and applies the resulting rotation $b_r$ and translation $t=2b_db_r^\ast$. In the laboratory, the ring that LBS shrinks to radius 0.071 at a 90-degree twist and to 0 at 180 degrees keeps its radius of 0.100 under dual-quaternion skinning. Its own artefacts are a bulge on the outside of bent joints, because it preserves volume by rigid motion where real tissue compresses, and a discontinuity when the blended rotations differ by more than 180 degrees and the hemisphere test flips. Production rigs therefore combine skinning methods with learned or sculpted correctives, which is the approach SMPL takes.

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

**SMPL** (Loper et al., 2015) is the most widely used parametric body model. It represents a body by a mesh of 6,890 vertices driven by 24 joints (a root and 23 body joints) with pose $\theta\in\mathbb{R}^{72}$ (an axis–angle rotation per joint) and shape $\beta$ (typically 10 coefficients of a principal-component shape space learned from thousands of registered scans). The model is

```math
M(\beta,\theta)=W\left(T(\beta,\theta),J(\beta),\theta,\mathcal W\right),\qquad T(\beta,\theta)=\bar T+B_S(\beta)+B_P(\theta),
```

where $\bar T$ is the mean template, $B_S(\beta)=\sum_k\beta_kS_k$ adds identity-dependent shape offsets, $B_P(\theta)$ adds pose-dependent corrective offsets that are linear in the elements of $(R_j(\theta)-I)$ over the 23 non-root joints (207 numbers), the rest joint locations are regressed from the shaped mesh, $J(\beta)=\mathcal J(\bar T+B_S(\beta))$, and $W$ is linear blend skinning with weights $\mathcal W$. Everything except skinning is linear, which makes the model fast and differentiable; the laboratory checks that the rest-pose joints are affine in $\beta$. The corrective blend shapes are learned so that LBS plus correction matches scans, fixing much of the candy-wrapper and elbow-collapse error.

Extensions add detail. **SMPL-H** adds articulated hands from the MANO hand model; **SMPL-X** (Pavlakos et al., 2019) adds hands, an expressive face with jaw and eye joints, and expression coefficients, with 10,475 vertices and 54 joints; **GHUM** (Xu et al., 2020) replaces linear spaces with nonlinear ones learned by variational autoencoders and models the body with face and hands at several resolutions; **STAR** reduces SMPL's parameters with sparse, local corrective blend shapes. Industrial rigs used for avatars and animation (such as those named in job descriptions, including Meta's MHR and others) differ in joint sets, parameterisation and licensing, and converting between them requires fitting one model to another's mesh, which is itself an optimisation with error to report. Licensing deserves attention: the SMPL family's licences restrict commercial use, which affects products.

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

### How SMPL is learned from scans

A linear model with millions of parameters can be learned only if every training example is in the same mesh topology, so learning starts with **registration**: deforming a template mesh to fit each 3D scan, so that vertex $i$ means the same anatomical point in every scan. SMPL's registrations were made by *coregistration* (Hirshberg et al., 2012), which fits the template to the scan by minimising scan-to-mesh distance while coupling it to the current body model, so that registrations and model improve together and the model's prior fills holes and resolves ambiguous regions of the scans. The learning then separates pose from shape using two kinds of data. A **multi-pose** set (many poses of a few people) determines the pose-dependent parameters: the skinning weights $\mathcal W$ (initialised from an artist's rig), the pose blend shapes $\mathcal P$, and the joint regressor $\mathcal J$, by minimising the vertex error between registrations and the model posed with per-scan pose parameters and per-subject templates, alternating between the per-scan unknowns and the shared parameters, with regularisers that keep $\mathcal P$ small and $\mathcal W$ near its initialisation. The regressor is constrained to be sparse and non-negative, so each joint is a convex combination of nearby vertices and moves plausibly when shape changes. A **multi-shape** set (thousands of people in a standard pose, from the CAESAR survey) determines the shape space: each registration is "unposed" with the learned pose model, and principal component analysis of the unposed meshes gives the mean template $\bar T$ and the shape directions $S_k$ ordered by variance, of which the first 10 are usually used.

The pose blend shapes are linear in the 207 entries of $(R_j-I)$ over the 23 non-root joints. Subtracting the identity makes the correction exactly zero in the rest pose, so the template is not distorted; rotation-matrix entries are smooth functions of pose, unlike axis–angle near $\pi$; and linearity keeps the model a single matrix multiply, $6{,}890\times3\times207\approx4.3$ million parameters. The cost of linearity is that strongly nonlinear deformations are only approximated, and because every joint's rotation can affect every vertex, the learned correctives contain spurious long-range correlations; **STAR** (Osman et al., ECCV 2020) restricts each joint's correctives to a sparse local region and makes them depend on body shape. The laboratory learns correctives for the twisting forearm: the target "scan" twists the skin by half the wrist angle without shrinking it, and a linear map from the nine entries of $R-I$ to rest-pose offsets is fitted by least squares to 200 random twists within $\pm1.6$ radians. On held-out twists, the largest vertex error falls from 0.0090 with plain LBS to 0.0013 with correctives, and the corrective is exactly zero at rest. A PCA on 300 synthetic "registrations" generated from six shape directions plus noise shows the expected structure: the first, third, sixth and tenth components explain 0.551, 0.848, 0.893 and 0.896 of the variance, so six components capture all the structure and the rest is noise, which is how the number of shape components is chosen in practice.

### Hands, faces and the extended family

**MANO** (Romero et al., 2017) models the hand with 778 vertices and 16 joints (the wrist and three per finger), learned from about a thousand hand scans with the same recipe as SMPL; its 45 pose parameters are often replaced by the first 6 to 12 principal components of hand poses, which regularises fitting but cannot express unusual finger configurations. **FLAME** (Li et al., 2017) models the head with 5,023 vertices, joints for the neck, jaw and eyeballs, 300 shape and 100 expression components learned from 3D scans and 4D facial sequences, and pose correctives; expression blend shapes are linear and added in the rest pose, like identity shape. SMPL-X composes the body with a FLAME-like head and MANO hands into 10,475 vertices and 54 joints. Hand fitting adds problems of its own: self-occlusion of fingers, frequent contact with objects, and ambiguity between finger flexion and viewpoint. Methods penalise interpenetration with signed distance fields, encourage contact where the hand surface is close to the object (as in grasp datasets such as GRAB), and regress hands with large transformers trained on many datasets (HaMeR; Pavlakos et al., CVPR 2024). Face tracking fits FLAME to facial landmarks and, for detail, to image intensities with a differentiable renderer, and expression capture must separate expression from identity, which a single image cannot do without priors.

**Newer rigs** change the parameterisation rather than the principle. Meta's **Momentum Human Rig** (MHR, arXiv:2511.15586, November 2025) decouples skeleton and surface shape, following the ATLAS model, and pairs a production-style rig with a pose-corrective system inspired by its Momentum library; the SAM 3D Body model (arXiv:2602.15989, 2026) is the first mesh-recovery model built on it, with prompts such as keypoints and masks guiding inference (both from the papers' abstracts). Decoupling skeleton from shape matters for retargeting and animation because bone lengths can be set independently of soft-tissue shape. **Converting** between models with different topologies (SMPL to SMPL-X to MHR) is done by fitting: the target model is optimised to match the source mesh through a precomputed vertex correspondence (barycentric coordinates on the other mesh), and the residual, typically largest at hands, face and extreme body shapes, should be reported in millimetres, because a dataset converted between models carries this error into every model trained on it.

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

## Inverse kinematics

**Inverse kinematics** (IK) finds joint angles that place end effectors (hands, feet, head) at targets, used to fit bodies to keypoints, to retarget motion between skeletons, and to control robots. Linearising forward kinematics $f(q)$ around the current angles gives $f(q+\Delta q)\approx f(q)+J\Delta q$, with $J$ the Jacobian. Gauss–Newton solves $J\Delta q=e$ for the error $e$ in the least-squares sense, $\Delta q=J^\top(JJ^\top)^{-1}e$ for a redundant arm; near a **singularity** (an arm fully stretched, so that no joint velocity moves the hand along the arm), $JJ^\top$ is nearly singular and the step explodes. **Damped least squares** (Levenberg–Marquardt) solves

```math
\Delta q=J^\top\left(JJ^\top+\lambda^2I\right)^{-1}e,
```

trading accuracy near singularities for bounded steps. The laboratory solves IK for a planar three-link arm: for a reachable target both versions converge, the damped one with smaller steps (largest step 1.19 radians against 2.59); for a target out of reach, the undamped solver takes steps up to 17 radians and ends with an error of 0.29, while the damped solver stays stable (largest step 0.37) and reaches the closest achievable point (error 0.23, the distance by which the target exceeds the arm's reach).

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

Full-body IK adds joint limits (inequality constraints, handled by projection, penalties or constrained optimisation), multiple targets with priorities, and priors that keep poses natural. Learned IK maps sparse targets (for example head and hand positions from a virtual-reality headset and controllers) to full-body poses, where the problem is badly underdetermined and a motion prior is essential.

## Estimating pose from images and video

### Keypoints

Two-dimensional keypoint detectors predict joint locations in the image, usually as **heatmaps**, one per joint, whose peaks give positions with sub-pixel refinement; architectures keep high resolution throughout (HRNet; Sun et al., 2019) or use plain vision transformers (ViTPose; Xu et al., 2022). Multi-person methods are **top-down** (detect people, then estimate each person's pose in a crop; accurate but cost grows with the number of people and fails when detection fails under crowding) or **bottom-up** (detect all joints, then group them into people, for example with part affinity fields in OpenPose; Cao et al., 2017). Occlusion, motion blur, unusual poses and crowding are the main failure modes; training with synthetic occluders, blur augmentation and crowded-scene data helps, and temporal models can carry estimates through brief occlusions.

**Decoding a heatmap** into a coordinate is where systematic sub-pixel error enters. The network predicts each heatmap at a stride $s$ (typically 4) relative to the input crop, trained to match a Gaussian centred on the keypoint. Taking the argmax cell quantises the location: if the true location is uniformly distributed within a cell, the error in each axis is uniform on $\pm s/2$, and the expected Euclidean error is $s$ times the mean distance from the centre of a unit square to a uniform point in it, $(\sqrt2+\ln(1+\sqrt2))/6\approx0.383$, which is 1.53 pixels at stride 4 (the laboratory measures 1.53). The long-used heuristic of shifting a quarter cell towards the higher neighbour halves this (0.77 pixels). **DARK** (Zhang et al., CVPR 2020) uses the fact that the logarithm of a Gaussian is quadratic: a second-order Taylor expansion of $\log H$ at the maximum $m$ gives the sub-cell peak $\mu=m-(\nabla^2\log H)^{-1}\nabla\log H$, exact for a noise-free Gaussian (error 0.00 in the laboratory), with the predicted heatmap first smoothed so that it is closer to Gaussian. **Soft-argmax** or integral regression (Sun et al., ECCV 2018) takes the expectation of the coordinate under a softmax of the heatmap; it is differentiable, so the coordinate itself can be supervised, but probability mass on the background pulls the estimate towards the centre of the map, a bias of 0.17 pixels in the noise-free laboratory case that depends on the softmax temperature. With noise added to the heatmaps the ordering changes: argmax 2.05, quarter-shift 1.31, DARK 1.05 and soft-argmax 0.90 pixels, because averaging over many cells suppresses noise that a local Taylor expansion amplifies. **SimCC** (Li et al., ECCV 2022) avoids two-dimensional maps altogether, classifying the $x$ and $y$ coordinates separately into bins finer than a pixel. The training targets have their own bias: generating the target Gaussian at the quantised rather than the true sub-pixel location, or misaligning coordinates between resolutions and under horizontal flipping, adds systematic offsets, which "unbiased data processing" (Huang et al., CVPR 2020) corrected.

Two-dimensional pose is evaluated, as in the COCO benchmark, by **object keypoint similarity**, $\mathrm{OKS}=\sum_i\exp(-d_i^2/(2s^2k_i^2))\delta(v_i>0)/\sum_i\delta(v_i>0)$, where $d_i$ is the error of keypoint $i$, $s^2$ the person's area, $k_i$ a per-keypoint constant reflecting annotator variability (larger for hips than eyes), and $v_i$ visibility; average precision is computed over OKS thresholds from 0.50 to 0.95, so a fixed pixel error costs more for small people and for precisely annotated keypoints. **Whole-body** keypoints add feet, face and hands (133 points in COCO-WholeBody), where the small scale of hands and faces makes decoding error a larger fraction of OKS. The cost structure decides between pipeline types: top-down cost is one detector pass plus one pose pass per person, linear in the crowd size, while bottom-up cost is one pass plus grouping, nearly constant. Foundation models specialised to humans, such as Sapiens (Khirodkar et al., ECCV 2024), pretrained by masked autoencoding on a very large collection of human images at high resolution and fine-tuned for keypoints, segmentation, depth and normals, have become strong backbones.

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

### Detecting and tracking people

Video pipelines must keep each person's identity across frames, both to smooth estimates and to fit one body shape per person. The standard design is **tracking by detection**. Each track carries a motion model, usually a constant-velocity Kalman filter on the box or on keypoints (Chapter 155), which predicts its position in the next frame; a cost matrix between predicted tracks and new detections combines geometric distance (box IoU, or Mahalanobis distance under the filter's covariance) with appearance similarity from a re-identification embedding; an assignment step matches tracks to detections; unmatched detections start tracks and tracks unmatched for too long are deleted. The **Hungarian algorithm** finds the assignment of minimum total cost in $O(n^3)$; greedy matching, closest pair first, is cheaper and differs only when costs are ambiguous. **ByteTrack** (Zhang et al., ECCV 2022) observed that discarding low-confidence detections, standard practice to avoid false positives, throws away exactly the detections of partly occluded people; it associates high-score detections first and then matches the remaining tracks against the low-score detections, while letting only high-score detections start new tracks. **Re-identification** embeddings, trained with classification or triplet losses on person identities, recover identities after long occlusions or when people leave and re-enter, at the cost of failing on similar clothing.

Tracking is scored by metrics that weight different errors. **MOTA** $`=1-\sum_t(\mathrm{FN}_t+\mathrm{FP}_t+\mathrm{IDSW}_t)/\sum_t\mathrm{GT}_t`$ counts misses, false positives and identity switches against the number of ground-truth objects; it is dominated by detection errors, since there are many more of those than switches. **IDF1** $=2\thinspace\mathrm{IDTP}/(2\thinspace\mathrm{IDTP}+\mathrm{IDFP}+\mathrm{IDFN})$ first finds the best one-to-one mapping between predicted and true identities over the whole sequence and then counts frames consistent with it, so it measures how long identities are kept. **HOTA** (Luiten et al., IJCV 2021) is the geometric mean of a detection accuracy and an association accuracy, averaged over localisation thresholds, which balances the two. The laboratory simulates eight people for 200 frames, in a sparse and a crowded scene, with a quarter of the detections at low confidence (partly occluded) and some clutter, averaged over five scenes. Greedy and Hungarian assignment give the same MOTA (0.717 sparse, 0.698 crowded) and nearly the same IDF1 (0.752 and 0.749 sparse, 0.724 and 0.727 crowded), because the motion predictions are good relative to the spacing of people. The second, low-score stage changes everything: misses fall from about 446 to 88 per scene, MOTA rises to 0.941 and 0.937 and IDF1 to 0.886 and 0.905, at the cost of a few false positives (0.6 and 2.0 per scene). Crowding roughly doubles identity switches (about 7 against 15 without the second stage). The lesson is that the choice of what evidence to associate matters more than the optimality of the assignment, until people are so close that predictions become ambiguous, where appearance features matter most.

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

### Lifting two-dimensional keypoints to three dimensions

Lifting predicts 3D joints from detected 2D joints alone. The ambiguity it must resolve can be counted. Under orthographic (or weak-perspective) projection, reversing the depth component of any bone, $(d_x,d_y,d_z)\to(d_x,d_y,-d_z)$, preserves its projection and its length; the bones are independent, so a skeleton of $B$ bones has $2^B$ poses with identical projections and bone lengths, 65,536 for 16 bones. The laboratory builds a random 17-joint skeleton with 25-centimetre bones and finds that randomly flipped poses differ from the true one by 188 mm MPJPE on average. Full perspective breaks the symmetry, since a bone pointing towards the camera is magnified, but weakly: at 5 m with a 1,000-pixel focal length the flipped poses' projections differ from the true one by a median of 7.0 pixels (16.4 at most), for a person about 340 pixels tall, an amount comparable to keypoint detection error. Geometry alone therefore cannot resolve the ambiguity; priors on poses (joint limits, learned pose distributions), temporal consistency and image evidence about depth (shading, occlusion order, contact with the ground) do.

Lifting methods differ in how they apply those priors. Martinez et al. (ICCV 2017) showed that a simple multilayer perceptron from 2D detections to 3D joints is a strong baseline, which suggested that much of the difficulty of 3D pose lies in 2D detection. VideoPose3D (Pavllo et al., CVPR 2019) applies dilated temporal convolutions over windows of up to 243 frames and adds semi-supervised training by projecting predicted 3D poses back to 2D on unlabelled video; transformer lifters (PoseFormer, MotionBERT) model space and time jointly, and MotionBERT pretrains by recovering 3D motion from corrupted 2D sequences. Lifting is cheap, independent of appearance (so it transfers across domains) and good at temporal smoothness; it cannot recover what the 2D detector lost, and it discards the image's depth cues, so its errors concentrate on depth and on poses that are rare in its training data.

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

### Lifting and mesh recovery

Recovering 3D from one image is ambiguous (depth, scale and some limb directions are not observable), so methods combine learned priors with geometric constraints. **Optimisation-based fitting** (SMPLify; Bogo et al., 2016) fits SMPL to detected 2D keypoints by minimising reprojection error plus priors on pose (a mixture-of-Gaussians or learned prior such as VPoser), shape, joint angles and interpenetration. **Regression** (HMR; Kanazawa et al., 2018) predicts SMPL parameters and a camera directly from the image with a network, trained with 2D keypoint losses, 3D losses where available, and an adversarial prior on poses; **SPIN** (Kolotouros et al., 2019) puts optimisation in the training loop, using fits initialised by the network as pseudo-labels; transformer-based regressors trained on large mixtures of real and synthetic data (HMR 2.0; Goel et al., 2023) improved robustness substantially. **Dense** methods predict correspondences from every pixel to the body surface (DensePose) or vertex positions directly.

The fitting objective makes the trade-offs concrete. SMPLify minimises, over pose $\theta$, shape $\beta$ and camera translation $t$,

```math
E(\theta,\beta,t)=\sum_jc_j\rho\left(\Pi_K\left(J_j(\theta,\beta)+t\right)-x_j\right)+\lambda_\theta E_\theta(\theta)+\lambda_aE_a(\theta)+\lambda_\beta\lVert\beta\rVert^2+\lambda_{sp}E_{sp}(\theta,\beta),
```

where $x_j$ are detected 2D joints with confidences $c_j$, $\Pi_K$ is perspective projection with intrinsics $K$, $\rho$ is a robust penalty (Geman–McClure) against detection outliers, $E_\theta$ a learned pose prior, $E_a$ a penalty on unnatural bending of elbows and knees, and $E_{sp}$ an interpenetration penalty. The optimisation is non-convex, so it is run in stages (camera and torso first, then all joints, with decreasing prior weights) from several initial orientations, keeping the best. Its weaknesses are depth ambiguity (many 3D poses project to the same 2D joints, resolved only by the prior), sensitivity to initialisation, and speed (seconds per image). Regression is fast and robust but less precisely aligned with image evidence; this is why the best pipelines regress an initial estimate and refine it with a few optimisation steps (as SPIN does in training and many systems do at inference), and why pseudo-labels for training come from optimisation initialised by regression.

### The camera model inside a mesh regressor

Regressors such as HMR see a square crop around the person and predict, besides pose and shape, a **weak-perspective camera** $(s,t_x,t_y)$: the body's 3D joints are projected orthographically, scaled by $s$ and shifted, $x=s\Pi_\text{orth}(X)+t$. Converting to a perspective camera requires a focal length $f$ and gives a depth $t_z=2f/(bs)$ for a crop of $b$ pixels with coordinates normalised to $[-1,1]$; HMR-style training assumed a very large focal length (5,000 pixels), which makes the perspective camera nearly orthographic. Three systematic errors follow, and they matter far more for world-grounded applications than for PA-MPJPE.

First, **treating the crop as if it were centred** in the image. A person at horizontal distance $x_\text{off}$ from the principal point is seen along a ray tilted by $\arctan(x_\text{off}/f)$; a model that sees only the crop cannot know this and attributes the oblique view to the body's own orientation, so its global orientation is wrong by that angle: 16.7 degrees at 300 pixels and 31.0 degrees at 600 pixels from the centre with $f=1{,}000$, as the laboratory computes. CLIFF (Li et al., ECCV 2022) fixed this by feeding the crop's location and size in the full image to the network and computing the reprojection loss in full-image coordinates with an estimated focal length. Second, **weak perspective ignores depth variation within the body**: the laboratory projects a body 0.50 m deep with a perspective camera and compares it with a weak-perspective projection scaled for the body's mean depth; the largest discrepancy is 36.9 pixels at 2 m, 5.8 at 5 m and 1.4 at 10 m, so close-range images (selfies, egocentric views of others, robots near people) violate the model badly, and a network trained under it compensates by distorting the pose. Third, **focal length**: with the wrong $f$, distance and body size trade off against each other and foreshortening is misattributed to pose; CameraHMR (Patel and Black, 2025) estimates the field of view with a network trained on images whose camera parameters are known from their metadata and uses it to fit and train with full perspective (from the paper's abstract and summaries). For a robot that must place its feet where a human did, a 30-degree tilt or a 20 percent scale error is fatal even when PA-MPJPE is excellent.

### Training mixtures and pseudo-label quality

Mesh regressors are trained on mixtures: studio datasets with motion-capture ground truth (accurate, limited diversity), synthetic renders (perfect labels including camera and contact, with an appearance gap), and in-the-wild images with **pseudo-labels** from fitting (diverse, noisy). Pseudo-label noise is managed in four ways. *Filtering* discards fits with high reprojection error, high prior energy (unlikely poses), interpenetration or implausible physics. *Weighting* by detection confidence and fit quality lets uncertain labels contribute less. *Iterative refinement*, as in SPIN, refits labels with the improved network as initialiser, so labels and model improve together, with the risk of confirming the network's own biases. *Robust losses* bound the influence of the remaining outliers. HMR 2.0 (4DHumans) owes much of its robustness to a large pseudo-labelled collection built this way. BEDLAM's authors reported that a regressor trained only on their synthetic data, with simulated clothing and varied scenes, matches or exceeds real-data training on real benchmarks, which shifts the question from whether synthetic data works to which factors of realism (clothing physics, lighting, camera distribution) matter, a question their ablations began to answer.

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

### Temporal and world-grounded tracking

Per-frame estimates jitter and are inconsistent; video methods add temporal models (VIBE used a recurrent network with a motion discriminator; Kocabas et al., 2020) and motion priors (HuMoR models motion as a conditional variational autoencoder over transitions; Rempe et al., 2021). With a moving camera, body motion and camera motion are confounded: a person walking with a following camera appears stationary in the image. **World-grounded** methods estimate the camera's motion (with SLAM or visual odometry, Chapter 155) and the person's motion in world coordinates jointly, using priors such as feet that do not slide when in contact with the ground (SLAHMR, Ye et al., 2023; WHAM, Shin et al., 2024).

Smoothing trades jitter for lag. The laboratory filters a noisy position track with an exponential moving average: with no smoothing the static jitter (mean absolute acceleration) is 16.5 m/s² and the lag to reach 90 percent of a step change is zero; with smoothing factor 0.5 the jitter falls to 6.1 m/s² and the lag rises to 100 ms; with 0.2, 2.1 m/s² and 333 ms. Adaptive filters such as the One-Euro filter lower the smoothing when motion is fast, and offline methods can smooth without lag by using future frames; real-time systems must choose a point on this curve.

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

### World-grounded motion as trajectory optimisation

With a moving camera, the world-frame problem can be written as one optimisation over the whole sequence. The unknowns are the body's shape $\beta$ (one per person), its pose $\theta_t$, root orientation $\Phi_t$ and root translation $\tau_t$ in world coordinates, the camera poses $(R^c_t,c_t)$, the ground plane, and per-frame contact probabilities $p_{t,f}$ for each foot $f$. A typical objective is

```math
E=\sum_{t,j}w_{tj}\rho\left(\Pi\left(R_t^{c\top}(J_j(\beta,\theta_t,\Phi_t,\tau_t)-c_t)\right)-x_{tj}\right)+\lambda_m\sum_tE_\text{motion}(\theta_{t-1},\theta_t)+\lambda_c\sum_{t,f}p_{t,f}\lVert\dot X_{t,f}\rVert^2+\lambda_g\sum_{t,f}\max(0,-h_{t,f})+\lambda_s\sum_t\lVert\ddot c_t\rVert^2 ,
```

with a robust reprojection term over detected 2D joints, a motion prior, zero world velocity $\dot X$ for feet in contact, no penetration of the ground (height $h$), and smooth camera motion. The camera trajectory comes from SLAM or visual odometry (Chapter 155), which from a monocular camera is known only up to an unknown scale $s$, $c_t=s\hat c_t$. The human supplies what SLAM lacks: bodies have a known range of sizes, so their image size gives metric depth, and feet in contact are stationary in the world. The contact term alone determines the scale. If $p_t$ is a foot's position relative to the camera, its world position is $s\hat c_t+p_t$; zero velocity during contact means $s\Delta\hat c_t+\Delta p_t=0$, and least squares over contact frames gives

```math
\hat s=-\frac{\sum_t\Delta\hat c_t\cdot\Delta p_t}{\sum_t\lVert\Delta\hat c_t\rVert^2}.
```

The laboratory simulates a person walking with a following camera whose SLAM trajectory is scaled down by a factor 2.5, and recovers $\hat s=2.510$ from 176 contact frames. The estimate requires the camera to translate during contact; a camera that only rotates leaves the scale unobservable from contacts, and the body-size prior must provide it. Published systems use these ingredients in different ways: SLAHMR (Ye et al., 2023) optimises human and camera jointly with a learned motion prior; WHAM (Shin et al., 2024) regresses world-frame motion from 2D keypoint sequences and the camera's angular velocity and refines it with contact; TRAM (Wang et al., ECCV 2024) scales SLAM with metric depth; GVHMR (Shen et al., 2024) predicts motion in a per-frame "gravity-view" coordinate system defined by gravity and the camera's viewing direction, which avoids accumulating errors in the direction of gravity.

**World-frame metrics** need careful alignment, because the choice of alignment decides which errors are counted. Following WHAM and GVHMR, sequences are cut into segments of 100 frames; **W-MPJPE** aligns each predicted segment to the ground truth using only its first two frames, so drift within the segment counts fully, while **WA-MPJPE** aligns using the whole segment, which removes a constant offset and rotation and hides part of the drift; **RTE** is the root-translation error after rigid alignment, normalised by the distance travelled, in percent; **jitter** is the mean magnitude of the third derivative of joint positions, and **foot sliding** the mean displacement of feet during contact. In the laboratory, a trajectory that drifts slowly away from the truth has an error of 850 mm when aligned at the first frame and 484 mm when aligned over the whole sequence, with an end-point error of 9.2 percent of the distance travelled after alignment. Reporting only the whole-sequence-aligned number would understate by almost half the error that a downstream user (a robot replaying the motion) would experience.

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

### Multiple views

With calibrated cameras, 3D joints follow from triangulation (Chapter 51). The direct linear transform stacks two linear equations per view, $x(P_3^\top X)-P_1^\top X=0$ and $y(P_3^\top X)-P_2^\top X=0$, and takes the singular vector of the smallest singular value; the result is refined by minimising reprojection error. In the laboratory, with 2 pixels of noise and cameras four metres away, the mean 3D error is 61.2 mm from two nearby views (a narrow baseline makes depth poorly constrained), 19.9 mm from four and 8.8 mm from eight, which is why capture stages use many cameras. Learned multi-view methods fuse features across views in a 3D volume or with cross-view attention before predicting joints, which handles occlusion in individual views better than triangulating independent 2D detections.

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

**Learned multi-view fusion** addresses the weakness of triangulating independent detections: one occluded view, whose detector confidently places a joint on the wrong limb, corrupts the linear solve. *Algebraic* learnable triangulation (Iskakov et al., ICCV 2019) weights each view's two DLT rows by a confidence predicted by the network and back-propagates through the singular value decomposition, so the detector learns to report low confidence where it is unreliable. In the laboratory, with six views and one of them wrong by 60 pixels, plain DLT has a mean error of 114.7 mm and confidence-weighted DLT (with confidence 0.1 on the bad view) 11.5 mm. *Volumetric* triangulation goes further: 2D feature maps from every view are unprojected along camera rays into a voxel grid around the person, aggregated across views (summed, or weighted by learned confidences), and processed by a 3D convolutional network that outputs a volumetric heatmap per joint, decoded by soft-argmax. It reasons about all views jointly, so occlusion in one view is compensated by evidence in others, at the cost of memory cubic in the grid resolution; multi-person versions (VoxelPose; Tu et al., ECCV 2020) first localise people in a coarse grid of the room.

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

### Inertial motion capture

Body-worn **inertial measurement units** capture motion without cameras, outdoors and under occlusion. Each sensor reports its orientation (from on-board fusion of gyroscope, accelerometer and usually magnetometer) and its acceleration. Full suits with 15 or more sensors, one per segment, give orientations of every segment directly; the hard problem is **sparse** capture with about six sensors (wrists, lower legs, head and pelvis), which is wearable enough for daily use. Sparse sensors leave the pose underdetermined: an elbow angle is not fixed by the wrist's and pelvis's orientations alone, and a lower leg is nearly vertical both when standing and when sitting on a chair, so the thigh's posture is ambiguous. Methods resolve this with priors and dynamics: SIP (von Marcard et al., 2017) optimises SMPL over a sequence to match orientations and accelerations; DIP (Huang et al., SIGGRAPH Asia 2018) learns a bidirectional recurrent network from synthetic IMU data generated from motion capture; TransPose (Yi et al., SIGGRAPH 2021) predicts poses in stages and estimates global translation from predicted foot contacts, the zero-velocity update of pedestrian dead reckoning (Chapter 155); PIP (Yi et al., CVPR 2022) adds a physics-aware optimiser. Error sources are distinctive: sensor-to-segment misalignment (calibrated with a known pose at the start, and drifting as straps slip), magnetic disturbances indoors that corrupt heading, and double-integration drift of position, which contact detection bounds. Combining a few IMUs with a camera, as head-mounted devices do, constrains global position and heading from vision and body pose from inertia.

### Egocentric bodies

Head-mounted cameras see the wearer's own body poorly (hands and occasionally feet, heavily foreshortened) and see other people from close range. Egocentric body pose is estimated from the head's motion (from the device's visual–inertial tracking), the visible hands, and learned motion priors; datasets such as EgoBody and Ego-Exo4D (Grauman et al., 2024) pair egocentric recordings with exocentric capture to provide ground truth.

## Losses and constraints

Training and fitting losses encode what a plausible human is. **Data terms**: 2D keypoint reprojection error weighted by detection confidence, 3D joint error, vertex error where meshes are available, silhouette or dense-correspondence terms. **Priors**: on poses (learned densities), shapes (a Gaussian on $\beta$), and joint limits. **Biomechanical** terms: constant bone lengths over a sequence, joint angle limits, symmetric limb lengths. **Temporal** terms: penalties on acceleration or jerk, or a learned motion prior. **Physical** terms: feet do not penetrate the floor; a foot in contact with the ground does not slide (**foot skating**); the body does not interpenetrate itself or the scene; and the motion is consistent with gravity and contact forces.

Physical plausibility can be measured and enforced. **Foot skating** is measured as the horizontal velocity of a foot while its height is below a contact threshold; in the laboratory a synthetic foot track slides 11.3 cm while in contact. **Static balance** requires the projection of the centre of mass onto the ground to lie inside the support polygon formed by the contact points; dynamic balance uses the zero-moment point, the point on the ground where the net moment of gravity and inertial forces has no horizontal component, which must lie inside the support polygon for contact without tipping. **Inverse dynamics** computes the joint torques and contact forces that would produce an observed motion (with the Newton–Euler equations over the kinematic tree and estimated segment masses); implausible torques or forces that pull on the ground indicate errors. Physics-based methods go further and track the video with a simulated character controlled by a policy, so the result is physically valid by construction (for example, policies trained with reinforcement learning to imitate motion capture, as in DeepMimic; Peng et al., 2018), at the cost of simulation and the risk of falling when the estimate is poor.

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

### Inverse dynamics, derived

Inverse dynamics answers the question "what forces would produce this motion?", and its answer is the most sensitive test of whether an estimated motion is physical. For a serial chain, the **recursive Newton–Euler algorithm** computes joint torques in two passes, at cost linear in the number of links (Featherstone, 2008). The *forward pass* propagates angular velocities $\omega_i$, angular accelerations $\alpha_i$ and the linear accelerations $a_{c,i}$ of each link's centre of mass outward from the base; in the plane, with link $i$ of length $l_i$ along the unit vector $u_i$ and its normal $u_i^\perp$, the acceleration of a point at distance $r$ along the link is the acceleration of the link's proximal joint plus $\alpha_ir\thinspace u_i^\perp-\omega_i^2r\thinspace u_i$. Gravity is included by giving the base an upward acceleration $g$, which is equivalent to adding $-m_ig$ to every link. The *backward pass* propagates forces and moments inward from the free end: the force exerted on link $i$ by its parent is $f_i=m_ia_{c,i}+f_{i+1}$, and the torque at joint $i$ balances the link's angular momentum change and the moments of these forces,

```math
\tau_i=I_i\alpha_i+\tau_{i+1}+r_{c,i}\times m_ia_{c,i}+r_{i,i+1}\times f_{i+1},
```

with $r_{c,i}$ and $r_{i,i+1}$ the vectors from joint $i$ to the link's centre of mass and to the next joint. The laboratory implements both passes for a planar two-link leg and compares the result with the closed-form manipulator equation $M(q)\ddot q+C(q,\dot q)+G(q)=\tau$ derived by Lagrangian mechanics; over 100 random states they agree to $7.1\times10^{-15}$ N m.

A human is not a fixed-base manipulator: the pelvis is a **floating base** with six unactuated degrees of freedom, and the only forces that can move it are gravity and contact forces from the ground and objects. Inverse dynamics of the floating base therefore asks what external wrench (force and moment) the root needs; if that wrench is not achievable by the current contacts, because a foot would have to pull on the ground, or a sideways force exceeds what friction can supply ($|f_t|\le\mu f_n$), or a force is required while no foot is in contact, the motion is not physical. The size of this **residual root wrench** is the diagnostic used to reject or correct estimated motion. Residual force control (Yuan and Kitani, NeurIPS 2020) allows a learned external force at the root in simulation, which makes difficult motions trackable at the cost of physical honesty, and its magnitude should be reported.

**Balance and the zero-moment point.** For flat ground and coplanar contacts, balance is summarised by one point. Model the body as point masses $m_i$ at $(x_i,z_i)$ with accelerations $(\ddot x_i,\ddot z_i)$. The ground reaction force must supply the total force $\sum_im_i(\ddot x_i,\ddot z_i+g)$ and, about any ground point $p$, the moment of the inertial and gravity forces, $\sum_im_i[(x_i-p)(\ddot z_i+g)-z_i\ddot x_i]$ (rotational inertia of the segments neglected). The **zero-moment point** is the $p$ at which this moment vanishes,

```math
p_\text{ZMP}=\frac{\sum_im_i\left[(\ddot z_i+g)x_i-\ddot x_iz_i\right]}{\sum_im_i(\ddot z_i+g)} .
```

Since the ground can only push, the centre of pressure must lie inside the support polygon, so a motion is dynamically feasible without the feet rotating only if $p_\text{ZMP}$ lies there. Accelerating forward moves the ZMP backward: with the centre of mass at 1 m height, the linear inverted pendulum gives $p=x-(z_c/g)\ddot x$, a shift of 0.2 m per 2 m/s². The laboratory computes the ZMP of a three-mass body standing on a support that extends from $-0.10$ to $+0.15$ m: it is at 0.022 m at rest, $-0.058$ m at 1 m/s² of forward acceleration (inside), and $-0.138$ m at 2 m/s² (outside, so the feet would roll back on their heels). For uneven ground or contacts at hands and feet, the ZMP is replaced by the more general test that the required contact wrench lies in the cone of wrenches the contacts can supply.

**Contact estimation** decides which constraints apply. Heuristics threshold foot height and speed; learned classifiers predict contact from images or from motion; physical consistency checks that contact forces are non-negative and inside friction cones. Each source fails differently (heuristics on stairs and slopes, classifiers on unusual footwear or surfaces, physics when masses are wrong), so systems predict contact *probabilities* and weight constraints by them.

**Physics-based tracking** replaces kinematic estimates with a simulated character that is driven to follow them. Each joint is actuated by a proportional–derivative controller, $\tau=k_p(q^\text{target}-q)-k_d\dot q$, whose targets are output by a policy trained with reinforcement learning (Chapter 152). DeepMimic (Peng et al., 2018) rewards imitation with a weighted sum of exponentiated errors, $r=0.65r_\text{pose}+0.1r_\text{vel}+0.15r_\text{end-effector}+0.1r_\text{com}$ with terms of the form $\exp(-k\lVert\text{error}\rVert^2)$, and relies on two training devices: starting episodes at random states along the reference (reference state initialisation) and ending them when the character falls (early termination). AMP (Peng et al., 2021) replaces the hand-designed tracking reward with a discriminator that rewards motion resembling a dataset, which allows task rewards to be combined with natural style. PHC (Luo et al., 2023) trains a single tracker for most of the AMASS motion-capture dataset, with mechanisms for recovering after falls. The result of tracking is physically valid by construction, but a tracker that cannot follow an infeasible reference drifts from it or falls, so the tracking error is itself a measure of the reference's physical plausibility.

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

## Motion priors and generative motion models

Motion priors serve two purposes: regularising estimation (fitting a body to ambiguous evidence) and generating motion (animation, data augmentation, planning targets for robots). **VPoser** (Pavlakos et al., 2019) is a variational autoencoder on single body poses whose latent space (32 dimensions) is used as a pose prior in fitting: optimising in the latent space keeps poses natural. **HuMoR** (Rempe et al., 2021) models *transitions*, a conditional variational autoencoder for $p(x_t\mid x_{t-1})$ over pose, velocity and contact, so that test-time optimisation over a sequence is regularised by the likelihood of every step, including physically motivated contact predictions. **Motion diffusion** (MDM; Tevet et al., ICLR 2023) trains a transformer denoiser over whole motion sequences, conditioned on text or actions, that predicts the clean motion rather than the noise, which makes it easy to add geometric losses on joint positions, velocities and foot contact during training. **Tokenised** models quantise motion with a vector-quantised autoencoder and generate tokens autoregressively (T2M-GPT; Zhang et al., CVPR 2023) or by masked prediction with residual quantisation (MoMask; Guo et al., CVPR 2024). The diffusion and token families inherit the trade-offs discussed for images and audio in Chapters 22–24 and 159.

Generative motion is evaluated, on datasets such as HumanML3D, by a **Fréchet distance** between features of generated and real motion from a pretrained motion encoder, **R-precision** (whether the text retrieves its own motion among distractors under a text–motion embedding), diversity and multimodality, and increasingly by physical measures (foot skating, ground penetration, floating). The feature-based metrics depend on an encoder trained on the same dataset, so they reward matching the dataset's style and are biased at small sample sizes, as Chapter 157 shows for Fréchet distances in general; physical measures and human studies are needed alongside them.

## Evaluation

The standard metric is the **mean per-joint position error** (MPJPE), the average Euclidean distance between predicted and true joints after aligning the root. **Procrustes-aligned** MPJPE (PA-MPJPE) first applies the similarity transform (rotation, scale, translation) that best aligns the prediction to the truth, so it measures articulated pose alone. The two answer different questions: in the laboratory a prediction that is correct up to a 23-degree rotation, a 10 percent scale error and a 5 cm shift has an MPJPE of 170 mm but a PA-MPJPE of 13 mm. A robot learning from human video needs global orientation, scale and position, so PA-MPJPE alone can hide exactly the errors that matter. Further metrics include per-vertex error for meshes, **world-frame** errors over whole sequences (after aligning only the first frames, so drift counts), acceleration error for jitter, foot-skating rates, ground penetration, and contact precision and recall where contact labels exist. Benchmarks include Human3.6M (studio motion capture), 3DPW (outdoor video with IMU-based ground truth), EMDB (in-the-wild with electromagnetic sensors and global trajectories), and contact-annotated datasets of human–scene and human–object interaction (PROX, RICH, BEHAVE). Results should be reported by condition (occlusion, crowding, unusual poses, camera motion), because averages hide the failure modes that matter in deployment.

The definitions above are where evaluations differ silently. Root alignment for MPJPE can use the pelvis or the mean of the hips; PA-MPJPE aligns with a similarity transform per frame, which also removes per-frame scale errors that would show up as bone-length jitter; world-frame metrics depend on segment length and on whether alignment uses the first two frames (W-MPJPE) or the whole segment (WA-MPJPE), as the world-grounded section shows with a factor of almost two between them for the same trajectory. Two-dimensional pose uses OKS-based average precision or the percentage of correct keypoints within a threshold relative to the head or torso size (PCK), and tracking uses MOTA, IDF1 and HOTA, with the behaviours described above. A comparison between papers is meaningful only if these choices match, and a careful report states them.

## Data at scale

Training robust models needs millions of images and many hours of video with diverse people, clothing, poses, viewpoints and scenes. Ground truth comes from **motion capture** (accurate but in studios; AMASS (Mahmood et al., 2019) unifies many marker datasets as SMPL motions), **multi-view capture** with triangulation and fitting, **synthetic data** rendered from body models with realistic clothing and scenes (AGORA; BEDLAM, Black et al., 2023, showed that training only on synthetic data can match or beat real data for mesh regression), and **pseudo-labels** produced by fitting models to detected keypoints in internet video, filtered by fit quality.

Curating multi-terabyte collections is an engineering problem in its own right. Video is stored compressed and sharded (for example in tar archives of fixed size streamed during training), because random access to millions of small files is slow; decoding is often the bottleneck and is moved to GPUs or done once into frames at the training resolution. Metadata (camera parameters, capture conditions, subject consent and licence, pseudo-label quality scores) is stored alongside so that subsets can be selected without reading the media. Filtering removes corrupt files, near-duplicates (by perceptual hashing or embeddings), clips without people, and pseudo-labels with high reprojection error or implausible physics. Balancing matters because common poses (standing, walking) dominate natural video; sampling by pose clusters or by rarity improves performance on unusual poses. Splits are made by subject and by capture session, not by frame, to avoid leakage between nearly identical frames. Consent and privacy obligations attach to images of people and must be tracked per item.

**What synthetic data and pseudo-labels buy, quantitatively.** The published evidence supports three statements. Synthetic data with realistic clothing and scenes can replace real training data for mesh regression on standard benchmarks (BEDLAM's authors' result), so the bottleneck shifts to the realism of rendering and the distribution of cameras and poses. Pseudo-labels scale diversity at the price of systematic errors, which the filtering and refitting methods described with the camera model reduce but cannot remove: a fitting pipeline that cannot resolve depth ambiguity will label ambiguous images consistently wrong, and a network trained on them inherits the bias with high confidence. Label noise in keypoint annotations is itself measurable: the per-keypoint constants $k_i$ of OKS were estimated from repeated annotation of the same images, and they show that annotators disagree several times more on hips than on eyes, which sets a floor on achievable error for those joints.

## From human video to robot control

Human motion is a rich source of supervision for humanoid robots and manipulation, but the body of a human differs from a robot's in proportions, joint limits, degrees of freedom, mass distribution and actuation. **Kinematic retargeting** maps human poses to the robot's skeleton by optimisation (matching key positions and orientations subject to robot joint limits). **Dynamic feasibility** is then enforced by training a policy in simulation to track the retargeted motion with reinforcement learning (Chapter 152), which also discards motions the robot cannot perform; work such as PHC (Luo et al., 2023) and human-to-humanoid teleoperation and imitation systems follow this pattern. Contact information from the tracker (which foot is planted, where the hand touches an object) and estimated forces provide additional supervision, which is why roles bridging human tracking and robotics emphasise contact and physics-aware tracking.

Retargeting is itself an optimisation with choices that matter. A common formulation solves, frame by frame or over a window, for robot joint angles $q$ minimising weighted errors between robot and scaled human key points (feet, hands, pelvis, head) and orientations, plus regularisers for smoothness and joint limits as hard constraints; the scale factor accounts for different limb lengths, and the weights decide what is preserved (foot placement for locomotion, hand pose for manipulation). Contact must be preserved explicitly: a human foot planted on the ground must map to a robot foot planted at a reachable position, or the retargeted motion will slide or float. The resulting reference is then tracked in simulation by a policy rewarded for following it while staying balanced, which reveals motions the robot cannot perform (too fast for its actuators, requiring torques beyond its limits) and filters them from the training set. Errors in the upstream human tracker propagate: a 5-degree error in estimated trunk lean becomes a balance problem for the robot, which is why world-frame accuracy and physical plausibility, not PA-MPJPE, are the metrics that matter for this use.

Two recent systems show the state of practice. GMR ("Retargeting matters", arXiv:2510.02252, 2025) argues that artefacts introduced by retargeting (foot sliding, self-penetration, physically infeasible motion) are often left in reference trajectories and degrade the trained tracking policies; it applies a non-uniform local scaling of the human's limbs to the robot's proportions followed by a two-stage optimisation, and reports better tracking and fidelity than existing open-source retargeters on motion-capture data. VideoMimic (arXiv:2505.03729, 2025) closes the loop from monocular video: it reconstructs the person and the surrounding scene geometry from casual video, retargets the motion to a humanoid, trains a policy in simulation to track the references with the reconstructed scene, and deploys it on a Unitree G1 for skills such as climbing stairs and sitting on benches, trained from 123 videos (from the papers' abstracts). The weak points named by their authors and reviewers are the ones this chapter predicts: camera drift and scale errors in the reconstruction, and contact errors in the retargeting.

## Worked design: a human motion capture engine for robot learning

**Goal.** Produce world-grounded, physically plausible SMPL-X motion with contact labels from thousands of hours of monocular and multi-view video of people doing household tasks, to train humanoid policies.

**Pipeline.** Ingest and shard video; detect and track people across frames with re-identification; estimate 2D keypoints and per-frame mesh with a strong regressor; estimate camera motion and scale with visual SLAM and metric depth; optimise each track in world coordinates with priors on motion, bone length, joint limits, ground contact and no foot skating, initialised from the regressor; label contacts from foot velocity and proximity to estimated support surfaces; run a physics-based tracking policy in simulation to check feasibility and correct residual errors; and filter tracks by reprojection error, physical residuals and policy tracking error. Multi-view data provide ground truth to measure each stage.

**Training the regressor.** Mix synthetic data (perfect labels, controllable diversity), motion-capture-based renders, multi-view fits and filtered pseudo-labels; train on multi-node GPU clusters with data parallelism and sharded data loading; evaluate on held-out subjects and scenes with world-frame metrics, foot skating and contact accuracy as well as MPJPE.

**Risks.** Errors correlated with clothing, body shape or skin tone; systematic depth errors from monocular scale ambiguity; and retargeting failures for motions outside the robot's capability. The evaluation is stratified accordingly, and the downstream metric that decides success is the robot's task performance when trained on the data.

## Interview questions with model answers

**"Explain SMPL."** A mesh of 6,890 vertices with 24 joints. Shape coefficients add linear offsets to a template, pose-dependent corrective offsets are linear in the rotation matrices' deviations from identity, joints are regressed from the shaped mesh, and linear blend skinning poses the mesh. Everything except skinning is linear, so the model is fast and differentiable.

**"Why do networks predict a 6D rotation instead of axis–angle or quaternions?"** Representations in three or four dimensions have discontinuities: some nearby rotations correspond to far-apart parameter values, which makes regression hard. Two orthonormalised 3-vectors form a continuous representation.

**"What is the candy-wrapper effect and how is it fixed?"** Linear blend skinning averages rotation matrices; around a twisting joint, the average shrinks the skin toward the bone, collapsing it at 180 degrees. Fixes: dual-quaternion skinning, twist bones, or learned pose-corrective blend shapes as in SMPL.

**"Why damp inverse kinematics?"** Near singularities the Jacobian loses rank and undamped least squares produces enormous joint steps; damping bounds the step and gives the least-squares-closest solution for unreachable targets at the cost of slower convergence.

**"MPJPE or PA-MPJPE?"** PA-MPJPE removes global rotation, scale and translation, isolating articulation; MPJPE (root-aligned) includes global orientation; world-frame metrics include trajectory drift. For robotics or telepresence, report world-frame errors; PA-MPJPE can hide large global errors.

**"How do you detect and reduce foot skating?"** Measure foot velocity while the foot is within a height threshold of the ground. Reduce it with contact prediction plus a constraint that contacting feet have zero velocity in world coordinates, enforced in optimisation or by a physics-based tracker.

**"How would you build training data for a mesh regressor?"** Combine synthetic renders (perfect labels, diversity), motion capture, multi-view fits and filtered pseudo-labels from internet video; balance poses; split by subject and session; track licences and consent.

## Hard interview questions with worked answers

**Q1 (ambiguity). "A single-image mesh regressor has low PA-MPJPE but robots trained on its output fall over. Why?"** PA-MPJPE ignores global orientation, scale and translation; the regressor may have systematic errors in body lean (relative to gravity), depth and scale, and jitter that is invisible in per-frame metrics. Evaluate world-frame trajectories, orientation relative to gravity, foot skating and acceleration; add camera and gravity estimation, temporal priors, and contact constraints; and validate dynamic feasibility in simulation.

**Q2 (crowding). "Accuracy drops sharply in crowded scenes. Diagnose and fix."** Top-down pipelines fail when person detection or cropping merges people; keypoints swap identities; occluded joints are hallucinated. Use detectors trained on crowded data, bottom-up or one-stage multi-person methods, occlusion-aware training (synthetic occluders, crowd compositing), temporal tracking with re-identification to keep identities, and evaluate per occlusion level.

**Q3 (blur). "Fast sports motions produce blurred limbs and poor keypoints. What would you try?"** Train with synthetic motion blur and higher frame-rate synthetic renders; use temporal models that interpolate through blurred frames with motion priors; predict uncertainty and down-weight blurred detections in fitting; and, if hardware allows, shorter exposure or higher frame rates, which is often the most effective fix.

**Q4 (loss design). "Propose a loss that enforces physical plausibility for a video mesh estimator and explain its failure modes."** Sum of: contact-aware foot-velocity penalty (zero world velocity when contact probability is high), ground penetration penalty, bone-length constancy, joint limits, and a dynamics residual from inverse dynamics (penalising non-physical root forces). Failure modes: wrong contact estimates enforce false constraints (feet pinned while the person slides on ice), an incorrect ground plane, and over-smoothing of genuinely fast motion; mitigate by predicting contact probabilities with uncertainty and weighting terms accordingly.

**Q5 (scale). "Training on 500 TB of video is data-loader bound at 30 percent GPU utilisation. What do you do?"** Profile decoding versus I/O; pre-decode to the training resolution or use GPU video decoding; store sequential shards on fast storage and stream them; sample clips within shards to avoid random seeks; cache frequently used subsets; overlap loading with compute through more workers and prefetching; and measure samples per second at each stage.

**Q6 (decoding). "Your keypoint model's errors on small faces are dominated by a constant offset towards the top-left. What do you check?"** A constant offset is a systematic decoding or encoding bias, not noise. Check the decoder (argmax at stride 4 has an expected error of 0.38 cells, 1.5 input pixels, which is large relative to a small face; use DARK or soft-argmax), the target encoding (Gaussian centred at the quantised rather than the true location), the coordinate convention between resolutions (pixel centres at 0.5 versus 0) and the flip-test averaging (a flipped heatmap must be shifted by one pixel to align), which "unbiased data processing" corrected. Test on synthetic crops with known sub-pixel locations to separate decoding from learning.

**Q7 (tracking). "Identity switches double when people cross. Would replacing greedy matching with the Hungarian algorithm fix it?"** Usually not much: when motion predictions are good relative to the spacing of people, both find the same matches, as the laboratory shows. Switches during crossings come from ambiguous predictions (two tracks predicted near both detections) and from lost detections during occlusion. Fixes are better evidence rather than better assignment: associate low-score detections in a second stage, add appearance embeddings to the cost, use a motion model with uncertainty (Mahalanobis gating) and keep lost tracks alive longer with re-identification. Measure with IDF1 or HOTA's association accuracy, not MOTA, which barely registers switches.

**Q8 (camera). "Your mesh regressor is good in the centre of wide-angle images and bad at the edges; the bodies at the edges look tilted. Why?"** A crop-based regressor with a weak-perspective camera assumes the person is on the optical axis. At the edges of a wide-angle image the viewing ray is oblique by $\arctan(x/f)$, 31 degrees at 600 pixels with $f=1{,}000$, and the network explains the oblique view as body rotation. Feed the crop's position and size in the full image and the focal length (as CLIFF and CameraHMR do), supervise reprojection in full-image coordinates, and estimate or obtain the intrinsics; evaluate global orientation as a function of position in the image.

**Q9 (world frame). "Your world-grounded pipeline's trajectories are the right shape but 40 percent too large. Where can scale come from, and why did it fail?"** Monocular SLAM gives camera translation up to scale. Scale can come from body size (the shape prior gives metric height), from feet in contact (stationary in the world, which fixes the scale whenever the camera translates during contact), from metric depth networks, or from an IMU. If the camera mostly rotated during contact, the contact constraint is uninformative; if the shape prior was biased (children, unusual proportions), body-size scale is wrong; if contact labels were wrong, stance frames include swing motion. Check the conditioning of the scale estimate (its denominator, the camera's translation during contact) and combine sources with their uncertainties.

**Q10 (physics). "Inverse dynamics on your estimated motion shows a large vertical force at the root during a jump's flight phase. What does that mean?"** During flight no contact can supply force, so any required external force on the root means the estimated trajectory violates ballistic motion: the centre of mass must follow a parabola with acceleration $-g$. The estimate is wrong in its vertical acceleration (often from depth or scale errors, or temporal smoothing that flattens the jump). Constrain the flight phase to ballistic motion of the centre of mass, detect flight from contact probabilities, and report the residual force as a plausibility metric.

**Q11 (IMU). "A six-IMU capture system confuses sitting and standing. Explain and propose a fix."** The lower-leg sensors are nearly vertical in both postures and the pelvis orientation differs little, so the thigh angle is not observable from orientations; accelerations during the transition carry some information, but at rest the two postures produce nearly identical readings. Use temporal context (a model that remembers the transition), add a sensor on a thigh, or add vision or a pressure sensor on the seat; and evaluate on held-out transitions, where the ambiguity matters.

**Q12 (retargeting). "Policies trained on your retargeted human motions show foot sliding and frequent falls on the robot. The human motion looks clean. Where is the problem?"** Retargeting may have changed contact: uniform scaling of a human to a robot with different leg proportions moves the feet, and an optimisation that matches key-point positions without contact constraints lets planted feet slide. Enforce contact explicitly (planted feet stationary at reachable positions), scale limbs non-uniformly to the robot's proportions, add joint-limit and collision constraints, and filter references by inverse-dynamics residuals and by the tracking error of a policy in simulation before training on them.

## Exercises

**Exercise 154.1.** Derive Rodrigues' formula from the series of $\exp(\theta K)$ using $K^3=-K$ for a unit-axis skew matrix.

*Solution.* $\exp(\theta K)=I+\theta K+\frac{\theta^2}{2!}K^2+\frac{\theta^3}{3!}K^3+\dots$. With $K^3=-K$, $K^4=-K^2$, the odd terms give $K(\theta-\theta^3/3!+\dots)=\sin\theta K$ and the even terms give $K^2(\theta^2/2!-\theta^4/4!+\dots)=(1-\cos\theta)K^2$.

**Exercise 154.2.** Show that linear blend skinning of a vertex weighted equally between two joints whose relative rotation is 180 degrees about the bone axis maps a point at distance $r$ from the axis onto the axis.

*Solution.* The two transforms map the point to positions at distance $r$ on opposite sides of the axis (rotated by 0 and by 180 degrees about it); their average lies on the axis.

**Exercise 154.3.** For damped least squares, show that $\Delta q=J^\top(JJ^\top+\lambda^2I)^{-1}e$ minimises $\lVert J\Delta q-e\rVert^2+\lambda^2\lVert\Delta q\rVert^2$.

*Solution.* Setting the gradient to zero gives $(J^\top J+\lambda^2I)\Delta q=J^\top e$, so $\Delta q=(J^\top J+\lambda^2I)^{-1}J^\top e$. The push-through identity $(J^\top J+\lambda^2I)^{-1}J^\top=J^\top(JJ^\top+\lambda^2I)^{-1}$ gives the stated form, which inverts a smaller matrix when the task has fewer dimensions than the joints.

**Exercise 154.4.** Why does Procrustes alignment need the determinant correction $D$?

*Solution.* The orthogonal matrix maximising alignment from the singular value decomposition can be a reflection (determinant $-1$), which is not a physical rotation; $D$ flips the last singular direction to force a proper rotation.

**Exercise 154.5.** A subject's bone lengths vary by 4 percent across frames in a monocular estimate. Propose two ways to fix this and their trade-offs.

*Solution.* Optimise a single shape vector $\beta$ per subject over the sequence (consistent bones, but requires identity tracking and fails if the tracker swaps people); or add a bone-length variance penalty in a temporal model (no identity assumption across cuts, but softer).

**Exercise 154.6.** Design a held-out split for a mesh-regression dataset built from 2,000 capture sessions of 400 subjects.

*Solution.* Split by subject (no subject in both training and test), stratified by capture setting and demographics; if session-level conditions matter (location, cameras), hold out entire settings for a second, harder test; never split by frame.

**Exercise 154.7.** Show that the chordal distance between two rotations is $2\sqrt2\sin(d/2)$, where $d$ is their geodesic distance.

*Solution.* $\lVert R_1-R_2\rVert_F^2=\mathrm{tr}((R_1-R_2)^\top(R_1-R_2))=6-2\mathrm{tr}(R_1^\top R_2)$. With $\mathrm{tr}(R_1^\top R_2)=1+2\cos d$, this is $4-4\cos d=8\sin^2(d/2)$.

**Exercise 154.8.** Derive the expected argmax decoding error for a heatmap at stride $s$ when the true location is uniformly distributed within a cell.

*Solution.* The error is $s(u,v)$ with $u,v$ independent and uniform on $[-\frac12,\frac12]$, and $E\sqrt{u^2+v^2}=4\int_0^{1/2}\int_0^{1/2}\sqrt{u^2+v^2}\thinspace du\thinspace dv=(\sqrt2+\ln(1+\sqrt2))/6\approx0.383$, so the expected error is $0.383s$, 1.53 pixels at $s=4$.

**Exercise 154.9.** For a planar point-mass body, derive the zero-moment point and show that for constant height $z_c$ it reduces to $p=x-(z_c/g)\ddot x$.

*Solution.* Setting the total moment about $p$ of gravity, inertial forces and the ground reaction to zero gives $\sum_im_i[(x_i-p)(\ddot z_i+g)-z_i\ddot x_i]=0$, hence the formula in the text. With one mass at constant height, $\ddot z=0$ and $p=x-z_c\ddot x/g$.

**Exercise 154.10.** Show that for a tree of $B$ bones with nonzero depth components and no joint-limit constraints, orthographic projection cannot distinguish $2^B$ poses, and explain why perspective projection does so only weakly at a distance.

*Solution.* Each bone vector's projection is its $(d_x,d_y)$ components and its length is $\sqrt{d_x^2+d_y^2+d_z^2}$; both are unchanged by $d_z\to-d_z$, and the bones are independent, giving $2^B$ combinations. Under perspective, a point's image is scaled by $f/Z$; flipping a bone changes the depths of its descendants by about $2|d_z|$, which changes their image positions by a fraction of about $2|d_z|/Z$, small when $Z$ is large compared with the body.

**Exercise 154.11.** A person is 450 pixels to the right of the principal point of a camera with $f=900$ pixels. A crop-based regressor assumes a centred crop. What error in global yaw do you expect, and in which direction?

*Solution.* The viewing ray is rotated by $\arctan(450/900)=26.6$ degrees about the vertical axis. The regressor sees the person as if viewed head-on along the optical axis, so it reports the body's orientation relative to the ray rather than to the camera's axis, an error of 26.6 degrees of yaw, towards the side of the image where the person is.

**Exercise 154.12.** Why is MOTA insensitive to identity switches, and what metric would you use to evaluate a tracker for fitting one body shape per person?

*Solution.* MOTA sums misses, false positives and switches over all frames; switches are rare events compared with per-frame detection errors, so halving them barely moves MOTA. Fitting one shape per person needs long, pure identities, which IDF1 measures (the fraction of detections consistent with the best global identity mapping) and HOTA's association accuracy measures directly.

## Fundamentals and follow-up

### Pose tracking and ambiguity

**Fundamentals.** An average position error uses per-joint distances 1, 2 and 3 cm. What is the mean?

**Follow-up.** Compare joint position error with and without root alignment. What distinct mistakes can these measurements reveal?

### Worked solutions

**Fundamentals.** The mean is $(1+2+3)/3=2$ cm. It weights each of the three joints equally.

**Follow-up.** An absolute coordinate error includes global position and local articulation. Subtract the root joint separately from prediction and target before measuring landmark error to remove global translation, since every joint is shifted by the same root displacement. Report both quantities to expose overall positioning and root-relative pose quality.

## Further reading

Matthew Loper et al., "SMPL: a skinned multi-person linear model" (SIGGRAPH Asia 2015); Georgios Pavlakos et al., "Expressive body capture: 3D hands, face, and body from a single image" (SMPL-X, CVPR 2019); Javier Romero et al., "Embodied hands" (MANO, SIGGRAPH Asia 2017); Hongyi Xu et al., "GHUM and GHUML" (CVPR 2020); Ladislav Kavan et al., "Skinning with dual quaternions" (I3D 2007); Yi Zhou et al., "On the continuity of rotation representations in neural networks" (CVPR 2019); Federica Bogo et al., "Keep it SMPL" (ECCV 2016); Angjoo Kanazawa et al., "End-to-end recovery of human shape and pose" (CVPR 2018); Nikos Kolotouros et al., "Learning to reconstruct 3D human pose and shape via model-fitting in the loop" (ICCV 2019); Shubham Goel et al., "Humans in 4D" (ICCV 2023); Muhammed Kocabas et al., "VIBE" (CVPR 2020); Davis Rempe et al., "HuMoR" (ICCV 2021); Vickie Ye et al., "Decoupling human and camera motion from videos in the wild" (SLAHMR, CVPR 2023); Soyong Shin et al., "WHAM" (CVPR 2024); Ke Sun et al., "Deep high-resolution representation learning" (HRNet, CVPR 2019); Yufei Xu et al., "ViTPose" (NeurIPS 2022); Zhe Cao et al., "Realtime multi-person 2D pose estimation using part affinity fields" (CVPR 2017); Naureen Mahmood et al., "AMASS" (ICCV 2019); Michael Black et al., "BEDLAM" (CVPR 2023); Catalin Ionescu et al., "Human3.6M" (TPAMI 2014); Timo von Marcard et al., "Recovering accurate 3D human pose in the wild using IMUs and a moving camera" (3DPW, ECCV 2018); Manuel Kaufmann et al., "EMDB" (ICCV 2023); Mohamed Hassan et al., "PROX" (ICCV 2019); Chun-Hao Huang et al., "RICH" (CVPR 2022); Bharat Bhatnagar et al., "BEHAVE" (CVPR 2022); Kristen Grauman et al., "Ego-Exo4D" (CVPR 2024); Xue Bin Peng et al., "DeepMimic" (SIGGRAPH 2018); Zhengyi Luo et al., "Perpetual humanoid control for real-time simulated avatars" (ICCV 2023); Roy Featherstone, *Rigid Body Dynamics Algorithms* (2008), for inverse dynamics. On rotations: Richard Hartley et al., "Rotation averaging" (IJCV 2013); Ken Shoemake, "Animating rotation with quaternion curves" (SIGGRAPH 1985), for slerp. On body models: David Hirshberg et al., "Coregistration" (ECCV 2012); Tianye Li et al., "Learning a model of facial shape and expression from 4D scans" (FLAME, SIGGRAPH Asia 2017); Ahmed Osman, Timo Bolkart and Michael Black, "STAR: sparse trained articulated human body regressor" (ECCV 2020); "MHR: Momentum Human Rig" (Meta, arXiv:2511.15586, 2025) and "SAM 3D Body: robust full-body human mesh recovery" (arXiv:2602.15989, 2026), both read from their abstracts; Georgios Pavlakos et al., "Reconstructing hands in 3D with transformers" (HaMeR, CVPR 2024); Omid Taheri et al., "GRAB" (ECCV 2020). On keypoints and tracking: Feng Zhang et al., "Distribution-aware coordinate representation for human pose estimation" (DARK, CVPR 2020); Xiao Sun et al., "Integral human pose regression" (ECCV 2018); Yanjie Li et al., "SimCC" (ECCV 2022); Junjie Huang et al., "The devil is in the details: delving into unbiased data processing for human pose estimation" (CVPR 2020); Rawal Khirodkar et al., "Sapiens: foundation for human vision models" (ECCV 2024); Yifu Zhang et al., "ByteTrack" (ECCV 2022); Jonathon Luiten et al., "HOTA" (IJCV 2021); Ergys Ristani et al., "Performance measures and a data set for multi-target, multi-camera tracking" (IDF1, ECCV Workshops 2016). On lifting and cameras: Julieta Martinez et al., "A simple yet effective baseline for 3D human pose estimation" (ICCV 2017); Dario Pavllo et al., "3D human pose estimation in video with temporal convolutions and semi-supervised training" (CVPR 2019); Wentao Zhu et al., "MotionBERT" (ICCV 2023); Zhihao Li et al., "CLIFF: carrying location information in full frames into human pose and shape estimation" (ECCV 2022); Priyanka Patel and Michael Black, "CameraHMR: aligning people with perspective" (arXiv:2411.08128, 2025). On world-grounded motion: Yufu Wang et al., "TRAM" (ECCV 2024); Zehong Shen et al., "World-grounded human motion recovery via gravity-view coordinates" (GVHMR, arXiv:2409.06662, 2024). On multi-view and inertial capture: Karim Iskakov et al., "Learnable triangulation of human pose" (ICCV 2019); Hanyue Tu et al., "VoxelPose" (ECCV 2020); Timo von Marcard et al., "Sparse inertial poser" (2017); Yinghao Huang et al., "Deep inertial poser" (SIGGRAPH Asia 2018); Xinyu Yi et al., "TransPose" (SIGGRAPH 2021) and "Physical inertial poser" (CVPR 2022). On physics and generation: Ye Yuan and Kris Kitani, "Residual force control for agile human behavior imitation" (NeurIPS 2020); Xue Bin Peng et al., "AMP: adversarial motion priors" (SIGGRAPH 2021); Guy Tevet et al., "Human motion diffusion model" (ICLR 2023); Jianrong Zhang et al., "T2M-GPT" (CVPR 2023); Chuan Guo et al., "Generating diverse and natural 3D human motions from text" (HumanML3D, CVPR 2022) and "MoMask" (CVPR 2024). On retargeting to robots: "Retargeting matters: general motion retargeting for humanoid motion tracking" (GMR, arXiv:2510.02252, 2025); Arthur Allshire et al., "Visual imitation enables contextual humanoid control" (VideoMimic, arXiv:2505.03729, 2025), both read from their abstracts. Chapters 22–24, 50, 51, 94, 152, 155, 157 and 159 develop related topics.
