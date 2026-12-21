# 3D vision and neural rendering: cameras, geometry, NeRF, and Gaussian splatting

A point close to a camera can project to the same pixel as a point much farther away. A second camera can help distinguish them because it views that ray from another position. We will compute the pixel location from the camera geometry, recover depth in a simple stereo example, and then use rays to explain how neural models render a scene from a new viewpoint.

## Camera geometry

### Homogeneous coordinates and the pinhole camera

Write the three world coordinates of a point as $X_w=(X,Y,Z)^\top$. Let $R$ be a $3\times3$ rotation taking world axes to camera axes and $t$ a translation in camera coordinates. Then $X_c=RX_w+t$, with camera coordinates $X_c=(X_c^{(1)},X_c^{(2)},Z_c)^\top$. Use a camera frame in which positive $Z_c$ points in front of the camera.

In a pinhole camera, the line from the center through a point at positive depth intersects the plane $Z_c=1$ at $(X_c^{(1)}/Z_c,X_c^{(2)}/Z_c,1)^\top$. These are normalized image coordinates. To convert them to pixels, use the intrinsic matrix

```math
K=\begin{bmatrix}
f_x&s&c_x\\
0&f_y&c_y\\
0&0&1
\end{bmatrix}.
```

Here $f_x,f_y$ scale the two axes in pixels, $(c_x,c_y)$ is the projection of the camera's optical axis, and $s$ is the skew coefficient, often zero. Multiplying gives

```math
u=f_x\frac{X_c^{(1)}}{Z_c}+s\frac{X_c^{(2)}}{Z_c}+c_x,
\qquad
v=f_y\frac{X_c^{(2)}}{Z_c}+c_y.
```

Before the division we can represent the whole transformation as a matrix product. Append a one to the world coordinates to get $\tilde X=(X,Y,Z,1)^\top$, and write $\tilde p=(u,v,1)^\top$. Then $Z_c\tilde p=K[R\mid t]\tilde X$. The notation $[R\mid t]$ means append the translation as the fourth column. A nonzero scalar multiple of the three homogeneous pixel coordinates denotes the same pixel after dividing by its last coordinate. The scale of this particular product equals $Z_c$ because the last row of $K$ is $(0,0,1)$.

For the inverse question, choose a pixel and multiply $\tilde p$ by $K^{-1}$ to get its ray direction in camera coordinates. All positive multiples of that vector project to the same pixel. The camera center in world coordinates has $X_c=0$, so $RX_w+t=0$ gives $o=-R^\top t$, using $R^{-1}=R^\top$. Transform the direction back to world coordinates with the same inverse rotation to write the ray as $o+\lambda R^\top K^{-1}\tilde p$ for $\lambda>0$. Translation moves the ray's origin but does not rotate its direction.

**Practice.** A pinhole camera has focal lengths $f_x=f_y=400$ pixels and principal point $(320,240)$. Its rotation is the identity and its world-space center is $(1,0,0)$ metres. Find the ray for pixel $(420,190)$, then project the point on that ray at camera depth four metres back into the image.

**Solution.** Subtract the principal point and divide by the focal lengths to get the camera direction $(100/400,-50/400,1)=(1/4,-1/8,1)$. The rotation is the identity, so the world ray starts at $(1,0,0)$ with that same direction. Using $\lambda=4$ gives world point $(2,-1/2,4)$. Subtract the camera center to get camera coordinates $(1,-1/2,4)$. Project to $(400\cdot1/4+320,\thinspace400\cdot(-1/2)/4+240)=(420,190)$. The ray direction has third coordinate one, so its parameter here equals camera depth. Its Euclidean distance from the camera is $4\Vert(1/4,-1/8,1)\Vert_2$ instead.

This derivation assumes an ideal pinhole. Lens distortion can shift the observed pixel away from this prediction, so calibration estimates additional distortion parameters. When working with camera poses from two libraries, check which way their transforms map points and which camera axis points forward before composing matrices.

### Read the pose before composing it

The **camera-to-world** map reverses the equation above. Subtract $t$ from $X_c$ and multiply by $R^\top$ to get $X_w=R^\top X_c-R^\top t$. Its translation is the camera's world-space center $o$. The **world-to-camera** translation $t$ is expressed in camera coordinates. For example, take a world-to-camera rotation of $90^\circ$ about the positive $z$ axis and a world camera center $(1,2,0)^\top$. Then $t=-Ro=(2,-1,0)^\top$. For a world point $(3,1,4)^\top$, subtract the center and rotate $(2,-1,4)^\top$ to obtain $(1,2,4)^\top$. With $f_x=f_y=400$ and $(c_x,c_y)=(320,240)$, it projects to $(420,440)$. Replacing $t$ by the world camera center in $RX_w+t$ would give different pixels. COLMAP's `images.txt` stores the world-to-camera rotation and translation, with positive $z$ forward. [COLMAP output format](https://colmap.github.io/format.html#images-txt).

To map a point from camera 1 to camera 2, recover its world coordinates $R_1^\top(X_1-t_1)$, then apply camera 2's pose:

```math
X_2=R_2R_1^\top X_1+t_2-R_2R_1^\top t_1.
```

This defines the relative rotation $R_{21}=R_2R_1^\top$ and translation $t_{21}=t_2-R_{21}t_1$. Testing a known world point and the camera center is a quick way to catch a swapped convention before fitting geometry.

### Epipolar geometry

Two calibrated cameras view the same point. Write the relative world-to-camera map in the first camera frame as $X_2=RX_1+t$. Its translation $t$ is the position of camera 1’s origin in camera 2’s frame. The vectors $X_2$, $t$, and $RX_1$ are coplanar (the epipolar plane), so $X_2\cdot(t\times RX_1)=0$, that is,

```math
x_2^\top Ex_1=0,\qquad E=[t]_\times R,
```

for normalized image coordinates $x=K^{-1}\tilde p$, where $`[t]_\times`$ is the skew-symmetric matrix with $`[t]_\times v=t\times v`$. $E$ is the **essential matrix**. For a nonzero translation it has rank 2 and two equal nonzero singular values, and its decomposition gives two rotation candidates and two opposite translation directions. For a nondegenerate scene, triangulate matches for these candidates and choose the pose that puts the points in front of both cameras. The magnitude of the baseline remains unobservable without a source of scale. In pixel coordinates, $\tilde p_2^\top F\tilde p_1=0$ with the **fundamental matrix** $F=K_2^{-\top}EK_1^{-1}$. A point in one image constrains its match in the other to a line, $\ell_2=F\tilde p_1$, which reduces stereo matching to a one-dimensional search. The **eight-point algorithm** estimates $F$ from at least 8 correspondences. Each correspondence gives one linear equation in the 9 entries of $F$. Normalize the coordinates (centre them and scale to an average distance of $\sqrt2$, which is essential for numerical conditioning), solve the homogeneous least-squares problem by SVD, enforce rank 2 by zeroing the smallest singular value, and undo the normalization. With outliers, wrap it in **RANSAC**: fit to random minimal subsets and keep the model with the most inliers. The number of iterations needed for success probability $p$ with inlier ratio $w$ and sample size $s$ is $\log(1-p)/\log(1-w^s)$.

### Triangulation, pose, and bundle adjustment

**Triangulation** recovers $X$ from its projections in two or more calibrated cameras. With projection matrices $P_k=K_k[R_k\mid t_k]$, each observation gives two linear equations, $u_kP_k^{(3)}\tilde X-P_k^{(1)}\tilde X=0$ and $v_kP_k^{(3)}\tilde X-P_k^{(2)}\tilde X=0$, where $P^{(i)}$ is the $i$-th row. Stacking them and taking the right singular vector of the smallest singular value is the **direct linear transform** (DLT). It minimizes an algebraic error, so it is refined by minimizing reprojection error. Accuracy degrades when the rays are nearly parallel (small baseline). **Perspective-n-point** (PnP) recovers a camera's pose from known 3D points and their projections, which is used for localization against a map.

**Bundle adjustment** jointly refines all camera parameters $\theta_c$ and 3D points $X_j$ by minimizing the total reprojection error,

```math
\min_{\lbrace \theta_c\rbrace ,\lbrace X_j\rbrace }\sum_{(c,j)\in\mathcal{O}}\rho\Big(\big\Vert\pi(\theta_c,X_j)-p_{cj}\big\Vert^2\Big),
```

with a robust loss $\rho$, such as Huber, to reduce the effect of outlier matches. In a damped Gauss–Newton step, linearize the reprojection residuals and solve for increments $\delta_c$ in cameras and $\delta_x$ in points. Write the resulting normal equations as

```math
\begin{bmatrix}U&W\\W^\top&V\end{bmatrix}
\begin{bmatrix}\delta_c\\\delta_x\end{bmatrix}
=-\begin{bmatrix}g_c\\g_x\end{bmatrix}.
```

Every residual compares one point and one camera. Two different points therefore have no direct block in $V$, so its diagonal blocks can be solved separately. The second row gives $\delta_x=-V^{-1}(g_x+W^\top\delta_c)$. Substitute this into the first row:

```math
(U-WV^{-1}W^\top)\delta_c=-g_c+WV^{-1}g_x.
```

The matrix on the left is the **Schur complement**. Solve the smaller camera system first and recover the point increments from the second row. Here $V^{-1}$ denotes the action of a linear solve. An implementation can factor each point block without forming its inverse. The reduction can still produce off-diagonal camera couplings when two cameras see the same point.

A calibrated multiview reconstruction from images alone has a shared similarity gauge. Rotating, translating or uniformly scaling the scene along with all camera centers can preserve every projected pixel. Fix one camera's coordinate frame and add a scale constraint, such as a known baseline, if metric units are required. A damping term can make a linear solve possible during optimization, but it does not supply a metric scale. [Triggs et al., Bundle Adjustment](https://doi.org/10.1007/3-540-44480-7_21).

**Structure from motion** combines feature matching, robust two-view geometry, camera registration, triangulation and bundle adjustment. Its estimates often initialize the camera poses for NeRF and Gaussian splatting. In SLAM, the system tracks a moving sensor and updates a map as the observations arrive.

### Stereo and depth

Take two rectified cameras, so corresponding points lie on the same image row, with the right center displaced by $b>0$ along the horizontal axis of the left camera. Assume that their rectified images use the same horizontal focal length $f$ in pixels and the same horizontal principal point $c_x$. A point with horizontal coordinate $X$ and depth $Z$ in the left frame has horizontal coordinate $X-b$ in the right frame. Its projections are

```math
u_L=fX/Z+c_x,\qquad u_R=f(X-b)/Z+c_x,
```

so the disparity $d=u_L-u_R$ is $fb/Z$. Subtracting the pixel positions has canceled both the principal point and the point's horizontal position. If the rectified principal points differ, subtract their known offset from the measured disparity before applying this formula.

The depth estimate from positive disparity is $Z=fb/d$. Differentiating with respect to $d$ gives $-fb/d^2=-Z^2/(fb)$. If disparity has a small measurement error compared with $d$, linearization gives an approximate depth standard deviation $\sigma_Z\approx Z^2\sigma_d/(fb)$. This is a local approximation, since reciprocals of noisy disparities can be badly behaved near zero.

**Worked example.** With $b=0.2$ m and $f=1000$ pixels, a disparity of 20 pixels gives $Z=10$ m. A disparity standard deviation of 0.5 pixel gives $\sigma_Z\approx 10^2\cdot0.5/(1000\cdot0.2)=0.25$ m. At 20 m the predicted disparity is 10 pixels, and the same disparity uncertainty yields about one meter of depth uncertainty. The factor of four comes from the squared depth in the derivative.

Learned stereo networks build cost volumes over candidate disparities and regress disparity with a soft argmax. **Monocular depth** is fundamentally ambiguous in scale, since a scene and a copy scaled by 2 produce the same image. Networks learn scale from priors (known object sizes) and are trained with scale-invariant losses, or they output relative depth (MiDaS, Depth Anything) unless metric depth is supervised with camera intrinsics. Self-supervised monocular depth trains by predicting depth and ego-motion so that the warped neighbouring frames reproduce the current one (photometric reprojection loss), with masking of moving objects and occlusions.

## 3D representations

**Point clouds** (from lidar or structure from motion) are simple and sparse, but they lack connectivity and surfaces. Networks for them are permutation-invariant (PointNet; Chapter 49) or use sparse voxel convolutions. **Voxel grids** make 3D convolution easy, but memory grows cubically with resolution, so octrees or sparse tensors are needed. **Meshes** (vertices and triangular faces) are compact, render efficiently on graphics hardware, and are the standard for downstream use, but their topology is hard to optimize with gradients. **Implicit fields** represent geometry as a function of position. A **signed distance function** $f(x)$ is negative inside, positive outside, and zero on the surface, satisfies $\Vert\nabla f\Vert=1$ almost everywhere (encouraged by the Eikonal regularizer $(\Vert\nabla f\Vert-1)^2$ during learning), and gives surface normals as $\nabla f$. **Occupancy fields** predict the probability that a point is inside. Surfaces are extracted from implicit fields with marching cubes. Neural implicit representations (DeepSDF and Occupancy Networks) store a shape in an MLP's weights, with continuous resolution and topology changes for free. **Bird's-eye-view** representations, central in autonomous driving, lift image features into 3D using predicted depth distributions per pixel ("Lift-Splat-Shoot") or query them with attention from BEV grid cells (BEVFormer), then process the BEV grid with 2D networks for detection, mapping, and planning.

**Differentiable rendering.** Learning 3D from 2D images requires gradients of rendered pixels with respect to scene parameters. A hard coverage mask stays unchanged between moves that carry an edge across a pixel. Its coverage gradient is zero between such crossings, and the mask jumps at a crossing. The color of a covered pixel can still vary smoothly through barycentric interpolation. For instance, at pixel $(1/2,1/2)$ in the triangle $(0,0),(2,0),(0,2)$, the weight of the second vertex is $(1/2)/2=1/4$. Moving that vertex to $(3,0)$ leaves the pixel covered and changes its weight to $(1/2)/3=1/6$. Soft rasterizers blur coverage, and edge-sampling methods integrate boundary terms. Volume rendering and Gaussian splatting are differentiable by construction, which is a major reason for their success.

## Neural radiance fields

### Volume rendering from first principles

A NeRF (Mildenhall et al., 2020) represents a scene as a field $F_\theta(x,d)=(\sigma,c)$ giving volume density $\sigma(x)\ge0$ at a point and colour $c(x,d)$, which may depend on viewing direction $d$ to model specular effects. Consider a ray $r(t)=o+td$ for $t\in[t_n,t_f]$, with direction $d$ of unit length so that a change in $t$ is a distance. If you instead use a direction of length $\Vert d\Vert_2$, a parameter step $dt$ covers distance $\Vert d\Vert_2\thinspace dt$. Model light transport as absorption: the probability that a photon travelling along the ray is absorbed in $[t,t+dt]$, given that it reached $t$, is $\sigma(r(t))\thinspace dt$. The probability $T(t)$ of reaching $t$ without absorption satisfies $T(t+dt)=T(t)(1-\sigma\thinspace dt)+o(dt)$, where $\sigma=\sigma(r(t))$. Subtract $T(t)$ and take the limit after dividing by $dt$ to get $T'(t)=-\sigma(r(t))T(t)$. With $T(t_n)=1$, integrating $T'/T=-\sigma$ gives

```math
T(t)=\exp\Big(-\int_{t_n}^t\sigma(r(s))\thinspace ds\Big).
```

The probability density that the ray terminates at $t$ is $T(t)\sigma(r(t))$, and the expected colour is

```math
C(r)=\int_{t_n}^{t_f}T(t)\thinspace \sigma(r(t))\thinspace c(r(t),d)\thinspace dt\ \ (+\thinspace T(t_f)\thinspace c_{\text{bg}}).
```

**Discretization.** Partition the ray with endpoints $t_n=t_1< \dots< t_{N+1}=t_f$. Choose one representative sample in each interval and use its density and color throughout that interval of length $\delta_i=t_{i+1}-t_i$. The probability of surviving interval $i$ is $e^{-\sigma_i\delta_i}$, so the probability of terminating within it is $\alpha_i=1-e^{-\sigma_i\delta_i}$, and

```math
\hat C(r)=\sum_{i=1}^Nw_ic_i,\qquad w_i=T_i\alpha_i,\qquad T_i=\prod_{j< i}(1-\alpha_j)=\exp\Big(-\sum_{j< i}\sigma_j\delta_j\Big).
```

This is exact for piecewise-constant fields, and it is front-to-back alpha compositing. The weights are nonnegative and sum to $1-T_{N+1}\le1$, a discrete termination distribution. The opacity is $\sum_iw_i$. If the representative depth in interval $i$ is $s_i$, the sum $\sum_i w_i s_i$ is the unnormalized first moment of the discrete terminating samples. To get mean depth conditioned on termination within these intervals, divide it by the opacity when the opacity is positive. If a renderer assigns surviving mass to a background plane, include that depth with weight $T_{N+1}$ for an unconditional mean. When the weights are bimodal, the expected depth can lie in empty space, so the full weight distribution is more informative. Every operation is differentiable, so training minimizes $\sum_r\Vert\hat C(r)-C^\ast(r)\Vert^2$ over rays from posed images with gradient descent. The gradient with respect to $\sigma_i$ increases density where more of the target colour must come from sample $i$, and it decreases the contribution of everything behind it through $T$.

### Positional encoding and spectral bias

An MLP on raw coordinates fits low-frequency functions first and represents fine detail poorly. This **spectral bias** is explained by the neural tangent kernel's rapidly decaying eigenvalues at high frequencies (Chapter 12). NeRF maps each coordinate through Fourier features,

```math
\gamma(p)=\big(\sin(2^0\pi p),\cos(2^0\pi p),\dots,\sin(2^{L-1}\pi p),\cos(2^{L-1}\pi p)\big),
```

with $L=10$ for positions and $L=4$ for directions, giving the network direct access to high-frequency basis functions (Tancik et al., 2020). Too many frequencies cause noisy, aliased overfitting in sparsely observed regions. Coarse-to-fine schedules on the frequencies help when poses are also being optimized. The laboratory shows the effect on a 2D image.

### Turn coarse weights into fine samples

A coarse network estimates where a ray is likely to encounter something. Let $[b_i,b_{i+1})$ be the bins for a simplified importance sampler, with weights $w_i\ge0$. If their sum is positive, assign the bin probability $p_i=w_i/\sum_jw_j$. The density inside a bin is $p_i/(b_{i+1}-b_i)$, so wider bins with the same probability have lower density. Define cumulative boundaries by $Q_0=0$ and $Q_{i+1}=Q_i+p_i$. For a uniform draw $u\in[0,1)$, find the bin with $Q_i\le u< Q_{i+1}$ and interpolate:

```math
t=b_i+(b_{i+1}-b_i)\frac{u-Q_i}{Q_{i+1}-Q_i}.
```

The probability of selecting a bin is the length of its interval in cumulative probability, namely $p_i$. Interpolation gives uniform positions inside the selected bin. This policy skips zero-probability bins. When every weight is zero, one fallback is uniform distance over the entire interval, which weights unequal bins by their width. The original NeRF uses coarse samples to guide a denser set of fine evaluations. The renderer recomputes distances for the sorted samples it uses in the final rendering integral. [Mildenhall et al., Section 5.2](https://arxiv.org/abs/2003.08934).

**Worked example.** With boundaries $(1,2,3,4,7)$ and weights $(0,2,0,6)$, the nonzero masses are $1/4$ on $[2,3)$ and $3/4$ on $[4,7)$. A uniform draw of $0.125$ lies halfway through the first active bin and returns $2.5$. A draw of $0.625$ lies halfway through the other active bin and returns $5.5$. At exactly $0.25$, choose the next positive-width probability interval and return 4. A search rule that stops at the zero-mass bin can divide by zero at such boundaries.

**Anti-aliasing.** One pixel covers an area on the image plane and a cone of directions in space. At a distance, this footprint may include details too fine to resolve. Mip-NeRF approximates intervals along the cone as Gaussian footprints and averages the Fourier features over each footprint. The averaging attenuates high spatial frequencies, with stronger attenuation for a larger footprint.

**Acceleration.** Each query in the original NeRF evaluates an MLP. Instant-NGP uses multiresolution spatial hash tables to produce interpolated features for a smaller network and tracks occupied regions to skip empty intervals. Plenoxels stores coefficients in a sparse grid. TensoRF represents the field through low-rank tensor factors. These approaches target different costs: feature evaluation, traversal through empty space, or storage of the field.

**Failure modes and extensions.** With few views, many geometries explain the images, which produces "floaters" and background collapse. Depth priors, regularizers on weight distributions (distortion loss), and patch-based regularization help. Inaccurate camera poses blur results (BARF optimizes poses jointly). Changing lighting and transient objects violate the static-scene assumption (NeRF-W adds per-image appearance embeddings and transient heads). Unbounded scenes need space contraction (mip-NeRF 360). Dynamic scenes need deformation fields or time-conditioned representations. Geometry extracted from density is noisy, and NeuS and VolSDF instead parameterize density as a function of a signed distance for clean surfaces. Common image scores are PSNR, SSIM and LPIPS on held-out views. Keep their pixels out of the appearance and geometry training losses. Say whether their poses were supplied independently, estimated jointly by structure from motion, or registered against a fixed reconstruction. Those protocols expose different information to the pipeline.

## 3D Gaussian splatting

### Primitives and projection

3D Gaussian splatting (Kerbl et al., 2023) represents a scene explicitly with millions of anisotropic 3D Gaussians, each with a mean $\mu\in\mathbb{R}^3$, a covariance $\Sigma$, an opacity $o\in(0,1)$, and view-dependent colour from spherical-harmonic coefficients. The covariance is parameterized as $\Sigma=RSS^\top R^\top$, with a rotation $R$ (from a unit quaternion) and a diagonal scale $S$ (stored as log-scales), which guarantees positive semidefiniteness during gradient descent. Anisotropy matters: flat, elongated Gaussians cover surfaces and thin structures with far fewer primitives than spheres would need.

**Projection.** Transform the Gaussian into camera coordinates with the world-to-camera rotation $W$, so that the mean is $\mu_c=W\mu+t$ and the covariance is $W\Sigma W^\top$. Translation shifts the mean and leaves centered deviations unchanged. Perspective projection $\pi(x)=(f_xx/z,\thinspace f_yy/z)$ is nonlinear, so the Gaussian's image is not exactly Gaussian. Following EWA splatting (Zwicker et al., 2001), linearize $\pi$ at $\mu_c$ with its Jacobian

```math
J=\begin{bmatrix}f_x/z&0&-f_xx/z^2\\0&f_y/z&-f_yy/z^2\end{bmatrix},
```

so that the projected 2D covariance is $\Sigma'=JW\Sigma W^\top J^\top$ (a $2\times2$ matrix), centred at $\pi(\mu_c)$. The original implementation adds a small diagonal screen-space variance to give each splat a minimum footprint. Later methods treat changes in sampling rate explicitly. [Kerbl et al., 2023](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [Yu et al., 2024](https://arxiv.org/abs/2311.16493). The approximation is accurate when the Gaussian is small relative to its distance. Large Gaussians near the camera or at wide angles are distorted, which motivates alternatives that ray-trace or evaluate the Gaussians exactly.

### Rendering and optimization

**Alpha compositing.** For a pixel $p$, the original rasterizer composites Gaussians front to back using their center depth within each tile,

```math
C(p)=\sum_ic_i\alpha_i\prod_{j< i}(1-\alpha_j),\qquad\alpha_i=o_i\exp\Big(-\tfrac12(p-\mu_i')^\top\Sigma_i'^{-1}(p-\mu_i')\Big),
```

the same discrete form as NeRF's weights, but with explicit primitives instead of samples of a field. **Tile-based rasterization** divides the image into $16\times16$ tiles, assigns each projected Gaussian to the tiles its 3-sigma ellipse overlaps, sorts all (tile, depth) keys with one GPU radix sort, and lets each tile's thread block composite its list in order, stopping early when the accumulated transmittance falls below a threshold. The work scales with the number of Gaussian–tile overlaps, so large or numerous Gaussians are costly. Kerbl et al. reported real-time rendering at 1080p on their evaluation scenes and hardware. Cost depends on image resolution, overlap and the scene representation. The backward pass traverses the lists in reverse, recovering intermediate transmittances from the final one, so gradients reach all Gaussian parameters.

**Optimization.** Gaussians are initialized from the structure-from-motion point cloud. Training minimizes a weighted combination of L1 and D-SSIM photometric losses. **Adaptive density control** periodically clones small Gaussians with large view-space position gradients (under-reconstruction), splits large ones with large gradients (over-reconstruction), and prunes nearly transparent ones, with opacities periodically reset to remove floaters. Colour is represented with spherical harmonics up to degree 3 (16 coefficients per colour channel), evaluated at the viewing direction. Failure modes include floaters in unobserved regions, popping artifacts from the per-pixel depth sorting approximation, aliasing when zooming (addressed by Mip-Splatting's 3D smoothing and 2D filters), large memory footprints (millions of Gaussians with 59 parameters each, addressed by compression and quantization), and geometry less clean than signed distance methods (2D Gaussian surfels and regularized variants improve surface extraction). Gaussian splatting has largely displaced NeRF for real-time novel-view synthesis, and it is used in mapping and simulation for robotics and driving.

## Derive an inverse-rendering calculation all the way to its gradient

Rendering questions often test whether a candidate can connect geometry, probability, differentiation and numerical stability. An answer that names NeRF or Gaussian splatting without specifying coordinates, units and visibility is incomplete. The following derivations start with a camera convention and finish with independent derivative checks.

### Camera coordinates and a projection Jacobian

Use world point $X_w$, camera rotation $R$ and translation $t$, with $X_c=RX_w+t=(x,y,z)^\top$. This convention maps world coordinates into camera coordinates; a camera pose matrix mapping in the opposite direction must be inverted. For positive depth and focal lengths $(f_x,f_y)$, ignoring skew and distortion,

```math
u=f_xx/z+c_x,\qquad v=f_yy/z+c_y.
```

The derivative of pixel coordinates with respect to camera coordinates is

```math
J=\begin{pmatrix}
f_x/z&0&-f_xx/z^2\\
0&f_y/z&-f_yy/z^2
\end{pmatrix}.
```

The terms involving $z$ show that depth uncertainty changes image position, especially for off-axis points. The derivative becomes ill-conditioned near $z=0$. Rejecting or clipping such geometry is a defined visibility/numerical policy, not an invisible correction to an otherwise globally valid projection.

If a small 3D Gaussian has world covariance $\Sigma_w$, its camera covariance is $R\Sigma_wR^\top$ and its first-order screen covariance is $J R\Sigma_wR^\top J^\top$. This is the covariance transformation of a linearized map. Perspective projection is nonlinear; a large Gaussian spanning a wide depth range need not project to an exact Gaussian. Adding a small screen-space footprint can improve antialiasing and conditioning but changes the rendering model and must be included consistently in forward and backward computations.

For a single point, scaling its camera coordinates by a positive constant leaves $(u,v)$ unchanged. One image alone therefore cannot identify its depth from that projection. Multi-view geometry, known camera motion, depth observations or priors add information. A good training loss on one view does not resolve this scale/ray ambiguity. In bundle adjustment, global gauge freedoms must be fixed or handled explicitly before interpreting a singular Hessian as a solver defect.

### Project an anisotropic Gaussian one step at a time

An anisotropic Gaussian has different spreads along different directions. Take its camera-space center to be $(1,0.5,2)$ metres. Use focal lengths $(200,160)$ pixels, zero principal point and independent camera-coordinate variances $(0.04,0.01,0.09)$ square metres. The projected center is $(100,40)$ pixels. The projection derivative at that center has first row $(100,0,-50)$ and second row $(0,80,-20)$. A deeper point at the same $x,y$ moves both image coordinates toward the principal point, so both depth derivatives are negative.

Multiply each pair of row entries by the corresponding input variance and add. The horizontal variance is $100^2(0.04)+(-50)^2(0.09)=625$, the vertical variance is $80^2(0.01)+(-20)^2(0.09)=100$, and the covariance is $(-50)(-20)(0.09)=90$, all in squared pixels. The positive covariance comes from depth uncertainty shared by the two image coordinates.

```python
import numpy as np

center = np.array([1.0, 0.5, 2.0])
focal = np.array([200.0, 160.0])
J = np.array([[100.0, 0.0, -50.0], [0.0, 80.0, -20.0]])
step = 1e-5
offsets = step * np.eye(3)
ahead, behind = center + offsets, center - offsets
pixel_ahead = focal * ahead[:, :2] / ahead[:, 2, None]
pixel_behind = focal * behind[:, :2] / behind[:, 2, None]
np.testing.assert_allclose(((pixel_ahead - pixel_behind) / (2 * step)).T, J,
                           atol=1e-8)
np.testing.assert_allclose(J @ np.diag([0.04, 0.01, 0.09]) @ J.T,
                           [[625, 90], [90, 100]])
```

**Depth follow-up.** In rectified stereo, a 0.2 m baseline and a focal length of 1,000 pixels give depth $200/d$ metres at disparity $d$ pixels. At $d=1$ the depth is 200 m. An error of $-0.5$ pixels raises it to 400 m, while an error of $+0.5$ lowers it to about 133 m. Equal disparity errors give very different distance errors at long range. The local derivative is useful when the disparity error is small relative to $d$. Near zero, show the range implied by the disparity uncertainty, and state what the system does with nonpositive disparities.

### Discrete volume rendering and the density derivative

For ray samples with nonnegative density $\sigma_i$ over distances $\Delta_i>0$, define survival through a segment as $q_i=e^{-\sigma_i\Delta_i}$ and opacity $\alpha_i=1-q_i$. Density has units of inverse length so that the exponent is dimensionless. Changing coordinate scale while leaving densities unchanged changes opacity. Let $T_i=\prod_{k< i}q_k$ and $w_i=T_i\alpha_i$. With sample colors $c_i$ and background color $c_b$,

```math
C=\sum_{i=1}^Nw_ic_i+T_{N+1}c_b.
```

The weights telescope: $T_i\alpha_i=T_i-T_{i+1}$. Therefore $\sum_iw_i+T_{N+1}=1$ under this finite discretization. Dropping the background term while claiming an opaque normalized mixture changes the model whenever residual transmittance remains. For small $a=\sigma_i\Delta_i$, compute $1-e^{-a}$ with a numerically stable `-expm1(-a)` where available rather than subtracting two nearly equal numbers.

Increasing $\sigma_i$ has two competing effects. It increases the contribution of its own color, but reduces every later sample and the background through their transmittance. Differentiating gives the vector derivative

```math
\frac{\partial C}{\partial\sigma_i}
=\Delta_i\left(T_{i+1}c_i-\sum_{j>i}w_jc_j-T_{N+1}c_b\right).
```

A backward implementation that differentiates only $\alpha_i$ and treats all later transmittances as constants misses the second effect. For a scalar loss with color cotangent $g$, dot this vector with $g$. The suffix sum of later weighted colors can be accumulated in one reverse pass, so computing all density derivatives does not require a quadratic loop over sample pairs.

For the final segment, the formula becomes $\Delta_NT_{N+1}(c_N-c_b)$. If the last sample color equals the background, changing that segment's density cannot change the pixel. This is a useful exact test. If every sample and background has the same color, the rendered result is constant regardless of the densities, because all weights including the background sum to one. A renderer that fails this test has a normalization, background or transmittance error.

### Visibility makes inverse problems difficult

A completely hidden region can have a negligible gradient under the current view. This is a property of the observation and representation, not necessarily a broken optimizer. Multiple views, sampling schemes and priors can expose or constrain it. A surface that explains training views can still produce floaters or wrong geometry elsewhere; hold out viewpoints that test the desired geometric behavior rather than only nearby image interpolation.

Gaussian splatting approximates visibility by compositing projected primitives in an order chosen by the implementation. Sorting by center depth is not an exact solution to every overlap configuration of extended 3D Gaussians. Tiles, truncation, culling, densification and pruning all affect the computed image and its gradients. Differentiating through a fixed primitive set does not automatically differentiate through the discrete decision to create or delete primitives. State which operations are part of the smooth parameter update and which are heuristic structure changes.

Image reconstruction error also depends on exposure, tone mapping, distortion, rolling shutter and dynamic objects. A model can compensate for a calibration error by changing geometry or appearance, making its parameters hard to interpret. A research answer should propose an identifying experiment: freeze verified cameras, vary photometric calibration, test held-out viewpoints, compare depth where available and visualize residuals by image region. Better PSNR alone does not establish better geometry.

### Laboratory: covariance projection and complete transmittance derivatives

```python
import numpy as np

p51_point = np.array([.4, -.2, 2.])
p51_fx, p51_fy = 500., 450.
p51_j = np.array([[p51_fx/p51_point[2], 0, -p51_fx*p51_point[0]/p51_point[2]**2],
                  [0, p51_fy/p51_point[2], -p51_fy*p51_point[1]/p51_point[2]**2]])
def p51_project(point):
    return np.array([p51_fx*point[0]/point[2], p51_fy*point[1]/point[2]])
p51_direction = np.array([.2, .1, -.3])
p51_h = 1e-5
p51_numeric = (p51_project(p51_point+p51_h*p51_direction)-
               p51_project(p51_point-p51_h*p51_direction))/(2*p51_h)
assert np.allclose(p51_numeric, p51_j@p51_direction, atol=1e-7)
p51_cov = np.diag([.01, .02, .03])
assert np.linalg.eigvalsh(p51_j@p51_cov@p51_j.T).min() > 0
assert np.allclose(p51_project(3*p51_point), p51_project(p51_point))

p51_sigmas = np.array([.2, .8, .4])
p51_deltas = np.array([.5, .3, .7])
p51_colors = np.array([[.8, .1, .2], [.2, .7, .3], [.1, .2, .9]])
p51_background = np.array([.3, .3, .3])

def p51_render(sigmas, colors=p51_colors, background=p51_background):
    q = np.exp(-sigmas*p51_deltas)
    transmission = np.concatenate([[1.], np.cumprod(q)])
    opacity = -np.expm1(-sigmas*p51_deltas)
    weights = transmission[:-1]*opacity
    return weights@colors+transmission[-1]*background, weights, transmission

p51_value, p51_weights, p51_transmission = p51_render(p51_sigmas)
assert np.isclose(p51_weights.sum()+p51_transmission[-1], 1)
for p51_i in range(3):
    p51_suffix = p51_weights[p51_i+1:]@p51_colors[p51_i+1:]
    p51_exact = p51_deltas[p51_i]*(p51_transmission[p51_i+1]*p51_colors[p51_i]
                                  -p51_suffix-p51_transmission[-1]*p51_background)
    p51_step = np.zeros(3);p51_step[p51_i] = 1e-5
    p51_fd = (p51_render(p51_sigmas+p51_step)[0]-p51_render(p51_sigmas-p51_step)[0])/(2e-5)
    assert np.allclose(p51_exact, p51_fd, atol=1e-9)
p51_constant = np.tile(p51_background, (3, 1))
assert np.allclose(p51_render(p51_sigmas, p51_constant)[0], p51_background)
print('Projection Jacobian, scale ambiguity, covariance and complete rendering gradient: pass')

# A rotation plus a translation distinguishes the two pose conventions.
rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
camera_center = np.array([1., 2., 0.])
translation = -rotation @ camera_center
world_point = np.array([3., 1., 4.])
camera_point = rotation @ world_point + translation
np.testing.assert_allclose(camera_point, [1., 2., 4.])
np.testing.assert_allclose(rotation.T @ (camera_point - translation), world_point)
pixel = 400 * camera_point[:2] / camera_point[2] + [320, 240]
np.testing.assert_allclose(pixel, [420, 440])

def sample_bins(edges, weights, quantiles):
    widths = np.diff(edges)
    if not np.any(weights > 0):
        return edges[0] + (edges[-1] - edges[0]) * quantiles
    active = weights > 0
    mass = weights[active]
    cdf = np.r_[0., np.cumsum(mass)]
    cdf /= cdf[-1]
    bin_index = np.searchsorted(cdf, quantiles, side="right") - 1
    fraction = (quantiles - cdf[bin_index]) / (cdf[bin_index + 1] - cdf[bin_index])
    return edges[:-1][active][bin_index] + fraction * widths[active][bin_index]

edges = np.array([1., 2., 3., 4., 7.])
quantiles = np.array([0., .125, .25, .625])
np.testing.assert_allclose(sample_bins(edges, np.array([0., 2., 0., 6.]), quantiles),
                           [2., 2.5, 4., 5.5])
np.testing.assert_allclose(sample_bins(edges, np.zeros(4), quantiles), 1. + 6. * quantiles)
near_one = np.array([np.nextafter(1., 0.)])
assert sample_bins(edges, np.array([0., .3, .7, 0.]), near_one)[0] <= edges[-2]
black, _, _ = p51_render(p51_sigmas, background=np.zeros(3))
white, _, transmittance = p51_render(p51_sigmas, background=np.ones(3))
np.testing.assert_allclose(white - black, np.full(3, transmittance[-1]))

# One damped linearized problem with two independent point blocks.
camera_jacobian = np.array([[1., 0.], [1., 1.], [0., 2.], [1., -1.]])
point_jacobian = np.array([[1., 0.], [2., 0.], [0., 1.], [0., 3.]])
residual = np.array([1., -2., 0.5, 1.5])
design = np.column_stack((camera_jacobian, point_jacobian))
normal = design.T @ design + 0.1 * np.eye(4)
g_camera, g_point = np.split(design.T @ residual, 2)
U, W, V = normal[:2, :2], normal[:2, 2:], normal[2:, 2:]
reduced = U - W @ np.linalg.solve(V, W.T)
delta_c = np.linalg.solve(reduced, -g_camera + W @ np.linalg.solve(V, g_point))
delta_x = -np.linalg.solve(V, g_point + W.T @ delta_c)
np.testing.assert_allclose(np.r_[delta_c, delta_x], np.linalg.solve(normal, -design.T @ residual))
print("Pose round trip, sampling boundaries, background and Schur elimination passed.")

```

**Exercise 51.P1 (units).** Ray distances are converted from meters to centimeters. How must density change to preserve segment opacity? **Solution.** Distances multiply by 100, so density must divide by 100 to keep $\sigma\Delta$ unchanged. Color is unaffected by this units conversion under the stated model.

**Exercise 51.P2 (hidden derivative).** A front sample darkens a bright background as its density increases. Why can differentiating only its local color contribution predict the wrong sign? **Solution.** The increased density attenuates all later contributions, including the background. The full derivative includes that negative suffix term. If the local sample is darker, attenuation can dominate.

**Exercise 51.P3 (same pixel, different depth).** Two camera-space points differ by a positive scale factor. Are they distinguished by pinhole image position? **Solution.** No. Both ratios $x/z$ and $y/z$ are unchanged. Other observations or assumptions are needed to identify depth. The ambiguity is geometric, not resolved by a larger image encoder.


## Projective geometry and calibration

The camera section above uses homogeneous coordinates as notation. They are also a geometry, the projective plane, in which points and lines are treated alike and parallel lines meet, and several standard algorithms (homography estimation, calibration from a planar target, vanishing-point reasoning) are short derivations in it. Chapter 155 covers the two-view relations used in odometry (five-point solver, essential-matrix decomposition, PnP, homography decomposition, RANSAC) and calibration practice; this section supplies the projective foundations and the closed-form calibration they rely on. The reference is Hartley and Zisserman (2004), chapters 2, 4 and 8.

### Points, lines and points at infinity

A line $ax+by+c=0$ is the homogeneous vector $\ell=(a,b,c)^\top$, and a point $\tilde p=(x,y,1)^\top$ lies on it exactly when $\ell^\top\tilde p=0$. The line through two points is their cross product, $\ell=\tilde p\times\tilde q$, because the cross product is orthogonal to both; dually, the intersection of two lines is $\ell_1\times\ell_2$. Two parallel lines, $(a,b,c)$ and $(a,b,c')$, meet at $(b,-a,0)^\top$ up to scale: a point whose last coordinate is zero, a **point at infinity** in direction $(b,-a)$, and all such points form the line at infinity $(0,0,1)^\top$. The camera maps these consistently. A 3D direction $d$ is the point at infinity $(d,0)$ in homogeneous 3D coordinates, and it projects to $v=K[R\mid t]\thinspace(d,0)^\top=KRd$, the **vanishing point** of all lines with that direction. Vanishing points therefore depend on rotation and intrinsics but not on translation, which is why they are used to estimate camera orientation and, from three orthogonal directions, the focal length.

### Homographies and their estimation

A **homography** is an invertible linear map $H$ of the projective plane, $\tilde x'\simeq H\tilde x$, with 8 degrees of freedom (9 entries up to scale). It relates two images of a plane, two images taken by a camera rotating about its centre ($H=KRK^{-1}$), and an image to a planar target. Each correspondence gives two linear equations in the entries of $H$, obtained from $\tilde x'\times H\tilde x=0$, so four points in general position determine it. The **direct linear transform** stacks the equations from $n\ge4$ correspondences into a $2n\times9$ matrix and takes the right singular vector of the smallest singular value; as for the fundamental matrix, Hartley's normalisation of both point sets (zero mean, average distance $\sqrt2$) is needed for accuracy, and the algebraic solution is refined by minimising reprojection error.

### Zhang's calibration in closed form

Place a planar target at $Z=0$ in its own frame. Its points project by $\tilde x\simeq K[r_1\ r_2\ t]\thinspace(X,Y,1)^\top$, so each view gives a homography $H=[h_1\ h_2\ h_3]\simeq K[r_1\ r_2\ t]$. Because $r_1$ and $r_2$ are orthonormal, $r_1=K^{-1}h_1$ and $r_2=K^{-1}h_2$ up to a common scale satisfy

```math
h_1^\top\omega h_2=0,\qquad h_1^\top\omega h_1=h_2^\top\omega h_2,\qquad\omega=K^{-\top}K^{-1}.
```

The matrix $\omega$ (the image of the absolute conic) is symmetric with 6 entries up to scale, and each constraint is linear in them: writing $h_i^\top\omega h_j=v_{ij}^\top b$ for the vector $b$ of the six distinct entries of $\omega$, each view contributes the two rows $v_{12}^\top$ and $(v_{11}-v_{22})^\top$. Three views in general position determine $b$ by an SVD (two suffice if the skew is assumed zero). Then $\omega$ is positive definite, its Cholesky factorisation $\omega=U^\top U$ with $U$ upper triangular gives $U\propto K^{-1}$, and normalising $K_{33}=1$ yields the intrinsics; the extrinsics of each view follow from $r_1\propto K^{-1}h_1$, $r_2\propto K^{-1}h_2$, $r_3=r_1\times r_2$, $t\propto K^{-1}h_3$. Zhang (2000) then refines everything, including lens distortion, by nonlinear least squares on the reprojection error. Views must not all be parallel to the image plane: a fronto-parallel target gives $h_1,h_2$ that leave the focal length unconstrained, which is the formal reason behind the advice in Chapter 155 to tilt the target.

### Laboratory: lines, vanishing points, homographies and calibration

The line through $(1,2)$ and $(4,3)$ computed as a cross product contained both points, and the parallel lines $x-y=0$ and $x-y+3=0$ met at $(-3,-3,0)$, a point at infinity. Points $10^2$, $10^4$ and $10^6$ units along a 3D direction projected 8.26, 0.084 and 0.0008 pixels from $KRd$. The normalised DLT recovered a homography from 12 exact correspondences to $10^{-10}$. Zhang's closed form from six views of an $8\times6$ planar grid recovered $f_x=820.0$, $f_y=790.0$, $c_x=330.0$, $c_y=250.0$ and zero skew exactly without noise, and $(816.0,787.1,333.3,253.2)$ with skew $-1.46$ under 0.3-pixel noise, before any nonlinear refinement.

```python
def chapter51_projective_lab():
    import numpy as np
    rng = np.random.default_rng(5101)
    # Lines and points in the projective plane: join and meet by cross products; parallel lines meet at infinity.
    p, q = np.array([1.0, 2.0, 1.0]), np.array([4.0, 3.0, 1.0])
    line = np.cross(p, q)
    l1, l2 = np.array([1.0, -1.0, 0.0]), np.array([1.0, -1.0, 3.0])        # x - y = 0 and x - y + 3 = 0 (parallel)
    print("line through p and q contains both:", np.isclose(line @ p, 0) and np.isclose(line @ q, 0),
          "| meet of two parallel lines:", np.cross(l1, l2), "(last coordinate 0: a point at infinity)")
    # Vanishing point of a 3D direction d is K R d.
    K = np.array([[800.0, 0, 320], [0, 780, 240], [0, 0, 1]])
    th = 0.3; R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    d = np.array([0.2, -0.1, 1.0]); vp = K @ R @ d; vp = vp[:2] / vp[2]
    far = [K @ (R @ (np.array([1.0, 0.5, 2.0]) + s * d)) for s in (1e2, 1e4, 1e6)]
    print("projections of points far along d approach the vanishing point:",
          [round(float(np.linalg.norm(f[:2] / f[2] - vp)), 4) for f in far])
    # Homography from point correspondences by normalised DLT.
    def normalise(x):
        c = x.mean(0); s = np.sqrt(2) / np.linalg.norm(x - c, axis=1).mean()
        T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]]); return np.c_[x, np.ones(len(x))] @ T.T, T
    def dlt_h(x1, x2):
        a, Ta = normalise(x1); b, Tb = normalise(x2); rows = []
        for (u, v, w), (x, y, z) in zip(a, b):
            rows.append([0, 0, 0, -z * u, -z * v, -z * w, y * u, y * v, y * w])
            rows.append([z * u, z * v, z * w, 0, 0, 0, -x * u, -x * v, -x * w])
        H = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
        H = np.linalg.inv(Tb) @ H @ Ta; return H / H[2, 2]
    H_true = np.array([[1.1, 0.05, 30], [-0.08, 0.95, -12], [2e-4, -1e-4, 1.0]])
    x1 = rng.uniform(0, 640, (12, 2)); x2h = np.c_[x1, np.ones(12)] @ H_true.T; x2 = x2h[:, :2] / x2h[:, 2:]
    print("homography DLT from 12 exact correspondences: max entry error", np.abs(dlt_h(x1, x2) - H_true).max().round(10))

    # Zhang's calibration: three or more views of a plane give K from h1' w h2 = 0, h1' w h1 = h2' w h2, w = K^-T K^-1.
    K_true = np.array([[820.0, 0.0, 330.0], [0, 790.0, 250.0], [0, 0, 1]])
    grid = np.array([[x, y] for x in range(8) for y in range(6)], float) * 0.03          # planar target, Z = 0
    def rotation(axis, ang):
        a = axis / np.linalg.norm(axis); A = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
        return np.eye(3) + np.sin(ang) * A + (1 - np.cos(ang)) * A @ A
    def v_ij(H, i, j):
        h = H.T
        return np.array([h[i, 0] * h[j, 0], h[i, 0] * h[j, 1] + h[i, 1] * h[j, 0], h[i, 1] * h[j, 1],
                         h[i, 2] * h[j, 0] + h[i, 0] * h[j, 2], h[i, 2] * h[j, 1] + h[i, 1] * h[j, 2], h[i, 2] * h[j, 2]])
    for noise in (0.0, 0.3):
        V = []
        for view in range(6):
            Rv = rotation(rng.normal(size=3), rng.uniform(0.3, 0.7)); tv = np.array([-0.1, -0.08, 0.6 + 0.1 * view])
            Hv = K_true @ np.c_[Rv[:, 0], Rv[:, 1], tv]
            img = np.c_[grid, np.ones(len(grid))] @ Hv.T; img = img[:, :2] / img[:, 2:] + rng.normal(0, noise, (len(grid), 2))
            Hhat = dlt_h(grid, img)
            V += [v_ij(Hhat, 0, 1), v_ij(Hhat, 0, 0) - v_ij(Hhat, 1, 1)]
        b = np.linalg.svd(np.array(V))[2][-1]
        W = np.array([[b[0], b[1], b[3]], [b[1], b[2], b[4]], [b[3], b[4], b[5]]])
        W = W / W[2, 2] if np.linalg.eigvalsh(W / W[2, 2]).min() > 0 else -W / W[2, 2]
        Kinv = np.linalg.cholesky(W).T                                               # W = K^-T K^-1 = (K^-1)^T K^-1
        Kh = np.linalg.inv(Kinv); Kh = Kh / Kh[2, 2]
        print(f"Zhang closed form, 6 views, pixel noise {noise}: fx {Kh[0, 0]:.1f}, fy {Kh[1, 1]:.1f}, "
              f"cx {Kh[0, 2]:.1f}, cy {Kh[1, 2]:.1f}, skew {Kh[0, 1]:.2f} (true 820, 790, 330, 250, 0)")
chapter51_projective_lab()
```

## Triangulation and stereo matching, quantified

### Algebraic and geometric error

The DLT triangulation of the earlier section minimises an **algebraic** error: the residual of the stacked linear equations, whose scale depends on how each projection matrix happens to be scaled and on the depth of the point in each camera. The statistically meaningful objective under isotropic Gaussian pixel noise is the **reprojection error** $\sum_k\Vert\pi(P_k,X)-x_k\Vert^2$, the maximum-likelihood criterion, which is invariant to rescaling any $P_k$. The **midpoint** method takes the midpoint of the shortest segment between the two back-projected rays; it is simple and coordinate-free but not invariant to projective transformations of the scene and is not maximum likelihood. Hartley and Sturm (1997) gave a closed-form solution of the two-view reprojection-optimal problem as the root of a degree-six polynomial; in practice DLT followed by a few Gauss–Newton steps on the reprojection error is the standard. A triangulated point must also pass the **cheirality** test, positive depth in every camera, to reject solutions behind a camera.

### Depth uncertainty and parallax

For two cameras with baseline $b$ viewing a point at depth $Z$ near the optical axis, the disparity is $fb/Z$ and each image coordinate has noise $\sigma$, so the disparity has noise $\sqrt2\sigma$ and the depth has standard deviation $\sigma_Z\approx Z^2\sqrt2\sigma/(fb)$, the stereo formula of the earlier section. In angular terms, the **parallax angle** at the point is $\beta\approx b/Z$, and $\sigma_Z\approx Z\sqrt2(\sigma/f)/\beta$: the relative depth error is the angular noise divided by the parallax. Triangulated points with a parallax of a fraction of a degree carry little depth information, which is why SfM and SLAM systems require a minimum parallax before creating a landmark and why the depth of distant points is better treated as inverse depth (Chapter 155).

### Stereo matching

For rectified images, a **cost volume** $C(x,y,d)$ scores the dissimilarity of a left pixel and the right pixel $d$ columns away, by absolute or census differences aggregated over a window, or by correlations of learned features. Choosing the minimum cost per pixel (winner-take-all) fails in textureless regions and near occlusions, where costs are flat or misleading. **Semi-global matching** (Hirschmüller, 2008) adds a smoothness prior by dynamic programming along several 1D paths through the image:

```math
L_r(p,d)=C(p,d)+\min\Big(L_r(p-r,d),\ L_r(p-r,d\pm1)+P_1,\ \min_kL_r(p-r,k)+P_2\Big)-\min_kL_r(p-r,k),
```

summed over directions $r$, with a small penalty $P_1$ for disparity changes of one and a large one $P_2$ for jumps. Each path is an exact Viterbi recursion on a chain (Chapter 48); summing 4 to 16 of them approximates the 2D Markov random field's MAP at linear cost. Learned stereo networks build cost volumes from features and regress disparity with a **soft-argmin**, $\hat d=\sum_dd\thinspace\mathrm{softmax}(-C(\cdot,d)/\tau)$, which is differentiable and gives sub-pixel estimates when the cost is unimodal; when the cost has two minima (an occlusion boundary, a repeated texture) it returns a value between them that matches neither, which is the origin of "flying pixels" at depth discontinuities. RAFT-Stereo (Lipson et al., 2021) replaces the regression by iterative recurrent updates on correlation pyramids, and FoundationStereo (Wen et al., 2025) targets zero-shot generalisation with large-scale training; both are cited by title here.

### Laboratory: triangulation, parallax and semi-global matching

With $f=600$ pixels, 0.5-pixel noise and a point 10 m away, the first-order prediction of the depth standard deviation was 1.179, 0.236 and 0.059 m for baselines of 0.1, 0.5 and 2 m (parallax 0.57, 2.86 and 11.3 degrees); the measured median depth errors of DLT were 0.800, 0.154 and 0.042 m, matching $0.674\sigma_Z$, the median absolute value of a Gaussian (0.794, 0.159, 0.040). In this well-conditioned geometry DLT, the midpoint and the Gauss–Newton reprojection optimum gave almost identical errors (midpoint 0.809 m at the shortest baseline). Multiplying the second projection matrix by 1000, which changes nothing geometrically, raised DLT's mean squared reprojection error from about 0.24 to 0.475 pixels² because the algebraic residual now weights that camera a million times more; Gauss–Newton on the reprojection error brought it back to 0.237. On a synthetic random-dot stereo pair with a raised square, winner-take-all matching with a $3\times3$ window had 3.7% bad pixels (error above one disparity) and four-path semi-global aggregation 0.3%. A cost with minima at disparities 6 and 22 gave argmin 6 and soft-argmin 10.30.

```python
def chapter51_triangulation_stereo_lab():
    import numpy as np
    from scipy.ndimage import uniform_filter
    rng = np.random.default_rng(5102)
    # Triangulation: DLT, midpoint and Gauss-Newton on reprojection error, against baseline (parallax angle).
    f = 600.0; K = np.array([[f, 0, 0], [0, f, 0], [0, 0, 1.0]]); X = np.array([0.3, -0.2, 10.0])
    def proj(P, X): x = P @ np.r_[X, 1]; return x[:2] / x[2]
    def dlt(Ps, xs):
        A = np.vstack([np.vstack([u * P[2] - P[0], v * P[2] - P[1]]) for P, (u, v) in zip(Ps, xs)])
        Xh = np.linalg.svd(A)[2][-1]; return Xh[:3] / Xh[3]
    def midpoint(cs, ds):
        A = np.c_[ds[0], -ds[1]]; s = np.linalg.lstsq(A, cs[1] - cs[0], rcond=None)[0]
        return 0.5 * (cs[0] + s[0] * ds[0] + cs[1] + s[1] * ds[1])
    def gauss_newton(Ps, xs, X0, iters=10):
        X = X0.copy()
        for _ in range(iters):
            r, J = [], []
            for P, x in zip(Ps, xs):
                h = P @ np.r_[X, 1]; r.append(h[:2] / h[2] - x)
                J.append((P[:2, :3] * h[2] - np.outer(h[:2], P[2, :3])) / h[2] ** 2)
            r, J = np.concatenate(r), np.vstack(J); X = X - np.linalg.solve(J.T @ J, J.T @ r)
        return X
    for b in (0.1, 0.5, 2.0):
        Ps = [K @ np.c_[np.eye(3), np.zeros(3)], K @ np.c_[np.eye(3), np.array([-b, 0, 0])]]
        centres = [np.zeros(3), np.array([b, 0, 0])]
        errs = {"DLT": [], "midpoint": [], "reprojection (GN)": []}; reproj = {k: [] for k in errs}
        for _ in range(2000):
            xs = [proj(P, X) + rng.normal(0, 0.5, 2) for P in Ps]
            ds = [np.linalg.solve(K, np.r_[x, 1]) for x in xs]; ds = [d / np.linalg.norm(d) for d in ds]
            ests = {"DLT": dlt(Ps, xs), "midpoint": midpoint(centres, ds)}
            ests["reprojection (GN)"] = gauss_newton(Ps, xs, ests["DLT"])
            for k, E in ests.items():
                errs[k].append(np.linalg.norm(E - X)); reproj[k].append(sum(np.sum((proj(P, E) - x) ** 2) for P, x in zip(Ps, xs)))
        parallax = np.degrees(np.arctan2(b, X[2]))
        pred = X[2] ** 2 * 0.5 * np.sqrt(2) / (f * b)
        print(f"baseline {b} m (parallax {parallax:.2f} deg): predicted depth sd Z^2 sqrt(2) sigma/(f b) = {pred:.3f} m "
              f"(median |error| of a Gaussian = 0.674 sd = {0.674 * pred:.3f} m); "
              + "; ".join(f"{k} median error {np.median(v):.3f} m, mean reprojection SSE {np.mean(reproj[k]):.3f} px^2" for k, v in errs.items()))
    # DLT minimises an algebraic error that depends on how each projection matrix is scaled; reprojection error does not.
    b = 0.5; Ps = [K @ np.c_[np.eye(3), np.zeros(3)], 1000.0 * K @ np.c_[np.eye(3), np.array([-b, 0, 0])]]
    e_dlt, e_gn, s_dlt, s_gn = [], [], [], []
    for _ in range(2000):
        xs = [proj(P, X) + rng.normal(0, 0.5, 2) for P in Ps]
        Ed = dlt(Ps, xs); Eg = gauss_newton(Ps, xs, Ed)
        e_dlt.append(np.linalg.norm(Ed - X)); e_gn.append(np.linalg.norm(Eg - X))
        s_dlt.append(sum(np.sum((proj(P, Ed) - x) ** 2) for P, x in zip(Ps, xs))); s_gn.append(sum(np.sum((proj(P, Eg) - x) ** 2) for P, x in zip(Ps, xs)))
    print(f"second camera matrix scaled by 1000: DLT median error {np.median(e_dlt):.3f} m (SSE {np.mean(s_dlt):.3f} px^2); "
          f"after Gauss-Newton {np.median(e_gn):.3f} m (SSE {np.mean(s_gn):.3f} px^2)")
    # Stereo: winner-take-all vs semi-global aggregation on a random-dot pair; soft-argmin under a bimodal cost.
    H, W, D = 60, 90, 16
    disp = np.full((H, W), 3); disp[20:45, 30:60] = 10                                       # a raised square
    right = rng.random((H, W + D))
    left = np.zeros((H, W))
    for y in range(H):
        for x in range(W): left[y, x] = right[y, x + D - disp[y, x]]
    left += rng.normal(0, 0.15, left.shape)
    cost = np.zeros((H, W, D))
    for d in range(D):
        diff = np.abs(left - right[:, D - d:D - d + W]); cost[:, :, d] = uniform_filter(diff, 3)
    def sgm(C, P1=0.05, P2=0.6):
        total = np.zeros_like(C)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            Lr = np.zeros_like(C)
            ys = range(H) if dy >= 0 else range(H - 1, -1, -1); xs = range(W) if dx >= 0 else range(W - 1, -1, -1)
            if dx != 0:
                order = list(xs)
                Lr[:, order[0]] = C[:, order[0]]
                for x in order[1:]:
                    prev = Lr[:, x - dx]; m = prev.min(1, keepdims=True)
                    up = np.pad(prev, ((0, 0), (1, 0)), constant_values=np.inf)[:, :-1] + P1
                    dn = np.pad(prev, ((0, 0), (0, 1)), constant_values=np.inf)[:, 1:] + P1
                    Lr[:, x] = C[:, x] + np.minimum.reduce([prev, up, dn, np.broadcast_to(m + P2, prev.shape)]) - m
            else:
                order = list(ys)
                Lr[order[0]] = C[order[0]]
                for y in order[1:]:
                    prev = Lr[y - dy]; m = prev.min(1, keepdims=True)
                    up = np.pad(prev, ((0, 0), (1, 0)), constant_values=np.inf)[:, :-1] + P1
                    dn = np.pad(prev, ((0, 0), (0, 1)), constant_values=np.inf)[:, 1:] + P1
                    Lr[y] = C[y] + np.minimum.reduce([prev, up, dn, np.broadcast_to(m + P2, prev.shape)]) - m
            total += Lr
        return total
    valid = np.zeros((H, W), bool); valid[:, D:] = True
    for name, C in (("winner-take-all", cost), ("semi-global (4 paths)", sgm(cost))):
        est = C.argmin(2); print(f"{name}: bad-pixel rate (|error| > 1) {np.mean(np.abs(est - disp)[valid] > 1):.3f}")
    c = np.full(32, 4.0); c[6] = 0.0; c[22] = 0.3                                             # two minima at 6 and 22
    w = np.exp(-c / 0.3); w /= w.sum()
    print(f"bimodal cost with minima at 6 and 22: argmin {c.argmin()}, soft-argmin {w @ np.arange(32):.2f}")
chapter51_triangulation_stereo_lab()
```

## Monocular depth, implicit surfaces and spectral bias

### Scale, shift and the focal length

A single image constrains depth only up to transformations that leave it unchanged. Scaling the whole scene and the camera translation together leaves the image identical, so absolute scale is unobservable without priors. Datasets also disagree on depth conventions: some give metric depth, some relative depth, some disparity from stereo with unknown baseline and offset. MiDaS (Ranftl et al., 2019) trained across such datasets by predicting disparity up to an unknown **scale and shift** and aligning before computing the loss. For prediction $p$ and ground-truth disparity $d$ over valid pixels, the alignment

```math
(\hat s,\hat t)=\arg\min_{s,t}\sum_i(sp_i+t-d_i)^2
```

is ordinary least squares on two parameters, solved in closed form, and the loss is computed on $\hat sp+\hat t$, so it is invariant to any affine transformation of the prediction. The scale-invariant log loss of Q6 is the same idea in log space: $\frac1n\sum_id_i^2-\frac1{n^2}(\sum_id_i)^2$ with $d_i=\log\hat z_i-\log z_i$ is exactly the squared error after subtracting the best global log-scale, $\min_c\frac1n\sum_i(d_i-c)^2$.

**Metric depth needs the focal length.** The pinhole map $u=fX/Z$ is unchanged by $(f,Z)\mapsto(2f,2Z)$ with $X$ fixed: a fronto-parallel plane at 4 m seen with focal length 500 produces the same image as one at 8 m with focal length 1000. A network that predicts metric depth from appearance alone must therefore infer the focal length implicitly, and it fails when deployed with a camera whose field of view differs from its training cameras. Remedies are to condition on known intrinsics, to predict depth in a **canonical camera** and rescale by $f/f_{\mathrm c}$ (Metric3D), or to estimate the focal length from the image, as Depth Pro does. Recent models illustrate the practice. Depth Anything V2 (Yang et al., 2024) replaced all labelled real images with synthetic ones, scaled up the teacher, and trained students on large-scale pseudo-labelled real images, then fine-tuned for metric depth (from the abstract). Depth Pro (Bochkovskii et al., 2024) predicts metric depth without intrinsics, includes focal-length estimation from a single image, and produces a 2.25-megapixel depth map in 0.3 s on a standard GPU (from the abstract). MoGe (Wang et al., 2024) predicts affine-invariant point maps. Evaluations report the mean absolute relative error $\vert\hat z-z\vert/z$ and the fraction of pixels with $\max(\hat z/z,z/\hat z)<1.25$ after the stated alignment; comparing a metric model with an aligned relative model without saying so is a common error.

### Signed distance functions and unbiased volume rendering

A signed distance function satisfies the **eikonal equation** $\Vert\nabla f\Vert=1$ wherever it is differentiable: along the direction to the nearest surface point it changes at unit rate, and no direction can change it faster because $f$ is 1-Lipschitz. Neural SDFs encourage the property with the penalty $(\Vert\nabla f\Vert-1)^2$ at random points (Gropp et al., 2020), and surfaces are extracted at the zero level set by marching cubes. To learn an SDF from images, it must be turned into a density for volume rendering, and the naive conversion is **biased**. Let $\Phi_s(x)=1/(1+e^{-sx})$ and take $\sigma(t)=\phi_s(f(t))$, where $\phi_s=\Phi_s'$ is the logistic density, which peaks where the SDF is zero. The rendering weight is $w=T\sigma$, and $T$ decreases along the ray, so the product peaks *before* the surface; the bias grows for rays that cross the surface obliquely, where $f$ changes slowly along the ray.

NeuS (Wang et al., 2021) chose the density so that the weight peaks exactly at the zero crossing for a planar surface. Define the **opaque density**

```math
\rho(t)=\max\Big(-\frac{\frac{d}{dt}\Phi_s\big(f(t)\big)}{\Phi_s\big(f(t)\big)},\ 0\Big).
```

Where the ray enters the surface, $f$ decreases along the ray, $\rho=-\frac{d}{dt}\log\Phi_s(f(t))$, and the transmittance telescopes: $T(t)=\exp(-\int_{t_n}^t\rho)=\Phi_s(f(t))/\Phi_s(f(t_n))$. The weight is then $w(t)=T(t)\rho(t)=-\frac{d}{dt}\Phi_s(f(t))/\Phi_s(f(t_n))=\vert f'(t)\vert\thinspace\Phi_s'(f(t))/\Phi_s(f(t_n))$, which for a plane ($f'$ constant) is maximal where $f=0$. The discrete version uses $\alpha_i=\max\big((\Phi_s(f_i)-\Phi_s(f_{i+1}))/\Phi_s(f_i),0\big)$, and $s$ is learned, growing as the surface sharpens. VolSDF (Yariv et al., 2021) instead sets $\sigma=\alpha\Psi_\beta(-f)$ with $\Psi_\beta$ the cumulative distribution function of a Laplace distribution and derives a bound on the opacity error that guides sampling. Both produce cleaner surfaces than density-based NeRF, at some cost in fidelity for thin or semi-transparent structures.

### Fourier features as a stationary kernel

The spectral-bias argument for positional encoding can be made precise in the kernel regime. With features $\gamma(x)=\big(\cos(2\pi Bx),\sin(2\pi Bx)\big)$ for a matrix of frequencies $B$, the feature inner product is

```math
\gamma(x)^\top\gamma(x')=\sum_j\cos\big(2\pi b_j^\top(x-x')\big),
```

a **stationary** kernel whose spectrum is the set of frequencies $b_j$; for $b_j\sim\mathcal N(0,\sigma^2I)$ it approximates the Gaussian kernel $\exp(-2\pi^2\sigma^2\Vert x-x'\Vert^2)$ (Bochner's theorem). Tancik et al. (2020) showed that an MLP on $\gamma(x)$ trained in the neural-tangent-kernel regime behaves like regression with a kernel that is a function of this stationary kernel, and gradient descent reduces the error along each eigenfunction at a rate set by its eigenvalue; for a stationary kernel the eigenfunctions are Fourier modes and the eigenvalues are its spectrum. The scale $\sigma$ therefore sets which frequencies can be learned: too small and high frequencies are never fitted; too large and the model interpolates the training samples with high-frequency oscillations between them, an aliasing overfit. NeRF's octaves $2^\ell\pi$ are a fixed, deterministic choice of $B$.

### Laboratory: affine alignment, NeuS weights and Fourier-feature bandwidth

Least-squares alignment of a prediction with unknown scale and shift recovered $\hat s=2.6688$, $\hat t=-2.1337$ and a mean relative disparity error of 0.0405, unchanged after replacing the prediction by $5p-3$. For predictions off by a factor 3.7 with 10% log noise, the log-depth mean squared error was 1.7195 but the scale-invariant loss 0.010166, equal to the error after removing the best log-scale (estimated 1.307 against $\log3.7=1.308$). Along a ray crossing a plane at $t=2$, the naive SDF density put the weight peak at 1.952 for a perpendicular crossing with $s=10$, at 1.738 for an oblique crossing ($\cos\theta=0.4$), and at 1.935 when the sharpness rose to 40; the NeuS density put it at 2.000 in all three cases. Fitting a signal with frequencies 3 and 20 from 64 samples with 256 random Fourier features, the test PSNR was 12.6 dB at scale 1 (the high frequency is out of reach), 59.4 dB at scale 10, 18.5 dB at scale 25 and 4.9 dB at scale 200; at every scale from 10 upward the training samples were interpolated exactly (training PSNR above 100 dB), so the drop is overfitting between samples, the behaviour the kernel argument predicts. This CPU experiment replaces, for the purpose of this chapter's claims, the GPU-only image-fitting benchmark in the implementation laboratory.

```python
def chapter51_depth_surface_lab():
    import numpy as np
    rng = np.random.default_rng(5103)
    # Affine-invariant depth: least-squares scale and shift in closed form; the aligned error is invariant to (s, t).
    z = rng.uniform(2, 20, 5000); disp = 1 / z
    pred = 0.37 * (disp * np.exp(0.05 * rng.normal(size=5000))) + 0.8                    # unknown scale and shift
    def align(p, d):
        A = np.c_[p, np.ones_like(p)]; s, t = np.linalg.lstsq(A, d, rcond=None)[0]; return s, t
    s, t = align(pred, disp); s2, t2 = align(5 * pred - 3, disp)
    err = lambda p, s, t: np.mean(np.abs(s * p + t - disp) / disp)
    print(f"affine alignment in disparity: s={s:.4f}, t={t:.4f}; relative error {err(pred, s, t):.4f}; "
          f"after transforming the prediction by 5p-3: {err(5 * pred - 3, s2, t2):.4f}")
    # Scale-invariant log loss = variance of log ratios = squared error after the best global log-scale.
    d = np.log(3.7 * z * np.exp(0.1 * rng.normal(size=5000))) - np.log(z)               # prediction off by a factor 3.7
    print(f"log-depth MSE {np.mean(d ** 2):.4f}; scale-invariant loss {np.mean(d ** 2) - np.mean(d) ** 2:.6f} "
          f"= mean (d - c)^2 at the best log-scale c: {np.mean((d - d.mean()) ** 2):.6f} (c = {d.mean():.3f}, log 3.7 = {np.log(3.7):.3f})")
    # Metric depth needs the focal length: (f, Z) and (2f, 2Z) give the same image of a fronto-parallel plane.
    X = rng.uniform(-1, 1, (50, 2)); Z = 4.0
    print("same pixels for (f=500, Z=4) and (f=1000, Z=8):", np.allclose(500 * X / Z, 1000 * X / (2 * Z)))

    # NeuS: along a ray crossing a plane at t*=2 (SDF f(t) = (t* - t) cos(theta)), naive density s*sigmoid'(s f) peaks
    # before the surface; the opaque density rho = max(-d/dt Phi(f) / Phi(f), 0) puts the weight peak on the surface.
    t = np.linspace(0, 4, 40001); dt = t[1] - t[0]; tstar = 2.0
    sig = lambda x: 1 / (1 + np.exp(-x))
    for s_, cos in ((10.0, 1.0), (10.0, 0.4), (40.0, 0.4)):
        f = (tstar - t) * cos
        naive = s_ * sig(s_ * f) * (1 - sig(s_ * f))                                     # logistic density of the SDF
        T = np.exp(-np.cumsum(naive) * dt); w_naive = T * naive
        Phi = sig(s_ * f); rho = np.maximum(-np.gradient(Phi, dt) / Phi, 0)
        T2 = np.exp(-np.cumsum(rho) * dt); w_neus = T2 * rho
        print(f"s={s_:4.0f}, cos={cos}: weight peak naive at t={t[w_naive.argmax()]:.3f}, NeuS at t={t[w_neus.argmax()]:.3f} (surface 2.000)")

    # Spectral bias as kernel regression: Fourier features of scale sigma give a stationary kernel of bandwidth ~ sigma.
    xs = np.linspace(0, 1, 64, endpoint=False); xt = np.linspace(0, 1, 512, endpoint=False)
    target = lambda x: np.sin(2 * np.pi * 3 * x) + 0.5 * np.sin(2 * np.pi * 20 * x)
    B0 = rng.normal(size=256)
    for scale in (1.0, 10.0, 25.0, 200.0):
        feats = lambda x: np.c_[np.cos(2 * np.pi * scale * np.outer(x, B0)), np.sin(2 * np.pi * scale * np.outer(x, B0))]
        Ftr, Fte = feats(xs), feats(xt)
        w = np.linalg.lstsq(Ftr.T @ Ftr + 1e-6 * np.eye(Ftr.shape[1]), Ftr.T @ target(xs), rcond=None)[0]
        mse_tr = np.mean((Ftr @ w - target(xs)) ** 2); mse_te = np.mean((Fte @ w - target(xt)) ** 2)
        psnr = lambda m: 10 * np.log10(1.5 ** 2 / max(m, 1e-12))
        print(f"Fourier features, scale {scale:5.0f}: train PSNR {psnr(mse_tr):6.1f} dB, test PSNR {psnr(mse_te):5.1f} dB")
chapter51_depth_surface_lab()
```

## Anti-aliasing and the projection of Gaussians

### Integrated positional encoding

A pixel collects light from a cone, and a NeRF that encodes single points along the ray aliases when the cone is wide relative to the encoding's frequencies. Mip-NeRF (Barron et al., 2021) approximates the conical frustum covered by each sample interval by a Gaussian with mean $\mu$ and covariance $\Sigma$ and encodes the *expected* features. For $x\sim\mathcal N(\mu,\Sigma)$ the characteristic function gives

```math
\mathbb E[\sin(\omega^\top x)]=\sin(\omega^\top\mu)\thinspace e^{-\frac12\omega^\top\Sigma\omega},\qquad\mathbb E[\cos(\omega^\top x)]=\cos(\omega^\top\mu)\thinspace e^{-\frac12\omega^\top\Sigma\omega}.
```

Frequencies whose period is smaller than the frustum's extent ($\omega^\top\Sigma\omega\gg1$) are attenuated to zero, so the network cannot represent detail finer than the pixel's footprint at that distance, which is the anti-aliasing. Mip-NeRF 360 (Barron et al., 2021) added a **scene contraction** for unbounded scenes, $x\mapsto x$ for $\Vert x\Vert\le1$ and $(2-1/\Vert x\Vert)\thinspace x/\Vert x\Vert$ beyond, which maps all of space into a ball of radius 2; a small **proposal network** trained to bound the main network's weights, replacing the coarse network; and a **distortion loss** that penalises spread-out weight distributions along each ray, which suppresses floaters. Zip-NeRF (Barron et al., 2023) combined these anti-aliasing ideas with hash-grid representations (cited by title).

### Mip-Splatting's 3D smoothing filter

A 3D Gaussian optimised from images at one resolution can be arbitrarily thin along directions the training views never resolved, which produces aliasing when the scene is rendered closer or with a longer focal length. Mip-Splatting (Yu et al., 2023) attributes the artefacts to the lack of 3D frequency constraints and the 2D dilation filter, and constrains the size of each Gaussian with a **3D smoothing filter** based on the maximal sampling frequency induced by the training views (from the abstract). Convolving a Gaussian of covariance $\Sigma$ with an isotropic Gaussian of variance $s^2$ gives covariance $\Sigma+s^2I$. To keep its integrated contribution, $o(2\pi)^{3/2}\sqrt{\det\Sigma}$ for an unnormalised Gaussian $o\exp(-\frac12x^\top\Sigma^{-1}x)$, the opacity is rescaled by $\sqrt{\det\Sigma/\det(\Sigma+s^2I)}$. The 2D dilation of the original method is replaced by a 2D filter approximating the pixel's box footprint.

### Beyond EWA: unscented and ray-traced Gaussians

The EWA projection of the earlier section linearises the perspective map at the Gaussian's mean, which ignores curvature: the projected mean of a Gaussian is not the projection of its mean, and the error grows as the Gaussian becomes large relative to its depth (Chapter 157 measures this against Monte Carlo). The **unscented transform** (Julier and Uhlmann, 2004) instead propagates $2n+1$ sigma points $\mu$, $`\mu\pm(\sqrt{(n+\kappa)\Sigma})_k`$ through the exact nonlinear map and recomputes a weighted mean and covariance, which captures the mean exactly to second order for any smooth map, without Jacobians. 3DGUT (Wu et al., 2024) replaces EWA with this transform in a rasteriser, which evaluates the chosen nonlinear camera model, such as a fisheye or rolling-shutter model, at each sigma point. The mean and covariance reconstructed from those points are approximations. The method aligns the rendering formulation with ray-tracing methods so that secondary rays (reflections, refraction) can use the same representation. Ray-traced Gaussians go further: 3D Gaussian Ray Tracing (Moenne-Loccoz et al., 2024) traces particles directly, and EVER (Mai et al., 2024) performs exact volume rendering of ellipsoidal primitives, avoiding the **popping** of rasterised splatting, which composites primitives sorted by their centres' depth, an order that changes abruptly as the view moves; EVER reports about 30 frames per second at 720p on an RTX 4090 (from the abstract). The trade-off is speed against the correctness of visibility and camera models.

### Densification as sampling, and surfels

The adaptive density control of 3D Gaussian splatting (clone, split, prune) is a set of heuristics. Kheradmand et al. (2024) reinterpret the set of Gaussians as samples from a distribution describing the scene: adding noise turns the gradient updates into stochastic gradient Langevin dynamics, densification and pruning become deterministic state transitions that "relocate" low-opacity Gaussians to regions of high opacity while approximately preserving the sample probability, and a regulariser encourages unused Gaussians to disappear; the authors report better quality, direct control over the number of Gaussians and robustness to initialisation (from the abstract). For geometry, 2D Gaussian splatting (Huang et al., 2024) collapses each primitive to an oriented planar disk, which gives view-consistent depth and normals, renders with a perspective-correct ray–splat intersection, and adds depth-distortion and normal-consistency terms (from the abstract), trading some appearance quality for surfaces that can be meshed.

### Laboratory: integrated encoding, the 3D filter and the unscented projection

For a sample spread with standard deviation 0.02, the Monte Carlo average of $\sin(\omega x)$ matched $\sin(\omega\mu)e^{-\omega^2\sigma^2/2}$ at $\omega=\pi$, $16\pi$ and $256\pi$ ($+0.8074$, $+0.3544$ against $+0.3546$, and $+0.0003$ against 0), with attenuation factors 0.998, 0.603 and 0.000. Applying the 3D filter to a Gaussian whose smallest standard deviation was 0.020 raised it to 0.028 and lowered the opacity from 0.8 to 0.514, leaving the integrated density at 0.002254. Projecting Gaussians with $f=500$ and comparing with one million Monte Carlo samples (conditioned on $z>0.3$), EWA's projected mean was off by 0.04, 0.52 and 3.28 pixels for a Gaussian at 3 m, the same at 1 m, and one 2.5 times larger at 1 m, while the unscented transform's was off by 0.03, 0.03 and 0.08 pixels; the relative covariance errors of the two were similar (0.001, 0.004 and about 0.02).

```python
def chapter51_antialias_projection_lab():
    import numpy as np
    rng = np.random.default_rng(5104)
    # Integrated positional encoding: E[sin(w x)] for x ~ N(mu, var) equals sin(w mu) exp(-w^2 var / 2).
    mu, var = 0.3, 0.02 ** 2
    xs = rng.normal(mu, np.sqrt(var), 1_000_000)
    for L in (0, 4, 8):
        w = 2.0 ** L * np.pi
        print(f"frequency 2^{L} pi: Monte Carlo E[sin] {np.mean(np.sin(w * xs)):+.4f}, closed form {np.sin(w * mu) * np.exp(-0.5 * w * w * var):+.4f}, "
              f"attenuation {np.exp(-0.5 * w * w * var):.4f}")
    # Mip-Splatting 3D filter: convolve with an isotropic Gaussian, rescale opacity by sqrt(det S / det(S + s^2 I)).
    S = np.diag([0.04, 0.002, 0.0004]); s2 = 0.01 ** 2 * 4; o = 0.8
    S_f = S + s2 * np.eye(3); o_f = o * np.sqrt(np.linalg.det(S) / np.linalg.det(S_f))
    integral = lambda o, S: o * (2 * np.pi) ** 1.5 * np.sqrt(np.linalg.det(S))           # integral of o exp(-x'S^-1x/2)
    print(f"3D filter: smallest scale {np.sqrt(S[2, 2]):.3f} -> {np.sqrt(S_f[2, 2]):.3f}; opacity {o} -> {o_f:.3f}; "
          f"integrated density {integral(o, S):.6f} -> {integral(o_f, S_f):.6f}")
    # Projecting a 3D Gaussian: EWA linearisation vs the unscented transform vs Monte Carlo (conditioned on z > 0.3).
    def project(P): return 500 * P[..., :2] / P[..., 2:3]
    def ewa(m, C):
        x, y, z = m; J = np.array([[500 / z, 0, -500 * x / z ** 2], [0, 500 / z, -500 * y / z ** 2]])
        return project(m), J @ C @ J.T
    def unscented(m, C, kappa=0.0):
        n = 3; Lc = np.linalg.cholesky((n + kappa) * C)
        pts = np.vstack([m, m + Lc.T, m - Lc.T]); wts = np.r_[kappa / (n + kappa), np.full(2 * n, 1 / (2 * (n + kappa)))]
        Y = project(pts); mean = wts @ Y; D = Y - mean
        return mean, (wts[:, None] * D).T @ D
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3))); C0 = Q @ np.diag([0.10, 0.04, 0.02]) ** 2 @ Q.T
    for depth, scale in ((3.0, 1.0), (1.0, 1.0), (1.0, 2.5)):
        m = np.array([0.4, -0.2, depth]); C = C0 * scale ** 2
        P = rng.multivariate_normal(m, C, 1_000_000); P = P[P[:, 2] > 0.3]
        Y = project(P); mc_mean, mc_cov = Y.mean(0), np.cov(Y.T)
        out = []
        for name, (mean, cov) in (("EWA", ewa(m, C)), ("unscented", unscented(m, C))):
            out.append(f"{name}: mean error {np.linalg.norm(mean - mc_mean):6.2f} px, covariance error "
                       f"{np.linalg.norm(cov - mc_cov) / np.linalg.norm(mc_cov):.3f}")
        print(f"depth {depth}, std x{scale}: " + "; ".join(out))
chapter51_antialias_projection_lab()
```

## Feed-forward reconstruction: from pointmaps to visual geometry transformers

Classical reconstruction estimates cameras first (SfM, Chapter 155) and geometry second. Since 2023 a different pipeline has become standard for many tasks: a network maps images directly to dense 3D points, and cameras are read off the result. DUSt3R (Wang et al., 2023) casts pairwise reconstruction as regression of **pointmaps**, relaxing the hard constraints of projective camera models: for an image pair it predicts, for every pixel of both images, a 3D point expressed in the first camera's frame, together with a confidence; the formulation unifies monocular and binocular reconstruction, and a global alignment step expresses all pairwise pointmaps of a larger collection in a common frame (from the abstract). The training loss, as we understand the paper, is a confidence-weighted Euclidean distance between scale-normalised predicted and true pointmaps with a $-\log$ confidence penalty, so the network can down-weight sky and ambiguous pixels. Cameras follow from a pointmap by geometry: since $u-c_x=f_xX/Z$ for each pixel, the focal length is a one-parameter least-squares fit, and the relative pose between two pointmaps of the same scene is a rigid or similarity alignment.

That alignment, and the evaluation of any prediction known only up to scale, uses the closed-form **Umeyama** solution. To minimise $\sum_i\Vert sRa_i+t-b_i\Vert^2$ over scale $s$, rotation $R$ and translation $t$, centre both point sets ($\bar a$, $\bar b$), form the cross-covariance $\Sigma_{ba}=\frac1n\sum_i(b_i-\bar b)(a_i-\bar a)^\top=UDV^\top$, and set

```math
R=U\thinspace\mathrm{diag}\big(1,1,\det(UV^\top)\big)V^\top,\qquad s=\frac{\mathrm{tr}\big(D\thinspace\mathrm{diag}(1,1,\det(UV^\top))\big)}{\frac1n\sum_i\Vert a_i-\bar a\Vert^2},\qquad t=\bar b-sR\bar a.
```

The determinant correction keeps $R$ a rotation when the best orthogonal map would be a reflection (Umeyama, 1991). The successors scale the idea. MASt3R (Leroy et al., 2024) adds a head producing dense local features with a matching loss, improving the accuracy of DUSt3R's robust but coarse correspondences, and addresses the quadratic cost of dense matching (from the abstract). VGGT (Wang et al., 2025) is a feed-forward transformer that infers camera parameters, point maps, depth maps and 3D point tracks from one, a few or hundreds of views in under a second, and reports outperforming methods that post-process with geometric optimisation (from the abstract). $\pi^3$ (Wang et al., 2025) removes the reliance on a reference view with a fully permutation-equivariant architecture that predicts affine-invariant camera poses and scale-invariant local point maps (from the abstract). CUT3R (Wang et al., 2025) maintains a recurrent state that is updated with each new image and produces metric-scale pointmaps online in a common frame (from the abstract). On the classical side, GLOMAP (Pan et al., 2024) showed that global SfM can match or exceed the accuracy of incremental COLMAP while being orders of magnitude faster (from the abstract). The open questions are accuracy at large scale, where small per-view errors accumulate, metric scale without priors, and how much bundle adjustment on top of feed-forward predictions still buys; Chapter 157 discusses feed-forward Gaussian-splatting generators built on the same backbones.

### Laboratory: Umeyama alignment of a predicted point map

A synthetic "prediction" of 500 points, produced by applying scale 0.37, a random rotation and a translation to the ground truth and adding 1 cm noise, was aligned back with the closed form above: the recovered scale was 2.7034 against the true $1/0.37=2.7027$, the rotation error $8.7\times10^{-4}$, and the aligned RMSE 0.0467, which is the noise level ($0.01\times0.37^{-1}\times\sqrt3$).

```python
def chapter51_alignment_lab():
    import numpy as np
    rng = np.random.default_rng(5105)
    # Umeyama: closed-form similarity (s, R, t) aligning a predicted point map to ground truth up to scale.
    Xg = rng.normal(size=(500, 3)) + [0, 0, 5]
    Qr, _ = np.linalg.qr(rng.normal(size=(3, 3))); Qr *= np.sign(np.linalg.det(Qr))
    Xp = (0.37 * (Xg @ Qr.T) + [1.0, -2.0, 0.5]) + rng.normal(0, 0.01, Xg.shape)
    def umeyama(A, B):                                     # find s, R, t minimising |s R A + t - B|^2
        ma, mb = A.mean(0), B.mean(0); Ac, Bc = A - ma, B - mb
        U, Sv, Vt = np.linalg.svd(Bc.T @ Ac / len(A)); Dm = np.eye(3); Dm[2, 2] = np.sign(np.linalg.det(U @ Vt))
        R = U @ Dm @ Vt; s = np.trace(np.diag(Sv) @ Dm) / Ac.var(0).sum(); return s, R, mb - s * R @ ma
    s, R, t = umeyama(Xp, Xg)
    print(f"Umeyama: recovered scale {s:.4f} (true {1 / 0.37:.4f}); rotation error {np.abs(R - Qr.T).max():.1e}; "
          f"aligned RMSE {np.sqrt(np.mean(np.sum((s * Xp @ R.T + t - Xg) ** 2, 1))):.4f}")
chapter51_alignment_lab()
```

## Research state, 2024–2026

Three shifts define the field in 2026. Feed-forward geometry (DUSt3R, MASt3R, VGGT, $\pi^3$, CUT3R) now provides cameras and dense points in seconds and increasingly initialises or replaces SfM, with global SfM (GLOMAP) as the fast classical alternative; Chapter 155 covers the SLAM systems built on these networks. Gaussian splatting has absorbed most real-time view synthesis and is being made more correct: anti-aliased (Mip-Splatting), sampled rather than densified by heuristics (3DGS-MCMC), surface-aligned (2DGS), and compatible with real camera models and secondary rays (3DGUT, ray-traced Gaussians, EVER). Depth estimation has foundation models (Depth Anything V2, Depth Pro, MoGe) whose remaining difficulties are metric scale across cameras and sharp boundaries. What has not changed is the geometry underneath: every one of these systems is evaluated by projection, triangulation and alignment, and interview questions still begin there.

## Implementation laboratory

```python
import numpy as np, torch, math
rng = np.random.default_rng(0); torch.manual_seed(0)

# 1. Projection and unprojection.
K = np.array([[500., 0, 320], [0, 500, 240], [0, 0, 1]])
def rot(ax, ang):
    ax = ax / np.linalg.norm(ax); Kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx              # Rodrigues
R1, t1 = np.eye(3), np.zeros(3); R2, t2 = rot(np.array([0, 1, 0.1]), 0.2), np.array([-1.0, 0.1, 0.2])
Xw = rng.uniform([-2, -2, 4], [2, 2, 8], (100, 3))
def project(K, R, t, X): Xc = X @ R.T + t; p = Xc @ K.T; return p[:, :2] / p[:, 2:], Xc[:, 2]
p1, z1 = project(K, R1, t1, Xw); p2, z2 = project(K, R2, t2, Xw)
rays = np.c_[p1, np.ones(100)] @ np.linalg.inv(K).T                                # camera-1 rays (z = 1)
print("unprojection with true depth error:", np.abs(rays * z1[:, None] - Xw).max())

# 2. Eight-point algorithm (normalized) and the epipolar constraint.
def normalize(p):
    c = p.mean(0); s = np.sqrt(2) / np.linalg.norm(p - c, axis=1).mean()
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]]); return np.c_[p, np.ones(len(p))] @ T.T, T
def eight_point(pa, pb):
    a, Ta = normalize(pa); b, Tb = normalize(pb)
    A = np.stack([np.kron(b[i], a[i]) for i in range(len(a))])                      # row: b^T F a = 0
    F = np.linalg.svd(A)[2][-1].reshape(3, 3); U, S, Vt = np.linalg.svd(F); F = U @ np.diag([S[0], S[1], 0]) @ Vt
    F = Tb.T @ F @ Ta; return F / np.linalg.norm(F)
noise = 0.5
F_est = eight_point(p1 + rng.normal(0, noise, p1.shape), p2 + rng.normal(0, noise, p2.shape))
E_true = np.array([[0, -t2[2], t2[1]], [t2[2], 0, -t2[0]], [-t2[1], t2[0], 0]]) @ R2
F_true = np.linalg.inv(K).T @ E_true @ np.linalg.inv(K); F_true /= np.linalg.norm(F_true)
def sampson(F, a, b):
    a, b = np.c_[a, np.ones(len(a))], np.c_[b, np.ones(len(b))]; Fa, Ftb = a @ F.T, b @ F
    return np.mean((np.sum(b * Fa, 1)) ** 2 / (Fa[:, 0] ** 2 + Fa[:, 1] ** 2 + Ftb[:, 0] ** 2 + Ftb[:, 1] ** 2))
print(f"8-point with 0.5 px noise: mean Sampson error on clean points {sampson(F_est, p1, p2):.3f} px^2 (true F: {sampson(F_true, p1, p2):.1e}); "
      f"rank {np.linalg.matrix_rank(F_est, tol=1e-8)}")

# 3. DLT triangulation, and depth error growing as Z^2 for stereo.
P1, P2 = K @ np.c_[R1, t1], K @ np.c_[R2, t2]
def triangulate(P1, P2, a, b):
    A = np.stack([a[0] * P1[2] - P1[0], a[1] * P1[2] - P1[1], b[0] * P2[2] - P2[0], b[1] * P2[2] - P2[1]])
    X = np.linalg.svd(A)[2][-1]; return X[:3] / X[3]
Xt = np.array([triangulate(P1, P2, a, b) for a, b in zip(p1 + rng.normal(0, 0.5, p1.shape), p2 + rng.normal(0, 0.5, p2.shape))])
print("DLT triangulation RMS error with 0.5 px noise:", np.sqrt(((Xt - Xw) ** 2).sum(1).mean()))
f, b, sd = 500.0, 0.3, 0.5
for Z in (5.0, 10.0, 20.0):
    d = f * b / Z
    observed_disparity = d + rng.normal(0, sd, 200_000)
    # Physical acceptance gate: denominator is bounded away from zero.
    accepted = observed_disparity >= .5
    Zs = f * b / observed_disparity[accepted]
    print("accepted stereo fraction", accepted.mean())
    print(f"stereo Z={Z:4.0f} m: depth std {Zs.std():.3f} m, predicted Z^2 sd/(f b) = {Z ** 2 * sd / (f * b):.3f} m")

# 4. Volume rendering: weights, constant density, gradient, and inverse-CDF sampling.
def render(sigma, rgb, t):
    delta = torch.diff(t, append=t[-1:] + 1e10)
    alpha = 1 - torch.exp(-sigma * delta); T = torch.cumprod(torch.cat([torch.ones(1), 1 - alpha[:-1] + 1e-10]), 0)
    w = T * alpha; return (w[:, None] * rgb).sum(0), w
t = torch.linspace(2, 6, 64, dtype=torch.float64)
sig = torch.full((64,), 0.5, dtype=torch.float64)
_, w = render(sig, torch.ones(64, 3, dtype=torch.float64), t)
print(f"constant density 0.5 over [2,6]: opacity sum(w) = {w[:-1].sum().item():.6f}, analytic 1 - exp(-0.5*4) = {1 - math.exp(-2):.6f}")
sig_g = torch.rand(64, dtype=torch.float64).requires_grad_(); rgb_g = torch.rand(64, 3, dtype=torch.float64)
print("gradcheck of the renderer w.r.t. density:", torch.autograd.gradcheck(lambda s: render(s, rgb_g, t)[0], (sig_g,)))
def sample_pdf(bins, weights, n, generator=None):
    draw = torch.rand(n, dtype=bins.dtype, device=bins.device, generator=generator)
    selected = weights > 0
    if not selected.any():
        return bins[0] + draw * (bins[-1] - bins[0])
    cdf = torch.cat((bins.new_zeros(1), torch.cumsum(weights[selected], 0)))
    cdf = cdf / cdf[-1]
    index = torch.searchsorted(cdf, draw, right=True) - 1
    fraction = (draw - cdf[index]) / (cdf[index + 1] - cdf[index])
    return bins[:-1][selected][index] + fraction * bins.diff()[selected][index]

edges = torch.linspace(0, 1, 11, dtype=torch.float64); wts = torch.tensor([1, 1, 1, 1, 20, 20, 1, 1, 1, 1], dtype=torch.float64)
s = sample_pdf(edges, wts, 200_000)
print("inverse-CDF sampling, fraction in [0.4, 0.6]:", round(((s >= 0.4) & (s < 0.6)).double().mean().item(), 4), "expected", round(40 / 48, 4))

# 5. Projected Gaussian covariance: EWA linearization vs Monte Carlo projection.
q = rng.normal(size=4); q /= np.linalg.norm(q); a_, b_, c_, d_ = q
Rg = np.array([[1 - 2 * (c_ ** 2 + d_ ** 2), 2 * (b_ * c_ - a_ * d_), 2 * (b_ * d_ + a_ * c_)],
               [2 * (b_ * c_ + a_ * d_), 1 - 2 * (b_ ** 2 + d_ ** 2), 2 * (c_ * d_ - a_ * b_)],
               [2 * (b_ * d_ - a_ * c_), 2 * (c_ * d_ + a_ * b_), 1 - 2 * (b_ ** 2 + c_ ** 2)]])
Sg = np.diag([0.10, 0.03, 0.01]); Sigma = Rg @ Sg @ Sg.T @ Rg.T
for depth in (3.0, 1.0, .3):
    mu = np.array([.4, -.2, depth])
    proposed = rng.multivariate_normal(mu, Sigma, 400_000)
    for depth_floor in (.25, .5):
        pts = proposed[proposed[:, 2] >= depth_floor]
        if len(pts) < 1000:
            print("too few accepted points for this cutoff", depth, depth_floor)
            continue
        # The gate changes the law: use its conditional input mean/covariance.
        x, y, z = pts.mean(axis=0)
        J = np.array([[500/z, 0, -500*x/z**2], [0, 500/z, -500*y/z**2]])
        local_covariance = J @ np.cov(pts.T) @ J.T
        proj = 500 * pts[:, :2] / pts[:, 2:]
        projected_covariance = np.cov(proj.T)
        relative = np.linalg.norm(local_covariance-projected_covariance) / np.linalg.norm(projected_covariance)
        print(f"depth {depth}, floor {depth_floor}: accepted {len(pts)/len(proposed):.4f}, "
              f"local/finite projected covariance discrepancy {relative:.3f}")

# 6. Fit the same synthetic frequencies with raw coordinates or Fourier features.
device = "cuda" if torch.cuda.is_available() else "cpu"
height, width, steps = (128, 256, 2000) if device == "cuda" else (32, 64, 700)
axis = torch.linspace(0, 1, height, device=device)
yy, xx = torch.meshgrid(axis, axis, indexing="ij")
image = 0.5 + 0.5 * torch.sin(40 * xx) * torch.cos(30 * yy) * (xx + yy > 0.8)
coordinates = torch.stack((xx, yy), dim=-1).reshape(-1, 2)

def fourier_features(points, octaves=8):
    frequencies = math.pi * 2.0 ** torch.arange(octaves, device=points.device)
    phase = points[..., None] * frequencies
    return torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(1)

for name, inputs in (("raw coordinates", coordinates),
                     ("Fourier features L=8", fourier_features(coordinates))):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(inputs.shape[1], width), torch.nn.ReLU(),
                                torch.nn.Linear(width, width), torch.nn.ReLU(),
                                torch.nn.Linear(width, 1)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(steps):
        optimizer.zero_grad()
        loss = (model(inputs)[:, 0] - image.flatten()).square().mean()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final_mse = (model(inputs)[:, 0] - image.flatten()).square().mean().item()
    assert math.isfinite(final_mse) and final_mse > 0
    print(f"{device}, {height}x{height}, {steps} steps, {name}: training PSNR "
          f"{10 * math.log10(1 / final_mse):.1f} dB")

```

The projection, rendering and geometry checks run on CPU. The final image-fitting exercise uses a smaller image, network and step count when CUDA is unavailable. Within each device run, both networks fit the same pixels for the same number of optimizer steps.

**Measured results.** Unprojecting pixels with their true depths recovered the world points to $9\times10^{-16}$. The normalized eight-point algorithm on correspondences with 0.5-pixel noise produced a rank-2 fundamental matrix whose mean Sampson error on the noise-free correspondences was 0.031 px², against $10^{-27}$ for the true matrix. DLT triangulation with the same noise gave an RMS 3D error of 5.2 cm for points 4 to 8 m away. Stereo comparisons now condition on an explicit accepted disparity of at least 0.5 pixels. Without a positive lower bound, an untruncated Gaussian disparity denominator has mass arbitrarily near zero and the reciprocal depth has no finite population second moment. A benign seeded sample would not repair that model. The first-order prediction $Z^2\sigma_d/(fb)$ remains a local approximation for the accepted small-noise cases; the program reports their finite sample dispersions and acceptance fractions. For constant density 0.5 over $[2,6]$, the rendering weights summed to 0.864665, equal to $1-e^{-2}$. The renderer passed `gradcheck`. Inverse-CDF sampling put 83.35% of samples in the two heavy bins, against the expected 83.33%. Projection comparisons likewise enforce a strictly positive depth floor and recompute the accepted input mean and covariance before linearizing. This makes the compared projected moments finite and shows cutoff sensitivity near the camera. Merely requiring positive depth without a gap from zero would not suffice. The printed discrepancy measures a local approximation for that conditional law, not equality of exact Gaussian image-plane moments. On the 32×32 CPU exercise, the raw-coordinate network reached 13.8 dB and the Fourier-feature network reached 37.4 dB after 700 steps. These are training PSNR values on the observed synthetic pixels. Evaluating interpolation or antialiasing would require additional held-out pixels or scales.

## Interview questions with model answers

**"Write the projection of a world point to pixels."** $\lambda\tilde p=K[R\mid t]\tilde X$. Transform to camera coordinates, divide by depth, and apply the focal lengths and principal point. State which convention (camera-to-world or world-to-camera, and axis directions) you use.

**"Derive the epipolar constraint."** $X_2=RX_1+t$, so $X_2$, $t$, and $RX_1$ are coplanar, and $`X_2^\top[t]_\times RX_1=0`$. In normalized coordinates this is $x_2^\top Ex_1=0$ with $`E=[t]_\times R`$, and in pixels it uses $F=K^{-\top}EK^{-1}$.

**"How does stereo depth error scale with distance?"** $\sigma_Z\approx Z^2\sigma_d/(fb)$, quadratically. Wider baselines and longer focal lengths reduce it.

**"Derive NeRF's rendering weights."** Absorption gives $T'=-\sigma T$, so transmittance is exponential in the integrated density. For piecewise-constant density, the termination probability in interval $i$ is $T_i(1-e^{-\sigma_i\delta_i})$, and colour is the weight-averaged sample colour.

**"Why positional encoding?"** MLPs have a spectral bias toward low frequencies. Fourier features of the inputs make high-frequency functions easy to represent and learn.

**"How does Gaussian splatting render, and why is it fast?"** Each 3D Gaussian is projected to a 2D Gaussian with $JW\Sigma W^\top J^\top$. Gaussians are binned to tiles, sorted by depth with one radix sort, and alpha-composited front to back per pixel in shared memory. There is no per-sample network evaluation, and work is proportional to Gaussian–tile overlaps.

**"NeRF or Gaussian splatting for a robot's real-time map?"** Gaussian splatting renders in real time and is explicit, so it is editable and easy to update incrementally. It needs more memory and has less clean geometry. NeRF variants with hash grids are compact and give smooth fields. For collision checking, an SDF or occupancy representation is often needed in addition.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. 3D vision questions for robotics and autonomous-driving roles combine projective geometry with the numerical choices that make learning in 3D work.

**Q1 (math). "A camera has a horizontal field of view of 90 degrees and images 1,920 pixels wide. What is its focal length in pixels, and where does a point 10 m ahead and 2 m to the right project?"** For a pinhole camera, half the image width subtends half the field of view: $\tan(\mathrm{FOV}/2)=(W/2)/f_x$, so $f_x=960/\tan45^\circ=960$ pixels. With the principal point at the image centre $c_x=960$, a point at camera coordinates $(X,Y,Z)=(2,0,10)$ m projects to $u=f_xX/Z+c_x=960\times0.2+960=1152$. In matrix form, $\lambda(u,v,1)^\top=K\thinspace[R\mid t]\thinspace(X_w^\top,1)^\top$, with intrinsics $K$ and extrinsics $R,t$. The projection divides by depth, so a fixed pixel error corresponds to a lateral error proportional to $Z/f$: one pixel at 10 m is about 1 cm, at 100 m about 10 cm. Lens distortion (radial and tangential) must be removed before applying the pinhole model, which is part of calibration.

**Q2 (math). "How many degrees of freedom does the essential matrix have, and why normalize coordinates in the eight-point algorithm?"** The essential matrix $`E=[t]_\times R`$ relates normalized image points of two calibrated views by $x'^\top Ex=0$. It is determined by a rotation (3 degrees of freedom) and a translation direction (2, since scale cannot be recovered from images alone), so it has 5 degrees of freedom, and it satisfies the constraint that its two non-zero singular values are equal. The eight-point algorithm stacks one linear equation per correspondence in the nine entries of $E$ (or of the fundamental matrix $F$ for uncalibrated cameras) and solves by SVD, then enforces the rank-two constraint. With raw pixel coordinates of order 1,000, the entries of the design matrix range from about one to $10^6$, which makes the problem badly conditioned; In the laboratory, the ratio of the largest to the eighth singular value of the design matrix is $3.8\times10^6$ in pixel coordinates and $93$ after normalization. Hartley (1997) showed that translating and scaling points so they have zero mean and average distance $\sqrt2$ from the origin makes the linear algorithm accurate. Minimal five-point solvers inside RANSAC are the standard robust approach with outliers.

**Q3 (depth). "Why is bundle adjustment tractable despite having millions of variables?"** Bundle adjustment jointly optimizes camera poses and 3D point positions to minimize reprojection error, a nonlinear least-squares problem solved with Gauss–Newton or Levenberg–Marquardt, each iteration solving the normal equations $J^\top J\delta=-J^\top r$. The key structure is sparsity: each residual involves one camera and one point, so $J^\top J$ has a block structure in which the point–point block is block-diagonal ($3\times3$ blocks). Eliminating the points with the Schur complement leaves a reduced system in the camera parameters only, whose size is the number of cameras times six, solved by sparse Cholesky or preconditioned conjugate gradients; the points are then recovered by back-substitution. Robust loss functions (Huber, Cauchy) reduce the influence of mismatched correspondences. This structure is why structure-from-motion scales to thousands of images and why SLAM systems use sliding windows or keyframes to bound the problem.

**Q4 (depth). "Which rotation representation should a neural network regress?"** Euler angles have singularities (gimbal lock) and discontinuities at the wrap-around; quaternions are smooth locally but double-cover rotations ($q$ and $-q$ are the same rotation), so the target is discontinuous as a function of the rotation, and a network must handle the sign ambiguity. Zhou et al. (2019) proved that any representation of 3D rotations in four or fewer real dimensions is discontinuous, and proposed a continuous 6D representation: regress two 3-vectors and orthonormalize them by Gram–Schmidt to form the first two columns of the rotation matrix, with the third column their cross product. It gave lower errors than quaternions or Euler angles in their experiments. Alternatives are regressing a $3\times3$ matrix and projecting onto the rotation group by SVD (the closest rotation in Frobenius norm), and probabilistic outputs over rotations for symmetric objects. Losses should be geodesic, such as the angle of $R_{\text{pred}}^\top R_{\text{true}}$, not differences of parameters.

**Q5 (math). "Show that NeRF's rendering weights along a ray sum to at most one."** Along a ray sampled at points $i=1,\dots,N$ with densities $\sigma_i$ and spacings $\delta_i$, each segment has opacity $\alpha_i=1-e^{-\sigma_i\delta_i}$ and the transmittance up to it is $T_i=\prod_{j< i}(1-\alpha_j)$. The weight of sample $i$ is $w_i=T_i\alpha_i=T_i-T_{i+1}$, since $T_{i+1}=T_i(1-\alpha_i)$. The sum telescopes: $\sum_iw_i=T_1-T_{N+1}=1-T_{N+1}\le1$, where $T_{N+1}$ is the probability that the ray passes through the whole volume, which is assigned to the background. The weights therefore form a probability distribution over where the ray terminates (plus the background), which is also used for importance sampling in the hierarchical sampling step and for computing expected depth as $\sum_iw_it_i$. The laboratory checks the telescoping identity.

**Q6 (math). "Why do monocular depth networks use a scale-invariant loss?"** From a single image, absolute scale is ambiguous: a scene and a model of it scaled by two produce the same image under a correspondingly scaled camera, and in practice scale is inferred only from learned priors about object sizes. Eigen et al. (2014) proposed a loss on log-depth differences $d_i=\log\hat z_i-\log z_i$: $\frac1n\sum_id_i^2-\frac{\lambda}{n^2}(\sum_id_i)^2$. With $\lambda=1$ it is the variance of $d$, invariant to multiplying all predicted depths by a constant, so it measures relative structure only; $\lambda=0.5$ is a compromise that partly penalizes the global scale. Models trained across datasets with different cameras often predict relative or affine-invariant depth, and the scale (and shift) is recovered at deployment from another sensor, known camera height, or metric-depth fine-tuning. The laboratory confirms the invariance.

**Q7 (math). "Why does PointNet use max pooling, and what can it not represent?"** A point cloud is an unordered set, so a network over it should be permutation-invariant. PointNet applies the same MLP to every point and aggregates with a symmetric function, max pooling over points, giving $f(\lbrace x_i\rbrace)=\gamma(\max_ih(x_i))$, which is invariant to the order of points; Qi et al. (2017) showed such functions can approximate any continuous set function. Max pooling selects, for each feature dimension, a single critical point, which makes the representation robust to missing points but means local structure is captured only through what $h$ sees of each point in isolation: PointNet cannot model interactions between nearby points except through the global feature. PointNet++ applies PointNet hierarchically within local neighbourhoods, and later point-cloud networks use point convolutions, graph networks over neighbourhoods (Chapter 49), or point Transformers. For autonomous driving, voxel and pillar grids (with sparse convolutions) are often preferred for efficiency.

**Q8 (math). "Derive the closed-form step of checkerboard calibration."** A planar target at $Z=0$ projects by the homography $H\simeq K[r_1\ r_2\ t]$, estimated from corner correspondences by the normalised DLT. Orthonormality of $r_1=K^{-1}h_1$ and $r_2=K^{-1}h_2$ (up to a common scale) gives two equations linear in the symmetric matrix $\omega=K^{-\top}K^{-1}$: $h_1^\top\omega h_2=0$ and $h_1^\top\omega h_1=h_2^\top\omega h_2$. With five intrinsic unknowns (six entries up to scale), three views in general position suffice; solve the stacked system by SVD, factor $\omega$ by Cholesky to get $K^{-1}$, then recover each view's pose and refine everything, with distortion, by minimising reprojection error. Views parallel to the image plane are degenerate for the focal length. The laboratory recovered $(820,790,330,250)$ exactly from noise-free data and within about 4 pixels with 0.3-pixel noise before refinement.

**Q9 (debugging). "Triangulation results got worse after a refactor that changed the units of one camera's projection matrix. Geometry is unchanged. Why?"** DLT minimises the norm of a stacked linear residual, an algebraic error whose weighting depends on the scale of each projection matrix and on the point's depth in each camera. Multiplying one $P_k$ by a constant multiplies that camera's rows, so the least-squares solution favours it, and the estimate is no longer the maximum-likelihood point. In the laboratory, scaling one matrix by 1000 raised the mean squared reprojection error from about 0.24 to 0.475 pixels². Normalise the matrices (or the image coordinates), and refine with Gauss–Newton on the reprojection error, which is invariant to such scaling and restored 0.237.

**Q10 (math). "Why can't you plug an SDF into a NeRF by making density a bump around the zero level set?"** The rendering weight is transmittance times density, and transmittance falls monotonically along the ray, so a density symmetric about the surface produces a weight that peaks in front of it; the bias is largest for oblique rays, where the SDF changes slowly along the ray. NeuS defines the opaque density $\rho=\max(-\frac{d}{dt}\log\Phi_s(f(t)),0)$, which makes the transmittance $\Phi_s(f(t))/\Phi_s(f(t_n))$ and the weight proportional to $\vert f'\vert\Phi_s'(f)$, peaked exactly at $f=0$ for a plane. In the laboratory, the naive weight peaked at $t=1.738$ for an oblique crossing at $t=2$; the NeuS weight peaked at 2.000.

**Q11 (depth). "Users see shimmering and thin artefacts when they zoom into a Gaussian-splat scene. Explain and fix."** Training views bound the frequencies the scene was observed at, but nothing bounds how thin an optimised Gaussian can become, and the 2D dilation used at render time does not match the pixel footprint at new scales; zooming in exposes sub-pixel structures as aliasing. Mip-Splatting convolves each Gaussian with a 3D filter whose size is set by the highest sampling rate among the training views (covariance $\Sigma+s^2I$, opacity scaled by $\sqrt{\det\Sigma/\det(\Sigma+s^2I)}$ to preserve its integral) and replaces dilation with a 2D filter approximating the pixel's box. For distorted or rolling-shutter cameras, replace EWA's linearisation with the unscented transform, which in the laboratory cut the projected-mean error of a large nearby Gaussian from 3.28 to 0.08 pixels.

**Q12 (depth). "A monocular metric-depth model works on the phone it was trained on but is off by a constant factor on a new camera. Why?"** The image of a scene is unchanged when focal length and depth are scaled together, so a model that predicts metric depth from appearance alone has learned the focal lengths of its training cameras. A wider or narrower lens produces a systematic scale error. Provide intrinsics as input, predict in a canonical camera and rescale by $f/f_{\mathrm c}$, or estimate the focal length from the image; when only relative depth is needed, evaluate after an explicit scale-and-shift alignment.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: focal length from field of view, and projection.
fx = 960 / np.tan(np.radians(45)); u = fx * 2 / 10 + 960
print(f"Q1 fx = {fx:.1f} px, u = {u:.1f}; lateral size of one pixel at 10 m and 100 m: {10 / fx * 100:.2f} cm, {100 / fx * 100:.1f} cm")

# Q2: essential matrix from R, t satisfies the epipolar constraint and has equal non-zero singular values.
def rot(axis, ang):
    a = axis / np.linalg.norm(axis); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
R = rot(rng.standard_normal(3), 0.3); t = rng.standard_normal(3); tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]); E = tx @ R
P = rng.standard_normal((20, 3)) + [0, 0, 6]; x1 = P / P[:, 2:]; P2 = P @ R.T + t; x2 = P2 / P2[:, 2:]
print("Q2 max |x2^T E x1|:", np.abs(np.einsum('ni,ij,nj->n', x2, E, x1)).max(), " singular values:", np.round(np.linalg.svd(E, compute_uv=False), 4))
# Hartley normalization: compare sigma_1 / sigma_8 of the eight-point design matrix for pixel vs normalized coordinates.
def design(a, b): return np.einsum('ni,nj->nij', b, a).reshape(len(a), 9)
p1 = np.column_stack([x1[:, :2] * 1000 + 960, np.ones(20)]); p2 = np.column_stack([x2[:, :2] * 1000 + 960, np.ones(20)])
def normalize(p):
    c = p[:, :2].mean(0); s = np.sqrt(2) / np.linalg.norm(p[:, :2] - c, axis=1).mean(); return np.column_stack([(p[:, :2] - c) * s, np.ones(len(p))])
for name, (a, b) in (("pixels", (p1, p2)), ("normalized", (normalize(p1), normalize(p2)))):
    sv = np.linalg.svd(design(a, b), compute_uv=False); print(f"Q2 {name:10s}: sigma_1 / sigma_8 = {sv[0] / sv[7]:.1e}")
# Q4: Gram-Schmidt 6D representation yields a proper rotation; q and -q give the same rotation.
v = rng.standard_normal(6); a1 = v[:3] / np.linalg.norm(v[:3]); b2 = v[3:] - (a1 @ v[3:]) * a1; a2 = b2 / np.linalg.norm(b2); Rm = np.column_stack([a1, a2, np.cross(a1, a2)])
print("Q4 6D -> R: orthogonality error", np.abs(Rm.T @ Rm - np.eye(3)).max(), " det", round(np.linalg.det(Rm), 6))
def q2R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
q = rng.standard_normal(4); print("Q4 q and -q give the same matrix:", np.allclose(q2R(q), q2R(-q)))

# Q5: NeRF weights telescope to 1 - T_{N+1}.
sig = rng.uniform(0, 3, 64); dl = np.full(64, 0.05); alpha = 1 - np.exp(-sig * dl); T = np.concatenate([[1.0], np.cumprod(1 - alpha)])
w = T[:-1] * alpha; print("Q5 sum of weights:", round(w.sum(), 6), " 1 - T_{N+1}:", round(1 - T[-1], 6))

# Q6: scale-invariant loss with lambda = 1 is unchanged by scaling predictions.
z = rng.uniform(1, 20, 1000); zh = z * np.exp(0.1 * rng.standard_normal(1000))
si = lambda zh, z, lam=1.0: np.mean((np.log(zh) - np.log(z)) ** 2) - lam * np.mean(np.log(zh) - np.log(z)) ** 2
print("Q6 scale-invariant loss, prediction x1 vs x3:", round(si(zh, z), 6), round(si(3 * zh, z), 6))

# Q7: PointNet-style max pooling is permutation-invariant.
W1 = rng.standard_normal((3, 16)); pts = rng.standard_normal((100, 3)); f = lambda p: np.maximum(p @ W1, 0).max(0)
print("Q7 permutation changes the global feature:", not np.allclose(f(pts), f(pts[rng.permutation(100)])))
```

## Exercises

**Exercise 51.1.** A stereo rig has $f=1000$ px and $b=0.5$ m, and its disparity noise is 0.25 px. Estimate the depth error at 40 m.

*Solution.* $\sigma_Z\approx40^2\cdot0.25/(1000\cdot0.5)=0.8$ m.

**Exercise 51.2.** Show that the NeRF weights sum to $1-T_{N+1}$.

*Solution.* $w_i=T_i-T_{i+1}$, since $T_{i+1}=T_i(1-\alpha_i)$. The sum telescopes to $T_1-T_{N+1}=1-T_{N+1}$.

**Exercise 51.3.** Why must the eight-point algorithm normalize coordinates?

*Solution.* Pixel coordinates in the hundreds make the entries of the design matrix differ by many orders of magnitude (products like $u_1u_2\sim10^5$ next to 1), so the linear system is badly conditioned and the SVD solution is dominated by noise. Normalizing to unit scale balances them (Hartley, 1997).

**Exercise 51.4.** Why is the covariance of a Gaussian splat parameterized as $RSS^\top R^\top$?

*Solution.* Gradient steps on a raw covariance matrix can make it indefinite. The rotation-scale factorization stays positive semidefinite for any parameter values, and it is interpretable as orientation and axis lengths.

**Exercise 51.5.** With $K=\mathrm{diag}(800,800,1)$ (principal point at the origin) and $R=I$, where is the vanishing point of the direction $(1,0,1)$?

*Solution.* $KRd=(800,0,1)$, so the vanishing point is at pixel $(800,0)$: 45 degrees to the right of the axis lies one focal length from the principal point.

**Exercise 51.6.** How many views of a planar target are needed by Zhang's closed form if skew is free, and if skew is fixed to zero?

*Solution.* Each view gives two linear constraints on the six entries of $\omega$ up to scale, five unknowns with skew. Three views are needed; with zero skew (one more linear constraint on $\omega$) two views suffice.

**Exercise 51.7.** For an integrated positional encoding with spread $\sigma$ along one axis, at what frequency is a feature attenuated by half?

*Solution.* $e^{-\omega^2\sigma^2/2}=1/2$ gives $\omega=\sqrt{2\ln2}/\sigma\approx1.18/\sigma$.

**Exercise 51.8.** An isotropic Gaussian with variance $v$ per axis is smoothed by a 3D filter of variance $s^2$. By what factor is its opacity multiplied?

*Solution.* $\sqrt{\det(vI)/\det((v+s^2)I)}=\big(v/(v+s^2)\big)^{3/2}$.

**Exercise 51.9.** A coarse renderer gives a ray three termination weights $(0.1,0.2,0.3)$ at depths $(2,4,8)$ metres. What does its depth map report if it uses the unnormalized moment, the mean given termination, or an unconditional mean with a background plane at 12 metres?

*Solution.* The terminating mass is $0.6$. The unnormalized moment is $0.1\cdot2+0.2\cdot4+0.3\cdot8=3.4$ m. Conditional on termination, the expected depth is $3.4/0.6=5.67$ m. With a background at 12 m, the surviving mass is $0.4$, so the unconditional mean is $3.4+0.4\cdot12=8.2$ m. The 5.67 m mean can lie between objects. A depth study should say which statistic it uses and report how it handles rays with no terminating mass.

## Fundamentals and follow-up

### Perspective projection

**Fundamentals.** With camera focal length $f=100$ pixels and zero principal-point offset, an object coordinate $(X,Z)=(2,10)$ maps to horizontal pixel coordinate $u=fX/Z$. Find $u$.

**Follow-up.** Find a different positive-depth point with the same $u$. Explain what additional observation can break the ambiguity and when it fails.

### Worked solutions

**Fundamentals.** The image coordinate is $100\cdot2/10=20$ pixels. The ratio uses coordinates measured in the same length units.

**Follow-up.** The point $(4,20)$ has the same $X/Z$ and also gives 20 pixels. A second calibrated camera with a different center supplies another viewing ray. In ideal geometry their intersection locates the point. Baseline-free pure rotation gives rays from the same center, so it cannot resolve depth from this correspondence alone.

## Further reading

Hartley and Zisserman, *Multiple View Geometry in Computer Vision* (2004). Szeliski, *Computer Vision: Algorithms and Applications* (2nd ed., 2022). Hartley, "In defense of the eight-point algorithm" (TPAMI 1997). Triggs et al., "Bundle adjustment — a modern synthesis" (1999). Schönberger and Frahm, "Structure-from-motion revisited" (COLMAP, CVPR 2016). Mildenhall et al., "NeRF" (ECCV 2020). Tancik et al., "Fourier features let networks learn high frequency functions" (NeurIPS 2020). Barron et al., "Mip-NeRF" (ICCV 2021) and "Mip-NeRF 360" (CVPR 2022). Müller et al., "Instant neural graphics primitives" (SIGGRAPH 2022). Wang et al., "NeuS" (NeurIPS 2021). Kerbl et al., "3D Gaussian splatting for real-time radiance field rendering" (SIGGRAPH 2023). Zwicker et al., "EWA splatting" (2001). Yu et al., "Mip-Splatting" (CVPR 2024). Philion and Fidler, "Lift, splat, shoot" (ECCV 2020). Park et al., "DeepSDF" (CVPR 2019). Zhang, "A flexible new technique for camera calibration" (2000). Hartley and Sturm, "Triangulation" (1997). Hirschmüller, "Stereo processing by semiglobal matching and mutual information" (2008). Lipson et al., RAFT-Stereo ([arXiv:2109.07547](https://arxiv.org/abs/2109.07547)); Wen et al., FoundationStereo ([arXiv:2501.09898](https://arxiv.org/abs/2501.09898)). Ranftl et al., MiDaS ([arXiv:1907.01341](https://arxiv.org/abs/1907.01341)); Yang et al., Depth Anything V2 ([arXiv:2406.09414](https://arxiv.org/abs/2406.09414)); Bochkovskii et al., Depth Pro ([arXiv:2410.02073](https://arxiv.org/abs/2410.02073)); Wang et al., MoGe ([arXiv:2410.19115](https://arxiv.org/abs/2410.19115)). Gropp et al., IGR ([arXiv:2002.10099](https://arxiv.org/abs/2002.10099)); Yariv et al., VolSDF ([arXiv:2106.12052](https://arxiv.org/abs/2106.12052)). Barron et al., Zip-NeRF ([arXiv:2304.06706](https://arxiv.org/abs/2304.06706)). Tagliasacchi and Mildenhall, "Volume rendering digest" ([arXiv:2209.02417](https://arxiv.org/abs/2209.02417)). Julier and Uhlmann, "Unscented filtering and nonlinear estimation" (2004). Wu et al., 3DGUT ([arXiv:2412.12507](https://arxiv.org/abs/2412.12507)); Moenne-Loccoz et al., 3D Gaussian ray tracing ([arXiv:2407.07090](https://arxiv.org/abs/2407.07090)); Mai et al., EVER ([arXiv:2410.01804](https://arxiv.org/abs/2410.01804)). Kheradmand et al., 3DGS as MCMC ([arXiv:2404.09591](https://arxiv.org/abs/2404.09591)); Huang et al., 2DGS ([arXiv:2403.17888](https://arxiv.org/abs/2403.17888)). Wang et al., DUSt3R ([arXiv:2312.14132](https://arxiv.org/abs/2312.14132)); Leroy et al., MASt3R ([arXiv:2406.09756](https://arxiv.org/abs/2406.09756)); Wang et al., VGGT ([arXiv:2503.11651](https://arxiv.org/abs/2503.11651)); Wang et al., $\pi^3$ ([arXiv:2507.13347](https://arxiv.org/abs/2507.13347)); Wang et al., CUT3R ([arXiv:2501.12387](https://arxiv.org/abs/2501.12387)). Pan et al., GLOMAP ([arXiv:2407.20219](https://arxiv.org/abs/2407.20219)). Umeyama, "Least-squares estimation of transformation parameters between two point patterns" (1991). The linear-algebra background (SVD and Schur complements) is in Chapter 1, and optimization (Levenberg–Marquardt) in Chapter 5.
