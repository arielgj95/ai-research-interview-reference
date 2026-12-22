# 3D vision and neural rendering: cameras, geometry, NeRF, and Gaussian splatting

Take a photo of a toy car held close to the lens, and it can look the same as a photo of a real car far away. One photo tells us the direction in which we see a point, but not how far away the point is. If we step to the side and take a second photo, the toy moves a lot in the picture and the real car hardly moves. The second position gives us the distance.

This chapter builds on that observation. We first write down exactly how a camera turns a 3D point into a pixel. Then we use two or more cameras to go back from pixels to 3D points. After that we look at the ways to store a 3D scene, and at lidar, a sensor that measures distance directly. Last come the two methods that learn a scene from photos and draw it from new positions: neural radiance fields and Gaussian splatting.

We assume vectors, matrices and the singular value decomposition (Chapter 1), probability densities (Chapter 3), gradient descent and Gauss–Newton steps (Chapter 5), and the detection ideas of Chapter 50. Everything about cameras starts from zero here. Tracking a moving sensor over time (state estimation and SLAM) is in Chapter 155.

## Camera geometry

### From a 3D point to a pixel

We need two coordinate frames. The **world frame** is fixed to the scene. The **camera frame** moves with the camera: its origin is the camera centre, its first axis points right, its second axis points down, and its third axis points forward, into the scene.

Write a point in world coordinates as $X_w$ and the same point in camera coordinates as $X_c$. Both are vectors of three numbers in metres. A rotation matrix $R$ of size $3\times3$ and a translation $t$ of three numbers connect them:

```math
X_c=RX_w+t.
```

Together $R$ and $t$ are the **extrinsic parameters**, or the **pose**. They say where the camera is.

Now name the camera coordinates $X_c=(x,y,z)^\top$. The number $z$ is the **depth**, the distance measured along the forward axis. An ideal **pinhole camera** sees the point along the straight line from the camera centre through the point. Place an imaginary plane at depth 1. The line meets that plane where the depth has been scaled from $z$ to 1, so all coordinates are divided by $z$:

```math
\Big(\frac xz,\ \frac yz,\ 1\Big).
```

The pair $(x/z,\thinspace y/z)$ is called the **normalized image coordinates**. This division is why distant things look small. A pole 2 m high at depth 10 m has normalized height 0.2, and at depth 20 m it has 0.1.

A pixel position is a scaled and shifted copy of the normalized coordinates:

```math
u=f_x\frac xz+c_x,\qquad v=f_y\frac yz+c_y.
```

Here $u$ is the column and $v$ the row. The numbers $f_x$ and $f_y$ are the **focal lengths in pixels**. The point $(c_x,c_y)$ is the **principal point**, the pixel straight ahead of the camera. These four numbers are the **intrinsic parameters**. They describe the camera itself, wherever it stands.

**Worked example.** Let $f_x=f_y=400$ and $(c_x,c_y)=(320,240)$. The point $(1,-0.5,4)$ in camera coordinates has normalized coordinates $(0.25,-0.125)$. Its pixel is $u=400\cdot0.25+320=420$ and $v=400\cdot(-0.125)+240=190$. The point $(2,-1,8)$, twice as far on the same line, gives the same pixel.

### The same thing as one matrix product

Division makes the map from points to pixels nonlinear. There is a standard trick to postpone the division. Add a third number to the pixel and write $\tilde p=(u,v,1)^\top$. Agree that a vector and any nonzero multiple of it mean the same pixel, which we read off by dividing by the last entry. So $(840,380,2)$ means pixel $(420,190)$. These are **homogeneous coordinates**.

Collect the intrinsic parameters in a matrix:

```math
K=\begin{bmatrix}
f_x&s&c_x\\
0&f_y&c_y\\
0&0&1
\end{bmatrix}.
```

The extra number $s$ is the **skew**. It is nonzero only if the pixel axes are not at a right angle, and for modern sensors it is set to zero. Multiply $K$ by $X_c$ with $s=0$:

```math
KX_c=\begin{bmatrix}f_xx+c_xz\\f_yy+c_yz\\z\end{bmatrix}
=z\begin{bmatrix}u\\v\\1\end{bmatrix}=z\tilde p.
```

The result is the pixel multiplied by the depth. Divide by the last entry and we have the pixel.

The pose fits into the same scheme. Append a 1 to the world point, $\tilde X=(X,Y,Z,1)^\top$. Let $[R\mid t]$ be the $3\times4$ matrix whose fourth column is $t$. Then $[R\mid t]\tilde X=RX_w+t$, and

```math
z\tilde p=P\tilde X,\qquad P=K[R\mid t].
```

The $3\times4$ matrix $P$ is the **projection matrix**. It contains the whole camera.

### What are the units of the intrinsic matrix?

Interviewers ask this because it shows whether $K$ is understood or only remembered. All of $f_x,f_y,c_x,c_y,s$ are in **pixels**. The last row has no unit. The normalized coordinates are metres divided by metres, so they have no unit either, and pixels times a pure number gives pixels.

The physical focal length in millimetres becomes pixels when we divide by the width of one pixel on the sensor. A 4 mm lens on a sensor with pixels 0.004 mm wide gives $f_x=4/0.004=1000$ pixels. This has practical consequences. If you resize the image to half its size, $f_x,f_y,c_x$ and $c_y$ are all halved. If you crop 100 columns from the left, $c_x$ falls by 100 and $f_x$ does not change. Forgetting this after resizing is a frequent bug. (If your convention puts integer coordinates at pixel centres, resizing also shifts $c_x$ and $c_y$ by a fraction of a pixel.)

The focal length also fixes the **field of view**. Half the image width $W$ is seen at normalized coordinate $W/(2f_x)$, so the horizontal angle is $2\arctan(W/(2f_x))$. For $W=640$ and $f_x=400$ it is $2\arctan(0.8)\approx77.3^\circ$. A longer focal length means a narrower view.

### From a pixel back to a ray

Now go the other way. Given a pixel, which 3D points could have produced it? Undo $K$ first: $K^{-1}\tilde p$ is the vector $(x/z,\thinspace y/z,\thinspace 1)$, with $z$ unknown. Every positive multiple of it lands on the same pixel. So a pixel corresponds to a **ray**, not to a point.

To describe the ray in world coordinates we need its start and its direction. It starts at the camera centre, which has $X_c=0$. Solve $RX_w+t=0$. The inverse of a rotation is its transpose, so the centre is

```math
o=-R^\top t.
```

The direction is turned back into the world frame by $R^\top$. A translation moves the start of an arrow but does not change its direction, so $t$ plays no part. The ray is

```math
X_w(\lambda)=o+\lambda R^\top K^{-1}\tilde p,\qquad\lambda>0.
```

**Worked example.** Use the camera of the earlier example. It is not rotated, and its centre is at $(1,0,0)$ metres. Take pixel $(420,190)$. Subtract the principal point and divide by the focal length: the direction is $(100/400,\thinspace-50/400,\thinspace1)=(1/4,-1/8,1)$. The ray starts at $(1,0,0)$. At $\lambda=4$ it reaches the world point $(2,-1/2,4)$.

Check it by projecting back. Subtract the centre to get camera coordinates $(1,-1/2,4)$, which is the point that gave pixel $(420,190)$ before. Notice what $\lambda$ means. The third entry of the direction is 1, so $\lambda$ is the depth. It is not the distance to the camera, which is $4\Vert(1/4,-1/8,1)\Vert_2=4.153$ m. Some datasets store depth and others store distance along the ray. Mixing them up bends flat walls.

### Read a pose before you use it

The most common error in 3D code is not a hard formula. It is a pose used in the wrong direction. Two conventions exist.

The **world-to-camera** pose is the one above, $X_c=RX_w+t$. The **camera-to-world** pose is its inverse: subtract $t$, then multiply by $R^\top$,

```math
X_w=R^\top X_c-R^\top t=R^\top X_c+o.
```

The translation of the camera-to-world pose is the camera centre. The translation of the world-to-camera pose is **not** the camera centre.

**Worked example.** A camera has world-to-camera rotation $90^\circ$ about the $z$ axis, so $R$ sends $(a,b,c)$ to $(-b,a,c)$. Its centre is $o=(1,2,0)$. Then $t=-Ro=-(-2,1,0)=(2,-1,0)$, which looks nothing like the centre. Take the world point $(3,1,4)$. Subtract the centre to get $(2,-1,4)$ and rotate to get $(1,2,4)$. The formula $RX_w+t=(-1,3,4)+(2,-1,0)=(1,2,4)$ agrees. With $f_x=f_y=400$ and principal point $(320,240)$ the pixel is $(420,440)$. If we had put the centre in place of $t$, the camera coordinates would have been $(0,5,4)$ and the pixel $(320,740)$, outside a normal image.

COLMAP, the usual tool for estimating poses from photos, stores the world-to-camera rotation and translation, with $z$ forward ([COLMAP output format](https://colmap.github.io/format.html#images-txt)). Many rendering codes store camera-to-world, and some let the camera look along $-z$ with $y$ up. Two quick tests catch most mistakes. The camera centre must map to zero. A point you know to be visible must have positive depth and land inside the image.

To go from camera 1 to camera 2, first return to the world and then apply the second pose. From $X_1=R_1X_w+t_1$ we have $X_w=R_1^\top(X_1-t_1)$, and therefore

```math
X_2=R_2X_w+t_2=\underbrace{R_2R_1^\top}_{R_{21}}X_1+\underbrace{t_2-R_2R_1^\top t_1}_{t_{21}}.
```

The matrix $R_{21}$ and the vector $t_{21}$ are the **relative pose**.

### Lens distortion

Real lenses are not pinholes. Straight lines near the edge of a wide-angle image look curved. The main effect is **radial distortion**: a point moves towards or away from the image centre, more so when it is far from the centre. The usual model acts on the normalized coordinates, before $K$ is applied. Write $r^2$ for the sum of their squares. Then both coordinates are multiplied by

```math
1+k_1r^2+k_2r^4.
```

The numbers $k_1$ and $k_2$ are found by calibration. A negative $k_1$ pulls points inwards, which gives **barrel distortion**. A positive one gives **pincushion distortion**. Two smaller **tangential** terms describe a lens that is not parallel to the sensor. Very wide fisheye lenses need a different model, which works with the angle of the ray (Chapter 155).

**Worked example.** Let $k_1=-0.2$, $k_2=0$ and $f_x=400$. A point at normalized position $(0.5,0)$ has $r^2=0.25$ and factor $0.95$. It moves to 0.475, which is 190 instead of 200 pixels from the centre. That is an error of 10 pixels. A point at $(0.1,0)$ has factor $0.998$ and moves by only 0.08 pixels. An uncorrected lens can look fine in the middle of the image and be useless at the edge.

Going back, called **undistortion**, asks for the ideal position when the distorted one is known. The equation has no convenient closed solution, so we iterate. Guess that the ideal position equals the distorted one, compute the factor there, divide, and repeat. For 0.475 the guesses are 0.475, 0.4974, 0.4997 and 0.5000. In practice an entire image is undistorted once with a precomputed table: for every pixel of the clean image, compute where it lies in the distorted image and read the colour there.

*Likely follow-up: "Do you undistort the image or the points?"* For a few feature points, undistort the points, because no image has to be resampled. For a network or a dense stereo method that expects a pinhole, undistort the image, and use the new intrinsic matrix afterwards.

## Two views of the same point

### The epipolar constraint

Two cameras see the same point. In the first image we have its pixel. Where can it be in the second image? The first pixel gives a ray. The second camera sees that ray as a line. So the match must lie on that line, called the **epipolar line**. A search over the whole image becomes a search along one line. The constraint also gives a test: a proposed match far from its line must be wrong.

Let us derive it. Use the relative pose $X_2=RX_1+t$, where $X_1$ and $X_2$ are the same point in the two camera frames. The vector $t$ is where camera 1's centre lies in frame 2. Three arrows matter, all written in frame 2:

The first is $X_2$, from camera 2 to the point. The second is $t$, from camera 2 to camera 1. The third is $RX_1=X_2-t$, from camera 1 to the point. They form a triangle, so they lie in one plane, the **epipolar plane**.

The cross product $t\times RX_1$ is at a right angle to that plane. $X_2$ lies in the plane, so their dot product is zero:

```math
X_2^\top(t\times RX_1)=0.
```

A cross product with a fixed vector is a linear map, so it can be written as a matrix:

```math
t\times v=[t]_\times v,\qquad
[t]_\times=\begin{bmatrix}0&-t_3&t_2\\t_3&0&-t_1\\-t_2&t_1&0\end{bmatrix}.
```

Define the **essential matrix** $`E=[t]_\times R`$. The condition is $X_2^\top EX_1=0$. Finally divide by the two depths. This changes nothing, because the right side is zero. With normalized coordinates $x_1=X_1/z_1$ and $x_2=X_2/z_2$, each a vector ending in 1, we get the **epipolar constraint**

```math
x_2^\top Ex_1=0.
```

The depths have vanished. The equation involves only what the two images show and the relative pose.

The vector $\ell_2=Ex_1=(a,b,c)$ contains the coefficients of the epipolar line: the match $(x,y)$ must satisfy $ax+by+c=0$.

**Worked example 1: a step to the side.** The second camera is 1 m to the right of the first and not rotated. Then $X_2=X_1-(1,0,0)$, so $t=(-1,0,0)$, and

```math
E=[t]_\times=\begin{bmatrix}0&0&0\\0&0&1\\0&-1&0\end{bmatrix}.
```

The point $X_1=(1,\thinspace0.5,\thinspace4)$ has $x_1=(0.25,0.125,1)$. Its line is $Ex_1=(0,\thinspace1,\thinspace-0.125)$, that is $y=0.125$. The line is horizontal, at the same height as in the first image. The true match is $(0,0.5,4)/4=(0,0.125,1)$, which is on the line. This is the ideal arrangement for stereo cameras.

**Worked example 2: a step forward.** Now the camera moves 1 m forward, so $t=(0,0,-1)$. The same steps give $Ex_1=(0.125,\thinspace-0.25,\thinspace0)$, the line $y=x/2$. It passes through the image centre, and so do the lines of all other points. The point is now at $(1,0.5,3)$ and appears at $(1/3,1/6)$, on the line and further from the centre. That is the familiar picture of points streaming outwards as we drive.

The common point of all epipolar lines is the **epipole**. It is the image of the other camera's centre.

### Essential and fundamental matrix

If the intrinsic matrices are unknown we have pixels only. Put $x=K^{-1}\tilde p$ into the constraint:

```math
\tilde p_2^\top F\tilde p_1=0,\qquad F=K_2^{-\top}EK_1^{-1}.
```

$F$ is the **fundamental matrix**. It does for raw pixels what $E$ does for normalized coordinates.

How many unknowns does each have? $E$ has three for the rotation and three for the translation. But multiplying $t$ by any nonzero number keeps the constraint true, so the length of $t$ cannot be found. That leaves **5**. Photos alone never tell whether we took one large step in a large room or one small step in a doll's house. $F$ has nine entries, minus one for the free scale, minus one because $\det F=0$. That leaves **7**.

The determinant is zero because $`[t]_\times t=0`$: every matrix of this form has rank 2. A valid $E$ also has two equal nonzero singular values.

Once $E$ is known, its singular value decomposition gives the relative pose, but not uniquely. There are two possible rotations and two signs of $t$, so four combinations. Only one of them puts the points in front of both cameras. Triangulate the matches with each candidate and keep the one with positive depths. This is the **cheirality check**.

### The eight-point algorithm

We want $F$ from matching points. Write one match as $\tilde p_1=(u,v,1)$ and $\tilde p_2=(u',v',1)$. Multiply out the constraint:

```math
u'uF_{11}+u'vF_{12}+u'F_{13}+v'uF_{21}+v'vF_{22}+v'F_{23}+uF_{31}+vF_{32}+F_{33}=0.
```

The unknown entries of $F$ appear linearly. So each match gives one row of a matrix $A$, and we look for a vector $f$ of nine entries with $Af=0$. Eight matches leave one direction free, which is the solution up to scale. This is the **eight-point algorithm**.

With noise and more matches no exact solution exists. We take the unit vector $f$ that makes $\Vert Af\Vert$ smallest. This is the right singular vector of $A$ with the smallest singular value (Chapter 1).

Two details decide whether it works.

**Normalize first.** The match $(100,50)$ and $(80,60)$ gives the row

```math
(8000,\ 4000,\ 80,\ 6000,\ 3000,\ 60,\ 100,\ 50,\ 1).
```

The entries range from 1 to 8000. Small pixel errors in the large columns drown the small ones, and the problem is badly conditioned. So shift the points in each image to have mean zero, and scale them to have average distance $\sqrt2$ from the origin. All columns then have similar size. Solve for $F$ and undo the two transformations afterwards.

**Enforce rank 2.** The least-squares answer usually has a small nonzero third singular value. Then the epipolar lines do not meet in one point. Take the singular value decomposition of $F$, set the smallest singular value to zero, and multiply back.

If $K$ is known, five matches are enough to find $E$. The **five-point algorithm** does this (Chapter 155). Eight points fail when all of them lie on one plane, because then many matrices $F$ fit equally well. A street front or a table top is such a case, and we need a homography instead, as we will see below.

### RANSAC: fitting when some matches are wrong

Automatic matching produces wrong matches, called **outliers**. Least squares squares the errors, so one outlier can ruin the fit. **RANSAC** (random sample consensus) avoids this. Draw the smallest number of matches that determines a model, at random. Fit the model. Count how many of all matches agree with it within a threshold; these are its **inliers**. Repeat, and keep the model with the most inliers. Finally refit with least squares on those inliers only.

How often must we repeat? Let $w$ be the fraction of good matches and $s$ the size of a sample. A sample is entirely good with probability about $w^s$. All of $N$ samples are spoiled with probability $(1-w^s)^N$. We want this to be at most $1-p$, where $p$ is the success probability we ask for. Take logarithms and remember that $\log(1-w^s)$ is negative, which turns the inequality round:

```math
N\ge\frac{\log(1-p)}{\log(1-w^s)}.
```

For $p=0.99$ this gives the following numbers, rounded up.

| Model | Sample size $s$ | 70% good | 50% good |
|---|---:|---:|---:|
| Plane in a point cloud, or pose from 3 points | 3 | 11 | 35 |
| Homography | 4 | 17 | 72 |
| Essential matrix, five-point | 5 | 26 | 146 |
| Fundamental matrix, eight-point | 8 | 78 | 1,177 |

The table shows why small samples are worth hard algebra. With half the matches wrong, five points need 146 rounds and eight points need 1,177.

*Likely follow-up: "How do you set the threshold?"* Start from the noise. If a good match is off by about 1 pixel, a threshold of 2 to 3 pixels keeps nearly all good matches. Too small a threshold throws good matches away. Too large a one lets bad models collect support by accident.

## From images to 3D points and poses

### Triangulation

**Triangulation** finds a 3D point from its pixels in two or more cameras whose poses are known. In the ideal case the rays meet in the point.

**Worked example.** Use normalized coordinates. Camera 1 is at the origin and camera 2 is 1 m to the right. The point appears at $(0.25,0.125)$ in the first image and at $(0,0.125)$ in the second. Camera 1 says $X=0.25Z$ and $Y=0.125Z$. Camera 2 says $X-1=0\cdot Z$, so $X=1$. Therefore $Z=4$ and $Y=0.5$. The point is $(1,0.5,4)$.

Now add a little noise. Suppose the second image gives $0.01$ in place of $0$. Then $X-1=0.01Z$ together with $X=0.25Z$ gives $0.24Z=1$ and $Z=4.17$. An error of 0.01, which is 4 pixels at a focal length of 400, moved the point 17 cm further away.

In general there are four equations for three unknowns, and with noise the rays miss each other. We need a systematic method. Let $P^{(i)}$ be row $i$ of the projection matrix. The pixel is $u=P^{(1)}\tilde X/P^{(3)}\tilde X$. Multiply by the denominator to remove the division:

```math
\big(uP^{(3)}-P^{(1)}\big)\tilde X=0,\qquad
\big(vP^{(3)}-P^{(2)}\big)\tilde X=0.
```

Each camera gives two such rows. Stack them in a matrix $A$ and again take the right singular vector with the smallest singular value. Divide it by its fourth entry to get the point. This is the **direct linear transform**, or **DLT**. For the example the four rows are

```math
A=\begin{bmatrix}-1&0&0.25&0\\0&-1&0.125&0\\-1&0&0&1\\0&-1&0.125&0\end{bmatrix},
```

and $(1,\thinspace0.5,\thinspace4,\thinspace1)$ gives zero in every row.

The DLT makes the products above small. That is an **algebraic error**, with no direct meaning in the image. What we want to be small is the **reprojection error**: the distance in pixels between the observed point and the projection of the estimate. So the DLT serves as a starting point, and a few Gauss–Newton steps then reduce the reprojection error.

### Finding the camera pose from known points

The reverse problem is **perspective-n-point**, or **PnP**. The 3D points are known, for example from a map, and we see them in one image. Where is the camera? The pose has six unknowns, and each point gives two equations, so three points are the minimum. Three points can leave up to four possible poses, and a fourth point selects the right one. With outliers, put the three-point solver inside RANSAC and refine the reprojection error on the inliers. This is how a robot or a phone locates itself in a known map. Chapter 155 gives more detail.

### Bundle adjustment

In a real reconstruction we know neither the points nor the cameras exactly. **Bundle adjustment** improves all of them together. Let camera $c$ have parameters $\theta_c$, let point $j$ be at $X_j$, let $\pi$ be the projection, and let $p_{cj}$ be the pixel where camera $c$ observed point $j$. Minimize

```math
\sum_{(c,j)\ \text{observed}}\rho\big(\Vert\pi(\theta_c,X_j)-p_{cj}\Vert^2\big).
```

The function $\rho$ is a **robust loss**, for example Huber. It grows more slowly than the square, so that a wrong match does not dominate.

The problem is large. With 100 cameras of 6 parameters and 50,000 points of 3 parameters there are 150,600 unknowns. A Gauss–Newton step (Chapter 5) must solve a linear system of that size. It is possible because of the structure of the problem. Put the camera unknowns first and the point unknowns second:

```math
\begin{bmatrix}U&W\\W^\top&V\end{bmatrix}
\begin{bmatrix}\delta_c\\\delta_x\end{bmatrix}
=-\begin{bmatrix}g_c\\g_x\end{bmatrix}.
```

Here $\delta_c$ and $\delta_x$ are the steps we want, and $g_c$ and $g_x$ are the gradients. Each observation involves one camera and **one** point. Two different points never appear in the same residual. So $V$ consists of separate $3\times3$ blocks, one for each point, and it is cheap to invert.

Use this. The second row says $W^\top\delta_c+V\delta_x=-g_x$, so

```math
\delta_x=-V^{-1}(g_x+W^\top\delta_c).
```

Put that into the first row, $U\delta_c+W\delta_x=-g_c$, and collect the terms with $\delta_c$:

```math
(U-WV^{-1}W^\top)\delta_c=-g_c+WV^{-1}g_x.
```

The matrix on the left is the **Schur complement**. It has only camera unknowns, here 600 instead of 150,600. Solve it, then get each point from the formula for $\delta_x$, one small block at a time.

**Worked example.** Take one camera unknown and two points with one unknown each:

```math
U=4.5,\quad W=(2,\ 1),\quad V=\begin{bmatrix}4&0\\0&2\end{bmatrix},\quad g_c=-1,\quad g_x=(2,\ 2)^\top.
```

The Schur complement is $4.5-(2\cdot2/4+1\cdot1/2)=3$. The right side is $1+(2\cdot2/4+1\cdot2/2)=3$. So $\delta_c=1$. The points follow: $-(2+2\cdot1)/4=-1$ and $-(2+1\cdot1)/2=-1.5$. Check the first row of the full system: $4.5\cdot1+2\cdot(-1)+1\cdot(-1.5)=1=-g_c$.

One more point needs care. Move, rotate or enlarge the whole scene and all cameras together, and every pixel stays the same. The images cannot decide between these solutions. This freedom is called the **gauge**, and it has 7 dimensions: 3 for translation, 3 for rotation and 1 for scale. It makes the matrix of the linear system singular, which is not a bug. Fix the first camera and one distance, or add damping. Damping makes the system solvable, but it does not tell us the true scale. For that we need a known length, such as the distance between two mounted cameras ([Triggs et al., Bundle Adjustment](https://doi.org/10.1007/3-540-44480-7_21)).

### Structure from motion puts the pieces together

**Structure from motion** takes an unordered set of photos and returns camera poses and a sparse set of points. It uses the steps we now have, in this order. Detect and match features (Chapter 50). For each image pair, estimate $E$ or $F$ with RANSAC and drop the wrong matches. Start from one good pair and triangulate. Add the next image with PnP, triangulate new points, and run bundle adjustment. Repeat until no image is left. COLMAP works this way. Its poses are the usual input for NeRF and Gaussian splatting, and its points are the starting positions for the Gaussians.

**SLAM** (simultaneous localization and mapping) solves a similar problem while the sensor is moving, with new images arriving all the time (Chapter 155).

## Stereo depth

### Disparity gives depth

A **stereo rig** has two cameras side by side at a known distance $b$, the **baseline**. Assume the images are **rectified**: they have been warped so that the cameras look in the same direction, with the same focal length $f$ in pixels and the same principal point. Then we are in worked example 1 above. A point lies on the same row in both images, and only its column differs.

A point with coordinates $(X,Y,Z)$ in the left camera has horizontal coordinate $X-b$ in the right camera. So

```math
u_L=f\frac XZ+c_x,\qquad u_R=f\frac{X-b}Z+c_x.
```

Subtract. The principal point and $X$ both disappear:

```math
d=u_L-u_R=\frac{fb}Z,\qquad\text{so}\qquad Z=\frac{fb}d.
```

The difference $d$ is the **disparity**. Near points have a large disparity and far points a small one, just like the toy car and the real car. If the two principal points are not equal, subtract their known difference from $d$ first.

**How accurate is the depth?** The derivative of $fb/d$ with respect to $d$ is $-fb/d^2$. Since $d=fb/Z$, this equals $-Z^2/(fb)$. A small disparity error with standard deviation $\sigma_d$ therefore becomes

```math
\sigma_Z\approx\frac{Z^2}{fb}\sigma_d.
```

The error grows with the **square** of the depth.

**Worked example.** Let $f=1000$ pixels and $b=0.2$ m, so $fb=200$. A disparity of 20 pixels means $Z=10$ m. An error of 0.5 pixels means $\sigma_Z\approx100\cdot0.5/200=0.25$ m. At 20 m the disparity is 10 pixels, and the same 0.5 pixels means 1 m. Twice the distance, four times the error.

The formula is an approximation for errors that are small compared with $d$. At $d=1$ pixel the depth is 200 m. An error of $+0.5$ gives $200/1.5=133$ m and an error of $-0.5$ gives $200/0.5=400$ m. The two are far from symmetric, and the formula's answer of $\pm100$ m describes neither. For far points it is better to keep the disparity and its error than the depth.

*Likely follow-up: "How do you get better far-range depth?"* Increase $fb$: a wider baseline, a longer lens or a sensor with more pixels. Each has a price. A wide baseline makes the two images less similar and increases the region that only one camera sees. A longer lens narrows the field of view.

### Finding the match: stereo matching

The formula needs the disparity, so for each left pixel we must find its partner on the same row of the right image. For each candidate disparity $d$ we compute a **cost** $C(x,y,d)$: how different is the left pixel $(x,y)$ from the right pixel $(x-d,y)$? A simple cost is the absolute brightness difference, averaged over a small window. The table of all costs is the **cost volume**. An image with 500,000 pixels and 128 candidates has 64 million entries.

Taking the cheapest disparity at each pixel on its own is called **winner takes all**. It fails in three typical places. On a white wall all costs are similar. On a fence or tiled facade several disparities fit. Next to an object's edge, part of the background is visible to one camera only, so there is no partner at all.

**Semi-global matching** adds the expectation that neighbouring pixels usually have similar disparity. It walks along straight paths through the image. At each pixel $p$ it computes the best total cost of the path so far, if the path ends with disparity $d$. Let $L(q,\cdot)$ be the totals at the previous pixel $q$ of the path, and let $m$ be the smallest of them. The new total is

```math
L(p,d)=C(p,d)+\min\begin{cases}
L(q,d)&\text{same disparity}\\
L(q,d-1)+P_1&\text{one step}\\
L(q,d+1)+P_1&\text{one step}\\
m+P_2&\text{any jump}
\end{cases}-m.
```

The penalty $P_1$ is small, so that slanted surfaces are allowed. $P_2$ is larger and pays for a real depth edge. Subtracting $m$ only keeps the numbers from growing. This is the Viterbi recursion on a chain (Chapter 48). Four to sixteen path directions are added up, and then the cheapest $d$ is chosen ([Hirschmüller, 2008](https://doi.org/10.1109/TPAMI.2007.1166)).

**Worked example.** Three disparities 0, 1, 2. The totals at the previous pixel are $(1,4,9)$, so $m=1$. The costs here are $(5,4,0)$, with $P_1=1$ and $P_2=3$. For $d=0$ the cheapest entry is 1, giving $5+1-1=5$. For $d=1$ it is $1+1=2$, giving $4+2-1=5$. For $d=2$ it is the jump $1+3=4$, giving $0+4-1=3$. The evidence at this pixel is strong enough to pay for the jump.

A standard final test is the **left–right check**: match left to right and right to left, and reject pixels where the two answers disagree. This removes most points seen by one camera only.

**Learned stereo** networks compute the costs from learned features and often read out the disparity with a **soft argmin**. The costs become weights through a softmax, and the result is the weighted average of the disparities:

```math
\hat d=\sum_dd\cdot\frac{e^{-C(d)/\tau}}{\sum_ke^{-C(k)/\tau}}.
```

This is differentiable and gives fractions of a pixel. It has one weakness. If the cost has two good minima, say 6 for the foreground and 22 for the background, the average lies between them, where there is nothing. In the 3D reconstruction these points float between the object and the wall behind it. They are called **flying pixels**. RAFT-Stereo (Lipson et al., 2021) avoids the single average and improves a disparity estimate step by step with a recurrent network.

## Planes, homographies and camera calibration

### Lines and points at infinity

Homogeneous coordinates also describe lines. The line $ax+by+c=0$ is the vector $\ell=(a,b,c)$. The point $\tilde p=(x,y,1)$ is on it exactly when $\ell^\top\tilde p=0$. Two facts follow from the cross product, which is at a right angle to both of its factors. The line through two points is $\tilde p\times\tilde q$. The intersection of two lines is $\ell_1\times\ell_2$.

**Worked example.** The lines $x-y=0$ and $x-y+3=0$ are parallel. Their cross product is $(1,-1,0)\times(1,-1,3)=(-3,-3,0)$. The last entry is 0, so we cannot divide by it, and there is no ordinary intersection. Such a vector is a **point at infinity**. Here it stands for the direction $(1,1)$ that both lines share.

A camera makes points at infinity visible. The two rails of a straight track are parallel in the world and meet in the image. Take a line that runs in the 3D direction $d$ and move along it by a distance $s$. The projection is $K(R(X+sd)+t)$. For large $s$ the term $sKRd$ dominates, so the pixel approaches

```math
v\simeq KRd.
```

The sign $\simeq$ means equal up to a nonzero factor. This pixel is the **vanishing point** of the direction $d$. It depends on the rotation and on $K$, but not on the camera position. So vanishing points tell a camera how it is turned, for instance relative to the walls of a corridor.

### Homographies

A **homography** maps one image plane to another by an invertible $3\times3$ matrix, followed by the usual division:

```math
\tilde x'\simeq H\tilde x.
```

A factor in front of $H$ has no effect, so $H$ has $9-1=8$ degrees of freedom.

**Worked example.** Take $H$ with rows $(2,0,1)$, $(0,2,0)$ and $(0,0.5,1)$. The point $(2,2)$ becomes $(5,4,2)$, which is the pixel $(2.5,2)$. The last row makes the divisor depend on the position. That is what lets a homography turn a square into a trapezoid, as a camera does.

Homographies appear in two situations.

**The scene is a plane.** Let the plane satisfy $n^\top X_1=h$ in the first camera frame, with unit normal $n$ and distance $h$. Then $n^\top X_1/h=1$, and we may multiply $t$ by this 1:

```math
X_2=RX_1+t=RX_1+t\frac{n^\top X_1}h=\Big(R+\frac{tn^\top}h\Big)X_1.
```

The map between the views is linear in $X_1$, so in pixels $H=K_2(R+tn^\top/h)K_1^{-1}$.

**The camera only rotates.** Then $t=0$ and $X_2=RX_1$ for every point, near or far. So $H=K_2RK_1^{-1}$. This is how panoramas are stitched. It also shows that pure rotation carries no depth information.

To estimate $H$, write the map as two fractions and multiply by the denominator, as in triangulation. Each match gives two linear equations in the nine entries, so four matches determine $H$, as long as no three of the points are on one line. With more matches, normalize the points as in the eight-point algorithm, stack the rows, and take the last singular vector.

### Fundamental, essential or homography?

This comparison is a common interview question.

| | Essential $E$ | Fundamental $F$ | Homography $H$ |
|---|---|---|---|
| Works on | normalized coordinates | pixels | pixels or normalized |
| Needs $K$? | yes | no | no |
| Point in image 1 gives | a line in image 2 | a line in image 2 | a point in image 2 |
| Degrees of freedom | 5 | 7 | 8 |
| Rank | 2 | 2 | 3 |
| Fewest matches | 5 | 7 | 4 |
| Valid for | any rigid scene, camera has moved | the same | planar scene, or pure rotation |

A useful way to remember the third row: without knowing the depth, a pixel can only be narrowed down to a line. If all points lie on one known plane, the depth is determined, and we get a point.

*Likely follow-up: "Your essential matrix is unstable on some images. Why?"* Probably the camera hardly moved, or everything it sees is on one plane. A practical system fits both $E$ (or $F$) and $H$, and compares how well they explain the matches.

### Calibration from a flat target

**Calibration** finds the intrinsic matrix and the distortion. The usual recipe is to photograph a printed checkerboard from several angles. Its corners are at known positions, and it is flat, so each photo gives a homography. **Zhang's method** (2000) gets $K$ from these homographies.

Put the world frame on the board, so all corners have $Z=0$. Let $r_1,r_2,r_3$ be the columns of $R$. The third column is multiplied by $Z=0$ and drops out:

```math
\tilde p\simeq K[r_1\ r_2\ r_3\ t]\begin{bmatrix}X\\Y\\0\\1\end{bmatrix}=K[r_1\ r_2\ t]\begin{bmatrix}X\\Y\\1\end{bmatrix}.
```

So the measured homography, with columns $h_1,h_2,h_3$, equals $K[r_1\ r_2\ t]$ up to a factor. Hence $r_1$ is proportional to $K^{-1}h_1$ and $r_2$ to $K^{-1}h_2$, with the same factor.

We know two things about the columns of a rotation. They are at right angles, and they have the same length. Written with the unknown matrix $\omega=K^{-\top}K^{-1}$:

```math
h_1^\top\omega h_2=0,\qquad h_1^\top\omega h_1=h_2^\top\omega h_2.
```

The matrix $\omega$ is symmetric, so it has six different entries, known up to a common factor. Both equations are linear in them. Each photo gives two equations, so three photos in different orientations are enough. Two are enough if the skew is set to zero.

Finally recover $K$ from $\omega$. A Cholesky factorization writes $\omega$ as $U^\top U$ with $U$ upper triangular (Chapter 1). $K^{-1}$ is upper triangular too, so $U$ is $K^{-1}$ up to a factor. Invert it and scale so that the last entry of $K$ is 1. The pose of each photo follows from the columns of its homography. These values then start a nonlinear refinement of the reprojection error, which also estimates the distortion.

**Worked example.** Suppose the principal point is at zero and both focal lengths equal an unknown $f$. Then $\omega$ is diagonal with entries $a,a,1$, where $a=1/f^2$. Turn the board about the vertical axis by an angle with cosine 0.8 and sine 0.6. The measured columns are $h_1=(320,0,-0.6)$ and $h_2=(0,400,0)$. The second condition says

```math
320^2a+0.36=400^2a.
```

So $a=0.36/57600=1/160000$ and $f=400$.

Now hold the board parallel to the image. The columns are $(400,0,0)$ and $(0,400,0)$, and the condition reads $400^2a=400^2a$. It holds for every $f$. This is why the instructions say to tilt the board. Without tilt, a longer lens and a more distant board look the same.

### Laboratory: vanishing points, homographies and calibration

The program checks the statements of this section. It moves points far along a direction, estimates a homography from 12 exact matches, and calibrates a camera from six simulated photos of an $8\times6$ grid of points, once without noise and once with noise of 0.3 pixels.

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

**What it shows.** Points at distances $10^2$, $10^4$ and $10^6$ along a line were 8.26, 0.084 and 0.0008 pixels from the vanishing point. The homography was recovered with an error below $10^{-10}$. The calibration gave the following values.

| | $f_x$ | $f_y$ | $c_x$ | $c_y$ | skew |
|---|---:|---:|---:|---:|---:|
| True | 820 | 790 | 330 | 250 | 0 |
| No noise | 820.0 | 790.0 | 330.0 | 250.0 | 0.00 |
| 0.3 pixel noise | 816.0 | 787.1 | 333.3 | 253.2 | −1.46 |

Without noise the closed form is exact. With noise it is off by a few pixels, which is why the refinement step is needed. This is one simulated run, so the errors are an illustration and not a general accuracy figure.

## How accurate are triangulation and matching?

### Two kinds of error

We said that the DLT minimizes an algebraic error and that the reprojection error is the better goal. Two reasons support this.

First, if the pixel noise is Gaussian with the same size everywhere, minimizing the sum of squared reprojection errors is the maximum-likelihood estimate (Chapter 4). Second, the algebraic error depends on an arbitrary choice. Multiply one projection matrix by 1000. It still describes the same camera, because homogeneous coordinates ignore factors. But its rows in the DLT matrix are now 1000 times larger, so their squared errors count a million times more. The reprojection error does not change, because the factor cancels in the division.

A third method, the **midpoint**, takes the middle of the shortest segment between the two rays. It is easy to picture, but it measures distance in space, where the noise did not arise.

### Parallax

The angle between the two rays at the point is the **parallax**. For a baseline $b$ and depth $Z$ it is about $b/Z$ in radians. Suppose each image coordinate has independent noise $\sigma$. The disparity is a difference of two of them, so its standard deviation is $\sqrt2\sigma$ (variances add). Put this into the stereo formula and divide by $Z$:

```math
\frac{\sigma_Z}Z\approx\frac{\sqrt2(\sigma/f)}{b/Z}.
```

In words: the relative depth error is the angular noise divided by the parallax. If the parallax is a small fraction of a degree, the point has practically no depth information. SLAM systems therefore wait for enough parallax before they create a map point, or they store the inverse depth (Chapter 155).

### Laboratory: triangulation, parallax and semi-global matching

The first part triangulates a point 10 m away 2,000 times with 0.5 pixel noise and $f=600$, for three baselines. The second part multiplies one projection matrix by 1000. The third part matches a synthetic stereo pair in which a square stands out from the background. The last lines evaluate a cost with two minima.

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

**What it shows.** The predicted standard deviation comes from the formula. For a Gaussian error the median absolute error is 0.674 standard deviations, so we can compare it with the measured median.

| Baseline | Parallax | Predicted $\sigma_Z$ | $0.674\sigma_Z$ | Measured median, DLT |
|---:|---:|---:|---:|---:|
| 0.1 m | 0.57° | 1.179 m | 0.794 m | 0.800 m |
| 0.5 m | 2.86° | 0.236 m | 0.159 m | 0.154 m |
| 2 m | 11.3° | 0.059 m | 0.040 m | 0.042 m |

The simple formula predicts the measured errors well. In this setting the DLT, the midpoint and the reprojection optimum were almost equal (0.809 m for the midpoint at the shortest baseline). The choice of method mattered less than the baseline.

After multiplying the second camera matrix by 1000, the sum of squared reprojection errors per point of the DLT rose from about 0.24 to 0.475 square pixels. Gauss–Newton brought it back to 0.237.

In the matching test 3.7% of the pixels were wrong by more than one disparity with winner takes all, and 0.3% with semi-global matching along four paths. With minima at disparities 6 and 22, the argmin returned 6 and the soft argmin returned 10.30, a depth at which there is no surface.

## 3D representations

We can now compute 3D points and depths. The next question is how to store a 3D shape so that a program can draw it, change it or feed it to a network. There is no best answer. Each representation makes some operations easy and others hard.

### The main choices

| Representation | What is stored | Easy | Hard |
|---|---|---|---|
| Point cloud | a list of points | direct sensor output, only surfaces use memory | no surface between the points, no order |
| Voxel grid | a value in each cell of a 3D grid | 3D convolution, lookup by position | memory grows with the cube of the resolution |
| Mesh | corner points and triangles | fast drawing, compact, standard in design tools | changing the topology, for example opening a hole |
| Distance or occupancy field | a function of the position | smooth surfaces, inside/outside test, any topology | the surface must be searched for |
| Bird's-eye-view grid | features on the ground plane | planning, 2D networks | little information about height |
| Gaussians | position, shape, opacity and colour of soft blobs | fast differentiable drawing | clean surfaces, memory |

**Point clouds.** A lidar or structure from motion gives a point cloud. Swapping two rows of the list describes the same object, so a network must not depend on the order. We meet such a network, PointNet, below, and Chapter 49 has the general theory.

**Voxel grids.** A **voxel** is a small box, the 3D version of a pixel. A grid with 256 cells per side has $256^3\approx16.8$ million cells. With 512 per side it has 134 million: double the resolution, eight times the memory. But a surface is two-dimensional, so the number of cells that it touches grows only about four times. Most cells are empty. An **octree** splits a cell into eight smaller ones only where there is something. A **sparse tensor** stores only the occupied cells and their coordinates.

**Meshes.** A mesh stores a list of corner points (vertices) and a list of triangles, each given by three vertex numbers. Moving a vertex is a smooth change that a gradient can guide. Turning a ball into a ring is not, because the list of triangles itself has to change.

### Signed distance and occupancy

A **signed distance function** (SDF) gives, for each position, the distance to the nearest surface, with a sign: negative inside and positive outside. The surface is the set of points where the value is zero.

**Worked example.** For a ball of radius 2 at the origin the SDF is $f(x)=\Vert x\Vert-2$. At $(3,4,0)$ it is $5-2=3$: we are 3 units outside. At $(1,0,0)$ it is $-1$. The gradient at $(3,4,0)$ is $x/\Vert x\Vert=(0.6,0.8,0)$. It points straight away from the surface and has length 1.

Both facts hold in general. Moving directly away from the nearest surface point by a small step changes the distance by exactly that step. Moving in another direction changes it less. So the gradient has length 1 wherever it exists:

```math
\Vert\nabla f(x)\Vert=1.
```

This is the **eikonal equation**. On the surface, $\nabla f$ is the **normal**, the direction at right angles to the surface. A network that should learn an SDF gets the extra loss $(\Vert\nabla f\Vert-1)^2$ at random positions, which pushes it to be a real distance.

An **occupancy field** gives instead the probability that a position is inside the object. The surface is where the probability is $1/2$. DeepSDF and Occupancy Networks (both 2019) store such a field in the weights of a small network that takes a position and returns a value. The network can be asked at any position, so there is no fixed resolution.

**From a field to triangles.** **Marching cubes** evaluates the field at the corners of a grid. If two neighbouring corners have different signs, the surface crosses the edge between them. Linear interpolation gives the place. For values $0.3$ and $-0.1$ the crossing is $0.3/(0.3+0.1)=0.75$ of the way along. A fixed table says how to join the crossings of one cube by triangles.

**From depth images to a field.** A robot with a depth camera often keeps a **truncated signed distance** (TSDF) in each voxel near the surface. Each new depth image gives a new estimate of the distance, and the voxel stores a running average. If the stored value is $0.20$ m from three images and the new one is $0.04$ m, the average is $(3\cdot0.20+0.04)/4=0.16$ m. Averaging removes much of the sensor noise.

*Likely follow-up: "Which one for collision checking?"* A distance field. One lookup says how far the nearest obstacle is, and the gradient says in which direction to move away. A point cloud needs a search for the nearest point and does not know inside from outside.

### Bird's-eye view

A car moves on the ground, so most decisions need a map seen from above, called a **bird's-eye view** (BEV). Lidar points only have to be sorted into ground cells. Images are harder, because a pixel does not say how far away its content is.

**Lift, Splat, Shoot** (2020) lets the network predict, for each pixel, a probability for each of several depths. The pixel's feature is placed at every depth, multiplied by the probability. With a feature of 2 and probabilities $0.1,0.7,0.2$ for 10, 20 and 30 m, the ray gets $0.2$, $1.4$ and $0.4$. Then all values that fall into the same ground cell are added. **BEVFormer** (2022) goes the other way. Each ground cell asks: where would I appear in each camera? It projects itself into the images and collects features there by attention. Chapters 26 and 94 continue with sensor fusion and driving.

### Differentiable rendering

**Rendering** turns a 3D scene into an image. If each pixel has a derivative with respect to the scene, we can improve the scene by gradient descent until its rendered images look like the photos. This is **differentiable rendering**, and the rest of the chapter depends on it.

Ordinary triangle drawing causes a problem. Take the triangle $(0,0),(2,0),(0,2)$ and the pixel at $(\tfrac12,\tfrac12)$. The colour is a mixture of the three corner colours. The weight of the second corner is $\tfrac12/2=\tfrac14$. Move this corner to $(3,0)$. The pixel is still covered and the weight becomes $\tfrac12/3=\tfrac16$. So the colour *inside* a triangle changes smoothly.

But whether a pixel is covered is yes or no. If an edge moves a little without crossing the pixel centre, nothing changes and the derivative is zero. When it crosses, the value jumps. A zero derivative gives no hint that a triangle should move to the left to cover a pixel.

There are three ways out. A **soft rasterizer** replaces yes/no by a smooth value that falls off with the distance to the edge. **Edge sampling** adds the derivative that comes from the moving boundary as a separate term. Or we use a scene that is soft from the start: a cloud of density (NeRF) or soft blobs (Gaussian splatting).

### Comparing two shapes: Chamfer distance

How far is a predicted point cloud $A$ from the true one $B$? There is no list of which point belongs to which. The **Chamfer distance** lets every point look for its nearest neighbour in the other set:

```math
d_{\mathrm{CD}}(A,B)=\frac1{|A|}\sum_{a\in A}\min_{b\in B}\Vert a-b\Vert^2+\frac1{|B|}\sum_{b\in B}\min_{a\in A}\Vert a-b\Vert^2 .
```

Here $|A|$ is the number of points in $A$. The first sum asks whether the predicted points are on the true shape. The second asks whether every part of the true shape is covered. Leaving out the second is a typical mistake: one single correct point would then get a perfect score. Some papers use distances without the square, so say which one you report.

**Worked example.** On a line, let $A=\lbrace0,3\rbrace$ and $B=\lbrace0,1,4\rbrace$. From $A$: point 0 finds 0 (squared distance 0) and 3 finds 4 (1), with mean $0.5$. From $B$: 0 finds 0 (0), 1 finds 0 (1), 4 finds 3 (1), with mean $2/3$. The sum is $1.167$.

For the gradient, hold the nearest neighbours fixed. The derivative of $(a-b)^2$ is $2(a-b)$. The predicted point 3 appears in the first sum with weight $\tfrac12$ and in the second with $\tfrac13$, both times with the partner 4. So its derivative is

```math
\tfrac12\cdot2(3-4)+\tfrac13\cdot2(3-4)=-1-\tfrac23=-\tfrac53 .
```

A gradient step moves it to the right, towards 4. The derivative exists except when two neighbours are equally near.

**What Chamfer does not see.** Compare the prediction $\lbrace0,0,0,1\rbrace$ with the truth $\lbrace0,1,1,1\rbrace$. Every point has a partner at distance 0, so the Chamfer distance is 0, although the points are spread in a very different way. The **earth mover's distance** demands a one-to-one pairing. Two points have to move from 0 to 1, so the mean distance is $2/4=0.5$. It is more honest about density, but needs an assignment for all points, which is much slower (Chapter 23).

A third score is the **F-score** at a threshold. Precision is the share of predicted points that have a true point within the threshold. Recall is the share of true points that have a predicted point within it. F is their harmonic mean. With the first example and a threshold of $0.5$, precision is $1/2$, recall is $1/3$, and $F=2\cdot\tfrac12\cdot\tfrac13/(\tfrac12+\tfrac13)=0.4$. One wild point hurts a mean of squares a lot, but the F-score only counts it as one miss.

## Lidar and 3D object detection

A camera measures brightness and has to infer distance. A **lidar** measures distance directly. This section follows the points from the sensor to a list of 3D boxes.

### What a lidar measures

A lidar sends a short light pulse and waits for the echo. Light travels to the object and back, so the distance is half the path. With the speed of light $c$ and the waiting time $\Delta t$,

```math
r=\frac{c\thinspace\Delta t}2 .
```

An echo after 200 ns means $r=3\cdot10^8\cdot200\cdot10^{-9}/2=30$ m. An error of 1 ns is 15 cm, so the clock must be very good.

The sensor also knows in which direction it sent the pulse: the angle to the side (azimuth $\varphi$) and the angle up or down (elevation $\vartheta$). With $x$ forward, $y$ left and $z$ up, the point is

```math
x=r\cos\vartheta\cos\varphi,\qquad y=r\cos\vartheta\sin\varphi,\qquad z=r\sin\vartheta .
```

**Worked example.** Let $r=10$ m, $\cos\varphi=0.8$, $\sin\varphi=0.6$ and $\sin\vartheta=-0.18$. Then $\cos\vartheta=\sqrt{1-0.0324}=0.984$. The point is $(7.87,5.90,-1.8)$. If the sensor stands 1.8 m above the road, this echo comes from the road.

**Points become rare with distance.** Suppose neighbouring pulses differ by $0.2^\circ$ sideways and $0.4^\circ$ up. In radians these are $0.0035$ and $0.0070$. At 10 m the gaps between points are 3.5 cm and 7 cm. A person 0.5 m wide and 1.7 m high gets about $14\times24$, roughly 350 points. At 50 m both gaps are five times larger, so the same person gets about $2.9\times4.9$, or 14 points. The number of points falls with the *square* of the distance. This is why far objects are hard for lidar, and why results are reported by distance.

Each point usually also has the strength of the echo (reflectance). Road markings and signs reflect strongly.

### Camera, lidar or radar?

This is one of the most common questions for robotics roles.

| | Camera | Lidar | Radar |
|---|---|---|---|
| Measures | colour and brightness | distance and direction | distance, direction and radial speed |
| Strong at | reading signs and lights, naming objects, price, density | exact shape and position, day and night | speed, long range, rain and fog |
| Weak at | distance, darkness, glare | colour, few points far away, rain, fog and black surfaces | fine shape, reflections that create ghosts |

Radar measures speed in one shot through the **Doppler effect**: an echo from an approaching object has a higher frequency. For the wavelength $\lambda$ and radial speed $v$ the shift is $2v/\lambda$. At 77 GHz the wavelength is 3.9 mm, so 10 m/s gives a shift of about 5.1 kHz. Only the speed along the line of sight is measured. A car that crosses in front of you shows a shift near zero.

*Likely follow-up: "Which mix would you choose?"* Start from the failures that must not happen. Then choose sensors that do not fail in the same situation. A highway truck needs long range and speed, so lidar or long-range radar, plus cameras for signs. An indoor cleaning robot is slow and must be cheap: a depth camera or a flat lidar, plus a bumper. Say also what happens when one sensor is lost.

### Lidar points in the camera image

To combine the sensors, move each point from the lidar frame to the camera frame, then project it as before. The **extrinsic calibration** is the rotation $R$ and shift $t$ between the two sensors.

The axes differ. For the lidar we use $x$ forward, $y$ left, $z$ up. For the camera $x$ is right, $y$ down, $z$ forward. So camera-right is minus lidar-left, camera-down is minus lidar-up, and camera-forward is lidar-forward:

```math
R=\begin{bmatrix}0&-1&0\\0&0&-1\\1&0&0\end{bmatrix}.
```

**Worked example.** The lidar point is $(10,2,-1)$: 10 m ahead, 2 m left, 1 m below the lidar. After the rotation it is $(-2,1,10)$. The lidar is mounted 0.4 m above the camera, so the lidar's origin has camera coordinates $t=(0,-0.4,0)$. The point is $X_c=(-2,0.6,10)$. With focal length 1000 and principal point $(640,360)$, the pixel is $u=640-200=440$ and $v=360+60=420$.

**How exact must the calibration be?** An error of $1^\circ$ in the rotation moves the point by about $1000\cdot0.0175=17$ pixels, at *every* distance. An error of 5 cm in the shift moves it by $1000\cdot0.05/10=5$ pixels at 10 m, but only half a pixel at 100 m. So check the rotation with far objects and the shift with near ones. Time matters as well. At 20 m/s, a difference of 50 ms between image and scan is one metre.

A spinning lidar has a related problem inside one scan. A turn takes about 0.1 s, and at 20 m/s the car moves 2 m meanwhile. The points must be corrected for the car's motion, which is called **deskewing**. Chapter 155 explains it together with ICP, the method that aligns two scans.

### A classical pipeline: ground, clusters, boxes

Before networks, and still today as a safety check, obstacles were found in three steps: remove the ground, group the remaining points, put a box around each group.

**Remove the ground.** A fixed height does not work, because roads have slopes and the car tilts. So we fit a plane with RANSAC (see above). Three points define a plane. Its normal is the cross product of two edge vectors. The distance of a point $p$ from the plane through $a$ with normal $n$ is $|n^\top(p-a)|/\Vert n\Vert$.

**Worked example.** Draw $a=(0,0,0)$, $b=(10,0,1)$ and $c=(0,5,0)$: a road that rises 1 m in 10 m. The normal is

```math
n=(b-a)\times(c-a)=(10,0,1)\times(0,5,0)=(-5,0,50),\qquad\Vert n\Vert=\sqrt{2525}=50.2 .
```

The point $(20,3,2)$ gives $-100+100=0$: it is on the road, although its height is 2 m. The point $(20,0,2.5)$ gives $-100+125=25$ and the distance $25/50.2=0.50$ m: it is an obstacle.

RANSAC keeps the plane with the most points within, say, 10 cm. At the end, fit the plane again to all its inliers. Three things can go wrong. The largest plane may be a wall, so accept only planes whose normal points nearly upwards. One plane may not be enough for a curved road, so split the ground into regions. And a low object such as a kerb disappears if the threshold is too large.

**Group the points.** **Euclidean clustering** joins two points if they are closer than a radius, and continues from neighbour to neighbour until the group stops growing. It is DBSCAN (Chapter 10) with the core condition left out. A search tree (k-d tree) finds neighbours quickly. The radius is a compromise. If it is too small, a car breaks into pieces, above all far away where points are rare. If it is too large, a person next to a car becomes part of the car. A radius that grows with the distance helps.

**Put a box around each group.** Try a set of angles, and keep the rectangle that fits the visible sides best. We usually see only one or two sides of a car, so the box of the visible points is too small. Tracking over time or a known typical size helps.

This pipeline needs no labels and finds any solid object, also one that no training set contains. But it cannot name the objects, and it fails when objects touch. This is why networks took over the main job.

### Voxels and sampling

A scan has around 100,000 points, and their number changes. Two operations bring order.

**Voxelization** assigns each point to a cell: divide by the cell size and round *down*. For the size $0.2$ m, the point $(0.35,-0.12,0.9)$ gives $(1.75,-0.6,4.5)$ and the cell $(1,-1,4)$. Interviewers like this case, because converting to an integer in most languages rounds towards zero and gives $0$ for $-0.6$. Then the cell at zero is twice as wide as the others.

Keep one average point per cell and you have **voxel downsampling**. It makes the density even: near surfaces lose many points, far ones keep almost all. A dense grid is wasteful. An area of $100\times100\times4$ m with $0.1$ m cells has 40 million cells, and 100,000 points fill at most 0.25% of them. So store the occupied cells in a hash table with the cell as the key.

**Farthest point sampling** chooses exactly $k$ points that cover the shape. Start with one point. Then always add the point whose distance to the chosen ones is largest. For $0,1,2,6,10$ on a line, starting at 0, we get 10 and then 6, because their distances to the nearest chosen points are 10 and 4. It costs $O(Nk)$. Random sampling is cheaper, but takes most points where the density is already high.

### Laboratory: from a point cloud to obstacles

We simulate a road that rises by 2 degrees, with two cars, a person and a wall, and 2 cm noise. The program removes the ground, reduces the points with voxels and clusters them. It also tests farthest point sampling and an IoU for turned boxes, which we need below.

```python
import numpy as np
from scipy.spatial import cKDTree

def voxel_downsample(points, size):
    """Keep one point per occupied voxel: the mean of the points inside it."""
    cells = np.floor(points / size).astype(int)
    _, index, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    index = index.reshape(-1)
    return np.column_stack([np.bincount(index, points[:, k]) / count for k in range(3)])

def farthest_point_sampling(points, k):
    chosen, distance = [0], np.linalg.norm(points - points[0], axis=1)
    while len(chosen) < k:
        chosen.append(int(distance.argmax()))
        distance = np.minimum(distance, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return np.array(chosen)

def ransac_plane(points, threshold, rounds, rng):
    best = np.zeros(len(points), bool)
    for _ in range(rounds):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-9:                      # the three points are on one line
            continue
        inside = np.abs((points - a) @ normal) / length < threshold
        if inside.sum() > best.sum():
            best = inside
    return fit_plane(points[best])             # refit on the inliers

def fit_plane(points):
    """Total least squares: the normal is the direction of smallest spread."""
    centre = points.mean(0)
    normal = np.linalg.svd(points - centre, full_matrices=False)[2][-1]
    return normal * np.sign(normal[2]), centre

def euclidean_clusters(points, radius, smallest):
    tree, label, clusters = cKDTree(points), np.full(len(points), -1), []
    for start in range(len(points)):
        if label[start] >= 0:
            continue
        label[start], queue, members = start, [start], []
        while queue:                           # flood fill over neighbours
            i = queue.pop(); members.append(i)
            for j in tree.query_ball_point(points[i], radius):
                if label[j] < 0:
                    label[j] = start; queue.append(j)
        if len(members) >= smallest:
            clusters.append(np.array(members))
    return clusters

def corners(x, y, length, width, yaw):
    local = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [length / 2, width / 2]
    c, s = np.cos(yaw), np.sin(yaw)
    return local @ np.array([[c, s], [-s, c]]) + [x, y]

def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]

def area(polygon):
    x, y = np.asarray(polygon).T
    return 0.5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))

def rotated_iou(box1, box2):
    """Clip rectangle 1 by the four edges of rectangle 2 (corners run counter-clockwise)."""
    subject, clip = list(corners(*box1)), corners(*box2)
    for a, b in zip(clip, np.roll(clip, -1, axis=0)):
        side = [cross2(b - a, p - a) for p in subject]          # positive: inside
        kept = []
        for i, p in enumerate(subject):
            q, sp, sq = subject[(i + 1) % len(subject)], side[i], side[(i + 1) % len(subject)]
            if sp >= 0:
                kept.append(p)
            if sp * sq < 0:                                      # the edge p-q crosses the line
                kept.append(p + sp / (sp - sq) * (q - p))
        subject = kept
        if len(subject) < 3:
            return 0.0
    inter = area(subject)
    return inter / (box1[2] * box1[3] + box2[2] * box2[3] - inter)

rng = np.random.default_rng(51)
slope = np.tan(np.radians(2))                                    # the road rises by 2 degrees
ground = np.column_stack([rng.uniform(2, 40, 6000), rng.uniform(-10, 10, 6000), np.zeros(6000)])
def on_box(n, x, y, length, width, height, yaw):                 # points on the four sides of a box
    p = rng.uniform(-1, 1, (n, 3)); face = rng.integers(0, 4, n)
    p[face == 0, 0], p[face == 1, 0], p[face == 2, 1], p[face == 3, 1] = 1, -1, 1, -1
    p *= [length / 2, width / 2, height / 2]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.column_stack([p[:, :2] @ np.array([[c, s], [-s, c]]) + [x, y], p[:, 2] + height / 2 + 0.3])
objects = {"car A": on_box(900, 12, 3, 4.5, 1.8, 1.5, 0.3), "car B": on_box(500, 20, -4, 4.5, 1.8, 1.5, 0.0),
           "pedestrian": on_box(120, 9, -2, 0.5, 0.5, 1.6, 0.0)}
wall = on_box(3000, 25, 9, 30, 0.2, 5, 0.0)
cloud = np.vstack([ground, *objects.values(), wall])
cloud[:, 2] += slope * cloud[:, 0]
cloud += rng.normal(0, 0.02, cloud.shape)                        # 2 cm noise

tilt = lambda n: np.degrees(np.arccos(abs(n @ np.array([-slope, 0, 1]) / np.hypot(slope, 1))))
normal_all, _ = fit_plane(cloud)
normal, centre = ransac_plane(cloud, 0.1, 50, rng)
print(f"angle between fitted and true road: least squares on all points {tilt(normal_all):.2f} deg, RANSAC {tilt(normal):.2f} deg")

height = (cloud - centre) @ normal
flat = cloud[:, 2] > 0.2                                          # naive rule: fixed height
print(f"road points kept as obstacles: fixed height {flat[:6000].mean():.1%}, plane {(height > 0.2)[:6000].mean():.1%}")

obstacles = cloud[height > 0.2]
small = voxel_downsample(obstacles, 0.2)
print(f"{len(cloud)} points, {len(obstacles)} above the road, {len(small)} after 0.2 m voxels")
for radius in (0.3, 0.7, 4.0):
    sizes = sorted((len(c) for c in euclidean_clusters(small, radius, 10)), reverse=True)
    print(f"cluster radius {radius} m: {len(sizes)} clusters, sizes {sizes[:6]}")

line = np.column_stack([[0., 1, 2, 6, 10], np.zeros((5, 2))])
print("farthest point sampling from 0, 1, 2, 6, 10:", line[farthest_point_sampling(line, 3), 0])
near_far = np.vstack([rng.normal(0, 0.3, (950, 3)), rng.normal(0, 0.3, (50, 3)) + [10, 0, 0]])
random_pick, spread_pick = rng.choice(1000, 20, replace=False), farthest_point_sampling(near_far, 20)
print(f"20 of 1000 points, 50 of them on a far object: random keeps {(near_far[random_pick, 0] > 5).sum()} "
      f"far points, farthest point sampling {(near_far[spread_pick, 0] > 5).sum()}")

print(f"IoU of a 2 m square with itself turned by 45 deg: {rotated_iou((0, 0, 2, 2, 0), (0, 0, 2, 2, np.pi / 4)):.4f}")
for name, other in (("0.5 m sideways", (0, 0.5, 4, 2, 0)), ("0.5 m forward", (0.5, 0, 4, 2, 0)), ("turned by 10 deg", (0, 0, 4, 2, np.radians(10)))):
    print(f"IoU of a 4 m x 2 m car, {name}: {rotated_iou((0, 0, 4, 2, 0), other):.3f}")
probe = rng.uniform(-3, 3, (400_000, 2)); a, b = (0, 0, 4, 2, 0.2), (0.7, 0.3, 4, 2, 0.6)
def inside(p, box):
    c, s = np.cos(box[4]), np.sin(box[4]); q = (p - box[:2]) @ np.array([[c, -s], [s, c]])
    return (np.abs(q) <= [box[2] / 2, box[3] / 2]).all(1)
ia, ib = inside(probe, a), inside(probe, b)
print(f"clipping against a random-point estimate of the same IoU: {rotated_iou(a, b):.3f} and {(ia & ib).sum() / (ia | ib).sum():.3f}")
```

**What it shows.** A least-squares plane through all points was tilted by 7.52 degrees against the true road, because the wall and the cars pull it. The RANSAC plane was off by 0.01 degrees. With a fixed height limit of 0.2 m, 90% of the road points were called obstacles. With the plane, none were.

| Cluster radius | Clusters found | What happened |
|---:|---:|---|
| 0.3 m | 31 | the objects break into pieces |
| 0.7 m | 4 | wall, two cars, person |
| 4.0 m | 3 | the person is joined with a car |

The scene has four objects, and only the middle radius finds them. We chose the three values to show the effect. On real data the radius must be tuned on labelled scans. The simulation also covers all four sides of each object, while a real lidar sees only the sides that face it.

When 20 of 1,000 points were drawn, with 50 of them on a far object, random sampling kept none of the far points and farthest point sampling kept 7.

### PointNet: a network for a set of points

**PointNet** (2017) handles the missing order in a simple way. The same small network $h$ is applied to each point. Then we take the maximum over all points, separately for each feature. The maximum does not depend on the order. A second network $\gamma$ works on the result:

```math
f(x_1,\ldots,x_n)=\gamma\Big(\max_i h(x_i)\Big).
```

**Worked example.** Let $h(x,y)=(x,\ y,\ x+y)$. The points $(1,2),(3,0),(2,5)$ give the features $(1,2,3),(3,0,3),(2,5,7)$. The maximum per column is $(3,5,7)$. Any order gives the same result. The first point supplied none of the maxima, so we can delete it without any change. The points that do supply a maximum are the **critical points**. This explains why PointNet tolerates missing points. It also shows a weakness: one wild point can supply every maximum.

The main limit is that $h$ sees one point at a time, so it cannot describe how neighbours lie relative to each other, such as an edge or a corner. **PointNet++** (2017) repairs this. It picks centres by farthest point sampling, collects the neighbours of each centre, and runs a small PointNet on each neighbourhood, with coordinates relative to the centre. Repeating this gives larger and larger regions, like the layers of a CNN.

### Detectors for lidar

For large driving scenes, searching neighbours for every point is slow. Most detectors therefore first go to a grid, where convolutions are fast.

| Method | From points to grid | Then |
|---|---|---|
| VoxelNet (2017) | a small learned network in each voxel | 3D convolutions, then anchors on the ground plane |
| PointPillars (2018) | one tall column ("pillar") per ground cell, no split in height | only 2D convolutions, so it is fast |
| CenterPoint (2020) | either of the two | a heat map of object centres, no anchors |

**PointPillars** shows the idea best. Each point is described by its position, its reflectance, its offset from the mean of its pillar and its offset from the pillar's centre. A small PointNet turns all points of a pillar into one vector. The vectors are written back to their place on the ground. The result looks like an image with many channels, so an ordinary 2D detector finishes the job. The authors report 62 frames per second, and 105 for a faster version. The price is that details in height are squeezed into one vector.

**CenterPoint** predicts a peak at each object's centre and reads the size, direction and speed there. Turned boxes are the reason. Anchor boxes would need many angles, but a centre has no angle. The predicted speed also makes tracking simple: move each centre back by its speed and match the nearest one in the previous scan.

### Boxes in 3D

A 3D box has seven numbers: the centre $(x,y,z)$, length, width and height $(l,w,h)$, and the **yaw** $\theta$, the direction on the ground. We leave out the other two angles because cars stand on the road.

With an anchor box, the network predicts differences, as in two dimensions (Chapter 50). The centre is divided by the anchor's diagonal, and sizes use logarithms. For an anchor of $3.9\times1.6$ m the diagonal is $4.22$ m. A car whose centre is $0.5$ m further ahead and whose length is $4.5$ m has the targets $0.5/4.22=0.119$ and $\ln(4.5/3.9)=0.143$.

**The angle needs care.** Suppose the truth is $179^\circ$ and the prediction is $-179^\circ$. The directions differ by $2^\circ$, but the numbers differ by $358^\circ$. A squared loss would punish a nearly perfect answer. The usual repair is to predict $\sin\theta$ and $\cos\theta$, two numbers without a jump, and to get the angle back with `atan2`. Another choice is a loss on $\sin(\theta-\hat\theta)$. It is also zero when the car points backwards, since the box is the same. So a small classifier is added that tells front from back.

**IoU of turned boxes.** Intersection over union (Chapter 50) works in 3D as well, but the overlap of two turned rectangles is a polygon with up to eight corners. To find it, start with the first rectangle and cut it along each side of the second one, keeping the inner part. Then compute the area of the polygon that remains. The laboratory contains this code. For a square and the same square turned by $45^\circ$, the overlap is a regular octagon and the IoU is $1/\sqrt2=0.707$. For the 3D IoU, multiply the ground overlap by the overlap in height.

**Worked example.** A car of $4\times2$ m is predicted $0.5$ m too far to the side. The overlap is $4\cdot1.5=6$, the union is $8+8-6=10$, and the IoU is $0.6$. If the $0.5$ m error is along the length, the overlap is $3.5\cdot2=7$ and the IoU is $7/9=0.78$. If both boxes are $1.5$ m high and the first prediction is also $0.3$ m too high, the common volume is $6\cdot1.2=7.2$, the union is $12+12-7.2=16.8$, and the 3D IoU is $0.43$. Small errors in several directions add up quickly.

### How 3D detectors are scored

All major benchmarks use average precision (Chapter 50). They differ in when a detection counts as correct.

| Benchmark | A match is | Special feature |
|---|---|---|
| [KITTI](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d) | 3D IoU of at least 0.7 for cars, 0.5 for pedestrians and cyclists | since 2019 it averages over 40 recall positions, before that 11 |
| [Waymo](https://arxiv.org/abs/1912.04838) | IoU of 0.7 for vehicles, 0.5 for pedestrians | a second score, APH, gives less credit for a wrong heading |
| [nuScenes](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md) | distance between centres on the ground, averaged over 0.5, 1, 2 and 4 m | separate errors for position, size, direction, speed and attribute |

Why would anyone use the distance between centres? Take a pedestrian of $0.6\times0.6$ m, predicted $0.3$ m to the side. The IoU is $0.18/(0.72-0.18)=0.33$, which is a miss, although 30 cm may be good enough for a planner. The centre distance counts it as found and reports the other errors on their own.

nuScenes combines everything into one number, the **NDS**. It takes five parts from the mean average precision (mAP) and one part from each of the five errors, each turned into a score $1-\text{error}$ that cannot fall below 0. With mAP $0.5$ and errors $0.3,0.25,0.4,1.2,0.2$ the scores are $0.7,0.75,0.6,0,0.8$, with sum $2.85$. So the NDS is $(5\cdot0.5+2.85)/10=0.535$.

*Likely follow-up: "Your 3D mAP went up. Can we ship?"* Not on this number alone. Look at the results by distance, by number of lidar points and by class, at missed pedestrians in the car's path, at false objects that would cause hard braking, and at night and rain. Compare scores only within one benchmark, since the matching rules differ.

### Fusing camera and lidar

There are three places to combine sensors. **Early**: attach image information to each point. PointPainting (2019) runs semantic segmentation on the image, projects each lidar point into it, and adds the class scores to the point. **Middle**: compute a bird's-eye-view feature map from each sensor and join the maps. **Late**: run one detector per sensor and merge the boxes.

Early and middle fusion can use weak hints from both sensors together, but depend on exact calibration. Late fusion is easier to test and continues to work when one sensor fails, but an object that is weak in both sensors is lost in both. Chapter 26 treats fusion in general, and Chapter 94 the whole driving system.

## Neural radiance fields

You have 100 photos of a statue and know the camera pose of each. You want to see the statue from a position where nobody took a photo. This is **novel-view synthesis**. A **neural radiance field**, or **NeRF** (Mildenhall et al., 2020), solves it by learning a 3D scene whose rendered images look like the photos.

The scene is a function, computed by a small network. It takes a position $x$ and a viewing direction $d$ and returns two things. The **density** $\sigma(x)$ says how strongly the material at $x$ stops light: 0 for air, large for stone. The **colour** $c(x,d)$ may depend on the direction, because shiny things look different from different sides. The density depends only on the position, since the shape must not change when we walk around it.

### Following a ray through fog

Think of the scene as coloured fog. A ray starts at the camera centre $o$ and goes in direction $d$. After the distance $t$ it is at $r(t)=o+td$. For this to be a distance, $d$ must have length 1. If your code uses a direction of length 1.2, each step must be multiplied by 1.2.

Let $T(t)$ be the probability that the ray gets to distance $t$ without being stopped. It is called the **transmittance**. What happens in the next tiny step $dt$? If the ray has got so far, it is stopped with probability $\sigma\thinspace dt$. That is the meaning of density. So it survives with probability $1-\sigma\thinspace dt$:

```math
T(t+dt)=T(t)\big(1-\sigma(r(t))\thinspace dt\big).
```

Subtract $T(t)$ and divide by $dt$:

```math
T'(t)=-\sigma(r(t))\thinspace T(t).
```

The derivative of $\ln T$ is $T'/T$, which is $-\sigma$. The ray certainly reaches its start $t_n$, so $T(t_n)=1$ and $\ln T(t_n)=0$. Integrate from the start to $t$ and take the exponential:

```math
T(t)=\exp\Big(-\int_{t_n}^t\sigma(r(s))\thinspace ds\Big).
```

To stop near $t$, the ray must first get there (probability $T$) and then be stopped (density $\sigma$). So the stopping place has the density $T(t)\sigma(r(t))$. The colour of the pixel is the average colour at the stopping place, plus the background colour $c_{\mathrm b}$ if the ray leaves the scene at $t_f$:

```math
C=\int_{t_n}^{t_f}T(t)\thinspace\sigma(r(t))\thinspace c(r(t),d)\thinspace dt+T(t_f)\thinspace c_{\mathrm b}.
```

### From the integral to a sum

A computer needs a sum. Cut the ray into $N$ pieces. Piece $i$ has length $\delta_i$, and we treat density $\sigma_i$ and colour $c_i$ as constant inside it. By the formula for $T$, the ray survives piece $i$ with probability $e^{-\sigma_i\delta_i}$. So it is stopped there with probability

```math
\alpha_i=1-e^{-\sigma_i\delta_i}.
```

This is the **opacity** of the piece. To be stopped in piece $i$ it must survive all pieces before it:

```math
T_i=\prod_{j< i}(1-\alpha_j),\qquad w_i=T_i\alpha_i,\qquad C=\sum_{i=1}^Nw_ic_i+T_{N+1}c_{\mathrm b}.
```

This is the same as laying half-transparent sheets on top of each other, which graphics calls **alpha compositing**.

**The weights and the background sum to one.** Surviving one more piece means $T_{i+1}=T_i(1-\alpha_i)=T_i-w_i$. So $w_i=T_i-T_{i+1}$. In the sum over all $i$, each middle term appears once with plus and once with minus. What remains is $\sum_iw_i=T_1-T_{N+1}=1-T_{N+1}$.

**Worked example.** Take three pieces of length 1, each with $\sigma=0.693$. Since $e^{-0.693}=0.5$, every opacity is $0.5$. Grey values stand for colours, and the background is black.

| Piece | $T_i$ | $\alpha_i$ | $w_i$ | $c_i$ | $w_ic_i$ |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 0.5 | 0.5 | 0.2 | 0.1 |
| 2 | 0.5 | 0.5 | 0.25 | 0.8 | 0.2 |
| 3 | 0.25 | 0.5 | 0.125 | 1.0 | 0.125 |
| background | 0.125 | | 0.125 | 0 | 0 |

The pixel is $0.425$. The four weights sum to 1.

**Units.** The product $\sigma\delta$ goes into an exponential, so it has no unit, and the density has the unit "one per length". If you change a scene from metres to centimetres, all lengths grow by 100, and the density must shrink by 100. For very small $\sigma\delta$, computing one minus an exponential loses digits. Use `-expm1(-a)`, which avoids this.

**Depth from the weights.** The same weights give a depth. Let $s_i$ be the distance of piece $i$. The average stopping distance *of the rays that stop* is $\sum_iw_is_i/\sum_iw_i$. Forgetting the division gives a value that is too small whenever part of the light passes through. And an average can mislead: if half of the weight is on a fence at 2 m and half on a wall at 8 m, the mean is 5 m, where there is nothing. The median of the stopping place or the full list of weights says more.

### Training and the gradient

Training is simple to describe. Pick random pixels from the photos. Compute their rays from the poses, render the colours and compare them with the photos by a squared error. Change the network by gradient descent. No 3D labels are needed.

It helps to know what the gradient does. Increase $\sigma_i$ a little. Two things happen.

First, piece $i$ stops more light. The derivative of $\alpha_i$ is $\delta_ie^{-\sigma_i\delta_i}$. Multiplied by $T_i$ this is $\delta_iT_{i+1}$. So the pixel gains $\delta_iT_{i+1}c_i$.

Second, less light reaches everything behind it. Each later $w_j$ and the background contain the factor $e^{-\sigma_i\delta_i}$ exactly once. The derivative of this factor is $-\delta_i$ times itself. So each later contribution shrinks at the rate $\delta_i$. Together:

```math
\frac{\partial C}{\partial\sigma_i}=\delta_i\Big(T_{i+1}c_i-\sum_{j>i}w_jc_j-T_{N+1}c_{\mathrm b}\Big).
```

**Worked example.** In the table above, take the first, dark piece. The gain is $0.5\cdot0.2=0.1$. The loss is $0.2+0.125=0.325$. The derivative is $-0.225$: more density in front makes the pixel darker. If a program forgets the second effect, it gets $+0.1$, which even has the wrong sign.

The sum over later pieces can be collected in one pass from back to front, so all derivatives together cost no more than rendering. The formula also gives two exact tests for your code. If all pieces and the background have the same colour, the pixel must have that colour for any densities. And for the last piece the derivative is $\delta_NT_{N+1}(c_N-c_{\mathrm b})$, which is zero if its colour equals the background.

**What the training cannot see.** A region hidden in every photo has weights near zero, so its gradient is near zero too. The network may put anything there. Also, a wrong shape can sometimes be hidden by clever colours that depend on the direction. Good images are therefore no proof of a good shape. To test the shape, compare with measured depth.

### Positional encoding

If we give the network the plain coordinates $(x,y,z)$, the result is blurry. Networks learn slowly varying functions first and fine detail very late. This is called **spectral bias** (Chapter 12).

NeRF therefore first maps each coordinate $p$ to waves of increasing frequency:

```math
\gamma(p)=\big(\sin(2^0\pi p),\cos(2^0\pi p),\dots,\sin(2^{L-1}\pi p),\cos(2^{L-1}\pi p)\big).
```

For $p=0.25$ and $L=2$ this is $(0.707,0.707,1,0)$. Two positions that are close have almost the same coordinate but quite different high-frequency features, so the network can easily treat them differently. NeRF uses $L=10$ for the position, which makes 60 numbers from three, and $L=4$ for the direction, since colour changes slowly with the direction.

**Why not as many frequencies as possible?** Suppose we choose the frequencies $b_j$ at random from a normal distribution with standard deviation $s$ (Tancik et al., 2020). For two positions, compare their features by the inner product. For each frequency we use $\cos a\cos b+\sin a\sin b=\cos(a-b)$ and get

```math
\gamma(x)^\top\gamma(x')=\sum_j\cos\big(2\pi b_j(x-x')\big).
```

So the similarity depends only on the distance between the positions. Such a function is a **stationary kernel** (Chapter 8 introduces kernels). Averaged over the random frequencies, it becomes a bell curve:

```math
\exp\big(-2\pi^2s^2(x-x')^2\big).
```

Now put in numbers. Let the training pixels be $1/64=0.0156$ apart. With $s=1$ neighbours have similarity $0.995$, and the network can hardly give them different colours: blurry. With $s=10$ the similarity is $0.62$. With $s=200$ it is practically zero: each training pixel is remembered on its own, and nothing is known about the space between. The laboratory below shows both failures. For very wide networks, a theory makes this link between the similarity and the learning speed exact (the neural tangent kernel, Chapter 12). For ordinary networks it is a good guide, not a proof.

### Placing the samples where they matter

Most of a ray goes through air. NeRF spends its samples in two rounds. A **coarse** round with evenly spread samples gives weights. A **fine** round puts more samples where the weights are large.

To draw samples from the coarse weights we use **inverse-CDF sampling** (Chapter 3). Divide the weights by their sum, so they are probabilities $p_i$. Add them up from the left to get cumulative values $Q_i$. Draw a random number $u$ between 0 and 1. Find the interval in which the cumulative value passes $u$, and go forward inside it in proportion:

```math
t=b_i+(b_{i+1}-b_i)\thinspace\frac{u-Q_i}{Q_{i+1}-Q_i}.
```

Here $b_i$ and $b_{i+1}$ are the ends of the interval.

**Worked example.** The boundaries are $1,2,3,4,7$ and the weights $0,2,0,6$. The probabilities are $0,\tfrac14,0,\tfrac34$, and the cumulative values $0,0,\tfrac14,\tfrac14,1$. For $u=0.125$ we are halfway through the interval from 2 to 3 and get $2.5$. For $u=0.625$ we are halfway from $\tfrac14$ to 1, in the interval from 4 to 7, and get $5.5$. For exactly $u=0.25$ a careless search picks the empty interval from 3 to 4 and divides by zero. Choose the next interval with positive probability; it gives 4. If all weights are zero, spread the samples evenly over the ray.

The fine round uses both sets of samples, sorted by distance, with new lengths $\delta_i$. See [Section 5.2 of the paper](https://arxiv.org/abs/2003.08934).

### Making it fast

The original network is evaluated around 200 times per ray, for about a million rays per image. Later methods store part of the scene in a table, so that the network can be tiny or absent.

**Instant-NGP** (2022) keeps learned feature vectors on grids of several resolutions. A fine grid would be too large, so its corners are stored in a hash table of fixed size. Two corners may share an entry. Training usually works around such collisions, because they differ from level to level. **Plenoxels** uses a sparse voxel grid without any network. **TensoRF** writes the 3D grid as a sum of products of smaller factors, like a low-rank matrix (Chapter 1).

### When it fails

| Problem | What you see | Common repair |
|---|---|---|
| Few photos | floating blobs, a wall right in front of a camera | depth hints, penalties on spread-out weights |
| Wrong poses | blur everywhere | optimize the poses too (BARF) |
| Changing light, people walking by | ghosts, wrong colours | a small vector per photo for its appearance (NeRF in the Wild) |
| Open landscape | blurry background | squeeze far space into a ball (mip-NeRF 360) |
| Moving scene | blur of the moving part | add time, or a field that maps each time to a rest state |
| Need a clean surface | rough shape | render a distance field (next section) |

**How it is scored.** Render photos that were kept out of training and compare. **PSNR** is based on the squared error of the pixels, **SSIM** compares local structure, and **LPIPS** compares features of a trained network, which is closer to human judgment. Report also where the poses of the test photos came from. If they were estimated together with the training photos, the test photos have influenced the cameras.

## Surfaces from images

### Why a simple density is biased

A NeRF gives fog, not a surface. For a robot gripper or a printed model we want the surface itself. So let the network learn a signed distance $f$ and turn it into a density for rendering.

The first idea is a bump: the density is large where $f$ is near zero. Take the logistic function $\Phi_s(x)=1/(1+e^{-sx})$. Its derivative $\phi_s$ is a bump around zero, and a larger $s$ makes it narrower. Set $\sigma(t)=\phi_s(f(r(t)))$.

This puts the surface in the wrong place. The rendering weight is $w=T\sigma$. Its derivative along the ray follows from the product rule and $T'=-\sigma T$:

```math
w'=T'\sigma+T\sigma'=T(\sigma'-\sigma^2).
```

At the surface the bump has its top, so $\sigma'=0$ and $w'=-T\sigma^2<0$. The weight is *already falling* when the ray reaches the surface. Its peak lies in front. The reason is simple: some light was stopped earlier in the front half of the bump.

### NeuS: choose the density so that the weight is right

**NeuS** (Wang et al., 2021) turns the question around. We want the weight to be a bump with its top on the surface. Which density gives that?

Along a ray that enters the object, $f$ falls from positive to negative, so $\Phi_s(f)$ falls from about 1 to about 0. This is just how a transmittance behaves. So let us *demand* that $T$ is $\Phi_s(f(t))$, divided by its value at the start so that $T=1$ there. From $T'=-\sigma T$ we get the density:

```math
\sigma(t)=-\frac{T'(t)}{T(t)}=-\frac{\frac d{dt}\Phi_s(f(t))}{\Phi_s(f(t))} .
```

Then the weight is

```math
w=T\sigma=-T'=\frac{\phi_s(f(t))\thinspace|f'(t)|}{\Phi_s(f(t_n))} .
```

For a flat surface $f'$ is constant along the ray, so the weight has its top exactly where $f=0$. When the ray leaves an object, $f$ rises and the formula would give a negative density. There the density is set to 0.

In code, no derivative is needed. The opacity of a piece is one minus the ratio of the transmittances at its ends:

```math
\alpha_i=\max\Big(\frac{\Phi_s(f_i)-\Phi_s(f_{i+1})}{\Phi_s(f_i)},\thinspace0\Big).
```

With $s=2$, $f_i=1$ and $f_{i+1}=-1$ we have $\Phi_s=0.881$ and $0.119$, so $\alpha_i=0.865$. The value $s$ is learned and grows during training: the surface becomes sharper.

**VolSDF** (Yariv et al., 2021) uses another function of the distance as density and derives a bound for the sampling error. Both methods give smoother surfaces than NeRF. Both have trouble with hair, thin wires and glass, where "one surface" is the wrong picture.

## Depth from a single image

### What one image cannot tell

Look at a photo of a car. It may be a real car at 10 m or a toy car at 40 cm. If everything, including the distances, is multiplied by the same factor, the image stays exactly the same. So a network that gives metres from one image must use knowledge about usual sizes.

There is a second ambiguity. In $u=fX/Z$, doubling both $f$ and $Z$ changes nothing. A flat wall at 4 m, taken with a focal length of 500 pixels, gives the same image as the wall at 8 m with 1000 pixels. A network trained on one phone has silently learned that phone's focal length. On a camera with a different lens, its distances are wrong by a constant factor.

There are three repairs. Give the focal length to the network. Or predict the depth for one fixed imaginary camera with focal length $f_{\mathrm c}$ and multiply by $f/f_{\mathrm c}$ (Metric3D). For $f_{\mathrm c}=1000$, a predicted 8 m on a camera with $f=500$ becomes 4 m. Or estimate the focal length from the image as well, as Depth Pro does.

### Losses that ignore what cannot be known

**Scale and shift.** Large training sets mix sources. Some give metres, others only disparity with an unknown factor and offset. MiDaS (Ranftl et al., 2019) first fits the prediction $p$ to the true disparity $d$ by a factor $a$ and an offset $b$, and only then computes the loss:

```math
\min_{a,b}\sum_i(ap_i+b-d_i)^2 .
```

This is linear regression with one feature (Chapter 7). For $p=(1,2,3)$ and $d=(1,3,8)$ the means are 2 and 4. The slope is $a=(1\cdot3+0+1\cdot4)/2=3.5$ and the offset $b=4-3.5\cdot2=-3$. The fitted values are $0.5,4,7.5$, and the loss uses the errors $-0.5,1,-0.5$. A prediction of $5p-3$ would get exactly the same loss.

**Scale only.** Let $d_i=\ln\hat z_i-\ln z_i$ be the error of the logarithm of the depth. If all depths are too large by the factor 2, every $d_i$ is $\ln2$. Eigen et al. (2014) use

```math
L=\frac1n\sum_id_i^2-\frac{\lambda}{n^2}\Big(\sum_id_i\Big)^2 .
```

With $\lambda=1$ this is the mean of the squares minus the square of the mean, which is the variance of $d$. A constant error has variance zero, so a wrong global scale costs nothing. With $\lambda=0$ it is the ordinary squared error. In our example it is $0.48$ for $\lambda=0$, $0.24$ for $\lambda=0.5$ and $0$ for $\lambda=1$.

**No labels at all.** With a video, predict the depth of one frame and the camera motion to the next. Move the pixels of the second frame to the first with the projection formulas, and compare the colours. If depth and motion are right, the images match. Moving objects and plain walls break the assumption. The scale stays unknown, unless the stereo baseline or the speed is known.

### Current models and their scores

**Depth Anything V2** (2024) trains a large teacher only on synthetic images, whose depth is exact. The teacher labels a very large number of real images, and smaller students learn from these. **Depth Pro** (2024) predicts metres without a given focal length and makes a 2.25-megapixel depth map in 0.3 s on a standard GPU, according to its authors. **MoGe** (2024) predicts a 3D point for each pixel, up to a scale and a shift.

Two scores are common. **AbsRel** is the mean of $|\hat z-z|/z$. The score $\delta_1$ is the share of pixels for which the larger of $\hat z/z$ and $z/\hat z$ is below $1.25$. A prediction of 9 m for 10 m has the relative error $0.1$ and passes. A prediction of 8 m has $0.2$ and the ratio exactly $1.25$, so it fails. Always say whether the prediction was first aligned with the truth. A model that gets its scale from the truth cannot be compared with one that predicts metres on its own.

### Laboratory: alignment, unbiased surfaces and frequency scale

The program tests three claims of the last sections: alignment removes an unknown scale and shift; the simple density puts the surface too near while NeuS does not; and the frequency scale can be too small or too large.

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

**What it shows.** For the alignment, the fitted factor and offset were 2.6688 and −2.1337, and the mean relative error was 0.0405. Replacing the prediction by $5p-3$ did not change the error. For depths wrong by the factor 3.7 with 10% noise, the squared log error was 1.72 and the scale-invariant loss 0.010.

The true surface is at 2.000. The table shows where the rendering weight has its peak.

| Ray | $s$ | Simple density | NeuS |
|---|---:|---:|---:|
| straight | 10 | 1.952 | 2.000 |
| at an angle (cosine 0.4) | 10 | 1.738 | 2.000 |
| at an angle (cosine 0.4) | 40 | 1.935 | 2.000 |

A sharper function makes the bias smaller but does not remove it.

The third part fits a sum of two waves, with frequencies 3 and 20, from 64 points.

| Frequency scale $s$ | 1 | 10 | 25 | 200 |
|---|---:|---:|---:|---:|
| PSNR between the training points (dB) | 12.6 | 59.4 | 18.5 | 4.9 |

At scale 1 the fast wave is not learned. From scale 10 on, the training points themselves are fitted almost perfectly (above 100 dB), so the drop at 25 and 200 is pure overfitting between them.

## 3D Gaussian splatting

NeRF asks a network hundreds of times per ray. **3D Gaussian splatting** (Kerbl et al., 2023) stores the scene as a long list of soft, coloured, half-transparent blobs, often millions of them. To draw an image, each blob is thrown onto the image plane like a snowball that leaves a soft spot, a "splat". Nothing has to be searched along rays, so drawing is fast.

### One blob

A blob is a 3D Gaussian: a centre $\mu$ and a covariance matrix $\Sigma$ (Chapter 3). The covariance says how far the blob spreads in each direction. A flat, long blob covers a piece of wall much better than many small balls.

Training changes the numbers by gradient steps. If we changed the six entries of $\Sigma$ freely, a step could produce a matrix with a negative variance in some direction, which has no meaning. So the blob stores a rotation $R$ (as a quaternion) and three axis lengths, the diagonal of $S$, and builds

```math
\Sigma=RSS^\top R^\top .
```

For any vector $v$ we have $v^\top\Sigma v=\Vert S^\top R^\top v\Vert^2\ge0$, so the variance is never negative, whatever the training does. The axis lengths are stored as logarithms, which keeps them positive.

The colour may depend on the viewing direction. It is stored by **spherical harmonics**, which are for directions on a sphere what sine and cosine waves are for a circle. Degree 0 is one constant, degree 1 adds 3 functions, degree 2 adds 5 and degree 3 adds 7. That makes 16 numbers for each of red, green and blue.

In total a blob has $3$ (centre) $+3$ (lengths) $+4$ (quaternion) $+1$ (opacity) $+48$ (colour) $=59$ numbers. A million blobs with 4 bytes per number need 236 MB. Most of it is colour.

### Projecting a blob to the image

First move the blob into the camera frame. With the world-to-camera rotation $W$ and translation $t$, the centre becomes $\mu_c=W\mu+t$ and the covariance $W\Sigma W^\top$. The translation moves the blob without changing its shape.

If the projection were a linear map $A$, the covariance in the image would be $A\Sigma A^\top$. But we divide by the depth, which is not linear. So we replace the projection near the centre by its best linear approximation. This matrix of derivatives is the **Jacobian** $J$. For $u=f_xx/z$ the derivative with respect to $x$ is $f_x/z$, and with respect to $z$ it is $-f_xx/z^2$. The same holds for $v$:

```math
J=\begin{bmatrix}f_x/z&0&-f_xx/z^2\\0&f_y/z&-f_yy/z^2\end{bmatrix},\qquad\Sigma'=JW\Sigma W^\top J^\top .
```

This is known as the **EWA** projection, after "elliptical weighted average" (Zwicker et al., 2001).

**Worked example.** In camera coordinates the centre is $(1,0.5,2)$ m. The focal lengths are 200 and 160 pixels. The three coordinates vary independently, with variances $0.04,0.01,0.09$ square metres. The centre lands at $(200\cdot1/2,160\cdot0.5/2)=(100,40)$. The rows of $J$ are $(100,0,-50)$ and $(0,80,-20)$. Then

```math
\begin{aligned}
\text{variance of }u&:\ 100^2\cdot0.04+(-50)^2\cdot0.09=400+225=625,\\
\text{variance of }v&:\ 80^2\cdot0.01+(-20)^2\cdot0.09=64+36=100,\\
\text{covariance}&:\ (-50)(-20)\cdot0.09=90 .
\end{aligned}
```

The blob is 25 pixels wide and 10 pixels high (one standard deviation). Why do $u$ and $v$ vary together, although $x,y,z$ do not? Both are divided by the same depth. A deeper point moves towards the image centre in both coordinates.

This check computes the derivatives by small steps and compares.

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

### Drawing the image

At a pixel $p$, a blob with opacity $o_i$ is strongest at its projected centre $\mu_i'$ and fades outwards:

```math
\alpha_i=o_i\exp\Big(-\tfrac12(p-\mu_i')^\top\Sigma_i'^{-1}(p-\mu_i')\Big),\qquad C=\sum_ic_i\alpha_i\prod_{j< i}(1-\alpha_j).
```

The second formula is the same as for NeRF: front to back, each blob takes its share of the remaining light. For example, let $o=0.8$, the variances in the image 4 and 1, and the pixel 2 to the right and 1 below the centre. The exponent is $-\tfrac12(4/4+1/1)=-1$, so $\alpha=0.8\cdot0.368=0.294$.

The blobs must be in order of depth. The original program divides the image into tiles of $16\times16$ pixels. It notes for each blob which tiles it touches, up to three standard deviations. Then it sorts all pairs of tile and blob once by tile and depth on the graphics card. Each tile goes through its own list and stops when almost no light is left. The cost depends on how many blobs overlap each tile.

For training, the lists are walked back to front, and all parameters get their gradient, by the formula that we derived for NeRF.

### Training and changing the number of blobs

The blobs start at the points from structure from motion. The loss is a mixture of the absolute colour error and a structure term:

```math
L=0.8\thinspace L_1+0.2\thinspace(1-\mathrm{SSIM}).
```

Gradient descent can move and reshape blobs, but it cannot create one. So every few hundred steps the program applies fixed rules. If a blob's position still gets a large gradient, something is not yet described well there. A *small* blob is then copied (**clone**), because an area is missing. A *large* one is replaced by two smaller ones (**split**), because it covers too much detail. Almost transparent blobs are deleted (**prune**). From time to time all opacities are set to a low value. The useful blobs recover, the floating ones do not and are deleted.

These rules are not part of the gradient. A later method, **3DGS-MCMC** (Kheradmand et al., 2024), replaces them. It adds noise to the updates, so the blobs behave like random samples of the scene, and moves nearly transparent ones to where they are useful. According to the authors this improves quality, depends less on the start, and lets us fix the number of blobs in advance.

### Laboratory: gradients, poses, sampling and elimination

This program checks several derivations of the chapter on small cases: the Jacobian against small steps, the scale ambiguity, the complete derivative of the rendered colour, the pose example with both conventions, inverse-CDF sampling with empty intervals, and the elimination of points in bundle adjustment.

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

All checks passed. The derivative formula agrees with finite differences to nine decimals, and solving the small camera system first gives the same step as solving the full system.

### NeRF or Gaussian splatting?

| | NeRF | Gaussian splatting |
|---|---|---|
| Scene | function in a network or grid | list of blobs |
| Drawing | many evaluations per ray | project, sort, blend; real time |
| Memory | small (a few MB for a plain network) | large (often hundreds of MB) |
| Editing | hard, since the scene is spread over the weights | easy: select blobs, move or delete them |
| Start | none needed | needs starting points, usually from structure from motion |
| Reflections, fisheye lenses | natural, because it follows rays | needs extensions |
| Surface | rough; use NeuS or VolSDF | rough; use flat blobs (2DGS) |

Typical problems of Gaussian splatting are floating blobs where no camera looked, a sudden change when two blobs swap their order (**popping**), and jagged or thin structures when zooming. The next section treats the last two.

**2D Gaussian splatting** (Huang et al., 2024) makes each blob a flat disk. A disk has a clear normal and a clear intersection with a ray, so depth is the same from all views and a mesh can be extracted. The price is some image quality.

*Likely follow-up: "The images got better. Is the geometry better?"* Not necessarily. A wrong exposure, a small calibration error or a moving object can be absorbed by strange blobs. Test it separately: keep verified camera poses fixed, compare depth with a laser scan where you have one, and look at views far from the training path.

## Zooming without artefacts

### Why a point is the wrong question

A pixel is not a point. It collects light from a small area, and the rays of this area form a cone that gets wider with distance. If a renderer looks only along the central ray, a distant fence may be hit in one pixel and missed in the next, and it flickers when the camera moves. This is **aliasing** (Chapter 50).

**Mip-NeRF** (Barron et al., 2021) asks for the *average* of the features over a piece of the cone. It describes the piece by a Gaussian with mean $\mu$ and variance $\sigma^2$. The average of a wave over a Gaussian has a simple form:

```math
\mathbb E[\sin(\omega x)]=\sin(\omega\mu)\thinspace e^{-\omega^2\sigma^2/2}.
```

Here is why. Write $x=\mu+\sigma z$ with $z$ from the standard normal distribution. Then $\sin(\omega x)=\sin(\omega\mu)\cos(\omega\sigma z)+\cos(\omega\mu)\sin(\omega\sigma z)$. The second part averages to zero, because $z$ and $-z$ are equally likely. It remains to find $g(a)$, the average of $\cos(az)$. Its derivative is $g'(a)=-\mathbb E[z\sin(az)]$. The normal density $\phi$ satisfies $\phi'(z)=-z\phi(z)$, so integration by parts turns this into $g'(a)=-a\thinspace\mathbb E[\cos(az)]=-a\thinspace g(a)$. With $g(0)=1$ the solution is $g(a)=e^{-a^2/2}$. Here $a=\omega\sigma$.

Now read the formula. If the wave is long compared with the spread, the factor is near 1 and nothing changes. If it is short, positive and negative parts cancel and the factor is near 0. So detail that the pixel cannot resolve disappears by itself. With $\sigma=0.02$, the frequencies $\pi$, $16\pi$ and $256\pi$ get the factors $0.998$, $0.603$ and $0.000$.

**Mip-NeRF 360** adds three ideas for open scenes. Points at a distance $\Vert x\Vert>1$ are moved to the distance $2-1/\Vert x\Vert$ in the same direction, so 10 becomes 1.9 and 100 becomes 1.99, and the whole world fits in a ball of radius 2. A small **proposal network** decides where to put samples. A **distortion loss** punishes weights that are spread out along a ray, which removes floating fog. **Zip-NeRF** brings such ideas to hash grids.

### The same problem for blobs

During training, nothing stops a blob from becoming thinner than any training photo could show. From the training distance this looks fine. When we zoom in, we see thin needles.

**Mip-Splatting** (Yu et al., 2023) limits the thinness. It works out how finely the training photos sampled each blob, and blurs the blob with a small ball of variance $s^2$ of that size. Blurring adds variances, so $\Sigma$ becomes $\Sigma+s^2I$. The blob is now larger, so it would also be too strong. To keep its total amount, multiply the opacity by

```math
\sqrt{\frac{\det\Sigma}{\det(\Sigma+s^2I)}},
```

because the integral of $e^{-\frac12x^\top\Sigma^{-1}x}$ is proportional to $\sqrt{\det\Sigma}$. If a round blob has variance $s^2$ itself, each variance doubles, and the factor is $\sqrt{1/8}=0.354$. A second filter in the image imitates the area of a pixel.

### When the linear approximation is too rough

EWA replaces the projection by a linear map at the centre of the blob. For a large blob close to the camera this is wrong, because its near half is enlarged much more than its far half. So the average of the projected points is not the projection of the centre.

The **unscented transform** (Julier and Uhlmann, 2004) uses a few test points instead of a derivative. In one dimension with standard deviation $\sigma$ take the centre and two points at $\mu\pm\sqrt3\thinspace\sigma$, with weights $\tfrac23,\tfrac16,\tfrac16$. Send all three through the exact function and take the weighted mean and variance.

**Worked example.** Let $u=100/z$, with $z$ around 2 and standard deviation $0.5$. The linear method gives the mean $100/2=50$. The test points are $2$, $2.866$ and $1.134$, with images $50$, $34.9$ and $88.2$. The weighted mean is $33.3+5.8+14.7=53.8$. A second-order expansion of the true mean gives $50(1+0.25/4)=53.1$. So the test points see the shift that the linear method misses.

**3DGUT** (Wu et al., 2024) uses this in a rasterizer. It needs only the projection function, not its derivative, so fisheye lenses and rolling shutters are easy. Other methods follow rays through the blobs: **3D Gaussian Ray Tracing** (2024), which allows mirrors and shadows, and **EVER** (2024), which integrates ellipsoids of constant density exactly and has no popping. EVER reports about 30 frames per second at 720p on one graphics card. So the choice is between speed and correct visibility.

### Laboratory: averaged waves, filtered blobs and better projections

The program compares the formula for the averaged wave with a random average, applies the 3D filter to one blob, and compares both projections with one million random points.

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

**What it shows.** The averaged waves agree with the formula, for instance $0.3544$ from samples and $0.3546$ from the formula at $16\pi$. The filter raised the smallest standard deviation from 0.020 to 0.028 and lowered the opacity from 0.8 to 0.514, with the same total amount as before.

| Blob | Error of the projected mean, EWA | Unscented |
|---|---:|---:|
| 3 m away | 0.04 pixels | 0.03 pixels |
| 1 m away | 0.52 pixels | 0.03 pixels |
| 1 m away, 2.5 times larger | 3.28 pixels | 0.08 pixels |

The errors of the *covariance* were similar for both methods, up to about 2%. So the gain is in the position. The comparison uses only points with $z>0.3$, because a point near the camera plane would be projected to infinity.

## Networks that output geometry directly

### From images to point maps

Structure from motion is a chain of steps, and it fails if one step fails, for instance when two photos hardly overlap. Since 2023, networks do the whole job at once.

**DUSt3R** (2023) takes two images and predicts a **point map** for each: for every pixel, a 3D point. Both maps use the frame of the *first* camera. This is the trick. The network has to understand the relative pose to do this, but nobody has to state it. It also predicts a confidence for each pixel. The loss is confidence times error, minus a constant times the logarithm of the confidence. So the network may give low confidence to the sky, but it pays a price for doing so.

The cameras can be read off the result. In the first map each pixel has its point $(X,Y,Z)$. Since $u-c_x=f\thinspace X/Z$ for every pixel, $f$ is the slope of a line through zero, found by least squares. The pose of the second camera follows from the known points and their pixels by PnP.

| Method | What it adds |
|---|---|
| MASt3R (2024) | local features for exact matching |
| VGGT (2025) | one pass for one up to hundreds of images: cameras, depth, points, tracks |
| $\pi^3$ (2025) | no special first image, so the order of the images does not matter |
| CUT3R (2025) | processes a stream, keeps a memory and outputs metres |

The classical side also improved. **GLOMAP** (2024) estimates all cameras together instead of one after another. Its authors report accuracy at the level of COLMAP or better, and a much shorter time. A common mixture is to start from a network and then run bundle adjustment.

### Aligning two point sets

Predicted points come in their own frame and scale. To compare them with the truth, we look for the scale $s$, rotation $R$ and shift $t$ that bring points $a_i$ closest to their partners $b_i$:

```math
\min_{s,R,t}\sum_i\Vert sRa_i+t-b_i\Vert^2 .
```

There is an exact solution (Umeyama, 1991). We find it in three steps.

*Shift.* For fixed $s$ and $R$, the best $t$ makes the mean error zero, so $t=\bar b-sR\bar a$ with the means $\bar a$ and $\bar b$. From now on let $a_i$ and $b_i$ have their means subtracted.

*Rotation.* Expand the square: $\Vert sRa_i-b_i\Vert^2=s^2\Vert a_i\Vert^2-2s\thinspace b_i^\top Ra_i+\Vert b_i\Vert^2$. A rotation keeps lengths, so $R$ appears only in the middle term. We must make $\sum_ib_i^\top Ra_i$ as large as possible. Collect the data in the matrix $M=\frac1n\sum_ib_ia_i^\top$ and take its SVD $M=UDV^\top$ (Chapter 1). The sum, divided by $n$, is

```math
\mathrm{tr}(R^\top M)=\mathrm{tr}(R^\top UDV^\top)=\mathrm{tr}(V^\top R^\top U\thinspace D).
```

The matrix $V^\top R^\top U$ is orthogonal, so its diagonal entries are at most 1. The entries of $D$ are not negative. So the best possible case is that it is the identity, which means $R=UV^\top$. If $UV^\top$ has determinant $-1$, it is a mirror image and not a rotation. Then flip the sign of the direction with the smallest singular value: $R=U\thinspace\mathrm{diag}(1,1,-1)\thinspace V^\top$.

*Scale.* What remains is $s^2v-2s\thinspace m$, with $v=\frac1n\sum_i\Vert a_i\Vert^2$ and $m$ the best trace, which is the sum of the singular values (with a minus for a flipped one). Setting the derivative $2sv-2m$ to zero gives $s=m/v$.

**Worked example** in the plane. Let $a$ be $(1,0),(0,1),(-1,0),(0,-1)$, and $b$ be $(0,2),(-2,0),(0,-2),(2,0)$. The means are zero. The sum of $b_ia_i^\top$, divided by 4, is

```math
M=\begin{bmatrix}0&-1\\1&0\end{bmatrix}.
```

This is itself a rotation by 90 degrees, so both singular values are 1 and $R=M$. The mean squared length is $v=1$, and $s=(1+1)/1=2$. Indeed $b$ is $a$ turned by 90 degrees and doubled.

This alignment is used to score SLAM paths, inside ICP, and to join partial reconstructions. The laboratory applies it to 500 points.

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

The prediction had been made with the scale 0.37 and 1 cm of noise. The program found the scale $2.7034$, where $1/0.37=2.7027$ is the truth, and an error of the rotation matrix of 0.0009. The remaining error was 0.0467. This is what we expect: the noise of 0.01 is enlarged by $1/0.37$, and three coordinates give another $\sqrt3$, which makes $0.0468$.

### Where the field stands (2024–2026)

Three changes are worth knowing. Networks such as DUSt3R and VGGT give cameras and points in seconds and often replace or start structure from motion. Chapter 155 describes SLAM systems built on them. Gaussian splatting has taken over most real-time view synthesis, and current work makes it more correct: less aliasing, better placement of blobs, clean surfaces, real lenses. And depth from one image has general models, whose open problems are exact metres on unknown cameras and sharp edges. Chapter 157 covers the generation of 3D scenes.

Open questions are accuracy over long distances, where small errors add up, exact scale without extra sensors, and how much bundle adjustment still helps after a good network. The geometry has not changed. All these systems are tested by projection, triangulation and alignment, and interviews still start there.

## Implementation laboratory

The last program puts the main algorithms side by side: projection and back, the eight-point algorithm, triangulation and stereo, volume rendering with its gradient, inverse-CDF sampling, the projection of a Gaussian, and a small image fitted with and without Fourier features.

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

**What it shows.** Going to pixels and back gave an error of $9\cdot10^{-16}$, which is rounding. The eight-point algorithm with noisy matches had a mean Sampson error (a first-order estimate of the squared distance to the epipolar line) of 0.031 square pixels. Triangulated points were off by 5.2 cm (root mean square).

For stereo, the program accepts only disparities of at least 0.5 pixels. This is not a detail. Depth is one over the disparity, and with Gaussian noise the disparity can come arbitrarily near zero. Without a limit the depth has no finite variance, and a simulated number would depend on luck. For the same reason the projection comparison uses only points with a positive minimum depth.

For a constant density of 0.5 over a ray from 2 to 6, the weights sum to $0.864665=1-e^{-2}$. The derivative passed PyTorch's numerical check. Inverse-CDF sampling put 83.35% of the samples into the two heavy intervals; 83.33% was expected.

The small image network reached 13.8 dB from plain coordinates and 37.5 dB with Fourier features on a processor ($32\times32$ pixels, 700 steps). The program uses a larger setting when it finds a graphics card ($128\times128$ pixels, 2,000 steps), and there we measured 14.5 and 40.2 dB. The last digit can differ between machines. These values are for the training pixels. They show that the features make fitting easier. They do not show how well the network fills in unseen pixels.

## Interview questions with model answers

**"Write the projection of a world point to pixels."** In homogeneous coordinates, $\lambda\tilde p=K[R\mid t]\tilde X$. Read it in three steps. Move the point into the camera frame, $X_c=RX_w+t$. Divide by the depth $z$. Multiply by the focal lengths and add the principal point. Then say which conventions you use: whether the pose is world-to-camera, and which way the axes point.

**"Derive the epipolar constraint."** From $X_2=RX_1+t$, the vectors $X_2$, $t$ and $RX_1$ form a triangle, so they lie in one plane. The product $t\times RX_1$ is at a right angle to it, so $`X_2^\top[t]_\times RX_1=0`$. Dividing by the depths gives $x_2^\top Ex_1=0$ with $`E=[t]_\times R`$. In pixels the matrix is $F=K_2^{-\top}EK_1^{-1}$.

**"How does the stereo depth error grow with distance?"** With the square: $\sigma_Z\approx Z^2\sigma_d/(fb)$. It follows from $Z=fb/d$, whose derivative has the size $fb/d^2=Z^2/(fb)$. A wider baseline, a longer focal length or a better match reduces it.

**"Derive NeRF's rendering weights."** In a small step $dt$, a share $\sigma\thinspace dt$ of the remaining light is stopped, so $T'=-\sigma T$. With constant density in each interval, interval $i$ stops the share $\alpha_i=1-e^{-\sigma_i\delta_i}$ of what arrives. What arrives is $T_i=\prod_{j< i}(1-\alpha_j)$. So the weight is $T_i\alpha_i$, and the colour is the weighted sum of the sample colours.

**"Why positional encoding?"** A plain network learns slow changes first and sharp detail very slowly. Sines and cosines of many frequencies place neighbouring points far apart in the input, so sharp detail becomes easy to express.

**"How does Gaussian splatting render, and why is it fast?"** Each blob is projected to a 2D Gaussian with covariance $JW\Sigma W^\top J^\top$. The blobs are assigned to image tiles, sorted by depth and blended from front to back. No network is evaluated along rays, and empty space costs nothing.

**"NeRF or Gaussian splatting for a robot's map?"** Splatting draws in real time and can be extended blob by blob, but it needs more memory and its surface is rough. A NeRF is compact and slower. For collision checking neither is ideal. The planner asks "how far is the nearest obstacle?", so keep an occupancy grid or a signed distance field as well.

## Hard interview questions with worked answers

3D vision interviews combine geometry on the whiteboard with questions about why a numerical method behaves as it does. These twelve follow that pattern. The program after them checks the numbers.

**Q1 (math). "A camera has a horizontal field of view of 90 degrees and images 1,920 pixels wide. What is its focal length in pixels, and where does a point 10 m ahead and 2 m to the right appear?"**

Half the image width and the focal length are the two short sides of a right triangle, and the angle at the camera is half the field of view. So $\tan45^\circ=960/f$, and $f=960$ pixels. Take the principal point at the image centre, $c_x=960$. The point has $X/Z=0.2$, so $u=960\cdot0.2+960=1152$.

A useful addition: one pixel corresponds to $Z/f$ metres sideways. At 10 m this is about 1 cm, at 100 m about 10 cm. All of this assumes that the lens distortion has been removed.

**Q2 (math). "How many degrees of freedom does the essential matrix have, and why do we normalize coordinates in the eight-point algorithm?"**

The rotation has 3 and the translation has 3, but the length of the translation cannot be seen in images. That leaves 5. In matrix terms, one singular value is zero and the other two are equal.

The eight-point algorithm writes one linear equation per match and solves for the nine entries. In pixels, a product such as $u'u$ is about $10^6$, while the last entry of the row is 1. A solver then works with columns of very different size, and small errors in the large ones hide the small ones. The laboratory measured the ratio of the largest to the eighth singular value: $3.8\times10^6$ in pixels and 93 after normalization. To normalize, shift the points to mean zero and scale them to average distance $\sqrt2$ (Hartley, 1997). Afterwards undo the change and enforce rank 2. With wrong matches, put a five-point solver inside RANSAC.

**Q3 (depth). "Why can bundle adjustment be solved although it has millions of variables?"**

Because each measurement involves only one camera and one point. Bundle adjustment minimizes the squared reprojection errors, and each Gauss–Newton step solves $J^\top J\delta=-J^\top r$. No measurement connects two points. So the part of $J^\top J$ that belongs to the points consists of separate $3\times3$ blocks, which are inverted one by one.

This lets us eliminate the points first (Schur complement). What remains is a system with six unknowns per camera. For 100 cameras and 50,000 points, 150,600 unknowns become 600. Then each point is recovered by a tiny computation. For very many cameras the reduced system is itself sparse. A robust loss limits the damage from wrong matches, and a robot that runs for hours keeps only a window of recent keyframes.

**Q4 (depth). "Which representation of a rotation should a network output?"**

Euler angles jump from 180 to $-180$ degrees, and they lose a degree of freedom in some positions (gimbal lock). Quaternions have two values for each rotation, $q$ and $-q$, so somewhere a continuous choice must jump. Zhou et al. (2019) proved that every representation with four or fewer numbers has such a jump. A network is a continuous function and learns a jump badly.

Their solution outputs two 3-vectors. Normalize the first. Remove from the second its part along the first, and normalize it. The third column is the cross product. Another good way is to output nine numbers and take the nearest rotation by SVD. Measure the error by the angle between the rotations: the angle $\theta$ of $R_{\mathrm{pred}}^\top R_{\mathrm{true}}$, from $\cos\theta=(\mathrm{tr}-1)/2$. If you use quaternions, choose the sign that is closer to the target. For a symmetric object, several rotations are correct, and the loss must accept each of them.

**Q5 (math). "Show that NeRF's weights along a ray sum to at most one."**

After interval $i$ the remaining light is $T_{i+1}=T_i(1-\alpha_i)$. So the weight is $w_i=T_i\alpha_i=T_i-T_{i+1}$: what was there before minus what is there after. In the sum all middle terms cancel:

```math
\sum_{i=1}^Nw_i=T_1-T_{N+1}=1-T_{N+1}\le1 .
```

The missing part $T_{N+1}$ is the light that passes through everything, and it shows the background. So the weights and $T_{N+1}$ together are a probability distribution over where the ray ends. That is why we may draw samples from the weights and use them to compute an expected depth.

**Q6 (math). "Why do networks for depth from one image use a scale-invariant loss?"**

A doll's house seen from near and a real house seen from far give the same photo. Only learned knowledge about object sizes tells them apart. If the training data come from many cameras, the loss should not punish the network for an unknown factor.

Let $d_i=\log\hat z_i-\log z_i$. Multiplying all predictions by $c$ adds $\log c$ to every $d_i$. The variance of the $d_i$ does not notice an added constant. Eigen et al. (2014) used

```math
\frac1n\sum_id_i^2-\frac{\lambda}{n^2}\Big(\sum_id_i\Big)^2 .
```

For $\lambda=1$ this is exactly the variance, so only the relative structure counts. For $\lambda=0$ it is the usual squared error. They used $\lambda=0.5$. At deployment the metres must come from somewhere: the known height of the camera, a second sensor, or training on metric data with the camera's focal length as an input.

**Q7 (math). "Why does PointNet use max pooling, and what does it miss?"**

A point cloud is a set, and the order in the file has no meaning. PointNet applies the same small network $h$ to each point and takes the maximum of each feature over all points: $f=\gamma(\max_ih(x_i))$. A maximum does not depend on the order. Given enough features, such functions can approximate any continuous function of a set (Qi et al., 2017).

Each feature keeps only the one point that wins, so the result changes little when other points are missing. But each point goes through $h$ alone, and the network never compares two neighbours directly. Fine local shape is lost. PointNet++ groups points into neighbourhoods and applies PointNet to each, again and again. Driving systems with large clouds often prefer voxels or pillars.

**Q8 (math). "Derive the closed-form step of checkerboard calibration."**

Put the board in the plane $Z=0$. Then the third column of the rotation is multiplied by zero, and the projection is a homography $H\simeq K[r_1\ r_2\ t]$. We can measure $H$ from the corners. Up to a common factor, $r_1=K^{-1}h_1$ and $r_2=K^{-1}h_2$. These are two columns of a rotation, so they are orthogonal and have equal length. With $\omega=K^{-\top}K^{-1}$ this reads

```math
h_1^\top\omega h_2=0,\qquad h_1^\top\omega h_1=h_2^\top\omega h_2 .
```

Both equations are linear in the six entries of the symmetric matrix $\omega$, which count as five unknowns because the scale is free. Each view gives two equations, so three views are enough. Solve by SVD, get $K$ from $\omega$ by a Cholesky factorization, then the poses. Finally refine everything, including distortion, by minimizing the reprojection error. A view parallel to the image says nothing about the focal length: it only shows the ratio of focal length to distance. The laboratory recovered $(820,790,330,250)$ exactly without noise, and within about 4 pixels with 0.3 pixels of noise.

**Q9 (debugging). "After a refactor, the triangulated points got worse. The only change was the unit of one camera's projection matrix. The geometry is the same. Why?"**

Multiplying a projection matrix by a constant does not change where points appear. But the linear method (DLT) does not minimize pixel errors. It minimizes the length of $AX$, and the rows of that camera have become longer. So this camera now has more weight, and the solution follows its noise. In the laboratory, a factor of 1,000 on one matrix raised the sum of squared reprojection errors per point from about 0.24 to 0.475 square pixels.

The fix: scale all matrices in the same way, for example so that the third row of the left $3\times3$ block has length one. Then refine with a few Gauss–Newton steps on the reprojection error, which does not depend on the scale. That brought it to 0.237.

**Q10 (math). "Why can't we put a signed distance function into NeRF by making the density a bump around zero?"**

The weight is density times remaining light. The bump is symmetric around the surface, but the remaining light falls along the ray. So the product has its maximum *in front of* the surface. The error is larger for a slanted ray, which stays in the bump for longer.

NeuS goes the other way. It chooses the remaining light first, $T(t)=\Phi_s(f(t))$ up to a constant, where $\Phi_s$ is a sigmoid, and $f$ is the signed distance. The density that produces it is $\rho=\max(-\frac{d}{dt}\log\Phi_s(f(t)),0)$. The weight is $\rho T=-T'$, which is the slope of the sigmoid, and that is steepest at $f=0$. In the laboratory, for a slanted ray that meets the surface at 2, the bump put the maximum at 1.738 and NeuS at 2.000.

**Q11 (depth). "Users zoom into a Gaussian-splat scene and see shimmering and thin needles. Explain and fix it."**

The training photos show details only down to their pixel size. Nothing in the loss stops a blob from being thinner, since no photo would show it. Zooming in shows it. The original renderer also widens every blob by a fixed number of pixels, which does not fit other image scales.

Mip-Splatting repairs both. It blurs each blob in 3D by an amount $s$ given by the finest training view: $\Sigma+s^2I$, with the opacity multiplied by $\sqrt{\det\Sigma/\det(\Sigma+s^2I)}$. And it uses a filter in the image that imitates the area of a pixel. If the artefacts are near the edges of a wide lens, the cause may be the linear projection instead. In the laboratory the unscented transform cut the position error of a large near blob from 3.28 to 0.08 pixels.

**Q12 (depth). "A model that outputs metres from one image works on the phone it was trained on. On a new phone it is wrong by a constant factor. Why?"**

An object of size $S$ at distance $Z$ covers $fS/Z$ pixels. If $f$ and $Z$ both double, the image is the same. So the network can only answer in metres if it knows $f$, and it has silently learned the $f$ of the training phone. A new phone with a focal length of twice the size makes everything look twice as near.

Give the focal length to the model as an input. Or predict for a standard camera with focal length $f_{\mathrm c}$ and multiply by $f/f_{\mathrm c}$. Or estimate $f$ from the image. To confirm the diagnosis, plot predicted against true depth on the new phone: the points should lie on a line through zero with slope $f_{\text{train}}/f_{\text{new}}$. A cropped or resized photo changes $f$ in pixels as well, and it causes the same error.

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

## More practice, from easy to hard

Several of these exercises are modelled on questions collected in public lists: a [collection of robotics and self-driving questions](https://gist.github.com/sunsided/b76260626cefb7512a9b3579f1c9660e), [lidar processing](https://resources.skill-lync.com/branches/automobile-engineering/questions/adas-autonomous/lidar-point-cloud-processing), [computer-vision interview reports](https://static.glassdoor.fr/Interview/computer-vision-interview-questions-SRCH_KO0,15_IP45.htm), and [calibration and geometry for autonomy](https://prachub.com/concepts/camera-calibration-and-3d-geometry-for-autonomy). We cannot confirm where or how often they were asked. The wording and the numbers here are our own. Try each one before you read the solution.

### Warm-up

**Exercise 51.10.** A camera has $f_x=f_y=500$ and principal point $(320,240)$. Where does the point $(1,-0.4,5)$ m, given in the camera frame, appear? Name a second point with the same pixel.

*Solution.* $u=500\cdot0.2+320=420$ and $v=500\cdot(-0.08)+240=200$. Every point on the same ray has this pixel, for example $(2,-0.8,10)$. One image does not contain the depth.

**Exercise 51.11.** You resize the photo of that camera to half its width and height. What are the new focal length and principal point? What changes if you instead cut away the left 100 columns?

*Solution.* Resizing halves everything measured in pixels: $f=250$ and principal point $(160,120)$, up to a shift of a fraction of a pixel that depends on where the program puts pixel centres. Cutting does not change the size of anything, so $f$ stays 500, and only $c_x$ becomes $220$. Forgetting this step after preparing images for a network is a common error.

**Exercise 51.12.** A world-to-camera pose has $R=I$ and $t=(0,0,5)$. Where is the camera, and does it see the world origin?

*Solution.* The centre is $-R^\top t=(0,0,-5)$. The origin has camera coordinates $(0,0,5)$. Its depth is positive, so it is in front of the camera, 5 m away.

**Exercise 51.13.** A lidar pulse returns after 400 ns. How far is the object? How large is the error in distance if the clock is wrong by 0.2 ns?

*Solution.* Light travels 0.3 m per nanosecond, and the path goes there and back. The distance is $0.3\cdot400/2=60$ m. The error is $0.3\cdot0.2/2=0.03$ m. It is the same at every distance, unlike the error of stereo.

**Exercise 51.14.** Two pieces along a ray have $\alpha_1=0.25$ and $\alpha_2=0.8$, with brightness 1 and 0.5. The background is black. What is the brightness of the pixel? What is it with a white background?

*Solution.* The weights are $0.25$ and $0.75\cdot0.8=0.6$. The pixel is $0.25\cdot1+0.6\cdot0.5=0.55$. The light that remains is $0.75\cdot0.2=0.15$, so a white background adds 0.15 and gives $0.70$.

### Cameras and two views

**Exercise 51.15.** Your colleague calibrates a camera in millimetres and gets a translation $t=(100,0,0)$. Your code uses metres. Which of $K$, $R$ and $t$ must change?

*Solution.* Only $t$, which becomes $(0.1,0,0)$. $R$ has no unit. $K$ is in pixels, and the ratios $x/z$ do not depend on the unit. If $t$ is forgotten, the reprojection error can still look perfect, because it does not notice a common scale of points and translation. Only a known length reveals the error.

**Exercise 51.16.** Explain the difference between a fundamental matrix, an essential matrix and a homography. Which one do you use for photos of a painting taken by two unknown cameras?

*Solution.* $F$ and $E$ map a point to a *line* in the other image: they hold for any scene, but do not say where on the line the match lies. $F$ works with pixels and has 7 degrees of freedom. $E$ needs calibrated cameras and has 5. A homography maps a point to a *point* and has 8. It holds only if the scene is a plane or the camera only rotated. A painting is flat, so use a homography. $F$ cannot be determined from points on one plane.

**Exercise 51.17.** Two cameras have the same orientation, and the second is 0.5 m to the right of the first. In normalized coordinates the first image shows a point at $(0.1,0.2)$. Which of the matches $(0.05,0.2)$, $(0.05,0.25)$ and $(0.15,0.2)$ are possible? How deep is the point for the possible one?

*Solution.* The epipolar line is $y=0.2$, so $(0.05,0.25)$ is impossible. When the camera moves right, the point moves left by $0.5/Z$. For $(0.05,0.2)$ this gives $0.5/Z=0.05$ and $Z=10$ m. The match $(0.15,0.2)$ is on the line but would need $Z=-10$ m, behind the cameras. So the constraint rejects many wrong matches, but not all, and the sign of the depth is a second test.

**Exercise 51.18.** Forty percent of your matches are wrong. How many rounds of RANSAC does a five-point solver need for 99% success, and how many does an eight-point solver need? One round takes 0.1 ms. Is this fast enough for a camera with 30 images per second?

*Solution.* With $w=0.6$ we have $w^5=0.0778$ and $w^8=0.0168$. The formula gives 57 rounds and 272 rounds. That is 5.7 ms and 27.2 ms. An image arrives every 33 ms. The five-point version leaves time for other work, the eight-point version hardly does. In practice both need more rounds, because a sample of good but noisy matches can still give a poor model.

**Exercise 51.19.** Relative poses between images 1 and 2 have a translation of length one, and so do those between 2 and 3. May you add them to get the camera path?

*Solution.* Not directly. From two images the length of each step is unknown and was simply set to one. The real steps may be 1 m and 3 m. Triangulate points from images 1 and 2, find them again in image 3, and compute the pose of camera 3 from these points by PnP. All steps then share one scale. The one common scale still needs a known length, a stereo pair, or an inertial sensor.

### Point clouds and lidar

**Exercise 51.20 (coding).** Write a function that turns a point cloud into voxels and keeps the mean of each voxel. What is its cost? What goes wrong with `astype(int)`?

*Solution.*

```python
import numpy as np

def voxel_downsample(points, size):
    cells = np.floor(points / size).astype(np.int64)
    _, which = np.unique(cells, axis=0, return_inverse=True)
    which = which.reshape(-1)
    count = np.bincount(which)
    return np.stack([np.bincount(which, points[:, k]) / count for k in range(points.shape[1])], axis=1)

cloud = np.array([[.1, .1, 0.], [.3, .1, 0.], [.9, .1, 0.], [-.1, .1, 0.]])
kept = voxel_downsample(cloud, .5)
assert np.allclose(kept, [[-.1, .1, 0], [.2, .1, 0], [.9, .1, 0]])
print(kept)
```

Sorting inside `np.unique` costs $O(n\log n)$; a hash table does it in $O(n)$ on average. `astype(int)` without `floor` cuts towards zero, so $-0.2$ and $0.2$ both become 0. The cells next to zero are then twice as wide, and points on both sides of the sensor are merged.

**Exercise 51.21 (coding).** Fit a plane to points with RANSAC. Then name two reasons why the plane with the most inliers may not be the road.

*Solution.*

```python
import numpy as np

def ransac_plane(points, threshold, rounds, rng):
    best = np.zeros(len(points), bool)
    for _ in range(rounds):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        length = np.linalg.norm(normal)
        if length < 1e-9:              # three points on a line
            continue
        inside = np.abs((points - a) @ normal) / length < threshold
        if inside.sum() > best.sum():
            best = inside
    centre = points[best].mean(0)      # refit on the inliers only
    normal = np.linalg.svd(points[best] - centre)[2][-1]
    return normal * np.sign(normal[2]), centre, best

rng = np.random.default_rng(0)
road = np.c_[rng.uniform(-10, 10, (300, 2)), rng.normal(0, .02, 300)]
things = rng.uniform([-10, -10, .5], [10, 10, 3], (150, 3))
normal, _, inside = ransac_plane(np.r_[road, things], .1, 50, rng)
assert normal[2] > .9999 and inside[:300].mean() > .99 and not inside[300:].any()
print(np.round(normal, 4), inside.sum())
```

A long wall next to the car can have more points than the road. So accept only planes whose normal is nearly vertical and that lie at about the known height below the sensor. Second, a road with a slope or a curved surface is not one plane. Fit several planes at different distances, or use a height map.

**Exercise 51.22.** Euclidean clustering joins points that are closer than 0.5 m. A pedestrian stands 0.3 m from a parked car. What happens? What happens to a car at 80 m whose neighbouring points are 0.6 m apart? Suggest a remedy for each.

*Solution.* The pedestrian and the car become one object, which is dangerous. The far car falls into many pieces. One radius cannot serve both. Let the radius grow with distance, because the spacing of the beams does. For the pedestrian, use what clustering ignores: a learned detector, the camera image, or motion over several scans. This is the main reason why driving systems use learned detectors and keep clustering as a safety net for unknown objects.

**Exercise 51.23.** Two chairs have the same shape, but the points of one are sampled twice as densely on its seat. How do the Chamfer distance and the earth mover's distance react?

*Solution.* Chamfer asks only for the nearest neighbour, so extra points on the seat hardly change it. The earth mover's distance matches all points one to one. It must carry surplus points from the seat to other parts, and it becomes larger. So Chamfer does not notice uneven density. This can be welcome, if the density is an accident of the sensor, or a fault, if a generator puts nearly all points in one place.

**Exercise 51.24.** Which sensors would you put on (a) a delivery robot on pavements at walking speed, (b) a truck on motorways, (c) a cheap vacuum cleaner? Give one reason for each choice.

*Solution.* (a) Cameras for signs, kerbs and people, and a short-range lidar or depth camera, since 10 to 20 m is enough at this speed. (b) The truck needs several seconds to stop, so it must see beyond 200 m: radar for range, speed and bad weather, a long-range lidar for shape, and cameras for lanes and signs. (c) A bump sensor and one cheap sensor for the map, such as a spinning 2D lidar or a camera. The general rule: choose sensors that fail in *different* conditions. A camera fails in the dark, a lidar in thick fog, a radar on fine shape.

**Exercise 51.25.** A detector predicts a car box with the correct size and position, but turned by 180 degrees. What is its 3D IoU? Which measure notices the error, and why does it matter?

*Solution.* The box covers the same space, so the IoU is 1. The orientation error of nuScenes, or the heading-weighted precision of Waymo, notices it. It matters because the heading tells in which direction the car will move next. A planner that trusts this box expects the car to come nearer when it drives away.

### Neural scenes

**Exercise 51.26.** A trained NeRF used metres. You convert all coordinates to centimetres. What must happen to the density so that the images stay the same?

*Solution.* The image depends on $\sigma\delta$. The lengths $\delta$ become 100 times larger as numbers, so the density must be divided by 100. Density has the unit "one over length". This is also why a learning setup tuned for one scene size can fail for another.

**Exercise 51.27.** Someone computes the gradient of a pixel with respect to the first density as $\delta_1(1-\alpha_1)c_1$. What is missing? When is the true gradient negative although $c_1$ is positive?

*Solution.* More density in the first piece also hides everything behind it. The complete derivative is $\delta_1(1-\alpha_1)(c_1-C_{\mathrm{behind}})$, where $C_{\mathrm{behind}}$ is the colour that the later pieces and the background would give without the first piece. It is negative whenever the things behind are brighter than the first piece. With $c_1=0.2$ and $C_{\mathrm{behind}}=0.65$, more density makes the pixel darker.

**Exercise 51.28.** A blob has the variances $0.09,0.09,0.0001$ along its axes. Describe its shape. What happens to its opacity 0.9 under a 3D filter with $s^2=0.0003$?

*Solution.* The standard deviations are 0.3, 0.3 and 0.01: a thin round disk, like a sticker on a wall. The filter makes the variances $0.0903,0.0903,0.0004$. The factor is $\sqrt{(0.09/0.0903)^2\cdot0.0001/0.0004}=0.9967\cdot0.5=0.498$. The opacity becomes about 0.45. Only the thin direction matters.

**Exercise 51.29.** Your Gaussian splatting scene has a PSNR of 34 dB on the training photos and 21 dB on held-out photos. Name three possible causes and one test for each.

*Solution.* Too few directions: large blobs float where only one camera looked. Test by plotting the error against the distance to the nearest training camera. Changing exposure: the blobs explain brightness differences between photos by fake view-dependent colours. Test by fitting one gain and offset per photo, or by lowering the degree of the spherical harmonics. Wrong poses: each training photo is fitted, but between them edges are doubled. Test by checking the reprojection error of the structure from motion and by refining the poses. Do not choose settings on the held-out photos and then report their PSNR. Keep a third set for this.

**Exercise 51.30.** A depth network predicts $2,4,10$ m where the truth is $4,8,20$ m. Compute the mean relative error (AbsRel) before and after scaling by the median ratio. May you report the second value for a robot that must stop before a wall?

*Solution.* Each prediction is half the truth, so AbsRel is $0.5$. The median ratio of truth to prediction is 2, and after scaling the error is 0. The scaled value uses the true depth, which the robot does not have. It shows that the *shape* is perfect. For stopping, the unscaled error counts.

### Challenge

**Exercise 51.31.** Show that the epipole in the second image, $e_2=K_2t$, satisfies $e_2^\top F=0$, and explain what this means.

*Solution.* $F=K_2^{-\top}EK_1^{-1}$ with $`E=[t]_\times R`$. So $`e_2^\top F=t^\top K_2^\top K_2^{-\top}[t]_\times RK_1^{-1}=t^\top[t]_\times RK_1^{-1}`$. For any $v$, $`t^\top[t]_\times v=t\cdot(t\times v)=0`$, because a cross product is at a right angle to both factors. So the result is zero. For every point $\tilde p_1$ this gives $e_2^\top(F\tilde p_1)=0$: the epipole lies on every epipolar line. This makes sense, since $e_2$ is the image of the first camera's centre, and every ray of the first camera starts there.

**Exercise 51.32.** A camera only rotates between two photos. Show that the match of a pixel does not depend on its depth. What follows for a robot that turns on the spot?

*Solution.* With $t=0$, $X_2=RX_1$. Write $X_1=z\thinspace K^{-1}\tilde p_1$. Then $KX_2=z\thinspace KRK^{-1}\tilde p_1$. The factor $z$ disappears in the division. So $\tilde p_2\simeq KRK^{-1}\tilde p_1$, a homography that holds for the whole image. That is useful for panoramas. For the robot it means that turning gives no depth, whatever the algorithm. A SLAM system with one camera must not create new map points during such a turn.

**Exercise 51.33.** Two unbiased sensors measure the same distance: stereo with standard deviation $0.02\thinspace Z^2/10$ (all in metres) and lidar with $0.05$. Find the best weighted average, its standard deviation at 5 m, and the distance at which the lidar becomes better.

*Solution.* Let the variances be $s_1^2$ and $s_2^2$, and the average $wz_1+(1-w)z_2$. With independent errors its variance is $w^2s_1^2+(1-w)^2s_2^2$. Setting the derivative $2ws_1^2-2(1-w)s_2^2$ to zero gives $w=s_2^2/(s_1^2+s_2^2)$, and the variance is $s_1^2s_2^2/(s_1^2+s_2^2)$. At 5 m stereo also has $0.02\cdot25/10=0.05$, so both sensors are equal: this is the distance we were asked for. The weights are one half, and the standard deviation is $0.05/\sqrt2=0.035$. At 20 m stereo has 0.8 m and the weight 0.004, so it adds almost nothing there.

**Exercise 51.34 (design).** Design the 3D detection of a self-driving car with one roof lidar and six cameras. The answer must be ready 100 ms after the scan.

*Solution.* *Requirements first.* At 30 m/s, 100 ms are 3 m of driving, and braking from this speed at 6 m/s² needs $30^2/(2\cdot6)=75$ m. So objects must be found well beyond 80 m. Small objects count more than the average score suggests.

*Input.* Correct each lidar point for the motion of the car during the scan. Transform the last few scans into the current frame and give each point its age, so that far objects have more points and the network can see speed.

*Model.* Turn the points into pillars or voxels and process them into a grid seen from above. Lift the image features of the six cameras into the same grid and join them there. A CenterPoint-style head predicts centre, size, heading and speed. If a camera fails, the grid still contains the lidar part. Train with randomly removed sensors, so that the network can work like this.

*Safety net.* Run ground removal and clustering in parallel. A cluster in the driving path without a detection is an unknown obstacle, and the car must treat it as real.

*Evaluation.* Report results by distance, class, weather and number of points, not only the mean. Measure the time on the car's computer at the 99th percentile. Test wrong calibration on purpose: turn one camera by 0.5 degrees and see how much the score falls. Split training and test data by place and day. Neighbouring frames in both sets would make the result look too good.

**Exercise 51.35.** You align two point clouds with the Umeyama formula and get a matrix with determinant $-1$. All points lie on a flat wall. Is the data wrong?

*Solution.* Not necessarily. For points in a plane, one singular value of $M$ is zero, and the direction across the wall is not determined by the data. A mirror image across the wall fits exactly as well as the rotation, and the SVD may return either. The correction $\mathrm{diag}(1,1,-1)$ flips just that direction. It costs nothing, since the singular value is zero, and it gives a proper rotation. If the determinant is negative and *no* singular value is near zero, then something is wrong, for example one axis has the opposite sign in one of the files.

## Check the hand calculations

The small examples in this chapter are meant to be done on paper. This script recomputes them, so that a printed number can be trusted.

```python
import numpy as np
from math import atan, ceil, cos, degrees, exp, log, pi, radians, sin, sqrt

def same(a, b, tol=6e-3):
    assert np.allclose(a, b, rtol=0, atol=tol), (a, b)

def cross_matrix(t):
    return np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]], float)

def pixel(f, c, X):
    return np.array([f * X[0] / X[2] + c[0], f * X[1] / X[2] + c[1]])

def rounds(good, size, success=.99):
    return ceil(log(1 - success) / log(1 - good**size))

def composite(alpha, colour, background=0.):
    left = np.r_[1, np.cumprod(1 - np.asarray(alpha, float))]
    weight = left[:-1] * alpha
    return weight, weight @ np.asarray(colour, float) + left[-1] * background

def check_cameras():
    K = np.array([[400, 0, 320], [0, 400, 240], [0, 0, 1.]])
    same(pixel(400, (320, 240), (1, -.5, 4)), [420, 190]); same(degrees(2 * atan(.8)), 77.3, .05)
    same(K @ [1, .5, 2] / 2, [520, 340, 1])
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.]]); o = np.array([1, 2, 0]); t = -R @ o
    same(t, [2, -1, 0]); same(R @ [3, 1, 4] + t, [1, 2, 4])
    same(pixel(400, (320, 240), (1, 2, 4)), [420, 440])
    same(pixel(400, (320, 240), R @ [3, 1, 4] + o), [320, 740])
    guess, seen = .475, [.475]
    for _ in range(3):
        guess = .475 / (1 - .2 * guess**2); seen.append(guess)
    same(seen, [.475, .4974, .4997, .5], 1e-4); same(400 * .1 * .002, .08)
    x1 = np.array([.25, .125, 1])
    same(cross_matrix([-1, 0, 0]) @ x1, [0, 1, -.125]); same(cross_matrix([0, 0, -1]) @ x1, [.125, -.25, 0])
    same(np.array([1 / 3, 1 / 6, 1]) @ cross_matrix([0, 0, -1]) @ x1, 0)
    same(np.outer([80, 60, 1], [100, 50, 1]).ravel(), [8000, 4000, 80, 6000, 3000, 60, 100, 50, 1])
    assert [(rounds(.7, s), rounds(.5, s)) for s in (3, 4, 5, 8)] == [(11, 35), (17, 72), (26, 146), (78, 1177)]
    A = np.array([[-1, 0, .25, 0], [0, -1, .125, 0], [-1, 0, 0, 1], [0, -1, .125, 0]])
    same(A @ [1, .5, 4, 1], 0); same(1 / .24, 4.17)
    U, W, V, gc, gx = 4.5, np.array([2., 1]), np.diag([4., 2]), -1., np.array([2., 2])
    S = U - W @ np.linalg.solve(V, W); dc = (-gc + W @ np.linalg.solve(V, gx)) / S
    same([S, dc, *(-np.linalg.solve(V, gx + W * dc))], [3, 1, -1, -1.5]); assert 600 + 150_000 == 150_600
    same([200 / 20, 100 * .5 / 200, 400 * .5 / 200, 200 / 1.5, 200 / .5], [10, .25, 1, 133.33, 400])
    prev, cost = np.array([1, 4, 9]), np.array([5, 4, 0])
    total = [cost[d] + min(prev[d], prev.min() + 3, *(prev[k] + 1 for k in (d - 1, d + 1) if 0 <= k < 3)) - prev.min() for d in range(3)]
    assert total == [5, 5, 3]
    same(np.cross([1, -1, 0], [1, -1, 3]), [-3, -3, 0])
    same(np.array([[2, 0, 1], [0, 2, 0], [0, .5, 1]]) @ [2, 2, 1], [5, 4, 2]); same(sqrt((400**2 - 320**2) / .36), 400)

def check_shapes_and_lidar():
    assert 256**3 == 16_777_216 and 512**3 == 134_217_728
    same([.3 / .4, (3 * .2 + .04) / 4, .5 / 2, .5 / 3], [.75, .16, .25, .167])
    chamfer = lambda A, B: np.mean([min((a - b)**2 for b in B) for a in A]) + np.mean([min((a - b)**2 for a in A) for b in B])
    same(chamfer([0, 3], [0, 1, 4]), 1.167); assert chamfer([0, 0, 0, 1], [0, 1, 1, 1]) == 0
    h = 1e-6; same((chamfer([0, 3 + h], [0, 1, 4]) - chamfer([0, 3 - h], [0, 1, 4])) / (2 * h), -5 / 3, 1e-6)
    same([np.abs(np.subtract([0, 0, 0, 1], [0, 1, 1, 1])).mean(), 2 * (1 / 6) / (5 / 6)], [.5, .4])
    c = 3e8; same([c * 200e-9 / 2, c * 1e-9 / 2, c * 400e-9 / 2], [30, .15, 60])
    e = sqrt(1 - .18**2); same([10 * e * .8, 10 * e * .6, -1.8], [7.87, 5.90, -1.8])
    side, up = radians(.2), radians(.4); same([10 * side, 10 * up], [.035, .07], 5e-4)
    same([.5 / (10 * side), 1.7 / (10 * up), .5 / (50 * side), 1.7 / (50 * up)], [14.3, 24.4, 2.9, 4.9], .06)
    wave = c / 77e9; same([wave * 1e3, 2 * 10 / wave / 1e3], [3.9, 5.13], .01)
    R = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]]); X = R @ [10, 2, -1] + [0, -.4, 0]
    same(X, [-2, .6, 10]); same(pixel(1000, (640, 360), X), [440, 420]); same(1000 * radians(1), 17.45)
    n = np.cross([10, 0, 1], [0, 5, 0]); same(n, [-5, 0, 50]); same(np.linalg.norm(n), 50.25)
    same([abs(n @ p) / np.linalg.norm(n) for p in ([20, 3, 2], [20, 0, 2.5])], [0, .5])
    assert np.floor(np.array([.35, -.12, .9]) / .2).tolist() == [1, -1, 4]
    assert round(1000 * 1000 * 40) == 40_000_000 and 100_000 / 40_000_000 == .0025
    pts = np.array([[1, 2], [3, 0], [2, 5]]); assert np.c_[pts, pts.sum(1)].max(0).tolist() == [3, 5, 7]
    diag = np.hypot(3.9, 1.6); same([diag, .5 / diag, log(4.5 / 3.9)], [4.22, .119, .143], 5e-3)
    same([6 / 10, 7 / 9, 7.2 / 16.8, .18 / .54, (2.5 + 2.85) / 10], [.6, .778, .429, .333, .535])

def check_fields_and_blobs():
    weight, colour = composite([.5] * 3, [.2, .8, 1]); same([*weight, colour], [.5, .25, .125, .425], 1e-9)
    render = lambda s: composite(1 - np.exp(-np.array([s, log(2), log(2)])), [.2, .8, 1])[1]
    same((render(log(2) + 1e-6) - render(log(2) - 1e-6)) / 2e-6, -.225, 1e-6)
    same([sin(pi / 4), cos(pi / 4), sin(pi / 2), cos(pi / 2)], [.707, .707, 1, 0])
    same([exp(-2 * pi**2 * (s / 64)**2) for s in (1, 10, 200)], [.995, .62, 0], 4e-3)
    same([2 + .125 / .25, 4 + 3 * (.625 - .25) / .75], [2.5, 5.5])
    phi = lambda x: 1 / (1 + exp(-2 * x)); same([phi(1), phi(-1), 1 - phi(-1) / phi(1)], [.881, .119, .865])
    a, b = np.polyfit([1, 2, 3], [1, 3, 8], 1); same([a, b, a + b, 2 * a + b, 3 * a + b], [3.5, -3, .5, 4, 7.5])
    same([(1 - k) * log(2)**2 for k in (0, .5, 1)], [.48, .24, 0])
    assert sum(2 * k + 1 for k in range(4)) == 16 and 3 + 3 + 4 + 1 + 48 == 59 and 59 * 4 == 236
    x, y, z, fx, fy = 1, .5, 2, 200, 160
    J = np.array([[fx / z, 0, -fx * x / z**2], [0, fy / z, -fy * y / z**2]])
    same(J @ np.diag([.04, .01, .09]) @ J.T, [[625, 90], [90, 100]]); same(.8 * exp(-1), .294)
    same([exp(-(k * pi * .02)**2 / 2) for k in (1, 16, 256)], [.998, .603, 0], 5e-4)
    same([2 - 1 / 10, 2 - 1 / 100, sqrt(1 / 8)], [1.9, 1.99, .354], 5e-4)
    points = 2 + .5 * sqrt(3) * np.array([0, 1, -1]); values = 100 / points
    same(points, [2, 2.866, 1.134]); same(values, [50, 34.9, 88.2], .06)
    same([values @ [2 / 3, 1 / 6, 1 / 6], 50 * (1 + .25 / 4)], [53.8, 53.1], .06)
    P = np.array([[1, 0], [0, 1], [-1, 0], [0, -1.]]); Q = np.array([[0, 2], [-2, 0], [0, -2], [2, 0.]])
    M = Q.T @ P / 4; left, D, right = np.linalg.svd(M); same(M, [[0, -1], [1, 0]]); same([left @ right, np.diag(D)], [M, np.eye(2)])
    same(2 * P @ M.T, Q); same(sqrt(3) * .01 / .37, .0468, 1e-4)

def check_exercises():
    same(pixel(500, (320, 240), (1, -.4, 5)), [420, 200]); same(composite([.25, .8], [1, .5])[1], .55)
    same(composite([.25, .8], [1, .5], 1.)[1], .7); same(960 * .2 + 960, 1152)
    assert (rounds(.6, 5), rounds(.6, 8)) == (57, 272)
    v, s2 = np.array([.09, .09, .0001]), .0003; factor = sqrt(np.prod(v / (v + s2)))
    same([factor, .9 * factor], [.498, .449], 1e-3)
    s = lambda z: .02 * z**2 / 10; same([s(5), .05 / sqrt(2), s(20), .05**2 / (.05**2 + s(20)**2)], [.05, .035, .8, .004], 1e-3)
    K, R, t = np.diag([500., 500, 1]), np.eye(3), np.array([.3, .1, -.4])
    F = np.linalg.inv(K).T @ cross_matrix(t) @ R @ np.linalg.inv(K); same(K @ t @ F, 0, 1e-12)
    same(30**2 / (2 * 6), 75)

check_cameras(); check_shapes_and_lidar(); check_fields_and_blobs(); check_exercises()
print("small examples: all hand calculations confirmed")
```

## Fundamentals and follow-up

### Perspective projection

**Fundamentals.** With camera focal length $f=100$ pixels and zero principal-point offset, an object coordinate $(X,Z)=(2,10)$ maps to horizontal pixel coordinate $u=fX/Z$. Find $u$.

**Follow-up.** Find a different positive-depth point with the same $u$. Explain what additional observation can break the ambiguity and when it fails.

### Worked solutions

**Fundamentals.** The image coordinate is $100\cdot2/10=20$ pixels. The ratio uses coordinates measured in the same length units.

**Follow-up.** The point $(4,20)$ has the same $X/Z$ and also gives 20 pixels. A second calibrated camera with a different center supplies another viewing ray. In ideal geometry their intersection locates the point. Baseline-free pure rotation gives rays from the same center, so it cannot resolve depth from this correspondence alone.

## Further reading

Hartley and Zisserman, *Multiple View Geometry in Computer Vision* (2004). Szeliski, *Computer Vision: Algorithms and Applications* (2nd ed., 2022). Hartley, "In defense of the eight-point algorithm" (TPAMI 1997). Triggs et al., "Bundle adjustment — a modern synthesis" (1999). Schönberger and Frahm, "Structure-from-motion revisited" (COLMAP, CVPR 2016). Mildenhall et al., "NeRF" (ECCV 2020). Tancik et al., "Fourier features let networks learn high frequency functions" (NeurIPS 2020). Barron et al., "Mip-NeRF" (ICCV 2021) and "Mip-NeRF 360" (CVPR 2022). Müller et al., "Instant neural graphics primitives" (SIGGRAPH 2022). Wang et al., "NeuS" (NeurIPS 2021). Kerbl et al., "3D Gaussian splatting for real-time radiance field rendering" (SIGGRAPH 2023). Zwicker et al., "EWA splatting" (2001). Yu et al., "Mip-Splatting" (CVPR 2024). Philion and Fidler, "Lift, splat, shoot" (ECCV 2020). Park et al., "DeepSDF" (CVPR 2019). For lidar and 3D detection: Qi et al., PointNet ([arXiv:1612.00593](https://arxiv.org/abs/1612.00593)) and PointNet++ ([arXiv:1706.02413](https://arxiv.org/abs/1706.02413)); Zhou and Tuzel, VoxelNet ([arXiv:1711.06396](https://arxiv.org/abs/1711.06396)); Lang et al., PointPillars ([arXiv:1812.05784](https://arxiv.org/abs/1812.05784)); Yin et al., CenterPoint ([arXiv:2006.11275](https://arxiv.org/abs/2006.11275)); Vora et al., PointPainting ([arXiv:1911.10150](https://arxiv.org/abs/1911.10150)); Li et al., BEVFormer ([arXiv:2203.17270](https://arxiv.org/abs/2203.17270)). Zhou et al., "On the continuity of rotation representations in neural networks" ([arXiv:1812.07035](https://arxiv.org/abs/1812.07035)). Eigen et al., "Depth map prediction from a single image" ([arXiv:1406.2283](https://arxiv.org/abs/1406.2283)). Zhang, "A flexible new technique for camera calibration" (2000). Hartley and Sturm, "Triangulation" (1997). Hirschmüller, "Stereo processing by semiglobal matching and mutual information" (2008). Lipson et al., RAFT-Stereo ([arXiv:2109.07547](https://arxiv.org/abs/2109.07547)); Wen et al., FoundationStereo ([arXiv:2501.09898](https://arxiv.org/abs/2501.09898)). Ranftl et al., MiDaS ([arXiv:1907.01341](https://arxiv.org/abs/1907.01341)); Yang et al., Depth Anything V2 ([arXiv:2406.09414](https://arxiv.org/abs/2406.09414)); Bochkovskii et al., Depth Pro ([arXiv:2410.02073](https://arxiv.org/abs/2410.02073)); Wang et al., MoGe ([arXiv:2410.19115](https://arxiv.org/abs/2410.19115)). Gropp et al., IGR ([arXiv:2002.10099](https://arxiv.org/abs/2002.10099)); Yariv et al., VolSDF ([arXiv:2106.12052](https://arxiv.org/abs/2106.12052)). Barron et al., Zip-NeRF ([arXiv:2304.06706](https://arxiv.org/abs/2304.06706)). Tagliasacchi and Mildenhall, "Volume rendering digest" ([arXiv:2209.02417](https://arxiv.org/abs/2209.02417)). Julier and Uhlmann, "Unscented filtering and nonlinear estimation" (2004). Wu et al., 3DGUT ([arXiv:2412.12507](https://arxiv.org/abs/2412.12507)); Moenne-Loccoz et al., 3D Gaussian ray tracing ([arXiv:2407.07090](https://arxiv.org/abs/2407.07090)); Mai et al., EVER ([arXiv:2410.01804](https://arxiv.org/abs/2410.01804)). Kheradmand et al., 3DGS as MCMC ([arXiv:2404.09591](https://arxiv.org/abs/2404.09591)); Huang et al., 2DGS ([arXiv:2403.17888](https://arxiv.org/abs/2403.17888)). Wang et al., DUSt3R ([arXiv:2312.14132](https://arxiv.org/abs/2312.14132)); Leroy et al., MASt3R ([arXiv:2406.09756](https://arxiv.org/abs/2406.09756)); Wang et al., VGGT ([arXiv:2503.11651](https://arxiv.org/abs/2503.11651)); Wang et al., $\pi^3$ ([arXiv:2507.13347](https://arxiv.org/abs/2507.13347)); Wang et al., CUT3R ([arXiv:2501.12387](https://arxiv.org/abs/2501.12387)). Pan et al., GLOMAP ([arXiv:2407.20219](https://arxiv.org/abs/2407.20219)). Umeyama, "Least-squares estimation of transformation parameters between two point patterns" (1991). The linear-algebra background (SVD and Schur complements) is in Chapter 1, and optimization (Gauss–Newton) in Chapter 5.
