# Computer vision: detection, segmentation, and modern visual models

An image can contain two bicycles and a road. A classifier may only need to say that a bicycle is present. A detector has to draw a box around each of the two bicycles. A segmentation model may have to say, for every pixel, whether it belongs to the first bicycle, to the second, or to the road. The question we ask decides what the output looks like, and the output decides what counts as a mistake.

The chapter follows that idea. We start with the classical tools: filters, edges, corners, descriptors and optical flow. They need no training, they are still used in cameras and robots, and interviewers still ask for them. Then we treat classification, detection, segmentation and tracking. For each one we ask three questions: what is the output, how is a correct output rewarded during training, and how is it scored afterwards.

We assume convolutions and receptive fields (Chapter 14), attention (Chapter 16), and cross-entropy (Chapter 3). Geometry with several cameras is in Chapter 51. Human pose is in Chapter 154, and visual localization for robots is in Chapter 155.

## The task determines the output

Let $K$ be the number of classes. The main tasks differ in what they return for one image.

| Task | Output |
|---|---|
| Classification | one probability for each of the $K$ classes |
| Detection | a list of boxes, each with a class and a confidence score |
| Semantic segmentation | one class for every pixel |
| Instance segmentation | one mask, class and score for every object |
| Panoptic segmentation | a class for every pixel, and an object number where the class can be counted |
| Keypoint estimation | coordinates of named points, such as an elbow |
| Depth estimation | one distance per pixel (Chapter 51) |
| Optical flow | one motion vector per pixel |
| Tracking | boxes over time, with an identity that stays the same for the same object |

Take the photo with two bicycles that overlap. **Semantic segmentation** paints both with the class "bicycle", so the two become one region and we cannot count them. **Instance segmentation** returns two masks, but says nothing about the road. **Panoptic segmentation** does both: every pixel gets a class, and the pixels of the two bicycles also get different object numbers. Countable classes such as bicycles are called **things**. Uncountable ones such as road and sky are called **stuff**.

One difference matters more than the others. Classification and semantic segmentation have a fixed number of outputs. Detection does not: one image has two objects, the next has none, another has fifty. A network has a fixed number of output units, so a detector needs a trick. Either it makes many candidate predictions and removes the surplus afterwards, or it makes a fixed set of predictions and learns to answer "no object" for the ones it does not need. We will see both.

## Classical vision: filters, edges and corners

### An image is a table of numbers

A grey image is a table. The entry $I(x,y)$ is the brightness at column $x$ and row $y$, usually from 0 (black) to 255 (white). The $x$ axis points right and the $y$ axis points **down**. A colour image has three such tables, one each for red, green and blue.

The simplest operations change each pixel on its own. **Histogram equalization** is one of them. A dark photo uses only a few of the 256 levels, so details are hard to see. Equalization spreads the levels out. It replaces a level by the fraction of pixels that are at that level or below, multiplied by the largest level.

**Worked example.** An image has 8 pixels and levels 0 to 7. The values are $2,2,2,3,3,4,4,5$. The fractions at or below 2, 3, 4 and 5 are $\frac38,\frac58,\frac78$ and $1$. Multiplied by 7 and rounded they become 3, 4, 6 and 7. The range 2 to 5 has become 3 to 7. The order of the pixels has not changed. The weakness is that noise in a flat region is spread out as well. A common variant works on small tiles and limits how much the contrast may grow. It is called CLAHE, for contrast-limited adaptive histogram equalization.

### Filters combine neighbouring pixels

Most other operations look at a small neighbourhood. A **linear filter** places a small table of weights, the **kernel** $k$, on the pixel. It multiplies each weight by the pixel below it and adds the products:

```math
J(x,y)=\sum_{a=-r}^{r}\sum_{b=-r}^{r}k(a,b)I(x+a,y+b).
```

Here $r$ is the radius, so a $3\times3$ kernel has $r=1$. Strictly speaking this formula is a **cross-correlation**. **Convolution** uses $I(x-a,y-b)$ instead, which is the same as rotating the kernel by 180 degrees first. For a symmetric kernel there is no difference. For an edge kernel the sign changes. Deep learning libraries compute the first form and call it convolution. This does no harm, because the weights are learned anyway.

**Smoothing** removes noise. If the noise in different pixels is independent with standard deviation $s$, a weighted average has noise variance $s^2\sum k(a,b)^2$. The plain average over $3\times3$ pixels has nine weights of $\frac19$, so the variance falls by $9\cdot\frac1{81}=\frac19$ and the standard deviation by 3. Noise of 20 grey levels becomes about 6.7. The price is that an edge is averaged too, so it becomes blurred.

A **Gaussian filter** gives nearby pixels more weight, with $`k(a,b)\propto e^{-(a^2+b^2)/(2\sigma^2)}`$. The number $\sigma$ is the width in pixels. Interviewers like three of its properties.

It is **separable**. Because $`e^{-(a^2+b^2)/(2\sigma^2)}`$ is the product of a factor in $a$ and a factor in $b$, we can filter along the rows and then along the columns. A $15\times15$ kernel needs 225 multiplications per pixel. Two one-dimensional passes need only 30.

It **adds in variance**. Smoothing with $\sigma_1$ and then with $\sigma_2$ equals one smoothing with $\sqrt{\sigma_1^2+\sigma_2^2}$. Widths 3 and 4 together give 5.

It must come **before shrinking**. If we keep only every fourth pixel without smoothing first, fine stripes turn into false coarse ones. This is called aliasing (Chapter 14).

Two useful filters are not linear. The **median filter** replaces a pixel by the median of its neighbourhood. Take the values $60,61,59,60,255$. The mean is 99, pulled up by one broken pixel. The median is 60. So the median is the right tool for **salt-and-pepper noise**, where a few pixels are completely wrong. The **bilateral filter** is a Gaussian average with a second weight, which is small when the neighbour's brightness is very different. Pixels on the other side of an edge then hardly count, so the edge stays sharp.

### An edge is a large derivative

An **edge** is a place where brightness changes quickly. Speed of change is a derivative. On a grid we approximate it by the **central difference**

```math
I_x(x,y)\approx\frac{I(x+1,y)-I(x-1,y)}2.
```

The two derivatives form the **gradient** $\nabla I=(I_x,I_y)$. It points toward increasing brightness. The edge itself runs at a right angle to it. The edge strength is the length $\sqrt{I_x^2+I_y^2}$, and the direction is $\mathrm{atan2}(I_y,I_x)$.

Differences are sensitive to noise. The true brightness of two nearby pixels is almost the same and cancels in the subtraction. Their noise is independent and does not cancel. The **Sobel** filter therefore averages three such differences, taken side by side along the edge, with weights 1, 2, 1:

```math
S_x=\begin{bmatrix}-1&0&1\cr-2&0&2\cr-1&0&1\end{bmatrix},\qquad S_y=\begin{bmatrix}-1&-2&-1\cr0&0&0\cr1&2&1\end{bmatrix}.
```

**Worked example.** Consider a vertical edge. Every row of the $3\times3$ patch is $60,60,180$. The filter $S_x$ gives $(180-60)(1+2+1)=480$. The weights on each side add up to 4 and the two columns are 2 pixels apart, so we divide by 8 to get a slope: 60 grey levels per pixel. The central difference gives the same $(180-60)/2=60$. The filter $S_y$ gives 0, because the rows are equal. The gradient points right, and the edge is vertical.

If somebody asks you to design an edge filter, check two things. The weights must add up to zero, so that a flat region gives zero. And the filter should average along the edge, to reduce noise.

**Why smooth first?** Let $G$ be a Gaussian. Derivatives and filters can be exchanged, so $`\nabla(G*I)=(\nabla G)*I`$, where $`*`$ is convolution. One filter, the derivative of a Gaussian, smooths and differentiates at once. A large $\sigma$ suppresses noise but moves and merges fine edges. A small one keeps detail and noise. No single value is right for every image.

A second approach uses the **Laplacian** $\nabla^2I=I_{xx}+I_{yy}$, the sum of the second derivatives. At the middle of an edge the first derivative is largest, so the second one passes through zero. The Laplacian needs only one filter, but it gives no direction and it is more sensitive to noise.

### The Canny detector turns gradients into thin lines

If we simply threshold the gradient, we get thick bands along strong edges, holes in weak ones, and dots from noise. **Canny's detector** (1986) repairs each of these problems in one of its four steps.

**Step 1: smooth** with a Gaussian. This removes most noise dots.

**Step 2: compute the gradient** strength and direction, for example with Sobel.

**Step 3: thin the bands.** Keep a pixel only if its strength is larger than that of the two neighbours *along the gradient*, one on each side of the edge. Suppose the strengths across an edge are $20,50,35$. Only the 50 survives. This is called **non-maximum suppression**. The same name returns later in detection, with the same idea: keep the best of several answers to one question.

**Step 4: use two thresholds.** Pixels above the high threshold are certain edges. Pixels below the low one are discarded. Pixels in between are kept only if a chain of kept pixels connects them to a certain edge. This is **hysteresis**. Take a high threshold of 40, a low one of 15, and strengths $45,30,18,25$ along one line. All four are kept, because the last three are connected to the 45. A lone 30 elsewhere is dropped. With one threshold we would have to choose between broken lines and noise.

*Likely follow-up: "How do you choose the parameters?"* The smoothing width sets the smallest detail to keep. The high threshold sets how sure the start of an edge must be. The low one sets how far it may fade. A common start is a ratio of 2 or 3 between the thresholds, followed by tuning on real images. Neither the filter nor the thresholds know which edges matter: the outline of a person and the pattern on their shirt look the same.

### Corners are patches that change in every direction

To follow a point from one image to another, we need a patch that we can recognize at one place only. A piece of blank wall looks the same everywhere. A piece of a straight edge looks the same if we slide along the edge. A corner changes whichever way we slide. **Harris and Stephens** (1988) turned this into a formula.

Shift a small window by $d=(u,v)$ and measure how much its content changes:

```math
E(u,v)=\sum_{x,y}w(x,y)\big[I(x+u,y+v)-I(x,y)\big]^2.
```

The weights $w$ are usually a Gaussian centred on the pixel. For a small shift, a first-order Taylor expansion gives $I(x+u,y+v)\approx I(x,y)+I_xu+I_yv$. The term $I(x,y)$ cancels:

```math
E(u,v)\approx\sum w(I_xu+I_yv)^2=\sum w\big(I_x^2u^2+2I_xI_yuv+I_y^2v^2\big).
```

This is a quadratic form, so we can collect the coefficients in a $2\times2$ matrix:

```math
E(u,v)\approx d^\top Md,\qquad M=\sum w\begin{bmatrix}I_x^2&I_xI_y\cr I_xI_y&I_y^2\end{bmatrix}.
```

The matrix $M$ is the **structure tensor**. It is symmetric, so it has two eigenvalues $\lambda_1\ge\lambda_2\ge0$ with directions at right angles (Chapter 1). Moving one pixel along an eigenvector changes the window by its eigenvalue. So we can read the patch from the two numbers.

| Eigenvalues | Patch |
|---|---|
| both small | flat, no shift changes anything |
| one large, one small | edge, sliding along it changes nothing |
| both large | corner, every shift changes the window |

Harris and Stephens avoided computing the eigenvalues. Their product is the determinant and their sum is the trace, so the score is

```math
R=\det M-k(\mathrm{tr}\thinspace M)^2=\lambda_1\lambda_2-k(\lambda_1+\lambda_2)^2,
```

with $k$ around 0.04 to 0.06. **Shi and Tomasi** (1994) used the smaller eigenvalue $\lambda_2$ itself as the score, because the weakest direction decides how well the point can be followed.

**Worked example.** Take four pixels with weight 1. *Edge:* all four gradients are $(4,0)$. Then $M$ has $I_x^2$ sum $4\cdot16=64$ and zeros elsewhere. The eigenvalues are 64 and 0. With $k=0.05$, $R=0-0.05\cdot64^2=-204.8$. *Corner:* two gradients are $(4,0)$ and two are $(0,4)$. Then $M$ is diagonal with entries 32 and 32, and $R=1024-0.05\cdot64^2=819.2$. *Flat:* $R=0$. So $R$ is negative on edges, near zero on flat areas, and clearly positive at corners. The trace is 64 in both of the first two cases: the edge has as much gradient as the corner. What it lacks is a second direction.

**What does the detector tolerate?** Adding a constant to the brightness changes no gradient, so $R$ stays the same. Rotating the image rotates the eigenvectors but not the eigenvalues, so $R$ stays the same too. Multiplying the brightness by $a$ multiplies $M$ by $a^2$ and $R$ by $a^4$: the ranking of corners survives, but a fixed threshold does not. Changing the **scale** is the real problem. Look at a rounded corner from very close, and a small window sees only a gently bent edge. To handle scale we need the next idea.

## Classical vision: descriptors that can be matched

### SIFT finds points that survive scaling and rotation

**SIFT**, the scale-invariant feature transform (Lowe, 2004), takes an image and returns a list of points. Each has a position, a size, an orientation, and a vector of 128 numbers that describes the area around it. Two photos of the same building, taken from different distances, should give many points with similar vectors. It works in four stages. Each stage removes one kind of variation.

**Stage 1: find the size.** How large is the structure at this point? Smooth the image with increasing $\sigma$ and watch how strongly a blob detector responds. The detector is the Laplacian of the smoothed image, multiplied by $\sigma^2$. The factor makes responses at different $\sigma$ comparable, since derivatives become smaller as an image becomes smoother.

Let us see that it finds the size. Take a blob $`e^{-(x^2+y^2)/(2s^2)}`$ of width $s$. Smoothing adds the variances, so its width becomes $\sqrt{s^2+\sigma^2}$, and its height falls to $\frac{s^2}{s^2+\sigma^2}$. At the centre of a two-dimensional Gaussian of variance $c$ and height $h$, the Laplacian is $-2h/c$. With $c=s^2+\sigma^2$, the size of the response is

```math
\sigma^2\cdot\frac{2s^2}{(s^2+\sigma^2)^2}.
```

Write $t=\sigma^2$. The derivative of $\frac t{(s^2+t)^2}$ has the sign of $(s^2+t)-2t=s^2-t$. It is positive for $t< s^2$ and negative after that. The response peaks exactly at $\sigma=s$. So the best $\sigma$ *measures* the blob. If the photo is taken from half the distance, the blob is twice as wide, and the best $\sigma$ doubles with it.

The Laplacian is expensive at many scales, so SIFT uses a **difference of Gaussians**, DoG: the image smoothed with $k\sigma$ minus the image smoothed with $\sigma$. The Gaussian satisfies $\frac{\partial G}{\partial\sigma}=\sigma\nabla^2G$. Hence

```math
G(k\sigma)-G(\sigma)\approx(k\sigma-\sigma)\frac{\partial G}{\partial\sigma}=(k-1)\sigma^2\nabla^2G.
```

This is the normalized Laplacian up to the constant $k-1$, and it costs one subtraction. A candidate point must be larger, or smaller, than its 26 neighbours: 8 in the same layer, 9 in the layer above and 9 in the layer below.

**Stage 2: discard bad points.** A quadratic fit gives a position finer than one pixel. Points with weak contrast are dropped, because noise moves them. Points on edges are dropped too, since they slide. The test is like Harris's, on the matrix of second derivatives of the DoG: if one curvature is more than 10 times the other, the point goes.

**Stage 3: find the orientation.** Collect the gradient directions around the point in a histogram with 36 bins of 10 degrees. Weight them by gradient strength. The highest peak becomes the orientation of the point. If another peak reaches 80% of it, create a second point there. From now on all directions are measured relative to this orientation. If the photo is rotated by 30 degrees, every gradient and the reference turn by 30 degrees, and the differences do not change. This answers the common question "why is SIFT rotation invariant?"

**Stage 4: describe the surroundings.** Take a $16\times16$ grid of samples around the point, rotated and scaled according to stages 1 and 3. Divide it into $4\times4$ cells. In each cell build a histogram of gradient directions with 8 bins. This gives $4\cdot4\cdot8=128$ numbers. Divide the vector by its length. Cap entries at 0.2 and normalize again.

Why histograms rather than pixels? A histogram does not record exactly where in the cell a gradient lies, so a small shift hardly matters. Why divide by the length? A change of contrast multiplies all gradients by the same factor, and the division removes it. An added brightness has already vanished in the gradient. Why the cap? A bright reflection can create a few huge gradients, and it should not dominate the whole vector.

**Matching.** For each point in image A, find the nearest descriptor in image B. The distance alone is not a good test, because a window on a facade looks like all the other windows. Lowe's **ratio test** compares the nearest distance $d_1$ with the second nearest $d_2$ and accepts only if $d_1/d_2<0.8$. With $d_1=200$ and $d_2=400$ the match is clear. With $200$ and $210$ there are two almost equal candidates, and we reject. The surviving matches still contain errors. They go to RANSAC, which fits a geometric model and discards the matches that disagree (Chapters 51 and 155).

SIFT is not invariant to everything. It tolerates moderate changes of viewpoint, not large ones. It ignores colour. It finds nothing on blank walls. **SURF** replaces the Gaussians by box filters, which are fast with the integral images described below. **ORB** uses a fast corner test and a binary descriptor, compared by counting different bits, which suits small processors. Learned features and matchers now do better when light and viewpoint change a lot. Chapter 155 covers them.

### HOG describes a whole window

**HOG**, histograms of oriented gradients (Dalal and Triggs, 2005), was built to detect pedestrians. It also uses histograms of gradient directions, but it covers a whole window with a dense grid, not a single point.

The window has $64\times128$ pixels. Divide it into cells of $8\times8$ pixels, which gives $8\times16$ cells. In each cell make a histogram with 9 bins over 0 to 180 degrees. The sign of the gradient is dropped, because a dark coat on a light background and a light coat on a dark one have the same shape. Then group $2\times2$ cells into a **block** and divide its 36 numbers by their length, so that local lighting does not matter. Blocks move by one cell, so they overlap. There are $7\times15=105$ positions, and the final vector has $105\cdot36=3780$ numbers.

A linear SVM (Chapter 8) decides whether the vector shows a person. To search an image, slide the window over all positions. Repeat on smaller copies of the image to find larger people. Then merge the overlapping hits. Modern detectors keep this structure: dense positions, several scales, classification, and merging.

*Likely follow-up: "Is HOG rotation invariant?"* No. The angles are measured from the image axes, and there is no stage that finds a reference direction. A person lying down gives a different vector. For pedestrians this is useful, because upright shape is part of the evidence. HOG is also not scale invariant by itself: the image pyramid takes care of scale.

### Viola–Jones: fast sums and an early exit

The face detector of **Viola and Jones** (2001) ran in real time on the computers of its day. Two of its ideas are worth knowing.

The first is the **integral image**. Entry $S(x,y)$ holds the sum of all pixels above and to the left, including the pixel itself. Then the sum over any rectangle needs four numbers, however large the rectangle is.

**Worked example.** The image has rows $1,2,3$, then $4,5,6$, then $7,8,9$. We want the sum of the lower right $2\times2$ block, $5+6+8+9=28$. Take the whole sum, 45. Subtract the first row, 6. Subtract the first column, 12. The corner value 1 has now been removed twice, so add it back: $45-6-12+1=28$.

The detector compares sums of neighbouring rectangles, for example a dark eye region with the brighter cheeks below. The AdaBoost algorithm selects the useful comparisons (Chapter 9).

The second idea is the **cascade**. Almost every window contains no face. So a very cheap test runs first and throws away about half of the windows. Only the survivors reach the next, more expensive test. Suppose there are 10 stages, each of which keeps 99% of the faces and 50% of the other windows. If the stages act independently, $`0.99^{10}\approx90\%`$ of the faces survive, but only $`0.5^{10}\approx0.1\%`$ of the others. The same principle returns in recommender systems (Chapter 78) and in two-stage detectors.

## Classical vision: motion and simple shapes

### Optical flow: which way did each pixel move?

**Optical flow** assigns to every pixel a vector $(u,v)$ that says how far it moved between two frames. **Dense** flow gives a vector for all pixels. **Sparse** flow follows only selected points, typically corners, and is much cheaper.

The basic assumption is **brightness constancy**: a point keeps its brightness while it moves. If it moves by $(u,v)$ between time $t$ and time $t+1$, then

```math
I(x+u,y+v,t+1)=I(x,y,t).
```

If the motion is small, we can expand the left side to first order:

```math
I(x,y,t)+I_xu+I_yv+I_t\approx I(x,y,t).
```

Here $I_t$ is the change in brightness at a fixed pixel from one frame to the next. Subtracting $I(x,y,t)$ gives the **optical flow constraint**

```math
I_xu+I_yv+I_t=0.
```

**A one-dimensional example.** Brightness rises by 10 per pixel to the right, so $I_x=10$. At a fixed pixel it falls by 5, so $I_t=-5$. Then $u=-I_t/I_x=0.5$: the pattern moved half a pixel to the right. This makes sense. If a ramp that rises to the right moves right, each fixed pixel now sees a darker part of it.

In two dimensions we have *one equation and two unknowns*. The equation fixes only the motion along the gradient. Motion along an edge leaves no trace. This is the **aperture problem**: look at a long diagonal stripe through a small hole, and you cannot tell whether it moves right, down, or both. We need another assumption, and there are two classical choices.

**Lucas–Kanade** (1981) assumes that all pixels in a small window move in the same way. A $5\times5$ window gives 25 equations for the two unknowns. They cannot all hold exactly, so we minimize the squared error

```math
\sum_i\big(I_{x,i}u+I_{y,i}v+I_{t,i}\big)^2.
```

Set the derivative with respect to $u$ to zero: $\sum I_x(I_xu+I_yv+I_t)=0$. Do the same for $v$. Together,

```math
\begin{bmatrix}\sum I_x^2&\sum I_xI_y\cr\sum I_xI_y&\sum I_y^2\end{bmatrix}\begin{bmatrix}u\cr v\end{bmatrix}=-\begin{bmatrix}\sum I_xI_t\cr\sum I_yI_t\end{bmatrix}.
```

The matrix on the left is the structure tensor $M$ again. We can solve only if both eigenvalues are clearly above zero. So *a point can be followed exactly when it is a corner*. On an edge $M$ has rank one, and this is the aperture problem in matrix form.

**Worked example.** Two pixels have gradients $(10,0)$ and $(10,10)$, with $I_t=-5$ and $-2$. The left matrix has entries $100+100=200$, $0+100=100$ and $0+100=100$. The sums on the right are $\sum I_xI_t=-50-20=-70$ and $\sum I_yI_t=-20$. We solve $200u+100v=70$ and $100u+100v=20$. Subtracting gives $100u=50$, so $u=0.5$, and then $v=-0.3$. The point moved half a pixel right and 0.3 pixels up, since $y$ points down.

**Horn and Schunck** (1981) keep every pixel separate but ask neighbouring vectors to be similar. They minimize over the whole image

```math
\sum_{x,y}\big(I_xu+I_yv+I_t\big)^2+\alpha^2\big(\Vert\nabla u\Vert^2+\Vert\nabla v\Vert^2\big).
```

The first part is the constraint. The second penalizes changes of the flow from pixel to pixel, with strength $\alpha^2$. In a blank region the first part says nothing, so the second fills it in from the surroundings. The result is dense. The weakness is at the boundary of a moving object: there the flow really does jump, and the penalty blurs the jump.

**Large motions.** The first-order expansion is good only for shifts that are small compared with the image detail, often about a pixel. The remedy is a **pyramid**. Shrink both images by 2, 4, 8 and so on. A shift of 12 pixels is only 3 pixels in an image shrunk by 4. Estimate it there, scale it up, shift the second image back by this amount, and estimate what remains at the next finer level.

**When the assumptions fail.** Brightness constancy fails under shadows, reflections, changing exposure and flicker. Small motion fails for fast objects. A shared motion in the window fails at object boundaries. A pixel that becomes hidden has no match at all. In practice, track forward and then backward, and reject points that do not return to where they started.

**Learned flow.** Modern methods keep the structure and learn the parts. **RAFT** (Teed and Deng, 2020) computes a feature vector for each position at one eighth of the resolution. It stores the similarity of *every* position in frame one with *every* position in frame two. A small recurrent network then improves the flow step by step, each time looking up the similarities around the current estimate. For a $440\times1024$ image the grid has $55\cdot128=7040$ positions, so the table has $7040^2\approx50$ million entries. The usual score is the **endpoint error**: the average length of the difference between the predicted and the true vector. If the prediction is $(3,4)$ and the truth is $(0,0)$, the error is 5 pixels. True flow is hard to measure in real scenes, so training relies heavily on rendered videos, and transfer to real ones must be checked.

### Lines, thresholds and shapes

Four small tools complete the classical set. They come up in quick questions, and in industrial inspection they are sometimes all we need.

**Otsu's threshold** splits a grey image into dark and bright. For each threshold, let $w_0$ and $w_1$ be the fractions of pixels on the two sides, and $\mu_0$ and $\mu_1$ their means. Choose the threshold with the largest $w_0w_1(\mu_1-\mu_0)^2$. This is the variance *between* the groups. Since the total variance is fixed and equals the variance between plus the variance within, it also gives the tightest groups. For the pixels $10,12,14,50,52,54$, the split in the middle gives $\frac12\cdot\frac12\cdot40^2=400$. A split after 12 gives $\frac13\cdot\frac23\cdot31.5^2=220.5$. The middle wins. One threshold fails if the lighting changes across the image. Then use a local one.

**Morphology** cleans a black-and-white mask. **Erosion** keeps a pixel only if its whole neighbourhood is foreground, so shapes shrink. **Dilation** adds a pixel if any neighbour is foreground, so shapes grow. **Opening** is erosion and then dilation: small dots vanish and large shapes return to roughly their size. **Closing** is the reverse order: small holes are filled.

The **Hough transform** finds lines by voting. Describe a line by its angle $\theta$ and its distance $\rho$ from the origin: $x\cos\theta+y\sin\theta=\rho$. Many lines pass through one edge pixel, and the pixel votes for each of them. The points $(0,2)$, $(1,1)$ and $(2,0)$ all vote for $\theta=45^\circ$ and $\rho=\sqrt2\approx1.41$, so this cell gets three votes. The cells with most votes are the lines. Gaps in a line only cost some votes. We avoid the form $y=mx+b$ because the slope $m$ of a vertical line is infinite.

**Template matching** slides a small picture over the image and compares. The usual score is **normalized cross-correlation**: subtract the mean from both patches, multiply pixel by pixel, add, and divide by both lengths. The result lies between $-1$ and $1$ and ignores brightness and contrast. It works when size and rotation are known, as on a production line. It fails when they are not. When touching objects must be separated, the **watershed** method treats the image as a landscape, floods it from chosen starting points, and draws a boundary where two lakes meet.

### When the classical tools are still a good choice

Use them when the scene is controlled, when there are no labels, when the processor is small, or when you must be able to explain each step. Calibration patterns, printed markers, tracking for drones and defect inspection are examples. Use a learned model when the category matters, or when light, viewpoint and background change freely: "find the pedestrians" cannot be written as a threshold. The two also combine well. A visual odometry system may use a learned detector for people and classical corners on the static background.

### Laboratory: filters, edges, corners, scale and flow

The program builds a clean image, a bright rectangle on a dark background, and tests each idea on it.

```python
def chapter50_classical_lab():
    import numpy as np
    from scipy import ndimage as ndi
    rng = np.random.default_rng(5005)
    # A bright rectangle on a dark background, values 60 and 180.
    clean = np.full((96, 128), 60.0); clean[30:70, 40:90] = 180.0
    truth = np.zeros(clean.shape, bool)
    truth[30:70, 40:90] = True
    boundary = truth ^ ndi.binary_erosion(truth)                      # the outermost pixels of the rectangle
    near = ndi.binary_dilation(boundary, iterations=2)

    # 1. Two kinds of noise, three filters: root-mean-square error to the clean image.
    gauss = clean + rng.normal(0, 20, clean.shape)
    pepper = clean.copy(); hit = rng.random(clean.shape) < 0.05
    pepper[hit] = rng.choice([0.0, 255.0], hit.sum())
    rms = lambda a: np.sqrt(np.mean((a - clean) ** 2))
    def bilateral(im, r=3, sd=1.5, sv=50.0):
        num = np.zeros_like(im); den = np.zeros_like(im)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                other = ndi.shift(im, (dy, dx), order=0, mode="nearest")
                w = np.exp(-(dx * dx + dy * dy) / (2 * sd ** 2) - (other - im) ** 2 / (2 * sv ** 2))
                num += w * other; den += w
        return num / den
    for name, im in (("Gaussian noise", gauss), ("salt and pepper", pepper)):
        print(f"{name}: RMS error noisy {rms(im):.1f}, Gaussian filter {rms(ndi.gaussian_filter(im, 1.5)):.1f}, "
              f"median 5x5 {rms(ndi.median_filter(im, 5)):.1f}, bilateral {rms(bilateral(im)):.1f}")

    # 2. Canny in four steps, compared with thresholding the raw gradient.
    def gradient(im):
        return ndi.sobel(im, axis=1) / 8, ndi.sobel(im, axis=0) / 8
    def canny(im, sigma, low, high):
        gx, gy = gradient(ndi.gaussian_filter(im, sigma)); mag = np.hypot(gx, gy)
        yy, xx = np.mgrid[:im.shape[0], :im.shape[1]]
        ux, uy = gx / (mag + 1e-9), gy / (mag + 1e-9)
        ahead = ndi.map_coordinates(mag, [yy + uy, xx + ux], order=1)
        behind = ndi.map_coordinates(mag, [yy - uy, xx - ux], order=1)
        thin = (mag > ahead) & (mag >= behind)                         # local maximum along the gradient
        weak = thin & (mag > low); strong = thin & (mag > high)
        label, n = ndi.label(weak, structure=np.ones((3, 3)))
        return np.isin(label, np.unique(label[strong])) & weak
    raw = np.hypot(*gradient(gauss)) > 15
    edges = canny(gauss, 1.5, 6, 15)
    for name, e in (("raw Sobel threshold", raw), ("Canny", edges)):
        found = (ndi.binary_dilation(e, iterations=2) & boundary).sum() / boundary.sum()
        print(f"{name}: {e.sum()} edge pixels, {(e & ~near).sum()} far from the true boundary, {found:.0%} of the boundary found")

    # 3. Structure tensor and Harris response on a flat area, an edge and a corner of the clean rectangle.
    gx, gy = gradient(ndi.gaussian_filter(clean, 1.0))
    w = lambda a: ndi.gaussian_filter(a, 2.0)
    A, B, C = w(gx * gx), w(gx * gy), w(gy * gy)
    R = A * C - B * B - 0.05 * (A + C) ** 2
    for name, (y, x) in (("flat", (10, 10)), ("edge", (50, 40)), ("corner", (31, 41))):
        lam = np.linalg.eigvalsh([[A[y, x], B[y, x]], [B[y, x], C[y, x]]])
        print(f"{name}: eigenvalues {lam[0]:.1f}, {lam[1]:.1f}; Harris response {R[y, x]:.0f}")
    peaks = (R == ndi.maximum_filter(R, 11)) & (R > 0.1 * R.max())
    print("Harris corners (row, column):", [tuple(int(v) for v in p) for p in np.argwhere(peaks)])

    # 4. Scale selection: the scale-normalised Laplacian of a Gaussian blob of width s peaks at sigma = s.
    yy, xx = np.mgrid[-60:61, -60:61]
    sig = np.arange(1.5, 14, 0.1)
    for s in (3.0, 6.0):
        blob = np.exp(-(xx ** 2 + yy ** 2) / (2 * s ** 2))
        resp = [-(t ** 2) * ndi.gaussian_laplace(blob, t)[60, 60] for t in sig]
        print(f"blob of width {s}: strongest response at sigma {sig[int(np.argmax(resp))]:.1f}")

    # 5. Lucas-Kanade on a smooth random texture: small shift, large shift, pyramid, and a striped patch.
    big = ndi.gaussian_filter(rng.normal(size=(200, 200)), 3.0); big = 50 * big / big.std()
    def lk(I0, I1, iters=1, d=(0.0, 0.0)):
        dy, dx = d; m = slice(25, -25)
        for _ in range(iters):
            moved = ndi.shift(I1, (-dy, -dx), order=3, mode="nearest")
            Iy, Ix = np.gradient(moved); It = moved - I0
            Ix, Iy, It = Ix[m, m].ravel(), Iy[m, m].ravel(), It[m, m].ravel()
            M = np.array([[Ix @ Ix, Ix @ Iy], [Ix @ Iy, Iy @ Iy]]); q = np.array([Ix @ It, Iy @ It])
            u, v = np.linalg.solve(M, -q); dx += u; dy += v
        return np.array([dx, dy]), np.linalg.cond(M)
    move = lambda dx, dy: ndi.shift(big, (dy, dx), order=3, mode="nearest")
    crop = lambda a: a[40:160, 40:160]
    print("Lucas-Kanade, true shift (0.6, -0.4): one step", np.round(lk(crop(big), crop(move(0.6, -0.4)))[0], 2),
          " five steps", np.round(lk(crop(big), crop(move(0.6, -0.4)), 5)[0], 2))
    I0, I1 = crop(big), crop(move(12, -8))
    direct = lk(I0, I1, 10)[0]
    down = lambda a: ndi.gaussian_filter(a, 2.0)[::4, ::4]
    def lk_small(a, b):
        d = np.zeros(2)
        for _ in range(10):
            mv = ndi.shift(b, (-d[1], -d[0]), order=3, mode="nearest"); Iy, Ix = np.gradient(mv); It = mv - a
            Ix, Iy, It = (z[5:-5, 5:-5].ravel() for z in (Ix, Iy, It))
            d += np.linalg.solve([[Ix @ Ix, Ix @ Iy], [Ix @ Iy, Iy @ Iy]], [-Ix @ It, -Iy @ It])
        return d
    coarse = lk_small(down(I0), down(I1))
    fine = lk(I0, I1, 10, (4 * coarse[1], 4 * coarse[0]))[0]
    print("true shift (12, -8): ten steps at full size", np.round(direct, 2), " coarse level", np.round(4 * coarse, 2), " then full size", np.round(fine, 2))
    stripes = np.tile(np.sin(np.arange(120) / 5.0) * 50, (120, 1))
    Iy, Ix = np.gradient(stripes)
    print("vertical stripes: structure tensor eigenvalues", np.round(np.linalg.eigvalsh([[np.mean(Ix * Ix), np.mean(Ix * Iy)], [np.mean(Ix * Iy), np.mean(Iy * Iy)]]), 2))
chapter50_classical_lab()
```

**What it shows.** First, the filters. The table gives the root-mean-square error in grey levels.

| Noise | Noisy | Gaussian filter | Median $5\times5$ | Bilateral |
|---|---|---|---|---|
| Gaussian, standard deviation 20 | 20.1 | 8.9 | 6.6 | 5.7 |
| Salt and pepper, 5% of pixels | 31.3 | 10.8 | 4.3 | 29.3 |

With ordinary noise, the filters that respect edges do better than the Gaussian one. With salt and pepper the bilateral filter fails almost completely. A broken pixel differs strongly from its neighbours, so the filter treats it as an edge and protects it. The best filter depends on the noise.

Next, the edges, on the image with Gaussian noise. A threshold on the raw gradient marked 3,137 pixels, of which 2,662 were far from the true boundary. Canny marked 174 pixels and none of them was far away. Both covered the whole boundary.

The Harris response was 0 on the flat area, about $-21{,}000$ on an edge and $+82{,}000$ at a corner. The four strongest points were the four corners. The blobs of width 3 and 6 gave their strongest response at $\sigma=3.0$ and $6.0$, as derived.

Finally, the flow. For a true shift of $(0.6,-0.4)$, one Lucas–Kanade step gave $(0.61,-0.41)$. For a shift of $(12,-8)$, ten steps at full size ended at $(2.97,-0.25)$, which is wrong. A first estimate on images shrunk by 4 gave $(9.29,-5.22)$, and from there the full-size steps reached $(12.00,-8.00)$. On vertical stripes one eigenvalue of the structure tensor was exactly 0: vertical motion cannot be seen.

These are small synthetic images. They show the mechanisms, not the performance on real photographs.

## Image classification: what the training recipe does

A classifier ends with $K$ numbers called logits. The softmax turns them into probabilities, and cross-entropy punishes a low probability for the correct class (Chapter 3). The architecture is a CNN (Chapter 14) or a Vision Transformer (Chapters 14 and 16). On top of this come many training choices, and together they matter as much as the architecture. Wightman, Touvron and Jégou (2021) trained an ordinary ResNet-50 with a modern recipe and reached 80.4% top-1 accuracy on ImageNet. The original recipe gives about 76.1%. So if a paper compares a new network with an old network trained the old way, we cannot tell which of the two changes helped. In practice we rarely start from zero. We take a network pretrained on many images and adapt it to our own (Chapter 58).

### The ingredients

**Augmentation** changes a training image in ways that do not change its label. Random crops and resizing vary the position and size of the object. Horizontal flips and colour changes vary pose and light. RandAugment and TrivialAugment draw such operations at random. Check each one against the task: a flipped "turn left" sign is a different sign.

**Mixup** blends two images, for example 70% of a cat and 30% of a dog, and blends the labels in the same proportion. **CutMix** pastes a rectangle of one image into another. If the rectangle covers 30% of the area, the label is 70% the first class and 30% the second. In mixup the share $\lambda$ is drawn at random from a Beta distribution. Both make the network change its answer gradually between examples, not in a sudden jump, and tend to improve calibration.

**Regularization** includes weight decay, label smoothing, and stochastic depth, which skips random layers during training (Chapter 13). **Optimization** usually means AdamW, or SGD with momentum, with a short warm-up and then a learning rate that falls along a cosine curve. An exponential moving average of the weights is often a little better than the final weights (Chapter 5).

**Resolution** has an effect that surprises people. A random crop takes a part of the image and enlarges it, so during training objects look *larger* than they are. The usual test takes a centred crop without that enlargement, so objects look smaller. The network has learned one size and is tested on another. Testing at a somewhat higher resolution makes the objects larger again and often improves accuracy (Touvron et al., 2019). This is the idea behind "train low, test high".

### Label smoothing sets a finite goal

With an ordinary label the target is 1 for the true class and 0 for the others. Softmax can only approach this if the logit gap grows without limit, so the weights keep growing and the model becomes overconfident.

**Label smoothing** takes a small share $\epsilon$ of the target and spreads it equally over all $K$ classes. The true class gets $1-\epsilon+\frac\epsilon K$, and every other class gets $\frac\epsilon K$. With $\epsilon=0.1$ and $K=10$ the targets are 0.91 and 0.01.

Cross-entropy is smallest when the predicted probabilities equal the targets. The ratio of two softmax probabilities is $e^{z_y-z_k}$, where $z_y$ is the logit of the true class and $z_k$ that of another class. So at the optimum

```math
z_y-z_k=\log\frac{1-\epsilon+\epsilon/K}{\epsilon/K}.
```

In the example this is $\log91\approx4.51$. The goal is now finite. (Some papers spread $\epsilon$ over the $K-1$ wrong classes only. The idea is the same and the numbers differ slightly.) There is a price: smoothing teaches the model to treat all wrong classes alike, so its outputs carry less information about which classes resemble each other. A teacher trained this way is worse for distillation (Müller, Kornblith and Hinton, 2019).

### Long tails: correct for the class frequencies

In real data a few classes are common and many are rare. This is a **long tail**. Suppose 99% of the training images are "normal" and 1% are "defect". For an unclear image, cross-entropy learns to answer "normal", because that is usually right. Ordinary accuracy likes this. But often we care about **balanced accuracy**: compute the accuracy within each class, and average the classes with equal weight.

What is the best rule for that? Let $\pi_y$ be the frequency of class $y$ in training. By Bayes' rule,

```math
p(y\mid x)=\frac{\pi_yp(x\mid y)}{p(x)}.
```

Balanced accuracy gives all classes equal weight, as if they were equally frequent. The best guess is then the class under which the image is most likely, that is, the largest $p(x\mid y)$. From the equation, $p(x\mid y)=p(y\mid x)p(x)/\pi_y$. The factor $p(x)$ is the same for all classes and can be dropped. So we divide each predicted probability by the class frequency. In terms of the logits $f_y(x)$, which equal $\log p(y\mid x)$ up to a common constant,

```math
\hat y(x)=\arg\max_y\big(f_y(x)-\log\pi_y\big).
```

This is **logit adjustment** (Menon et al., 2020).

**Worked example.** The model says 0.95 "normal" and 0.05 "defect". Dividing by 0.99 and 0.01 gives 0.96 and 5. The corrected answer is "defect". The model gave the defect five times its usual share, and that is the real evidence in the image.

We can apply the correction after training, as here. We can also build it into training: use cross-entropy on $f_y(x)+\log\pi_y$. The network then learns the frequencies through the added term, and the raw logits $f_y$ already give the balanced rule.

The older method is to **reweight** the loss by $1/\pi_y$. It aims at the same rule, but a few rare examples then get very large weights, which makes the gradient noisy. A large network can also fit all training examples whatever their weights. Cui et al. (2019) use a softer weight. They argue that the tenth similar image of a class adds less than the first, and replace the count $n_y$ by an "effective number" $\frac{1-\beta^{n_y}}{1-\beta}$. For $\beta=0.99$, 10 images count as 9.6 and 1,000 images as 100.

Logit adjustment has one assumption: the images *within* a class look the same in training and use, and only the frequencies differ. It cannot help if the network never learned features that separate the rare class.

### Laboratory: logit adjustment and the smoothed optimum

We draw three classes as Gaussian clouds with training frequencies 90%, 9% and 1%, train a logistic regression on 20,000 points, and test on balanced data. A number $\tau$ controls how much of $\log\pi_y$ is subtracted.

```python
def chapter50_recipe_lab():
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(5001)
    prior = np.array([0.90, 0.09, 0.01]); means = np.array([[0.0, 0.0], [1.6, 0.0], [0.0, 1.6]])
    def draw(n, p):
        y = rng.choice(3, n, p=p); return means[y] + rng.normal(size=(n, 2)), y
    Xtr, ytr = draw(20000, prior); Xte, yte = draw(30000, np.ones(3) / 3)            # balanced test set
    clf = LogisticRegression(C=1e3, max_iter=2000).fit(Xtr, ytr)
    logits = clf.decision_function(Xte)
    def balanced_acc(pred): return np.mean([np.mean(pred[yte == k] == k) for k in range(3)])
    pi_hat = np.bincount(ytr, minlength=3) / len(ytr)
    for tau in (0.0, 0.5, 1.0, 1.5):
        pred = (logits - tau * np.log(pi_hat)).argmax(1)
        print(f"logit adjustment tau={tau:.1f}: balanced accuracy {balanced_acc(pred):.3f}, recall per class "
              f"{[round(float(np.mean(pred[yte == k] == k)), 3) for k in range(3)]}")
    # Bayes rule for the balanced error: argmax p(x|y) (equal priors), from the true Gaussians.
    ll = -0.5 * ((Xte[:, None, :] - means[None]) ** 2).sum(-1)
    print(f"Bayes-optimal balanced accuracy (true class-conditionals): {balanced_acc(ll.argmax(1)):.3f}")
    # Label smoothing: the cross-entropy minimiser has a finite logit gap log((1 - eps + eps/K) / (eps/K)).
    K, eps = 10, 0.1
    target = np.full(K, eps / K); target[0] += 1 - eps
    z = np.zeros(K)
    for _ in range(5000):
        p = np.exp(z - z.max()); p /= p.sum(); z -= 1.0 * (p - target)
    print(f"label smoothing eps={eps}, K={K}: learned logit gap {z[0] - z[1]:.4f}, formula {np.log((1 - eps + eps / K) / (eps / K)):.4f}")
chapter50_recipe_lab()
```

**What it shows.** Recall is the accuracy within a class.

| Correction $\tau$ | Balanced accuracy | Recall, class 1 | Recall, class 2 | Recall, class 3 |
|---|---|---|---|---|
| 0 | 0.426 | 0.987 | 0.269 | 0.022 |
| 0.5 | 0.575 | 0.921 | 0.537 | 0.267 |
| 1 | 0.704 | 0.623 | 0.749 | 0.740 |
| 1.5 | 0.609 | 0.154 | 0.736 | 0.936 |

Without correction the rarest class is almost never found. The full correction reaches 0.704, the same as the best possible rule computed from the true distributions. Too much correction sacrifices the common class. In the second part, gradient descent on smoothed labels stopped at a logit gap of 4.5109, equal to the formula.

## Object detection

### Boxes and IoU

A detector returns boxes, so we need a number that says how well two boxes agree.

For a rectangle $B$ with sides parallel to the image, write the left, top, right and bottom coordinates as $(x_1,y_1,x_2,y_2)$, with $x_2>x_1$ and $y_2>y_1$. Its area is $(x_2-x_1)(y_2-y_1)$. For two rectangles, the common horizontal part starts at the larger of the two left coordinates and ends at the smaller of the two right coordinates. Its width is the difference, or zero if the difference is negative. The common height is found in the same way. Width times height is the intersection area $I$.

Let $B_p$ be the predicted box and $B_g$ the true box, called the **ground truth**. The area covered by at least one of them is the union $U=|B_p|+|B_g|-I$. We subtract $I$ because the common part was counted twice. The **intersection over union** is $\mathrm{IoU}=I/U$. It is 0 for boxes that do not touch and 1 for identical boxes. If we enlarge the whole picture, all areas grow by the same factor and the ratio does not change.

**Worked example.** The prediction is $(0,0,2,2)$ and the target is $(1,0,3,2)$. The intersection has width $2-1=1$ and height 2, so $I=2$. Both boxes have area 4, so $U=4+4-2=6$ and the IoU is $1/3$. An evaluation that asks for an IoU of at least $1/2$ rejects this box. Note how strict IoU is: half of each box is covered, and the score is only a third.

### From sliding windows to anchors

How can a network with a fixed output size return a variable number of boxes? The history of the answer explains the parts of a modern detector.

**R-CNN** (Girshick et al., 2014) took about 2,000 candidate regions from a classical method, cut each one out, resized it, and ran a CNN on it. It worked, but the CNN ran 2,000 times per image.

**Fast R-CNN** (2015) runs the CNN once on the whole image. For each region it cuts the matching part out of the *feature map*. The expensive work is now shared.

**Faster R-CNN** (Ren et al., 2015) also replaced the slow region method by a small network, the **region proposal network**. This is where anchors come in.

An **anchor** is a box of fixed size and shape, placed at every position of the feature map. Suppose the feature map is 16 times smaller than the image. Then neighbouring positions are 16 image pixels apart. This number is the **stride**. With three sizes and three shapes there are nine anchors per position. For each anchor the network answers two questions. Is there an object close to this box? And how should the box be moved and stretched to fit? So the network never has to invent a box. It only corrects a nearby one, and the number of outputs is fixed: one answer per anchor.

### How a box correction is written

Describe a box by its centre $(x,y)$, width $w$ and height $h$. The anchor is $(x_a,y_a,w_a,h_a)$. The network predicts four numbers:

```math
t_x=\frac{x-x_a}{w_a},\quad t_y=\frac{y-y_a}{h_a},\quad t_w=\log\frac{w}{w_a},\quad t_h=\log\frac{h}{h_a}.
```

**Worked example.** The anchor has centre $(100,100)$ and size $50\times50$. The object has centre $(110,95)$ and size $100\times25$. Then $t_x=10/50=0.2$, $t_y=-5/50=-0.1$, $t_w=\log2\approx0.69$ and $t_h=\log\frac12\approx-0.69$. To decode, reverse the steps: $x=100+50\cdot0.2=110$ and $w=50e^{0.69}=100$.

Each choice has a reason. Dividing by the anchor size makes errors relative: 10 pixels are a large mistake for a small object and a small one for a bus. The logarithm turns ratios into differences. Twice too wide and half as wide become $+0.69$ and $-0.69$, equally wrong. And the decoded width $w_ae^{t_w}$ is always positive.

The loss on these numbers is usually **smooth L1**. For an error $e$ it is $\frac12e^2$ when $|e|<1$ and $|e|-\frac12$ otherwise. Near zero it is smooth, like a square. For large errors it grows only linearly, so one badly wrong box does not dominate the batch.

### Which anchors should learn which object?

Training needs a label for every anchor. The classic rule uses IoU. In RetinaNet an anchor is **positive** if its IoU with an object is at least 0.5, **negative** (background) if it is below 0.4, and ignored in between. Only positive anchors get a box loss.

This rule is hard on small objects. Take an object of $16\times16$ pixels and a smallest anchor of $32\times32$. Even if the two are perfectly centred, the object lies inside the anchor, so the IoU is $256/1024=0.25$. The object can never reach 0.5. Unless there is a special rule that gives it at least its best anchor, the network is told that this object is background. This is a common interview question: "the objects are much smaller than your anchors, what happens?" The remedies are smaller anchors, feature maps with smaller stride, larger input images or image tiles, and the adaptive rules described below.

### Two-stage and one-stage detectors

**Two-stage detectors** such as Faster R-CNN work in two passes. The first proposes a few hundred to a few thousand regions that may contain an object. The second looks at each region again, decides the class, and corrects the box once more.

To look again, the second stage must cut a region out of the feature map. The older **RoIPool** rounded the region to whole cells. With stride 16, rounding can move it by several image pixels. That hardly matters for a class, but it hurts a small object or an exact mask. **RoIAlign** does not round. It reads the feature map at fractional positions by **bilinear interpolation**, a weighted average of the four surrounding cells. At a quarter of the way from a cell with value 8 to its right neighbour with value 12, it reads $0.75\cdot8+0.25\cdot12=9$.

**One-stage detectors** such as SSD, YOLO and RetinaNet predict class and box at every position in a single pass. The first YOLO divided the image into $7\times7$ cells. Each cell predicted two boxes, with five numbers each, and 20 class scores: $7\cdot7\cdot(2\cdot5+20)=1470$ numbers in total. This was very fast. It was weak on groups of small objects, because one cell could answer for only one class.

**Feature pyramids.** Objects come in very different sizes. Early layers of a CNN have fine resolution but simple features. Late layers have rich features on a coarse grid. A **feature pyramid network**, FPN (Lin et al., 2017), combines them. It takes the coarse, rich map, enlarges it, and adds the finer map of the layer below, step by step. Now every resolution has rich features. Large objects are detected on the coarse maps and small ones on the fine maps.

**Anchor-free detectors** drop the fixed boxes. **FCOS** treats a position inside an object as a positive and predicts the four distances from there to the sides of the box. **CenterNet** predicts a heatmap whose peaks are object centres, and the size at each peak. There are fewer settings to tune. The question "which positions should learn which object?" remains, and we will see that it matters more than the anchors.

*Likely follow-up: "One stage or two?"* Two stages were traditionally more accurate, and one stage faster. The gap has mostly closed. With a tight time limit, start with a one-stage or a real-time DETR model. Compare on your own data, at the same input size and including the post-processing time.

### Focal loss: too many easy negatives

How many anchors does a one-stage detector have? For an $800\times800$ image, RetinaNet uses grids with $100^2$, $50^2$, $25^2$, $13^2$ and $7^2$ positions and nine anchors at each. That gives $13{,}343\cdot9\approx120{,}000$ anchors, for perhaps five objects.

Almost all anchors see plain background, and the network soon gets them right. Suppose 100,000 background anchors have a probability of 0.99 for the correct answer. Each contributes only $-\ln0.99\approx0.01$ to the loss, but together they contribute about 1,000. Fifty hard anchors with loss 2 contribute 100. So the loss is mostly about anchors that are already correct. A two-stage detector has this problem to a lesser degree, because the first stage removes most of the background.

**Focal loss** (Lin et al., 2017) makes easy examples count less. Let $p_t$ be the probability given to the correct answer. The loss is

```math
\mathrm{FL}(p_t)=-(1-p_t)^\gamma\log p_t.
```

It is cross-entropy times the factor $(1-p_t)^\gamma$. With $\gamma=2$, an anchor with $p_t=0.99$ is multiplied by $0.01^2=10^{-4}$, and one with $p_t=0.5$ by $0.25$. In our example the easy anchors now contribute about $0.1$ in total. The hard ones, if their loss of 2 means $p_t=e^{-2}\approx0.135$, keep $`0.865^2\approx75\%`$ of their loss, about 75. The attention has moved to the hard ones.

The paper adds a class weight $\alpha_t$: 0.25 for objects and 0.75 for background. It surprises people that the rare class gets the *smaller* weight. The reason is that the factor $(1-p_t)^\gamma$ has already reduced the background so much that the balance must be moved back a little.

**What the gradient does.** For an object anchor with $p=\sigma(z)$, use the product rule and $\frac{dp}{dz}=p(1-p)$. The derivative of $(1-p)^\gamma$ is $-\gamma(1-p)^{\gamma-1}\cdot p(1-p)=-\gamma p(1-p)^\gamma$. The derivative of $\log p$ is $1-p$. Together

```math
\frac{\partial\mathrm{FL}}{\partial z}=(1-p)^\gamma\big(\gamma p\log p-(1-p)\big).
```

Cross-entropy gives $-(1-p)$. For $\gamma=2$ the focal gradient is about 0.60 times this at $p=0.5$, and 0.03 times at $p=0.9$. A common implementation error is to compute the factor $(1-p)^\gamma$ without letting the gradient through it. The first term in the bracket is then lost, and we optimize something else.

**A good start.** If all anchors start at $p=0.5$, then 100,000 background anchors have a total loss of about $100{,}000\cdot\ln2\approx69{,}000$. The first updates do nothing but push everything toward "background", and training may diverge. So set the bias of the last layer such that every anchor starts at a small probability $\pi$. Solving $\sigma(b)=\pi$ gives $b=-\log\frac{1-\pi}\pi$. For $\pi=0.01$ this is $-4.60$, and the initial loss falls to about 1,000.

### Non-maximum suppression

Several neighbouring anchors usually respond to the same object. **Non-maximum suppression**, NMS, removes the duplicates. Sort the boxes by score. Keep the best one. Delete every other box of the same class whose IoU with it is above a threshold, often 0.5. Repeat with the best of the remaining boxes.

**Worked example.** Three boxes have scores 0.9, 0.8 and 0.7. The IoU between the first two is 0.7. The third overlaps neither. We keep the 0.9 box, delete the 0.8 box, and keep the 0.7 box.

NMS assumes that two boxes with a large overlap show the same object. In a crowd this is false: two people who stand close together may overlap by more than 0.5, and one of them disappears. A higher threshold keeps both but lets duplicates through. **Soft-NMS** does not delete a box. It lowers its score according to the overlap. The threshold is one more setting to tune, and the network never learns about this step, because sorting and deleting have no useful gradient.

### DETR predicts a set

**DETR** (Carion et al., 2020) has neither anchors nor NMS. A backbone produces image features. A Transformer decoder starts from a fixed number of learned vectors, for example 100, called **object queries**. Each query looks at the image features by cross-attention and at the other queries by self-attention. In the end each query outputs one box and one class, where "no object" is a possible class. An image with three objects should give three real answers and 97 times "no object".

How do we train this? The objects in an image have no order. If query 7 finds the left bicycle and query 12 the right one, this is as good as the other way round. So before we compute the loss, we must decide which query is responsible for which object. DETR chooses the assignment that is cheapest in total. The cost between object $i$ with class $c_i$ and box $b_i$, and query $j$ with class probabilities $\hat p_j$ and box $\hat b_j$, is

```math
C_{ij}=-\hat p_j(c_i)+\lambda_1\Vert b_i-\hat b_j\Vert_1+\lambda_2\big(1-\mathrm{GIoU}(b_i,\hat b_j)\big).
```

It is low if the query gives the right class a high probability and its box is close. The numbers $\lambda_1$ and $\lambda_2$ set the balance. GIoU is a version of IoU that we derive below. The **Hungarian algorithm** finds the assignment with the smallest total cost, in time proportional to $N^3$ for $N$ queries.

**Worked example.** Objects A and B have costs $(1,2,6)$ and $(1.1,5,4)$ for queries 1, 2 and 3. Both prefer query 1, but only one can have it. If A takes query 1, B's best choice is query 3, total $1+4=5$. If A takes query 2, B can take query 1, total $2+1.1=3.1$. If A takes query 3, the best total is $6+1.1=7.1$. The best assignment is A to 2 and B to 1. Query 3 gets the target "no object".

After the matching, matched queries learn class and box, and all others learn "no object". This is why DETR needs no NMS. If two queries find the same bicycle, only one is matched, and the other is punished. Through self-attention a query can see that another one has already taken the object.

The matching itself is a discrete choice. We do not differentiate through it. We compute it, hold it fixed, and differentiate the loss of the chosen pairs. The "no object" class is far more frequent than the others, so its loss gets a smaller weight, 0.1 in the paper.

## Scoring a detector: average precision

### From matches to a curve

Fix one class and one IoU threshold, say 0.5. For each image, go through its detections from the highest score to the lowest. A detection takes the true box with the largest IoU among those not yet taken, provided that this IoU reaches the threshold. It is then a **true positive**. Otherwise it is a **false positive**. Each true box can be taken only once, so a second detection of the same object is a false positive even if its position is perfect.

Now put the detections of *all* images in one list, sorted by score. Go down the list and count. After each entry, let $T$ be the number of true positives so far, $F$ the number of false positives, and $M$ the total number of true objects. **Precision** is $T/(T+F)$: how many of my detections are right? **Recall** is $T/M$: how many of the objects have I found? Going down the list, recall can only grow. Precision moves up and down.

**Average precision**, AP, is the area under the precision-recall curve after smoothing its dents. For a recall $r$, take the highest precision at any point with recall at least $r$. If recall $r$ is never reached, take 0.

**Worked example.** There are two objects. In score order the detections are right, wrong, right. After the first: precision 1, recall $\frac12$. After the second: precision $\frac12$, recall $\frac12$. After the third: precision $\frac23$, recall 1. The smoothed curve is 1 up to recall $\frac12$, and $\frac23$ after that. The area is

```math
\frac12\times1+\frac12\times\frac23=\frac56\approx0.833.
```

**COCO** uses a slightly different sum. It reads the smoothed curve at the 101 recall values $0,0.01,\ldots,1$ and averages them. In the example, 51 of these values (0 to 0.50) have precision 1 and 50 have $\frac23$, so the result is $(51+50\cdot\frac23)/101\approx0.8350$. If the detector returned only the first two boxes, recall would stop at $\frac12$, and the score would be $51/101\approx0.505$.

The main COCO number averages over ten IoU thresholds, $0.50,0.55,\ldots,0.95$, and over all classes. It is often called mAP, or simply AP. **AP50** and **AP75** use one threshold. COCO also reports AP for small objects (area below $32^2$ pixels), medium ones, and large ones (above $96^2$).

### What average precision does and does not tell

AP depends only on the *order* of the scores. If we replace every score by its square, the order stays and AP does not change. So AP says nothing about whether a score of 0.9 means a 90% chance of being right (Chapter 11), and it does not choose the threshold you will use in production. For a product, also report precision and recall at the chosen threshold.

If AP50 improves and AP75 does not, the model probably finds more objects but places the boxes no better. To find out what is wrong, sort the errors into types: a missed object, the wrong class, a poor box, a duplicate, or a hit on background. The **TIDE** toolkit (Bolya et al., 2020) goes one step further. For each type it asks how much AP would rise if all errors of that type were repaired. That tells you what to work on first.

Two details matter when numbers are compared. First, some regions are marked as **crowd**, such as a stand full of spectators. A detection that falls inside such a region is ignored and not counted as wrong. There the overlap is divided by the area of the *detection*, so a small box inside a big crowd region has overlap 1. Second, COCO keeps at most 100 detections per image and uses a fixed rule for equal scores. For published results, use [COCO's reference evaluator](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) and not your own code. If a class has no true objects at all, recall divides by zero. Say how such classes are treated; do not let them count as 0 silently.

### Avoid evaluating an easier problem

Frames of one video look almost the same. So do two scans of one patient, or two crops of one photo. If such pairs are split between training and test, the test becomes a memory test. Split by the unit that will be new in use: by patient, by video, by camera, or by time.

### Resize the labels with the image

When an image is flipped, resized or padded, the boxes must follow. Many real failures come from here, and the network is innocent.

**Flipping.** In an image of width $W$, a horizontal flip sends the interval $[x_1,x_2]$ to $[W-x_2,W-x_1]$. The two ends change places. If you forget this, the box has a negative width. Here coordinates are measured from the left edge of the image. If they are instead the numbers of pixel centres, $0$ to $W-1$, use $W-1$ in place of $W$. The detector and the evaluator must use the same convention.

**Letterboxing** fits an image into a square without distortion. It is resized until the longer side fits, and the rest is filled with padding. With scale factors $s_x,s_y$ and left and top padding $p_x,p_y$,

```math
x'=s_xx+p_x,\qquad y'=s_yy+p_y.
```

To return to the original image, first subtract the padding and then divide by the scale.

**Worked example.** An image of $960\times540$ goes into a $640\times640$ input. The scale is $\frac23$, so the image becomes $640\times360$. The remaining 280 rows are split into 140 above and 140 below. The box $[150,90,450,300]$ becomes $[100,200,300,340]$. Going back, $(200-140)\cdot\frac32=90$ and $(340-140)\cdot\frac32=300$, as it should be. If we forget to subtract the padding, we get 300 and 510: the detector was right and the score is zero.

### Laboratory: AP envelope and overlap metrics

This program confirms the numbers above, including the letterbox example and the flip.

```python
def vision_depth_checks():
    import numpy as np
    outcomes = np.array([1, 0, 1])
    tp = np.cumsum(outcomes)
    precision = tp/np.arange(1, 4)
    recall = tp/2
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    ap = np.sum(np.diff(np.r_[0., recall])*envelope)
    assert np.isclose(ap, 5/6)
    def recall_grid_ap(recall, precision):
        # The envelope is nonincreasing. The first reachable index gives its value.
        grid = np.linspace(0, 1, 101)
        best_precision = np.maximum.accumulate(precision[::-1])[::-1]
        first_rank = np.searchsorted(recall, grid, side="left")
        return np.r_[best_precision, 0.][first_rank].mean()

    np.testing.assert_allclose(recall_grid_ap(recall, precision), 253/303)
    np.testing.assert_allclose(recall_grid_ap(recall[:2], precision[:2]), 51/101)

    # Box coordinates are continuous edges, in x_min, y_min, x_max, y_max order.
    box = np.array([150., 90., 450., 300.])
    scale = np.full(4, 2/3)
    padding = np.array([0., 140., 0., 140.])
    letterboxed = scale * box + padding
    np.testing.assert_allclose(letterboxed, [100., 200., 300., 340.])
    np.testing.assert_allclose((letterboxed - padding) / scale, box)
    flipped = box.copy()
    flipped[[0, 2]] = 960 - box[[2, 0]]
    np.testing.assert_allclose(flipped, [510., 90., 810., 300.])
    intersection, union = 3., 7.
    iou = intersection/union
    dice = 2*intersection/(union+intersection)
    assert np.isclose(dice, 2*iou/(1+iou))
    assert not np.isclose(np.mean(2*np.array([0., 1.])/(1+np.array([0., 1.]))),
                          2*0.5/(1+0.5))
    print("vision depth: interpolated AP and nonlinear metric averaging passed")
vision_depth_checks()
```

## Label assignment and the origin of duplicate detections

For each object, a dense detector must choose which of its many thousand predictions are trained as positives. This choice is called **label assignment**. Zhang et al. (2019) compared an anchor-based and an anchor-free detector and gave both the same definition of positives and negatives. The two then performed alike. So the assignment explained most of a gap that people had attributed to anchors.

### Better than a fixed threshold

We have seen that a fixed IoU threshold gives large objects many positives and small ones few or none. **ATSS** adapts the threshold to each object. For every pyramid level, take the $k$ anchors whose centres are closest to the centre of the object. Compute their IoUs with the object. The threshold is the *mean plus the standard deviation* of these IoUs. Keep the anchors above it whose centre lies inside the object.

**Worked example.** For a large object the candidate IoUs are $0.2,0.4,0.6,0.8$. The mean is 0.5 and the standard deviation 0.22, so the threshold is 0.72 and one anchor is kept. For a small object they are $0.05,0.10,0.15,0.30$. The mean is 0.15 and the standard deviation 0.09, so the threshold is 0.24. The anchor with 0.30 becomes positive, although a fixed threshold of 0.5 would have left this object with nothing.

### Assignment as a transport problem

Two objects close together may both want the same anchors. **OTA**, optimal transport assignment (Ge et al., 2021), settles this for all objects at once. Think of deliveries. Object $i$ has $k_i$ labels "positive" to give away. The background has all the remaining labels. Every anchor needs exactly one label. Delivering a label from object $i$ to anchor $j$ costs $C_{ij}$, the class loss plus box loss of this pair. We look for the cheapest delivery plan. Let $P_{ij}\ge0$ be the amount delivered:

```math
\min_P\sum_{i,j}P_{ij}C_{ij}\qquad\text{with}\quad\sum_jP_{ij}=k_i\quad\text{and}\quad\sum_iP_{ij}=1.
```

The Hungarian matching of DETR is the special case where every object gives away exactly one label.

Solving this exactly is slow. **Sinkhorn's method** (Cuturi, 2013) solves a slightly smoothed problem quickly. Start with the table $e^{-C_{ij}/\varepsilon}$, which is large where the cost is small. Rescale each row so that it adds up to its supply. Then rescale each column so that it adds up to 1. This disturbs the rows a little, so repeat until both fit. The smaller $\varepsilon$ is, the closer we get to the exact plan, and the more rounds we need. A cheaper variant, **SimOTA**, just gives each object its $k_i$ cheapest anchors.

### Why one-to-many training needs NMS

All the rules so far make several neighbouring predictions positive for one object. The network learns to answer several times, so at test time it does, and NMS has to clean up. The duplicates are not an accident. We trained them.

**One-to-one** assignment trains one prediction per object to answer and all others to stay silent. For this, the predictions must know about each other. In DETR they do, through self-attention between the queries. In a purely convolutional head, two neighbouring positions see nearly the same image and cannot agree on who should answer.

One-to-one training has its own cost. Only a handful of predictions per image get a positive label, so the backbone receives little guidance. Several methods combine the two kinds of training. **Co-DETR** (Zong et al., 2022) adds helper heads with one-to-many assignment during training and removes them afterwards. **Group DETR** trains several groups of queries, each with its own one-to-one matching. **YOLOv10** (Wang et al., 2024) gives a convolutional detector two heads: a one-to-many head that guides training, and a one-to-one head that is used at test time. Both use the same matching score, so that they agree on the best prediction.

### Why the first DETR trained slowly

The first DETR needed 500 passes over the data, while Faster R-CNN needs a few dozen. Two reasons are usually given.

The *matching is unstable* early in training. When two queries are almost equally close to an object, a tiny change decides which one is matched. A query may be told "you are the bicycle" in one step and "you are nothing" in the next. **Denoising training** (DN-DETR, DINO) adds extra queries that start from slightly shifted copies of the true boxes. For these the correct object is known, so no matching is needed and the goal does not jump.

The *attention is spread out* at first over all positions of the image and has to learn where to look. **Deformable DETR** (Zhu et al., 2020) lets each query look at only a few points, for example 4 on each of 4 resolutions, and learns where to put them. This also saves work. A map of $100\times150$ positions has $15{,}000^2=2.25\cdot10^8$ attention scores in the encoder. With 16 points per position there are $2.4\cdot10^5$.

### Real-time detectors without NMS

These ideas made DETR models fast enough for video. The figures below are the authors' own, from their abstracts, measured on their hardware.

| Model | Main idea | Reported result on COCO |
|---|---|---|
| RT-DETR (Zhao et al., 2023) | a faster encoder, no NMS delay | beats YOLO models of its time at equal speed |
| D-FINE (Peng et al., 2024) | predicts distributions over the box edges | 54.0 AP (L) at 124 frames/s and 55.8 (X) at 78 on a T4 |
| RF-DETR (Robinson et al., 2025) | architecture search from a pretrained backbone | above 60 AP in real time; smallest model 48.0 AP |

D-FINE reaches 57.1 and 59.3 AP when it is first trained on a larger dataset, Objects365. So part of such gains comes from data. The direction is clear, namely detectors without NMS on strong pretrained backbones. The ranking on *your* data is not.

### Laboratory: Sinkhorn assignment, adaptive thresholds and matching instability

```python
def chapter50_assignment_lab():
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from scipy.special import logsumexp
    rng = np.random.default_rng(5002)
    def sinkhorn(C, supply, demand, eps, iters=3000):
        logK = -C / eps; f = np.zeros(len(supply)); g = np.zeros(len(demand))
        for _ in range(iters):
            f = eps * (np.log(supply) - logsumexp((g[None, :] - C) / eps, axis=1))
            g = eps * (np.log(demand) - logsumexp((f[:, None] - C) / eps, axis=0))
        return np.exp((f[:, None] + g[None, :] - C) / eps)
    # 1. One-to-one: entropic OT with small eps recovers the Hungarian assignment.
    C = rng.random((6, 6))
    r, c = linear_sum_assignment(C)
    plan = sinkhorn(C, np.ones(6), np.ones(6), eps=0.01)
    print("Sinkhorn (eps=0.01) rounds to the Hungarian assignment:", np.array_equal(plan.argmax(1), c),
          "| transported cost", round(float((plan * C).sum()), 4), "vs optimum", round(float(C[r, c].sum()), 4))
    # 2. OTA-style one-to-many: each of 3 objects supplies k=4 positive labels, background absorbs the rest of 30 anchors.
    n_anchor, n_gt, k = 30, 3, 4
    cost = rng.random((n_gt, n_anchor)) * 2
    for g_ in range(n_gt): cost[g_, g_ * 10:g_ * 10 + 6] *= 0.2                  # anchors near each object are cheap
    Cfull = np.vstack([cost, np.full((1, n_anchor), 1.0)])                        # last row: background
    supply = np.array([k] * n_gt + [n_anchor - k * n_gt], float)
    plan = sinkhorn(Cfull, supply, np.ones(n_anchor), eps=0.05)
    owner = plan.argmax(0)
    print("OTA-style assignment: positives per object", [int(np.sum(owner == g_)) for g_ in range(n_gt)],
          "| background anchors", int(np.sum(owner == n_gt)))
    # 3. ATSS: threshold = mean + std of the candidate IoUs, per object.
    ious = rng.beta(2, 5, 9) * 0.9; thr = ious.mean() + ious.std()
    print(f"ATSS on 9 candidates: IoU threshold {thr:.3f}, positives {int(np.sum(ious >= thr))}")
    # 4. Matching instability: small changes of near-tied predictions flip the Hungarian assignment.
    gt = rng.random((5, 2)); flips = []
    for noise in (0.02, 0.1):
        changed = 0
        for _ in range(500):
            pred = gt[rng.permutation(5)] + rng.normal(0, noise, (5, 2))
            pred = np.vstack([pred, gt + rng.normal(0, noise, (5, 2))])           # 10 queries, two near each object
            a = linear_sum_assignment(np.linalg.norm(pred[:, None] - gt[None], axis=-1).T)[1]
            pred2 = pred + rng.normal(0, noise / 4, pred.shape)
            b = linear_sum_assignment(np.linalg.norm(pred2[:, None] - gt[None], axis=-1).T)[1]
            changed += not np.array_equal(a, b)
        flips.append(changed / 500)
    print(f"fraction of steps whose matching changes under a small perturbation: noise 0.02 -> {flips[0]:.2f}, 0.1 -> {flips[1]:.2f}")
    # 5. Attention cost: dense self-attention over a 100x150 feature map vs deformable attention (8 heads, 4 levels, 4 points).
    N = 100 * 150
    print(f"dense encoder attention score entries {N * N:.2e} per head; deformable sampled points {N * 4 * 4:.2e} per head")
chapter50_assignment_lab()
```

**What it shows.** On a random $6\times6$ problem, Sinkhorn with $\varepsilon=0.01$ chose the same pairs as the Hungarian algorithm, at a cost of 1.2182 against the optimum 1.2177. With three objects that each give four positives to 30 anchors, rounding the smooth plan gave 3, 4 and 5 positives and 18 background anchors. The plan itself is fractional, so rounding does not keep the counts exactly. ATSS on nine random candidates set a threshold of 0.478 and kept one.

The last test is about stability. Ten queries lie around five objects, two near each. A small random push changed the matching in 50% of the trials when the queries were close to the objects, and in 69% when they were further away. The push was a quarter of the spread of the queries. This is the jumping target described above.

## Box regression: overlap losses and distributions

### From IoU to GIoU, DIoU and CIoU

The score uses IoU, so why not train on $1-\mathrm{IoU}$ directly? It treats large and small boxes alike, which is good. But it is **flat when the boxes do not touch**. The IoU is 0 whether the gap is one pixel or a thousand, so the gradient is zero and nothing pulls the box toward its target.

**Generalized IoU**, GIoU, repairs this. Let $C$ be the smallest rectangle that contains both boxes. The part of $C$ that neither box covers has area $|C|-U$. Subtract its share:

```math
\mathrm{GIoU}=\mathrm{IoU}-\frac{|C|-U}{|C|}.
```

**Worked example.** Put the prediction at $(-3,0,-1,2)$ and the target at $(1,0,3,2)$. They do not touch, so the IoU is 0. The union is $4+4=8$. The enclosing rectangle runs from $-3$ to 3 and has area $6\cdot2=12$. So $\mathrm{GIoU}=0-\frac4{12}=-\frac13$. If the prediction moves away, the gap grows and GIoU falls toward $-1$. If it comes closer, GIoU rises. Now there is a direction to follow.

GIoU has a blind spot of its own. If the prediction lies **inside** the target, the enclosing rectangle is the target, and so is the union. The extra term is zero, and GIoU equals IoU. Moving the small box around inside the large one changes no area, so there is no gradient for its position. **DIoU** (Zheng et al., 2019) adds the distance between the two centres, divided by the diagonal of the enclosing rectangle, both squared:

```math
\mathrm{DIoU}=\mathrm{IoU}-\frac{\rho^2}{c^2}.
```

This pulls the centres together even when the areas do not change. **CIoU** also adds a term for the ratio of width to height. In practice an overlap loss is often combined with an L1 loss on the coordinates, as in DETR, because the two are flat in different places.

### Let the score say how good the box is

NMS and AP sort boxes by their class score. But a high class score means "this is surely a dog", not "this box is accurate". A sure dog with a poor box can then push out a better box. **Quality focal loss** (Li et al., 2020) changes the training target of the class score from 1 to the IoU of the predicted box. A score of 0.9 now says both "dog" and "good box".

### Predict a distribution for each side

Where exactly does a box end if the side is hidden behind a tree? One number cannot say "somewhere between 5 and 9". **Distribution focal loss** lets the network predict probabilities $S_0,S_1,\ldots$ for the distances $0,1,2,\ldots$ and uses the mean $\sum_iiS_i$ as the answer. A clear side gives one sharp peak, a hidden one a wide distribution.

The target is usually not a whole number. For a distance of 5.3 the loss rewards the two neighbours, 5 and 6, with weights 0.7 and 0.3:

```math
-\big[0.7\log S_5+0.3\log S_6\big].
```

This is a cross-entropy, so its minimum is at $S_5=0.7$ and $S_6=0.3$. The mean is then $5\cdot0.7+6\cdot0.3=5.3$, exactly the target. For a target $y$ between the whole numbers $i$ and $i+1$, the weights are $i+1-y$ and $y-i$. D-FINE refines such distributions step by step through its decoder layers.

### Laboratory: containment, the focal gradient and distributional targets

```python
def chapter50_regression_lab():
    import numpy as np
    def ious(p, t):
        ix = max(0.0, min(p[2], t[2]) - max(p[0], t[0])); iy = max(0.0, min(p[3], t[3]) - max(p[1], t[1]))
        inter = ix * iy; ap = (p[2] - p[0]) * (p[3] - p[1]); at = (t[2] - t[0]) * (t[3] - t[1]); union = ap + at - inter
        cw = max(p[2], t[2]) - min(p[0], t[0]); ch = max(p[3], t[3]) - min(p[1], t[1])
        iou = inter / union; giou = iou - (cw * ch - union) / (cw * ch)
        rho2 = ((p[0] + p[2]) / 2 - (t[0] + t[2]) / 2) ** 2 + ((p[1] + p[3]) / 2 - (t[1] + t[3]) / 2) ** 2
        diou = iou - rho2 / (cw ** 2 + ch ** 2)
        return iou, giou, diou
    target = np.array([0.0, 0.0, 10.0, 10.0])
    def grad_center(box, which, h=1e-5):                      # derivative of 1 - metric w.r.t. moving the box in x
        e = np.array([h, 0, h, 0]); return -(ious(box + e, target)[which] - ious(box - e, target)[which]) / (2 * h)
    small = np.array([1.0, 4.0, 3.0, 6.0])                    # inside the target, off-centre
    i, g, d = ious(small, target)
    print(f"contained box: IoU {i:.3f}, GIoU {g:.3f}, DIoU {d:.4f}; d(1-metric)/dx: IoU {abs(grad_center(small, 0)):.1e}, "
          f"GIoU {abs(grad_center(small, 1)):.1e}, DIoU {grad_center(small, 2):+.4f}")
    # Distribution focal loss: minimise -[(y_{i+1}-y) log S_i + (y-y_i) log S_{i+1}] over a softmax on bins 0..16.
    bins = np.arange(17.0); y = 5.3; i0 = int(np.floor(y))
    z = np.zeros(17)
    for _ in range(4000):
        S = np.exp(z - z.max()); S /= S.sum()
        target_dist = np.zeros(17); target_dist[i0] = i0 + 1 - y; target_dist[i0 + 1] = y - i0
        z -= 0.5 * (S - target_dist)
    S = np.exp(z - z.max()); S /= S.sum()
    print(f"distribution focal loss: expectation of the learned distribution {S @ bins:.4f} for target {y}; mass on bins 5,6: {S[5]:.3f}, {S[6]:.3f}")
    # Focal-loss gradient for a positive with p = sigmoid(z): (1-p)^gamma (gamma p log p - (1 - p)).
    for p in (0.5, 0.9, 0.99):
        zz = np.log(p / (1 - p)); h = 1e-6
        fl = lambda z: -(1 - 1 / (1 + np.exp(-z))) ** 2 * np.log(1 / (1 + np.exp(-z)))
        fd = (fl(zz + h) - fl(zz - h)) / (2 * h); formula = (1 - p) ** 2 * (2 * p * np.log(p) - (1 - p))
        print(f"p={p}: focal gradient {fd:+.3e} (formula {formula:+.3e}), cross-entropy gradient {-(1 - p):+.3e}, ratio {fd / -(1 - p):.4f}")
    # Prior initialisation: with 100,000 anchors of which 10 are positive, the initial loss with b=0 vs b=-log((1-pi)/pi).
    n, pos = 100_000, 10
    for pi in (0.5, 0.01):
        b = -np.log((1 - pi) / pi); p0 = 1 / (1 + np.exp(-b))
        loss = -(pos * np.log(p0) + (n - pos) * np.log(1 - p0))
        print(f"initial foreground probability {p0:.2f}: summed cross-entropy {loss:,.0f} (negatives contribute {-(n - pos) * np.log(1 - p0) / loss:.1%})")
chapter50_regression_lab()
```

**What it shows.** A $2\times2$ box inside a $10\times10$ target had IoU and GIoU of 0.040, and no gradient at all for its position. DIoU was $-0.0050$, with a gradient of size 0.0300 toward the centre. The measured focal gradients agreed with the formula. They were 0.597, 0.029 and 0.0003 times the cross-entropy gradient at $p=0.5$, 0.9 and 0.99. With 100,000 anchors, 10 of them positive, the initial loss was 69,315 at $p=0.5$ and 1,051 at $p=0.01$. For the target 5.3, the learned distribution put 0.700 and 0.300 on 5 and 6, with mean 5.3025.

## Segmentation: a label for every pixel

### Three versions of the task

**Semantic segmentation** gives every pixel a class. Two cars side by side become one "car" region. **Instance segmentation** finds each countable object and gives it its own mask, so the two cars are separate, but the road gets no label. **Panoptic segmentation** does both: every pixel gets a class, and pixels of countable objects also get an object number.

Choose by the question the product must answer. "Which part of the image is road?" is semantic. "How many cells are there, and how large is each?" is instance. "Describe the whole street" is panoptic.

### From one label per image to one label per pixel

**Fully convolutional networks**, FCN (Long et al., 2015). A classification network ends with pooling and a linear layer, and gives one label for the image. Remove the pooling. Apply the same linear layer at *every* position of the feature map. A linear layer applied at each position separately is a $1\times1$ convolution. Now we have a class score for every position.

The map is coarse, however. With a total stride of 32, a $512\times512$ image gives a $16\times16$ map: one label for each block of $32\times32$ pixels. We must enlarge it, either by interpolation or by a transposed convolution (Chapter 14). Enlarging does not bring back lost detail, so FCN also makes predictions from earlier, finer layers and *adds* them.

**U-Net** (Ronneberger et al., 2015) makes this idea systematic. The left half, the **encoder**, halves the resolution several times and learns what is in the image. The right half, the **decoder**, doubles it again until it reaches full size. At each resolution a **skip connection** copies the encoder's features over to the decoder, where they are *concatenated* with the decoder's own. The decoder then has both kinds of information: "there is a cell around here" from below, and "there is a sharp edge exactly here" from the side. U-Net trains well on small datasets and is still a standard first choice for medical images.

**DeepLab** takes another route. Instead of shrinking the map and enlarging it again, it keeps more resolution and widens the view of each filter. A **dilated** (or **atrous**) convolution leaves gaps between the pixels it reads. A $3\times3$ filter with dilation $r$ covers $2r+1$ pixels in each direction but still has 9 weights. With $r=6$ it covers $13\times13$. If the same dilation is used in several layers, some pixels are never read, which causes a grid pattern in the output. Therefore rates are mixed. DeepLab's **ASPP** block applies several rates in parallel and concatenates the results, so that small and large surroundings are seen together.

**Mask R-CNN** (He et al., 2017) does instance segmentation with a small addition to Faster R-CNN. For each detected box it cuts out the features with RoIAlign and predicts a mask of $28\times28$ values, which is then resized to the box. It predicts one mask *for each class*, each with its own sigmoid, and uses the mask of the class that the box head has chosen. So the mask branch only answers "which pixels belong to the object?", and does not have to decide the class as well. The authors found this clearly better than a softmax over classes at each pixel.

### Masks from queries

**MaskFormer** and **Mask2Former** (Cheng et al., 2021) treat all three tasks alike: predict a *set* of pairs, each a class and a mask. This is DETR for masks. Each query gives a class distribution, where "no object" is possible, and a vector. The network also computes a vector for each pixel. The dot product of the two vectors, passed through a sigmoid, says how strongly the pixel belongs to this query's mask. Training uses Hungarian matching, with a cost made from class and mask.

For instance segmentation, read each query as one object. For semantic segmentation, add up over the queries. The score of class $c$ at a pixel is

```math
s_c(\text{pixel})=\sum_q p_q(c)\thinspace m_q(\text{pixel}).
```

**Worked example.** At one pixel, query 1 has probability 0.9 for "car" and mask value 0.8. Query 2 has probability 0.7 for "car" and mask value 0.1. The car score is $0.9\cdot0.8+0.7\cdot0.1=0.79$. These scores need not add up to 1 over the classes. We only compare them.

Mask2Former adds **masked attention**: in each decoder layer, a query looks only at the pixels inside its current mask. It no longer has to learn where to look among all pixels, and training becomes faster.

## Scoring a segmentation

### Pixel accuracy hides small classes

Take 1,000 pixels: 950 background and 50 that show a crack. The network gets all background pixels right but finds only 10 of the crack pixels. **Pixel accuracy** is $`(950+10)/1000=96\%`$. That sounds excellent for a model that misses 80% of the crack.

**IoU per class** counts, for each class, the pixels that are right and divides by all pixels that are predicted as this class *or* belong to it. For the crack this is $10/50=0.2$. For the background, 990 pixels are predicted as background and 950 truly are, so the IoU is $950/990\approx0.960$. The **mean IoU**, mIoU, is the average over classes, here 0.58. It gives the small class the same weight as the large one.

**Dice** is a close relative, common in medicine. With $I$ common pixels and sizes $|P|$ and $|G|$ it is $2I/(|P|+|G|)$. For the crack, $20/(10+50)=\frac13$. For a single mask, Dice and the IoU $J$ determine each other: $\mathrm{Dice}=2J/(1+J)$. Indeed $0.4/1.2=\frac13$. They rank two masks for one object in the same way. Averages over many images can still disagree.

### Panoptic quality

For panoptic segmentation, segments must be matched first. A predicted and a true segment of the same class match if their IoU is *above* 0.5. This needs no Hungarian algorithm, because at most one prediction can reach it. The reason is short. An IoU above $\frac12$ means that the common part is more than half of the union, so more than half of the true segment. Predicted segments do not overlap in this task. Two of them cannot both cover more than half of the same segment.

**Panoptic quality** is

```math
\mathrm{PQ}=\frac{\sum_{\text{matches}}\mathrm{IoU}}{\mathrm{TP}+\frac12\mathrm{FP}+\frac12\mathrm{FN}}.
```

**Worked example.** Two matches have IoUs 0.9 and 0.7. There are two false segments and one missed segment. The denominator is $2+1+0.5=3.5$, so $\mathrm{PQ}=1.6/3.5\approx0.457$. It splits into two factors that are easier to read. The average IoU of the matches, the **segmentation quality**, is 0.8. The **recognition quality**, $2/3.5\approx0.571$, is an F1 score for finding segments. Their product is again 0.457. This model draws good masks but makes mistakes in what it finds.

### When the boundary matters

For a large object, IoU is blind to a ragged border, because the inside dominates. Suppose a predicted square is one pixel too small on every side. For a true square of $100\times100$ the IoU is $98^2/100^2\approx0.96$. For one of $10\times10$ it is $8^2/10^2=0.64$. The same border error costs very different amounts.

Several scores look at the border itself. **Boundary IoU** computes the IoU only of a thin band along the two outlines. The **Hausdorff distance** is the largest distance from a point on one outline to the nearest point of the other. A single stray pixel far away decides it, so people report **HD95**, the 95th percentile, instead. **Surface Dice** is the share of the two outlines that lie within a tolerance, such as 2 mm, of each other. In surgery planning this is often what matters. Give distances in millimetres and not in pixels if the scans have different resolutions.

## Training losses for masks

### Dice loss and its gradient

Cross-entropy averages over pixels. If 2% of the pixels are foreground, the average is mostly about background. **Dice loss** looks at the overlap instead. Let $p_i$ be the predicted foreground probability of pixel $i$ and $g_i$ its true label, 0 or 1. With $I=\sum_ip_ig_i$ and $S=\sum_ip_i+\sum_ig_i$, the loss is $1-2I/S$.

To differentiate, note that $\frac{\partial I}{\partial p_i}=g_i$ and $\frac{\partial S}{\partial p_i}=1$. The quotient rule gives

```math
\frac{\partial\mathcal L}{\partial p_i}=-\frac{2(g_iS-I)}{S^2}.
```

Read this in two cases. For a background pixel, $g_i=0$ and the gradient is $+2I/S^2$: push it down, by an amount that does not depend on the pixel. For a foreground pixel it is $-2(S-I)/S^2$, which is larger in size when the overlap is poor.

Two properties follow. A background pixel that is already at $p_i=0$ adds nothing to $I$ or $S$, so thousands of easy background pixels do not dilute the loss. That is what people mean when they say that Dice handles imbalance. And the gradient grows roughly like $1/S$. For a tiny object it is large and noisy, and one or two pixels can change the loss a lot. This is why Dice is usually *added* to cross-entropy, which is smooth and steady.

### Lovász loss: IoU by sorting

Can we train on IoU itself? The IoU of hard masks is a step function without a useful gradient. The **Lovász loss** (Berman et al., 2017) connects the steps by straight lines in a careful way. Give each pixel an error between 0 and 1. Sort the pixels from the largest error to the smallest. Add them to the set of "wrong pixels" one at a time, and note by how much $1-\mathrm{IoU}$ grows with each. That growth is the weight of the pixel's error.

**Worked example.** Pixels A and B are foreground, C is background. The errors are A 0.2, B 0.6 and C 0.5. The order is B, C, A. If only B is wrong, one of two foreground pixels is found: the IoU is $\frac12$ and the loss $\frac12$. If C is wrong too, the IoU is $\frac13$ and the loss $\frac23$. If all are wrong, the loss is 1. The increases are $\frac12$, $\frac16$ and $\frac13$, so the Lovász loss is

```math
0.6\cdot\tfrac12+0.5\cdot\tfrac16+0.2\cdot\tfrac13=0.45.
```

When every error is exactly 0 or 1, this gives the true $1-\mathrm{IoU}$. In between it is convex in the errors, so there are no steps.

### Decide which pixels to label

The network gives each pixel a probability. Which pixels should go into the final mask? If every wrong pixel costs the same, take those above $\frac12$. If we are scored by Dice, this is *not* the best choice.

**Worked example.** Two pixels are foreground with probabilities 0.45 and 0.40, independently. There are four possible truths: neither (probability $0.55\cdot0.60=0.33$), only the first ($0.45\cdot0.60=0.27$), only the second ($0.55\cdot0.40=0.22$), and both ($0.45\cdot0.40=0.18$). Count an empty prediction for an empty truth as Dice 1.

| Mask | Score | Expected Dice |
|---|---|---|
| empty, as the threshold $\frac12$ says | 1 if there is nothing | $0.33$ |
| first pixel | 1 if only the first is foreground, $\frac{2\cdot1}{1+2}=\frac23$ if both are | $0.27+\frac23\cdot0.18=0.39$ |
| both pixels | $\frac23$ if exactly one is foreground, 1 if both are | $\frac23\cdot0.49+0.18\approx0.507$ |

The second pixel alone gives 0.34. The best mask contains both pixels, although each is more likely background than not. The reason is that a missed object costs the whole score, while an extra pixel costs only a part of it.

**Which masks do we need to compare?** For a mask of $k$ pixels it is always best to take the $k$ most probable ones, if the pixels are independent. To see this, suppose the mask contains pixel $j$ but not the more probable pixel $i$. Swap them. The size of the mask stays the same, and so does the score whenever the two pixels have equal labels. If only $i$ is foreground, the swap gains one hit. If only $j$ is, it loses one. In both cases the denominator is the same. The gain is more likely than the loss, because

```math
q_i(1-q_j)-q_j(1-q_i)=q_i-q_j>0.
```

So we only compare masks made of the top $k$ pixels for $k=0,1,2,\ldots$. The best one corresponds to a threshold. For F1 computed from the total counts of a large dataset, that threshold is **half of the best reachable F1** ([Lipton et al., 2014](https://arxiv.org/abs/1402.1892)). If the best F1 is 0.6, the threshold is 0.3. This assumes calibrated probabilities. For a Dice score averaged over images, use it as a starting point and tune the threshold on validation data.

### Laboratory: Dice gradients and expected-Dice decisions

```python
def chapter50_dice_lab():
    import numpy as np
    rng = np.random.default_rng(5003)
    # Soft Dice ignores true negatives: adding background pixels predicted at 0 leaves it unchanged; mean CE does not.
    p = np.array([0.9, 0.6, 0.2, 0.1]); g = np.array([1, 1, 0, 0.0])
    dice = lambda p, g: 1 - 2 * (p * g).sum() / (p.sum() + g.sum())
    ce = lambda p, g: -np.mean(g * np.log(np.clip(p, 1e-12, 1)) + (1 - g) * np.log(np.clip(1 - p, 1e-12, 1)))
    p_big = np.r_[p, np.zeros(10000)]; g_big = np.r_[g, np.zeros(10000)]
    print(f"soft Dice loss {dice(p, g):.4f} -> {dice(p_big, g_big):.4f} after adding 10,000 easy negatives; "
          f"mean cross-entropy {ce(p, g):.4f} -> {ce(p_big, g_big):.6f}")
    I, S = (p * g).sum(), p.sum() + g.sum()
    grad = -2 * (g * S - I) / S ** 2
    h = 1e-6; fd = np.array([(dice(p + h * e, g) - dice(p - h * e, g)) / (2 * h) for e in np.eye(4)])
    print("soft Dice gradient (formula vs finite difference):", np.round(grad, 4), np.round(fd, 4))
    # Expected Dice under calibrated, independent pixel posteriors: threshold 0.5 vs the best top-k mask.
    def expected_dice(mask, q, draws=4000):
        G = rng.random((draws, len(q))) < q
        inter = (G & mask).sum(1); denom = G.sum(1) + mask.sum()
        return np.mean(np.where(denom > 0, 2 * inter / np.maximum(denom, 1), 1.0))
    for name, q in (("small, uncertain object", np.r_[rng.beta(2, 3, 40), rng.beta(1, 30, 2000)]),
                    ("large, confident object", np.r_[rng.beta(8, 2, 400), rng.beta(1, 30, 2000)])):
        order = np.argsort(-q); best_k, best = 0, -1.0
        for kk in range(2, 600, 2):
            m = np.zeros(len(q), bool); m[order[:kk]] = True; v = expected_dice(m, q, 1500)
            if v > best: best, best_k = v, kk
        m_best = np.zeros(len(q), bool); m_best[order[:best_k]] = True
        thr_best = q[order[best_k - 1]]
        print(f"{name}: expected Dice at threshold 0.5 {expected_dice(q > 0.5, q):.3f} ({int((q > 0.5).sum())} pixels); "
              f"best top-k {expected_dice(m_best, q):.3f} ({best_k} pixels, implied threshold {thr_best:.2f})")
chapter50_dice_lab()
```

**What it shows.** The Dice loss of a four-pixel example was 0.2105 before and after adding 10,000 easy background pixels. The mean cross-entropy fell from 0.2362 to 0.000094. The formula for the gradient matched finite differences. The second part decides on masks for two simulated objects:

| Object | Threshold 0.5 | Best top-$`k`$ mask |
|---|---|---|
| small, uncertain | expected Dice 0.185 with 13 pixels | 0.290 with 56 pixels, threshold 0.14 |
| large, clear | 0.819 with 395 pixels | 0.818 with 396 pixels, threshold 0.49 |

For the small object the best threshold is close to half of 0.290, as the theory suggests. For the large one the choice does not matter. The tiny difference there is simulation noise.

## Prompts instead of fixed classes

### Segment Anything

The models so far know a fixed list of classes. **SAM**, Segment Anything (Kirillov et al., 2023), has no classes. It gets an image and a **prompt**, such as a click, a box or a rough mask, and returns the mask of the object that is meant.

It has three parts. A large ViT, the **image encoder**, turns the image ($1024\times1024$) into a $64\times64$ map of 256-dimensional features. This is slow, but it is done only once per image. A small **prompt encoder** turns clicks and boxes into vectors. A light **mask decoder** combines the two by attention and gives the mask in about 50 ms in a web browser. So a person can click, see a mask, and click again to correct it.

A click is often **ambiguous**. A click on a shirt may mean the shirt or the person. If the network had to give one answer, it would learn an average of both. So SAM predicts three masks, roughly the whole, a part and a part of a part. In training only the mask with the smallest loss gets a gradient. A small head also predicts the IoU of each mask, so that the masks can be ranked.

The training data came from a loop. At first, people drew masks with the help of an early SAM (4.3 million masks). Then SAM filled in the clear objects and people added the rest (5.9 million more). Finally SAM was prompted with a grid of $32\times32$ points on 11 million images and produced 1.1 billion masks by itself. In the released dataset, 99.1% of the masks are automatic.

The authors name the limits: SAM can miss thin structures, invents small separate pieces, and has less crisp borders than some specialised methods. The heavy encoder is not real-time. And SAM does not tell you *what* the object is.

**SAM 2** (Ravi et al., 2024) extends this to video. It keeps a memory of past frames and predictions, so an object that was clicked once can be followed. The abstract reports three times fewer clicks than earlier methods in video, and six times the speed of SAM on images.

### Open-vocabulary detection

How can a detector find a "red forklift" if it has never been trained on that class? The last layer of a normal detector is a matrix with one weight vector per class. **Open-vocabulary detection** replaces these vectors by text embeddings. A model such as CLIP (Chapter 26) places images and texts in the same space. A region gets the label of the phrase whose embedding is most similar. New classes need new words and no new training.

**OWL-ViT** (Minderer et al., 2022) takes a pretrained image-text model, lets each output token of the ViT predict a box and an embedding, and fine-tunes on detection data. **Grounding DINO** (Liu et al., 2023) mixes language into a DETR-like detector at several stages. It also understands descriptions such as "the person on the left". **YOLO-World** (Cheng et al., 2024) brings the idea to a fast YOLO detector.

These models fail where CLIP fails: on rare words, on combinations and relations, and on objects that merely look similar. Report results separately for frequent and rare classes, and test on your own domain. If the classes are fixed and labels exist, a small detector trained on your data is often better and faster.

### Segmenting a concept

Clicks ask for *one* object. **SAM 3** (Carion et al., 2025) takes a short phrase, such as "yellow school bus", or an example image. It returns masks and identities for *all* objects that match, in an image or a video. According to the abstract, the data loop produced 4 million different concept labels, including hard negatives, and accuracy on this task doubled compared with earlier systems.

One design detail is instructive. Each query in a DETR-like model must answer two questions at once: does this concept occur in the image at all, and is it *here*? SAM 3 separates them with a **presence head**, which gives one score for the whole image. It is combined with the score of each query. If a phrase describes something that is absent, one low number removes all false detections. The abstract says that recognition and localisation are separated. That this helps most for absent concepts is our reading of the design.

## Multi-object tracking: association and its metrics

### Tracking by detection

A detector looks at each frame separately. A tracker must say which box in this frame is the same person as in the last one. The usual method has four steps.

*Predict.* For each track, a Kalman filter (Chapter 48) estimates where the box should be now, from its past positions and speed. *Compare.* Compute a cost for each pair of predicted track and new detection. It can use $1-\mathrm{IoU}$, or the distance between **appearance embeddings**, vectors that are similar for pictures of the same person. *Gate.* Forbid pairs that are physically impossible, for example too far apart. *Assign.* The Hungarian algorithm finds the cheapest one-to-one assignment. Then matched tracks are updated, unmatched detections may start new tracks, and a track that has found nothing for some frames, say 30, is closed.

**Worked example.** Tracks A and B have costs $(0.2,0.3)$ and $(0.1,0.9)$ for detections 1 and 2. If we let A choose first, it takes detection 1, and B is left with 0.9, total 1.1. The best assignment is A to 2 and B to 1, total 0.4. With a gate at 0.8, the first solution would even have lost track B.

**ByteTrack** (Zhang et al., 2021) made a simple observation. When a person walks behind a tree, the detector's score falls, perhaps to 0.3. If boxes with low scores are thrown away, the track breaks exactly there. So ByteTrack assigns twice. The first round uses the boxes with high scores. The second offers the low-score boxes to the tracks that are still unmatched. A low-score box that lies where a track is expected is probably real. One that fits no track is dropped.

### Three metrics that weigh errors differently

Let GT be the number of true boxes over all frames. An **identity switch**, IDSW, happens when a true object suddenly gets another number. **MOTA** adds up all errors:

```math
\mathrm{MOTA}=1-\frac{\mathrm{FN}+\mathrm{FP}+\mathrm{IDSW}}{\mathrm{GT}}.
```

A missed person is counted again in every frame. A switch is counted once, in the frame where it happens, although every later frame carries the wrong number. So MOTA is mostly about detection.

**IDF1** looks at whole tracks. It pairs each true track with at most one predicted track, such that as many boxes as possible agree. The agreeing boxes are the identity true positives, IDTP. Predicted boxes that do not agree are IDFP, and true boxes that do not are IDFN:

```math
\mathrm{IDF1}=\frac{2\thinspace\mathrm{IDTP}}{2\thinspace\mathrm{IDTP}+\mathrm{IDFP}+\mathrm{IDFN}}.
```

**HOTA** (Luiten et al., 2020) computes two scores and combines them. Detection accuracy is $\mathrm{DetA}=\mathrm{TP}/(\mathrm{TP}+\mathrm{FN}+\mathrm{FP})$. For association, take one correctly detected box. It belongs to a true track $g$ and has a predicted number $p$. Ask: of all boxes that belong to $g$ or carry $p$, which share have both? This is an IoU between two tracks. $\mathrm{AssA}$ is the average of this share over all correctly detected boxes. Then

```math
\mathrm{HOTA}=\sqrt{\mathrm{DetA}\cdot\mathrm{AssA}},
```

averaged over several IoU thresholds for the detections. With a product, a tracker cannot hide poor association behind good detection.

**Worked example.** Two people are visible for 20 frames, so GT is 40. The tracker finds both in every frame but exchanges their numbers after frame 10. There are no misses and no false boxes, and there are two switches. MOTA is $1-\frac2{40}=0.95$. For IDF1, each predicted number can be paired with one person and agrees in 10 frames. So IDTP is 20, and 20 boxes remain on each side: $\mathrm{IDF1}=\frac{40}{40+20+20}=0.5$. For HOTA, take a box of person A with number 1. Ten boxes have both. Person A has ten more with number 2, and number 1 has ten more on person B. The share is $\frac{10}{30}=\frac13$, and it is the same for all boxes. DetA is 1, so $\mathrm{HOTA}=\sqrt{1/3}\approx0.577$.

Chapter 154 covers tracking of people and body pose in more depth, and Chapter 156 real-time systems.

### Laboratory: MOTA and HOTA disagree

```python
def chapter50_tracking_metrics_lab():
    import numpy as np
    from collections import Counter
    # Two ground-truth tracks over 20 frames; matches between ground truth and predictions are given (IoU above threshold).
    frames = 20; gts = ["A", "B"]
    def tracker_switch():                      # detects everything; predicted IDs swap halfway through
        return {(t, g): (("1" if g == "A" else "2") if t < 10 else ("2" if g == "A" else "1")) for t in range(frames) for g in gts}
    def tracker_misses():                      # misses 30% of detections, never confuses identities
        rng = np.random.default_rng(5004)
        return {(t, g): ("1" if g == "A" else "2") for t in range(frames) for g in gts if rng.random() > 0.3}
    def metrics(match, fp=0):
        n_gt = frames * len(gts); tp = len(match); fn = n_gt - tp
        idsw = 0
        for g in gts:
            prev = None
            for t in range(frames):
                if (t, g) in match:
                    if prev is not None and match[(t, g)] != prev: idsw += 1
                    prev = match[(t, g)]
        mota = 1 - (fn + fp + idsw) / n_gt
        det_a = tp / (tp + fn + fp)
        pair_count = Counter((g, p) for (t, g), p in match.items())
        gt_count = {g: frames for g in gts}
        pr_count = Counter(match.values())
        ass = [pair_count[(g, p)] / (gt_count[g] + pr_count[p] - pair_count[(g, p)]) for (t, g), p in match.items()]
        ass_a = np.mean(ass)
        return mota, det_a, ass_a, np.sqrt(det_a * ass_a), idsw
    for name, m in (("one identity switch, no misses", tracker_switch()), ("30% misses, no switches", tracker_misses())):
        mota, det_a, ass_a, hota, idsw = metrics(m)
        print(f"{name}: MOTA {mota:.3f} (ID switches {idsw}); DetA {det_a:.3f}, AssA {ass_a:.3f}, HOTA {hota:.3f}")
chapter50_tracking_metrics_lab()
```

**What it shows.** The program compares this tracker with one that misses about 30% of the boxes but never confuses the two people:

| Tracker | MOTA | DetA | AssA | HOTA |
|---|---|---|---|---|
| finds everything, exchanges the numbers halfway | 0.950 | 1.000 | 0.333 | 0.577 |
| misses 30%, never exchanges | 0.650 | 0.650 | 0.665 | 0.658 |

MOTA prefers the first by a wide margin, HOTA the second. Which one is right depends on the use. To count people in each frame, take the first. To follow one person through a shop, take the second.

## Research state, 2024–2026

Four trends are visible in the papers reviewed for this chapter. *Detectors drop NMS.* YOLOv10 on the convolutional side, and RT-DETR, D-FINE and RF-DETR on the transformer side, use one-to-one matching at test time. Most add one-to-many guidance in training. *Box edges become distributions* and no longer single numbers. *Backbones are large and self-supervised.* DINOv3 (Siméoni et al., 2025) trains on much more data and adds "Gram anchoring", which keeps the features of single patches from getting worse during long training (Chapter 25). *Prompts have moved from clicks to concepts*, as in SAM 3. Such models are now also used to label new datasets.

Two cautions belong in every discussion of such results. A good result on COCO does not promise one on X-ray images or satellite photos. Collections such as Roboflow100-VL were built to test this. And a gain that comes with a larger backbone and more data is not evidence for the new detection head. A fair comparison fixes the data, the resolution and the training time.

## Implementation laboratory

This program implements the main tools from scratch and compares them with a library or with a brute-force search. It then trains a small U-Net.

```python
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np, torchvision
from torchvision.ops import box_iou, generalized_box_iou, nms
from scipy.optimize import linear_sum_assignment
torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cpu": torch.set_num_threads(2)
print("vision laboratory device:", dev)

def rand_boxes(n, size=100.):
    xy = torch.rand(n, 2) * size; wh = torch.rand(n, 2) * 40 + 5; return torch.cat([xy, xy + wh], 1)
def iou(a, b):                                                                    # pairwise IoU, (n,4) x (m,4)
    lt = torch.maximum(a[:, None, :2], b[None, :, :2]); rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1); area = lambda x: (x[:, 2:] - x[:, :2]).prod(-1)
    union = area(a)[:, None] + area(b)[None] - inter; return inter / union, union
def giou(a, b):
    i, union = iou(a, b)
    lt = torch.minimum(a[:, None, :2], b[None, :, :2]); rb = torch.maximum(a[:, None, 2:], b[None, :, 2:]); C = (rb - lt).prod(-1)
    return i - (C - union) / C
A, B = rand_boxes(50), rand_boxes(40)
print(f"IoU vs torchvision {(iou(A, B)[0] - box_iou(A, B)).abs().max():.1e}; GIoU vs torchvision {(giou(A, B) - generalized_box_iou(A, B)).abs().max():.1e}")
far = torch.tensor([[0., 0, 10, 10]]); boxes = torch.tensor([[20., 0, 30, 10], [60., 0, 70, 10]])
print("disjoint boxes: IoU", iou(far, boxes)[0].tolist(), "GIoU", giou(far, boxes).tolist(), "(GIoU decreases with distance)")

# Box encoding / decoding round trip.
def encode(b, a):
    cx, cy, w, h = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    ax, ay, aw, ah = (a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2, a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    return torch.stack([(cx - ax) / aw, (cy - ay) / ah, torch.log(w / aw), torch.log(h / ah)], 1)
def decode(t, a):
    ax, ay, aw, ah = (a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2, a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    cx, cy, w, h = t[:, 0] * aw + ax, t[:, 1] * ah + ay, aw * t[:, 2].exp(), ah * t[:, 3].exp()
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
anc = rand_boxes(50); print("box encode/decode round-trip error:", (decode(encode(A, anc), anc) - A).abs().max().item())

# Greedy NMS vs torchvision.
def greedy_nms(b, s, thr):
    order = s.argsort(descending=True); keep = []
    while len(order):
        i = order[0]; keep.append(int(i))
        if len(order) == 1: break
        order = order[1:][iou(b[i:i + 1], b[order[1:]])[0][0] <= thr]
    return keep
S = torch.rand(50)
print("greedy NMS equals torchvision.ops.nms:", greedy_nms(A, S, 0.5) == nms(A, S, 0.5).tolist())

# Focal loss: relative weight of easy vs hard examples.
for p in (0.99, 0.9, 0.5, 0.1):
    print(f"p_t={p:4.2f}: CE {-np.log(p):.4f}, focal(gamma=2) {-(1 - p) ** 2 * np.log(p):.6f}, ratio {(1 - p) ** 2:.4f}")

# Hungarian matching (DETR) vs brute force over permutations for a small case.
import itertools
cost = torch.rand(5, 3)                                                             # 5 queries x 3 ground-truth objects
r, c = linear_sum_assignment(cost.T.numpy())                                       # ground truth -> query
best = min(itertools.permutations(range(5), 3), key=lambda q: sum(cost[q[g], g] for g in range(3)))
print("Hungarian:", [int(x) for x in c], "brute force:", list(best), "| cost", cost[c, r].sum().item(), "vs", sum(cost[best[g], g] for g in range(3)).item())

# Average precision (all-point interpolation) for one class.
def average_precision(scores, is_tp, n_gt):
    if n_gt == 0:
        return np.nan  # No recall denominator for this class.
    order = np.argsort(-scores, kind="stable")
    tp = np.cumsum(is_tp[order])
    fp = np.cumsum(~is_tp[order])
    rec, prec = tp / n_gt, tp / (tp + fp)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])       # monotone envelope
    idx = np.where(mrec[1:] != mrec[:-1])[0]; return np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
scores_with_tie = np.array([.9, .8, .8])
np.testing.assert_allclose(average_precision(scores_with_tie, np.array([True, False, True]), 2), 5/6)
np.testing.assert_allclose(average_precision(scores_with_tie, np.array([True, True, False]), 2), 1)
assert np.isnan(average_precision(np.array([.8]), np.array([False]), 0))
sc = np.array([0.95, 0.9, 0.8, 0.7, 0.6, 0.5]); tpv = np.array([True, False, True, True, False, True])
print("AP with 5 ground-truth objects:", round(average_precision(sc, tpv, 5), 4),
      "(hand computation: 1*0.2 + 0.75*0.2 + 0.75*0.2 + 0.667*0.2 = 0.6333)")

# ViT patch embedding is a convolution with kernel = stride = patch size.
img = torch.randn(2, 3, 32, 32); conv = nn.Conv2d(3, 64, 8, 8)
patches = img.unfold(2, 8, 8).unfold(3, 8, 8).permute(0, 2, 3, 1, 4, 5).reshape(2, 16, 3 * 64)
lin = patches @ conv.weight.reshape(64, -1).T + conv.bias
print("patchify+linear vs conv:", (lin - conv(img).flatten(2).transpose(1, 2)).abs().max().item())

# Tiny U-Net on synthetic segmentation (one small noisy disc per image, about 2% foreground), CE vs CE+Dice.
def make_batch(n, H=64):
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(H), indexing="ij")
    c = torch.rand(n, 2) * (H - 16) + 8; r = torch.rand(n) * 4 + 3
    m = (((yy[None] - c[:, 0, None, None]) ** 2 + (xx[None] - c[:, 1, None, None]) ** 2) < r[:, None, None] ** 2).float()
    return (m + 0.8 * torch.randn(n, H, H))[:, None].to(dev), m.long().to(dev)
class UNet(nn.Module):
    def __init__(s, c=16):
        super().__init__(); blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1), nn.ReLU())
        s.e1, s.e2, s.b = blk(1, c), blk(c, 2 * c), blk(2 * c, 4 * c)
        s.u2, s.d2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), blk(4 * c, 2 * c)
        s.u1, s.d1 = nn.ConvTranspose2d(2 * c, c, 2, 2), blk(2 * c, c); s.out = nn.Conv2d(c, 2, 1)
    def forward(s, x):
        e1 = s.e1(x); e2 = s.e2(F.max_pool2d(e1, 2)); b = s.b(F.max_pool2d(e2, 2))
        d2 = s.d2(torch.cat([s.u2(b), e2], 1)); d1 = s.d1(torch.cat([s.u1(d2), e1], 1)); return s.out(d1)
def dice_loss(logits, y, eps=1.0):
    p = logits.softmax(1)[:, 1]; g = (y == 1).float()
    return 1 - (2 * (p * g).sum() + eps) / (p.sum() + g.sum() + eps)
xte, yte = make_batch(256)
for use_dice in (False, True):
    torch.manual_seed(0); net = UNet().to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)
    for step in range(300):
        x, y = make_batch(32); out = net(x); loss = F.cross_entropy(out, y) + (dice_loss(out, y) if use_dice else 0)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): pred = net(xte).argmax(1)
    inter = ((pred == 1) & (yte == 1)).sum().item(); union = ((pred == 1) | (yte == 1)).sum().item()
    print(f"U-Net {'CE+Dice' if use_dice else 'CE     '}: foreground IoU {inter / union:.3f} (foreground fraction {yte.float().mean().item():.3f})")
```

**Measured results.**

| Check | Result |
|---|---|
| IoU and GIoU against torchvision | equal |
| two boxes that do not touch | IoU 0 for both; GIoU $-0.33$ for the nearer and $-0.71$ for the farther one |
| box encoding, then decoding | returns the box, up to float32 rounding |
| NMS against `torchvision.ops.nms` | same boxes kept |
| focal factor at $p_t=0.99$ and at $0.5$ | $10^{-4}$ and $0.25$ |
| Hungarian matching against all assignments | same optimum |
| average precision of a small example | 0.6333, equal to the hand calculation |
| ViT patches against a convolution with stride equal to patch size | equal to $10^{-6}$ |
| U-Net, cross-entropy only | foreground IoU 0.856 |
| U-Net, cross-entropy plus Dice | foreground IoU 0.854 |

In the U-Net test, about 2% of the pixels were foreground, and adding Dice did *not* help. The task is easy, and 300 steps were enough for cross-entropy. So this experiment does not show the advantage that people expect from Dice. Expect it, if at all, with thinner structures, stronger imbalance or many classes, and measure it on your own task.

### Score duplicate detections and empty masks

Two cases are often handled silently, and both change published numbers.

**Equal scores.** An image has two objects. The best box matches the first. Two more boxes have the *same* score: one is a duplicate of the first object, the other matches the second object. If the duplicate is listed first, the order is right, wrong, right, and AP is $\frac56$. If it is listed last, the order is right, right, wrong, and AP is 1. The same detections give two results. Use the rule of the benchmark, and do not let the order depend on chance.

**Empty masks.** First remove pixels marked "ignore" from the prediction and from the truth. If the truth is empty and the prediction is not, Dice is 0. If both are empty, Dice is $0/0$. Some evaluators count this as 1, which rewards a correct "nothing here". Others skip the image, and then the score describes only images with an object. State which one you use. If *all* pixels of an image are ignored, there is nothing to score: return "not available" and not 1.

```python
import numpy as np

def foreground_dice(prediction, reference, valid):
    if not valid.any():
        return np.nan
    pred, target = prediction[valid], reference[valid]
    total = pred.sum() + target.sum()
    if total == 0:
        return 1.0   # Explicit both-empty policy for this teaching fixture.
    return 2 * np.count_nonzero(pred & target) / total

mask_prediction = np.array([True, True, False])
mask_reference = np.array([True, False, False])
observed_pixels = np.array([True, False, True])
assert foreground_dice(mask_prediction, mask_reference, observed_pixels) == 1
assert foreground_dice(mask_prediction, np.zeros(3, dtype=bool), observed_pixels) == 0
assert foreground_dice(np.zeros(3, dtype=bool), np.zeros(3, dtype=bool), observed_pixels) == 1
assert np.isnan(foreground_dice(mask_prediction, mask_reference, ~np.ones(3, dtype=bool)))
```

## Interview questions with model answers

**"Why is SIFT scale and rotation invariant?"** It looks for blobs over a whole range of blur levels and records the level at which each blob responds most strongly. That gives the size of the patch. It then finds the main gradient direction in the patch and measures all other directions relative to it. A larger or turned copy of the image gives the same patch after this correction, and so nearly the same descriptor.

**"Why does Canny use two thresholds?"** One threshold has to choose between noise and broken edges. Canny starts edges only at strong pixels and continues them through weaker ones that are connected. Isolated weak pixels, which are mostly noise, are dropped.

**"Why regress $\log(w/w_a)$ instead of $w$?"** The decoded width is always positive. Errors are relative to the size of the anchor. Twice too wide and half as wide are equally wrong.

**"What problem does focal loss solve?"** A dense detector sees around 100,000 background positions and a handful of objects. The easy background positions have small losses, but their sum hides the hard ones. The factor $(1-p_t)^\gamma$ shrinks the loss of examples that are already right. A small starting probability for "object" keeps the first steps stable.

**"How does DETR avoid NMS?"** It predicts a fixed-size set. The Hungarian matching gives each object exactly one prediction, and all others are trained to say "no object". A duplicate is therefore punished in training. Self-attention between the queries lets them agree on who answers.

**"Explain COCO mAP."** For one class and one IoU threshold, go through the detections in score order and match each to a free true box. Compute precision and recall along the list. Smooth the curve and average the precision at 101 recall values. Then average over the ten thresholds from 0.50 to 0.95 and over the classes.

**"Dice or cross-entropy for small structures?"** Averaged cross-entropy is dominated by background. Dice looks at the overlap and ignores easy background, but its gradient is noisy for tiny objects. Start with the sum of both and compare it with plain cross-entropy on validation data.

**"Why does U-Net have skip connections?"** The encoder gives up fine detail to see a larger area. The skips hand the fine detail directly to the decoder, which needs it to draw exact borders.

## Hard interview questions with worked answers

These questions need a derivation or a longer argument. Each answer can be read without going back to the text. The program after the last question checks several of the numbers.

**Q1 (math). "Implement IoU and non-maximum suppression. What is the complexity, and what goes wrong in crowded scenes?"** For two boxes, the width of the intersection is the smaller right side minus the larger left side, or zero if this is negative. The height works the same way. Their product is the intersection. Divide it by the sum of the two areas minus the intersection.

NMS sorts the boxes by score. It keeps the best box, removes all others that overlap it by more than a threshold, often 0.5, and repeats with the rest. Sorting costs $O(n\log n)$. If nothing is removed, we compare every pair, so the worst case is $O(n^2)$. Run it for each class separately.

In a crowd, two real people may overlap by more than the threshold. In the program below, two such boxes have IoU 0.667, and NMS keeps only one. We can raise the threshold, use Soft-NMS, which lowers scores and does not delete, or use a detector such as DETR that does not need NMS. A frequent bug in the implementation is to forget the zero: two negative sides then multiply to a positive "intersection".

**Q2 (math). "Why use a generalized IoU loss instead of $1-\mathrm{IoU}$?"** If two boxes do not touch, their IoU is zero at any distance. The loss is flat, and the gradient is zero. GIoU subtracts the share of the enclosing box that neither box covers. Take unit squares, with the prediction shifted by $s\ge1$ to the right. The enclosing box has area $s+1$, and the two squares cover 2 of it. So

```math
\mathrm{GIoU}=0-\frac{(s+1)-2}{s+1}=-\frac{s-1}{s+1}.
```

This is $-\frac13$ at $s=2$ and $-\frac23$ at $s=5$, so moving closer always helps. A second advantage is shared by all overlap losses: they do not depend on the size of the boxes, whereas an L1 loss on raw coordinates counts errors on large objects more. DETR uses both kinds together.

**Q3 (stats). "What is the difference between AP50 and COCO's AP? What has a detector done that improves AP50 but not AP?"** AP50 accepts a box if its IoU with the object is at least 0.5. COCO's AP averages over ten thresholds from 0.5 to 0.95, so it also rewards accurate boxes. If AP50 rises and AP does not, the gain at the loose threshold was lost at the strict ones. Typically the detector finds more objects, or orders them better, but places boxes less accurately. Check this by plotting AP against the threshold.

Two more things to look at. AP is averaged over classes, so a rare class counts as much as a common one. And the values for small, medium and large objects may show that all of the gain came from one size.

**Q4 (math). "How does the cost of a Vision Transformer grow with the resolution? How do you fine-tune at a higher resolution?"** With patches of side $p$, an image of $H\times W$ pixels gives $HW/p^2$ tokens. For $p=16$, a side of 224 gives $14^2=196$ tokens and 384 gives $24^2=576$, which is 2.94 times as many. The linear layers work on each token, so their cost also grows 2.94 times. Attention compares all pairs of tokens, so its cost grows $2.94^2\approx8.6$ times.

The learned position vectors exist only for the old $14\times14$ grid. Arrange them as a small picture, resize that picture to $24\times24$ by interpolation, and continue training. For dense tasks at high resolution, models such as Swin compute attention only inside windows, so that the cost grows linearly with the number of pixels.

**Q5 (debugging). "After adding random crops and flips, the detector got worse. What might be wrong?"** First suspect the labels. A flip must send $x_1$ to $W-x_2$ and $x_2$ to $W-x_1$. If the ends are not exchanged, the width becomes negative. A crop must shift the boxes, cut them at the border, and drop those that are nearly outside. Image and boxes must use the *same* random numbers.

Then ask whether the change preserves the meaning. A flipped "turn left" sign says "turn right". Text is ruined. In medical images, left and right matter. For body keypoints, the left and right elbow must exchange their names.

Draw twenty augmented images with their boxes and look at them. This takes minutes and finds most of these errors. If the labels are right, the augmentation may simply be too strong, or the training too short for it.

**Q6 (depth). "How can you adapt a classifier to a new domain at test time without labels?"** The simplest step is to compute the batch-normalization statistics again on the test images. If the new camera makes everything darker, the mean and variance of the features shift, and this corrects them (Schneider et al., 2020). **TENT** (Wang et al., 2021) also adjusts the scale and shift parameters of the normalization layers, so that the predictions become more certain, that is, have lower entropy.

Both can fail. The most certain prediction is to call everything a cat, so minimizing entropy can collapse. Small batches, or batches with one class only, give wrong statistics. On a long stream the model may drift further and further. In practice one needs a check that raises an alarm and a way back to the original weights. In a safety-critical system it can be wiser to detect the change and switch to a cautious mode.

**Q7 (math). "A classifier trained on long-tailed data almost never predicts the rare classes, and you are judged on balanced accuracy. Derive the fix."** Balanced accuracy treats all classes as equally frequent. Under equal frequencies, the best guess is the class with the largest $p(x\mid y)$. By Bayes' rule, $p(x\mid y)$ is proportional, over $y$, to $p(y\mid x)/\pi_y$, where $\pi_y$ is the frequency of class $y$ in training.

A network trained with cross-entropy estimates $\log p(y\mid x)$, up to a constant that is the same for all classes. So subtract $\log\pi_y$ from the logits at test time. The other way is to add $\log\pi_y$ to the logits inside the training loss. Then the logits without this term already follow the balanced rule.

In the laboratory above, balanced accuracy rose from 0.426 to 0.704, the best possible value there. Subtracting $1.5\log\pi_y$ went too far and gave 0.609. The method assumes that each class looks the same in training and in use. It cannot help if the features do not separate the rare classes at all.

**Q8 (depth). "Why do YOLO-style detectors need NMS while DETR does not? Can a convolutional detector do without it?"** Duplicates are trained in. With one-to-many assignment, several neighbouring positions are told to detect the same object, so they all do, and NMS must choose. DETR trains exactly one prediction per object, and its queries see each other through self-attention.

A convolutional detector can also be trained one-to-one, but it has two difficulties. Neighbouring positions see almost the same input and cannot agree on who answers. And very few positions get a positive label, so learning is slow. YOLOv10 uses two heads: one-to-many for a strong training signal and one-to-one for the output. Both rank predictions by the same measure, so that they prefer the same one. The gain is a simpler system, whose running time does not depend on the number of boxes and which has no threshold that fails in crowds.

**Q9 (math). "Your GIoU loss does not improve the position of predicted boxes that lie inside their targets. Why?"** If the prediction is inside the target, the enclosing box *is* the target, and so is the union. The extra term of GIoU is zero, and GIoU equals IoU. The IoU is now the area of the small box divided by that of the large one. Moving the small box changes neither area, so the gradient for its position is zero.

Its size still has a gradient. The box grows until it touches the border of the target, and only then does the position matter. DIoU repairs this by subtracting $\rho^2/c^2$, the squared distance of the centres over the squared diagonal. Suppose the centres differ by 3 along $x$ and the target is $10\times10$. The derivative of this term is $2\cdot3/200=0.03$ per pixel, toward the centre. This is the value measured in the laboratory. Adding an L1 loss on the coordinates also helps.

**Q10 (stats). "Your segmentation network is well calibrated. How should you threshold it to get the best Dice?"** Not at 0.5. That value gives the fewest wrong pixels, which is another goal. For F1 on total counts, which is the same formula as Dice, the best threshold is half of the best reachable F1. A short argument shows why. Let $F=2T/(P+G)$, with $T$ hits, $P$ predicted and $G$ true pixels. Add one pixel with probability $q$. On average, $2T$ grows by $2q$ and the denominator by 1. A fraction grows when the *added* fraction $2q/1$ is larger than the old one. So add the pixel exactly if $2q>F$, that is $q>F/2$.

Since $F\le1$, the threshold is never above 0.5. In the laboratory, the best mask for a small unclear object had threshold 0.14 and Dice 0.290, against 0.185 at threshold 0.5. For large clear objects the choice hardly mattered. In practice, tune one threshold per class on validation images, and check that the calibration still holds in use. If the score is averaged over images, decide first how empty images count.

**Q11 (debugging). "MOTA went up after a detector upgrade, but users see more identity swaps. How can both be true?"** MOTA counts a missed box in every frame, but a swap only once. A better detector removes hundreds of misses. That outweighs a few dozen more swaps, although each swap leaves a wrong number for the rest of the track.

HOTA and IDF1 show the problem. In the laboratory, a tracker with perfect detection and one exchange of numbers halfway had MOTA 0.95 but an association score of only $\frac13$. Of the 30 boxes that belong to the person or carry the number, only 10 do both. So report DetA and AssA separately, and IDF1. Then look at videos of the swaps. They usually happen when people cross. Better appearance embeddings, a tighter gate, or a longer memory for lost tracks may help. A new detector also has new score levels, so tune the tracker's thresholds again.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
def iou(a, b):
    ix = np.maximum(0, np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0])); iy = np.maximum(0, np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]))
    inter = ix * iy; area = lambda r: (r[..., 2] - r[..., 0]) * (r[..., 3] - r[..., 1]); return inter / (area(a) + area(b) - inter)
def nms(boxes, scores, thr=0.5):
    order = np.argsort(-scores); keep = []
    while order.size:
        i = order[0]; keep.append(int(i)); rest = order[1:]; order = rest[iou(boxes[i], boxes[rest]) <= thr]
    return keep

# Q1: NMS keeps one box per isolated object, but merges two heavily overlapping true objects.
boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [20, 0, 30, 10], [22, 0, 32, 10]], float)
scores = np.array([0.9, 0.8, 0.7, 0.95, 0.85])      # boxes 3 and 4 are two different people standing close together
print("Q1 IoU of boxes 3 and 4:", round(float(iou(boxes[3], boxes[4:5])[0]), 3), " kept by NMS at 0.5:", nms(boxes, scores))

# Q2: IoU is zero for disjoint boxes regardless of distance; GIoU decreases with distance and has a gradient.
def giou(p, t):
    ix = torch.clamp(torch.min(p[2], t[2]) - torch.max(p[0], t[0]), min=0); iy = torch.clamp(torch.min(p[3], t[3]) - torch.max(p[1], t[1]), min=0)
    inter = ix * iy; ap = (p[2] - p[0]) * (p[3] - p[1]); at = (t[2] - t[0]) * (t[3] - t[1]); union = ap + at - inter
    cw = torch.max(p[2], t[2]) - torch.min(p[0], t[0]); ch = torch.max(p[3], t[3]) - torch.min(p[1], t[1]); C = cw * ch
    return inter / union, inter / union - (C - union) / C
t = torch.tensor([0.0, 0.0, 1.0, 1.0])
for shift in (2.0, 5.0):
    p = torch.tensor([shift, 0.0, shift + 1, 1.0], requires_grad=True); i_, g_ = giou(p, t); (1 - g_).backward()
    print(f"Q2 shift {shift}: IoU {i_.item():.2f}, GIoU {g_.item():.3f}, gradient on x1 {p.grad[0].item():+.3f}")

# Q4: token counts and cost ratios.
for r in (224, 384):
    print(f"Q4 {r}px, patch 16: {(r // 16) ** 2} tokens")
print("Q4 cost ratios 384 vs 224: linear", round(576 / 196, 2), " attention", round((576 / 196) ** 2, 2))

# Q5: a correct horizontal flip of a box.
W = 100; box = np.array([10, 20, 30, 40]); flipped = np.array([W - box[2], box[1], W - box[0], box[3]])
print("Q5 flipped box:", flipped.tolist(), " width stays positive:", flipped[2] - flipped[0] > 0)
```

## Exercises

**Exercise 50.1.** Compute the IoU of boxes $[0,0,2,2]$ and $[1,1,3,3]$, and their GIoU.

*Solution.* The intersection is 1, and the union is $4+4-1=7$, so IoU is $1/7\approx0.143$. The enclosing box is $[0,0,3,3]$ with area 9, so GIoU is $1/7-(9-7)/9=0.143-0.222=-0.079$.

**Exercise 50.2.** Under focal loss with $\gamma=2$, by what factor is a background example with $p_t=0.999$ down-weighted relative to cross-entropy?

*Solution.* $(1-0.999)^2=10^{-6}$.

**Exercise 50.3.** Detections sorted by score are TP, FP, TP, and there are 2 ground truths. Compute AP.

*Solution.* Precision and recall after each detection are $(1,0.5)$, $(0.5,0.5)$, and $(0.667,1.0)$. The interpolated precision is 1 at recall up to 0.5 and 0.667 at recall from 0.5 to 1. AP is $0.5\cdot1+0.5\cdot0.667=0.833$.

**Exercise 50.4.** Why is RoIAlign better than RoIPool for small objects?

*Solution.* RoIPool rounds proposal coordinates and bin boundaries to the feature-map grid, which misaligns features by up to a stride (for example 16 pixels), a large fraction of a small object. RoIAlign samples features bilinearly at exact positions.

**Exercise 50.5.** A binary classifier is trained with priors 0.99 and 0.01. By how much must the rare class's logit be raised to obtain the balanced-error rule?

*Solution.* Subtract $\log\pi_y$ from each logit: the difference between the two shifts is $\log(0.99/0.01)=\log99\approx4.60$ in favour of the rare class.

**Exercise 50.6.** With label smoothing $\epsilon=0.1$ and $K=1000$ classes, what logit gap does cross-entropy drive toward?

*Solution.* $\log\big((1-\epsilon+\epsilon/K)/(\epsilon/K)\big)=\log(0.9001/0.0001)=\log9001\approx9.11$.

**Exercise 50.7.** What bias initialises a sigmoid classifier at foreground probability $\pi=0.01$?

*Solution.* $b=-\log\big((1-\pi)/\pi\big)=-\log99\approx-4.60$.

**Exercise 50.8.** A tracker has DetA 0.8 and AssA 0.5 at every localisation threshold. What is its HOTA, and how much would doubling AssA to 1.0 raise it compared with raising DetA to 1.0?

*Solution.* $\sqrt{0.4}\approx0.632$. With AssA 1.0 it becomes $\sqrt{0.8}\approx0.894$; with DetA 1.0, $\sqrt{0.5}\approx0.707$. The geometric mean rewards fixing the weaker component.

**Exercise 50.9.** The same detector produces the same output arrays in two validation runs. One run has much worse AP75, with predictions shifted down on landscape images and right on portrait images. The loader centres a resized image on a square canvas. What would let you isolate the cause?

*Solution.* Pick a labelled image from each aspect-ratio group and forward-map a known box using the loader's actual resize and padding. Pass the resulting box through the evaluator's inverse and compare with the original. For landscape inputs, the main padding is vertical. For portrait inputs, it is horizontal. A shift that lines up with the pad direction is consistent with subtracting padding on the wrong axis or with forgetting to subtract it. Check the exact input-space coordinates before touching the model or confidence thresholds. Keep one box in the interior so a clipping operation cannot hide the error.

## More practice, from easy to hard

Several of these exercises are modelled on questions collected in public interview lists: [filters, SIFT, HOG and detectors](https://interviewprep.org/computer-vision-interview-questions/), [detection in products](https://www.techinterview.org/post/3233460081/computer-vision-interview-questions-cnns-object-detection-and-transfer-learning/), and [object detection](https://pub.towardsai.net/interview-questions-object-detection-9430d7dee763). The optical-flow proof follows a [course sheet from TU Munich](https://cvg.cit.tum.de/_media/teaching/ss2018/mvg2018/material/ex05.pdf). We cannot confirm where or how often they were asked. The wording and the numbers here are our own. Try each one before you read the solution.

### Warm-up

**Exercise 50.10.** For each product, name the task: classification, detection, semantic, instance or panoptic segmentation, or tracking. (a) Count the apples on a conveyor belt and measure the area of each. (b) Tell whether an X-ray shows a fracture. (c) Mark the drivable road surface. (d) Count how many different people entered a shop today.

*Solution.* (a) Instance segmentation: we need separate objects and their areas. If the belt moves and an apple appears in several frames, add tracking. (b) Classification. If a doctor must see where, use detection or segmentation. (c) Semantic segmentation: road is one region that is not counted. (d) Detection with tracking. Without identities, one person who stays for 100 frames counts 100 times. A person who leaves and returns also needs recognition by appearance.

**Exercise 50.11.** A $3\times3$ patch has the rows $10,10,50$. Apply Sobel's $S_x$ and $S_y$. Then do the same for the patch turned by 90 degrees, with rows $10,10,10$, then $10,10,10$, then $50,50,50$.

*Solution.* First patch: $S_x$ gives $(50-10)(1+2+1)=160$ and $S_y$ gives 0. Dividing by 8, the slope is 20 per pixel to the right. Second patch: $S_x$ gives 0 and $S_y$ gives 160. The brightness grows downward, so the edge is horizontal. The strength is the same in both cases.

**Exercise 50.12.** Decide whether each $3\times3$ kernel smooths, finds edges, or does something else. (a) All entries $\frac19$. (b) Centre 4, the four direct neighbours $-1$, corners 0. (c) Centre 5, the four direct neighbours $-1$, corners 0. (d) Only the right middle entry is 1.

*Solution.* Look at the sum of the weights. (a) The sum is 1 and all weights are positive: smoothing. (b) The sum is 0, so a flat area gives 0: a Laplacian, up to sign, which reacts to edges and dots. (c) The sum is 1. It is the image plus the result of (b), so edges are strengthened: sharpening, which also strengthens noise. (d) Each pixel takes the value of its right neighbour. The picture moves one pixel to the left.

**Exercise 50.13.** A row of an image is $0,10,0,10,0,10$. You halve its size by keeping every second pixel. What do you get, and what should you do instead?

*Solution.* You get $0,0,0$, or $10,10,10$ if you start one pixel later. Fine stripes have become a flat black or white area, depending on chance. Smooth first. Averaging two neighbours gives 5 everywhere, and the small image is $5,5,5$: a grey that correctly says "stripes too fine to show".

**Exercise 50.14.** Four boxes of one class have scores A 0.9, B 0.8, C 0.75 and D 0.6. The IoUs are AB 0.6, BC 0.7, AC 0.3 and CD 0.55. All others are 0. Which boxes does NMS keep at threshold 0.5?

*Solution.* Keep A and remove B. The IoU of A and C is 0.3, so C stays in the list. C is now the best remaining box: keep it and remove D. The result is A and C. Note that B would have removed C, but B was already gone. A removed box does not suppress others.

**Exercise 50.15.** On a street image a model labels 10,000 pixels. True road: 6,000, of which 5,700 are found. True pavement: 4,000, of which 3,600 are found. All other pixels go to the other of the two classes. Compute pixel accuracy and mIoU.

*Solution.* Accuracy is $(5700+3600)/10000=0.93$. Pixels predicted as road are $5700+400=6100$. The union for road is $6000+6100-5700=6400$, and the IoU is $0.891$. Predicted pavement is $3600+300=3900$. The union is $4000+3900-3600=4300$, and the IoU is $0.837$. The mIoU is 0.864. It is lower than the accuracy, because each wrong pixel counts in the union of two classes.

### Classical vision

**Exercise 50.16.** Is the image gradient direction invariant to (a) adding 20 to all pixels, (b) multiplying all pixels by 2, (c) replacing $I$ by $255-I$?

*Solution.* (a) Yes. The constant cancels in every difference, so length and direction stay. (b) The direction stays and the length doubles. (c) Both derivatives change sign, so the direction turns by 180 degrees. HOG uses angles from 0 to 180 degrees, which makes it indifferent to (c). SIFT uses 0 to 360 degrees, so a negative of the photo gives different descriptors.

**Exercise 50.17.** The structure tensor of a window is $`M=\begin{bmatrix}4&3\cr3&4\end{bmatrix}`$. Find its eigenvalues, the Harris score for $k=0.05$, and the Shi–Tomasi score. In which direction is a shift hardest to see?

*Solution.* $M(1,1)^\top=(7,7)^\top$ and $M(1,-1)^\top=(1,-1)^\top$, so the eigenvalues are 7 and 1. Harris gives $\det M-k(\mathrm{tr}\thinspace M)^2=7-0.05\cdot64=3.8$. Shi–Tomasi gives 1. The hardest direction belongs to the smaller eigenvalue: $(1,-1)$, that is, right and up. The entries on the diagonal are equal, and still the patch changes seven times as much in one diagonal direction as in the other. Looking only at $I_x^2$ and $I_y^2$ would miss this.

**Exercise 50.18.** You must match photos of the same building, taken by day and by night, from different distances. Which steps of SIFT help, and where will it fail?

*Solution.* The scale search handles distance. The orientation step handles a tilted camera. Gradients and normalization handle a uniform change of brightness or contrast. But at night the light comes from other places. Windows that were dark by day now shine, and new shadows appear. The gradients themselves are different, so no normalization can help. Repeated windows also give ambiguous matches, which the ratio test rejects, so few matches remain. Use RANSAC to remove wrong matches, and try learned features and matchers that were trained on such pairs (Chapter 155).

**Exercise 50.19 (proof).** Let the Lucas–Kanade error be $E(d)=\sum_i(g_i^\top d+I_{t,i})^2$, where $g_i$ is the gradient at pixel $i$ and $d$ the unknown motion. (a) Show that the minimizer is $d=-M^{-1}q$ with $M=\sum g_ig_i^\top$ and $q=\sum I_{t,i}g_i$, if $M$ can be inverted. (b) Show that $M$ cannot be inverted exactly when all gradients in the window are parallel. (c) What does this mean for a straight edge?

*Solution.* (a) Differentiate each square: $\nabla E=2\sum_ig_i(g_i^\top d+I_{t,i})=2(Md+q)$. Setting it to zero gives $Md=-q$. The matrix of second derivatives is $2M$. For any vector $a$ we have $a^\top Ma=\sum(g_i^\top a)^2\ge0$, so $E$ is convex and the solution is a minimum.

(b) $M$ cannot be inverted exactly when there is a vector $a\ne0$ with $Ma=0$. Then $a^\top Ma=\sum(g_i^\top a)^2=0$. A sum of squares is zero only if each term is zero, so every $g_i$ is perpendicular to $a$. In the plane, all vectors perpendicular to $a$ lie on one line, so the gradients are parallel. Conversely, if all gradients are parallel, choose $a$ perpendicular to them, and $Ma=\sum g_i(g_i^\top a)=0$. A window without any gradient is included in this case.

(c) On a straight edge all gradients are perpendicular to the edge, so $a$ points *along* the edge. If $d$ is a solution, so is $d+sa$ for any number $s$. The data cannot tell how far the edge has moved along itself. This is the aperture problem.

**Exercise 50.20 (code).** Write a function that computes the integral image and one that returns the sum over any rectangle. Avoid special cases at the border.

*Solution.* Add a row and a column of zeros at the top and left. Entry $S[r,c]$ then holds the sum of the first $r$ rows and $c$ columns, and no index is ever negative.

```python
import numpy as np

def integral_image(image):
    return np.pad(np.asarray(image, dtype=np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)

def rectangle_sum(S, top, left, bottom, right):        # bottom and right are not included
    return S[bottom, right] - S[top, right] - S[bottom, left] + S[top, left]

rng = np.random.default_rng(0)
picture = rng.integers(0, 256, (40, 60)); table = integral_image(picture)
for _ in range(500):
    r0, r1 = np.sort(rng.integers(0, 41, 2)); c0, c1 = np.sort(rng.integers(0, 61, 2))
    assert rectangle_sum(table, r0, c0, r1, c1) == picture[r0:r1, c0:c1].sum()
assert rectangle_sum(integral_image([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 1, 1, 3, 3) == 28
print("integral image: 500 random rectangles agree with direct sums")
```

Building the table takes time proportional to the number of pixels. After that each sum takes three additions or subtractions. Use large integers. With 8-bit numbers the sums overflow, a common bug.

### Detection

**Exercise 50.21.** An anchor has centre $(200,120)$, width 80 and height 40. The network predicts $t=(0.25,-0.5,\ln1.5,0)$. Decode the box and give its corners.

*Solution.* The centre is $x=200+0.25\cdot80=220$ and $y=120-0.5\cdot40=100$. The width is $80\cdot1.5=120$ and the height 40. The corners are $(160,80)$ and $(280,120)$.

**Exercise 50.22.** Annotators place boxes with a random error of 2 pixels. Take a true square object and a labelled box that is shifted by 2 pixels to the right and 2 pixels down. Compute the IoU for a side of 20 and for a side of 200. What does this say about AP75 on small objects?

*Solution.* Side 20: the intersection is $18^2=324$, the union $2\cdot400-324=476$, and the IoU $0.68$. Side 200: $198^2=39204$, union $80000-39204=40796$, IoU $0.96$. A *perfect* detector that finds the true small object misses the 0.75 threshold because of the label. So part of the low score on small objects may come from the labels, not the model. Measure it: let two people label the same images and compute their agreement. That is a practical ceiling.

**Exercise 50.23.** A drone takes photos of $4000\times3000$ pixels. Birds are about 10 pixels wide. The detector takes $640\times640$ inputs and finds nothing. Explain with numbers and propose a solution. How many tiles are needed?

*Solution.* Fitting 4000 pixels into 640 is a factor of 0.16. The bird becomes 1.6 pixels wide, less than one cell of even the finest feature map, which has stride 4 or 8. The information is lost before the network starts. Cut the image into tiles of $640\times640$ at full resolution. Let neighbours overlap by more than the size of an object, for example by 64 pixels, so that every bird lies completely in at least one tile. Then a new tile starts every 576 pixels. Across we need $\lceil(4000-640)/576\rceil+1=7$ and down $\lceil(3000-640)/576\rceil+1=6$, so 42 tiles. Shift the boxes back to image coordinates and run NMS over the whole image, since a bird in an overlap is found twice. The price is about 42 times the computation. To reduce it, a cheap first model can choose the tiles worth looking at. Also check the anchors: a 10-pixel bird needs small ones, or an anchor-free head on a fine map.

**Exercise 50.24.** On your validation set AP50 is 0.80 and AP75 is 0.30. List the possible reasons and how you would tell them apart.

*Solution.* Objects are found, but the boxes are not exact. The causes can lie in the labels, the coordinates or the model. *Labels:* have some images labelled twice and compare. *Coordinates:* a wrong offset or rounding shifts all boxes the same way. Plot the mean of predicted minus true position. It should be near zero, and a constant shift points to a bug. *Model:* if the errors scatter around zero, look at them by object size and by stride. Then try a higher input resolution, an overlap loss in the box head, RoIAlign in place of RoIPool, or a second refinement stage. Finally check whether NMS keeps the wrong box: if a better-placed box with a lower score was removed, train the score to reflect the IoU.

**Exercise 50.25.** Two objects and three queries have the cost matrix with rows $(0.2,0.4,0.9)$ and $(0.3,0.9,0.8)$. Find the best assignment. By how much must the cost of object 2 with query 1 rise before the best assignment changes?

*Solution.* The totals are, for (object 1, object 2): queries (1,2) $1.1$; (1,3) $1.0$; (2,1) $0.7$; (2,3) $1.2$; (3,1) $1.2$; (3,2) $1.8$. The best is object 1 to query 2 and object 2 to query 1. If the cost of object 2 with query 1 rises by $e$, this total becomes $0.7+e$. The best total without that pair is 1.0. So the assignment changes when $e>0.3$. Then object 1 goes to query 1 and object 2 to query 3: *both* targets change because of one cost. This is why the training targets of DETR can jump.

### Segmentation and tracking

**Exercise 50.26.** Three $3\times3$ convolutions follow each other with stride 1. How large is the receptive field with dilations $1,1,1$ and with $1,2,4$? How many weights per channel pair are used?

*Solution.* A $3\times3$ layer with dilation $r$ adds $r$ pixels on each side, so $2r$ to the width. We get $1+2(1+1+1)=7$ and $1+2(1+2+4)=15$. Both use $3\cdot9=27$ weights. Dilation doubles the view at no cost, and the output keeps its resolution. With dilations $4,4,4$ the field would be 25 wide, but only every fourth pixel would be read.

**Exercise 50.27.** A paper reports a Dice of 0.80 for a tumour mask. Another reports an IoU of 0.70. Which mask is better?

*Solution.* From $\mathrm{Dice}=2J/(1+J)$ we get $J=\mathrm{Dice}/(2-\mathrm{Dice})=0.8/1.2\approx0.667$. The second is slightly better. The conversion is exact for one mask only. If both numbers are averages over patients, they cannot be converted exactly, and they come from different patients. A fair comparison runs both models on the same scans.

**Exercise 50.28.** A panoptic result for the class "car" has matched segments with IoUs 0.8, 0.6 and 0.7. One predicted car has IoU 0.45 with a real one, and nothing else overlaps. Compute PQ.

*Solution.* The last pair does not reach 0.5. It counts as a false positive *and* a false negative. So $\mathrm{PQ}=2.1/(3+0.5+0.5)=0.525$, with segmentation quality 0.7 and recognition quality 0.75. If that mask improved to 0.51, PQ would become $2.61/4\approx0.65$. The score jumps at the threshold, so look at the masks close to it.

**Exercise 50.29 (code).** Compute the IoU for each class from two label maps, without a loop over the pixels. Handle an "ignore" label and classes that do not occur.

*Solution.* Combine the true and predicted class of each pixel into one number, $K\cdot\text{true}+\text{predicted}$, and count how often each number occurs. This gives the confusion matrix.

```python
import numpy as np

def class_iou(truth, prediction, classes, ignore=255):
    keep = truth != ignore
    pairs = classes * truth[keep].astype(np.int64) + prediction[keep]
    confusion = np.bincount(pairs, minlength=classes ** 2).reshape(classes, classes)
    hit = np.diag(confusion)
    union = confusion.sum(0) + confusion.sum(1) - hit
    return np.divide(hit, union, out=np.full(classes, np.nan), where=union > 0)

crack_truth = np.r_[np.zeros(950, int), np.ones(50, int), np.full(7, 255)]
crack_prediction = np.r_[np.zeros(990, int), np.ones(10, int), np.ones(7, int)]
scores = class_iou(crack_truth, crack_prediction, classes=3)
assert np.allclose(scores[:2], [950 / 990, 0.2]) and np.isnan(scores[2])
print("IoU per class", np.round(scores, 3), "mean over classes that occur", round(float(np.nanmean(scores)), 3))
```

Add up the confusion matrices of all images and compute the IoU once at the end. The average of the IoUs of single images is a different number. In the example, class 2 occurs nowhere, so its IoU is undefined. Counting it as 0 would lower the mean from 0.58 to 0.39 without any mistake by the model.

**Exercise 50.30.** One person is visible for 100 frames. A tracker finds the person in all frames, with number 1 in frames 1 to 60 and number 2 in frames 61 to 100. Compute MOTA, IDF1 and HOTA for one IoU threshold.

*Solution.* There is one switch, so MOTA is $1-\frac1{100}=0.99$. For IDF1, pair the person with number 1: $\mathrm{IDTP}=60$, $\mathrm{IDFP}=40$ and $\mathrm{IDFN}=40$, so $\mathrm{IDF1}=\frac{120}{200}=0.6$. For HOTA, a box with number 1 has share $\frac{60}{100}$: of the 100 boxes of the person, 60 have this number, and number 1 occurs nowhere else. A box with number 2 has share $0.4$. The average is $0.6\cdot0.6+0.4\cdot0.4=0.52$. DetA is 1, so $\mathrm{HOTA}=\sqrt{0.52}\approx0.721$.

### Judgment and systems

**Exercise 50.31.** A defect detector reaches 95% in the laboratory and 70% in the factory. How do you proceed?

*Solution.* First make sure that the two numbers measure the same thing: same metric, same definition of a defect, same share of defects. Then run the *laboratory images* through the *factory software*. If the result is worse than before, the software is the cause: a different resize method, the colour channels in another order, compression, rounding to 8 bits, or another threshold. If it is the same, the images differ. Collect a few hundred factory images, label them, and sort the errors by camera, shift, product and light. Also check how the laboratory test was split. If several photos of the same part were in training and test, 95% was never true.

Then act on the largest group. Fixed lighting or a clean lens may be cheaper than any training. Otherwise label the factory images on which the model fails, and train with them. Imitate the observed blur or light in the augmentation. Keep a test set from days and machines that were never used in training, and watch the input statistics after release.

**Exercise 50.32.** Design pedestrian detection for a dashboard camera. The computer may use 10 watts. The car drives at up to 50 km/h in town. What must the system achieve, and what would you build?

*Solution.* Begin with the distance. At 50 km/h the car covers 13.9 m per second. Assume 0.5 s until the brakes act and a braking deceleration of 7 m/s². The car needs $13.9\cdot0.5\approx6.9$ m plus $13.9^2/(2\cdot7)\approx13.8$ m, about 21 m. Plan with a margin, say 40 m.

Now the size in the image. A person of 1.7 m at distance $Z$ appears $f\cdot1.7/Z$ pixels tall, where $f$ is the focal length in pixels. For $f=1000$ and 40 m this is 42 pixels. If we shrink the image by 2 to save power, 21 remain. So the input resolution follows from the braking distance, not from habit.

As for time, at 20 frames per second the car moves 0.7 m per frame. That leaves room to confirm a detection over two or three frames, which removes many false alarms. Take a small one-stage or real-time DETR model, convert it to 8-bit integers (Chapter 45), and crop the sky. Measure time and power on the real device, including image decoding and NMS, after it has become warm. Add a tracker to bridge single missed frames.

For evaluation, report recall by distance, by day and night, and for partly hidden people and children, and count false alarms per hour of driving. A miss is much worse than a false alarm, but too many false alarms make drivers switch the system off. Split the data by drive and city. Finally define what happens when the camera is blind from sun or dirt: the system must notice and say so.

**Exercise 50.33.** A warehouse wants to find 12 types of package. There are 200 labelled images. Would you use an open-vocabulary detector, a fine-tuned small detector, or both?

*Solution.* Both, in different roles. Start with the open-vocabulary model and phrases for the 12 types. It needs no labels and shows in an hour which types are easy. It will probably confuse types that differ in a detail for which there is no common word. Use it to propose boxes on a few thousand unlabelled photos, and let people correct them. This is faster than drawing from nothing. But do not use such proposals as the truth in the *test* set, because then the model's own errors look correct. Then fine-tune a small pretrained detector on the corrected labels. The classes are fixed, so it will probably be faster and more exact. Compare both on a hand-labelled test set from other days. Keep the open-vocabulary model for finding new package types.

**Exercise 50.34.** A robot must find the position of a metal plate with four round holes on a fixed table. The light is constant. A colleague proposes a segmentation network. What do you say?

*Solution.* Try the classical way first. Otsu's threshold separates the holes from the metal, opening removes dust, and connected regions of the right area and roundness are the holes. Their centres are averages over many pixels, so they are accurate to a fraction of a pixel. The known pattern of four holes gives position and angle. There is nothing to label, it runs in milliseconds, and each failure can be explained. It also has a built-in check: if it does not find exactly four holes at the right distances, stop. Say too when you would change your mind: reflections that move, many plate types, oil on the surface, or changing light. Then collect those images. They are the training set for the network.

### Challenge

**Exercise 50.35.** Two teams debate box losses. A one-dimensional box is an interval. Let the target be $[0,10]$ and the prediction $[c-1,c+1]$ with $1< c<9$. Compute IoU, GIoU and DIoU as functions of $c$. Which losses move the prediction to the centre? Do we need this?

*Solution.* The prediction lies inside the target. The intersection is 2, the union 10, and the enclosing interval 10. So $\mathrm{IoU}=\mathrm{GIoU}=0.2$ for every $c$: neither moves the box. In one dimension the "diagonal" is the length 10, so $\mathrm{DIoU}=0.2-\frac{(c-5)^2}{100}$, which is largest at $c=5$. Its derivative is $-\frac{c-5}{50}$ and points to the centre.

Is this needed? With IoU alone the *width* still gets a gradient, and the interval grows. It touches one end of the target first. From then on, growing beyond that end enlarges the union, while the other end still gains. In principle the IoU loss alone can reach the target, but the path is longer. So DIoU mainly makes training faster and does not change the best solution, since all three are 1 exactly for equal boxes.

**Exercise 50.36.** Derive the form of Sinkhorn's solution. Minimize $\sum_{ij}P_{ij}C_{ij}+\varepsilon\sum_{ij}P_{ij}(\log P_{ij}-1)$ with row sums $r_i$ and column sums $c_j$. Explain why the algorithm rescales rows and columns.

*Solution.* Introduce a multiplier $a_i$ for each row condition and $b_j$ for each column condition (Chapter 2). The Lagrangian is the objective minus $\sum_ia_i(\sum_jP_{ij}-r_i)$ and minus $\sum_jb_j(\sum_iP_{ij}-c_j)$. The derivative of $P(\log P-1)$ is $\log P$. Setting the derivative for $P_{ij}$ to zero gives

```math
C_{ij}+\varepsilon\log P_{ij}-a_i-b_j=0,\qquad\text{so}\qquad P_{ij}=e^{a_i/\varepsilon}\thinspace e^{-C_{ij}/\varepsilon}\thinspace e^{b_j/\varepsilon}.
```

So the solution is the table $e^{-C_{ij}/\varepsilon}$ with row $i$ multiplied by one positive number and column $j$ by another. We do not know these numbers, but each row number can be found from its row sum if the column numbers are fixed, and the other way round. Doing this in turn is Sinkhorn's algorithm. The added term is strictly convex, so there is only one solution. All entries are positive, so the plan is never exactly 0 or 1, and we must round. For very small $\varepsilon$ the table contains numbers like $e^{-1000}$, which a computer stores as 0. Therefore the laboratory works with logarithms.

**Exercise 50.37.** A box side has the target 5.3. (a) Give two different distributions over $0,1,\ldots,10$ whose mean is 5.3. (b) Why is it not enough to train only the mean? (c) What does the distribution focal loss change?

*Solution.* (a) Weights 0.7 on 5 and 0.3 on 6 give 5.3. So do 0.47 on 0 and 0.53 on 10. (b) A loss on the mean is zero for both, so it cannot tell a sure answer from a wild one. The width of the distribution would mean nothing, and we could not use it as a measure of doubt. (c) The distribution focal loss is a cross-entropy with target 0.7 and 0.3 on the two neighbours. Its smallest value is the entropy $-(0.7\ln0.7+0.3\ln0.3)\approx0.61$, reached only by the first distribution. If the same kind of image shows sides at 5 and at 9 equally often, the cross-entropy is smallest for a distribution with two peaks. So the learned width shows how uncertain the data are.

## Check the hand calculations

The small examples in this chapter are meant to be done on paper. This script recomputes them, so that a printed number can be trusted.

```python
import numpy as np
from itertools import permutations, product
from math import ceil, exp, log, pi, sqrt

def same(a, b, tol=6e-3):
    assert np.allclose(a, b, rtol=0, atol=tol), (a, b)

def box_scores(p, g):
    side = lambda a, b, c, d: max(0.0, min(b, d) - max(a, c))
    inter = side(p[0], p[2], g[0], g[2]) * side(p[1], p[3], g[1], g[3])
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    union = area(p) + area(g) - inter
    w, h = max(p[2], g[2]) - min(p[0], g[0]), max(p[3], g[3]) - min(p[1], g[1])
    rho2 = ((p[0] + p[2] - g[0] - g[2])**2 + (p[1] + p[3] - g[1] - g[3])**2) / 4
    iou = inter / union
    return iou, iou - (w * h - union) / (w * h), iou - rho2 / (w * w + h * h)

def best_assignment(C):
    C = np.asarray(C, float); n, m = C.shape
    return min((sum(C[i, q] for i, q in enumerate(qs)), qs) for qs in permutations(range(m), n))

def check_classical():
    v = np.array([2, 2, 2, 3, 3, 4, 4, 5])
    assert [round(7 * np.mean(v <= k)) for k in (2, 3, 4, 5)] == [3, 4, 6, 7]
    same([20 / 3, np.hypot(3, 4), np.mean([60, 61, 59, 60, 255]), np.median([60, 61, 59, 60, 255])], [6.67, 5, 99, 60])
    Sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]); Sy = Sx.T
    edge = np.tile([60, 60, 180], (3, 1)); weak = np.tile([10, 10, 50], (3, 1))
    assert [(k * p).sum() for p in (edge, weak, weak.T) for k in (Sx, Sy)] == [480, 0, 160, 0, 0, 160]
    harris = lambda M, k=.05: np.linalg.det(M) - k * np.trace(M)**2
    same([harris(np.diag([64., 0])), harris(np.diag([32., 32])), harris(np.array([[4., 3], [3, 4]]))], [-204.8, 819.2, 3.8])
    same(np.linalg.eigvalsh([[4, 3], [3, 4]]), [1, 7])
    t = np.linspace(.01, 100, 99991); same(t[np.argmax(t / (9 + t)**2)], 9)
    assert (4 * 4 * 8, 7 * 15 * 36, 45 - 6 - 12 + 1, 55 * 128, (55 * 128)**2) == (128, 3780, 28, 7040, 49561600)
    same([.99**10, .5**10], [.904, .00098], 5e-4)
    g, it = np.array([[10., 0], [10, 10]]), np.array([-5., -2])
    same(np.linalg.solve(g.T @ g, -g.T @ it), [.5, -.3])
    x = np.array([10., 12, 14, 50, 52, 54])
    between = lambda k: k / 6 * (6 - k) / 6 * (x[k:].mean() - x[:k].mean())**2
    same([between(3), between(2)], [400, 220.5]); assert max(range(1, 6), key=between) == 3
    same([(a * np.cos(pi / 4) + b * np.sin(pi / 4)) for a, b in ((0, 2), (1, 1), (2, 0))], [sqrt(2)] * 3)

def check_training_and_detection():
    same([log(.91 / .01), .95 / .99, .05 / .01, (1 - .99**10) / .01, (1 - .99**1000) / .01], [4.51, .96, 5, 9.56, 100])
    same(box_scores((0, 0, 2, 2), (1, 0, 3, 2))[0], 1 / 3)
    same(box_scores((-3, 0, -1, 2), (1, 0, 3, 2))[1], -1 / 3)
    same([box_scores((s, 0, s + 1, 1), (0, 0, 1, 1))[1] for s in (2, 5)], [-1 / 3, -2 / 3])
    same([10 / 50, -5 / 50, log(2), 50 * exp(.69), 7 * 7 * 30, .75 * 8 + .25 * 12], [.2, -.1, .69, 100, 1470, 9], .4)
    assert (100**2 + 50**2 + 25**2 + 13**2 + 7**2) * 9 == 120087
    same([16**2 / 32**2, 1e5 * -log(.99), 1e5 * -log(.99) * 1e-4, 2 * (1 - exp(-2))**2 * 50], [.25, 1005, .1, 74.8], .06)
    ratio = lambda p: -((1 - p)**2 * (2 * p * log(p) - (1 - p))) / (1 - p)
    same([ratio(.5), ratio(.9), ratio(.99)], [.597, .029, .0003], 6e-4)
    same([1e5 * log(2), 1e5 * -log(.99) + 10 * -log(.01), -log(99)], [69315, 1051, -4.595], .5)
    total, pick = best_assignment([[1, 2, 6], [1.1, 5, 4]]); same(total, 3.1); assert pick == (1, 0)
    r = np.arange(101); same([np.where(r <= 50, 1, 2 / 3).mean(), np.where(r <= 50, 1, 0).mean(), 5 / 6], [.8350, .505, .833], 6e-4)
    c = np.array([150, 90, 450, 300]) * 2 / 3 + [0, 140, 0, 140]; same(c, [100, 200, 300, 340]); same(c[[1, 3]] * 1.5, [300, 510])
    for ious, want in (([.2, .4, .6, .8], .72), ([.05, .1, .15, .3], .24)): same(np.mean(ious) + np.std(ious), want)
    assert (15000**2, 15000 * 16) == (225_000_000, 240_000)
    same(box_scores((1, 4, 3, 6), (0, 0, 10, 10)), [.04, .04, .04 - 9 / 200]); same(2 * 3 / 200, .03, 1e-9)

def check_masks_and_tracks():
    same([950 / 990, (950 / 990 + .2) / 2, 20 / 60, 1.6 / 3.5, .8 * 2 / 3.5, .98**2, .64], [.960, .58, .333, .457, .457, .96, .64])
    same(.9 * .8 + .7 * .1, .79); same(.6 / 2 + .5 / 6 + .2 / 3, .45)
    q = (.45, .40)
    def expected(mask):
        value = 0
        for y in product((0, 1), repeat=2):
            weight = np.prod([a if b else 1 - a for a, b in zip(q, y)]); size = sum(mask) + sum(y)
            value += weight * (2 * sum(a * b for a, b in zip(mask, y)) / size if size else 1)
        return value
    same([expected(m) for m in ((0, 0), (1, 0), (0, 1), (1, 1))], [.33, .39, .34, .507], 1e-3)
    total, pick = best_assignment([[.2, .3], [.1, .9]]); same(total, .4); assert pick == (1, 0)
    same([1 - 2 / 40, 40 / 80, sqrt(10 / 30)], [.95, .5, .577])

def check_exercises():
    same([5700 / 6400, 3600 / 4300, (5700 / 6400 + 3600 / 4300) / 2], [.891, .837, .864])
    same([box_scores((2, 2, s + 2, s + 2), (0, 0, s, s))[0] for s in (20, 200)], [.681, .961])
    assert (ceil((4000 - 640) / 576) + 1) * (ceil((3000 - 640) / 576) + 1) == 42
    total, pick = best_assignment([[.2, .4, .9], [.3, .9, .8]]); same(total, .7); assert pick == (1, 0)
    total, pick = best_assignment([[.2, .4, .9], [.61, .9, .8]]); same(total, 1); assert pick == (0, 2)
    same([.8 / 1.2, 2.1 / 4, .7 * .75, 2.61 / 4], [.667, .525, .525, .65])
    same([.6**2 + .4**2, sqrt(.52), 120 / 200], [.52, .721, .6])
    same([50 / 3.6, 50 / 3.6 / 2 + (50 / 3.6)**2 / 14, 1700 / 40, 50 / 3.6 / 20], [13.89, 20.7, 42.5, .69], .03)
    same([.7 * 5 + .3 * 6, .53 * 10, -(.7 * log(.7) + .3 * log(.3))], [5.3, 5.3, .61])

check_classical(); check_training_and_detection(); check_masks_and_tracks(); check_exercises()
print("small examples: all hand calculations confirmed")
```

## Fundamentals and follow-up

### Intersection over union

**Fundamentals.** A predicted mask has area 12 and the target has area 10. They overlap on 6 pixels. Find their intersection over union.

**Follow-up.** Two equally confident predicted masks each overlap the same target at intersection over union above the threshold. In a one-to-one evaluation, what can happen to precision and recall if both predictions are kept?

### Worked solutions

**Fundamentals.** The union contains $12+10-6=16$ pixels. The intersection-over-union score is $6/16=0.375$.

**Follow-up.** Only one mask can match the target. Keeping both produces one true positive and one false positive, so precision is $1/2$ and recall for that one target is 1. Removing the duplicate would give precision 1 at the same recall, provided the retained mask still matches.

## Further reading

Classical vision: Canny, "A computational approach to edge detection" (1986). Harris and Stephens, "A combined corner and edge detector" (1988). Shi and Tomasi, "Good features to track" (1994). Lowe, "Distinctive image features from scale-invariant keypoints" (2004). Dalal and Triggs, "Histograms of oriented gradients for human detection" (2005). Viola and Jones, "Rapid object detection using a boosted cascade of simple features" (2001). Lucas and Kanade, "An iterative image registration technique" (1981). Horn and Schunck, "Determining optical flow" (1981). Otsu, "A threshold selection method from gray-level histograms" (1979). Teed and Deng, "RAFT" ([arXiv:2003.12039](https://arxiv.org/abs/2003.12039)).

Learned models: Girshick et al., "R-CNN" (CVPR 2014). Girshick, "Fast R-CNN" (ICCV 2015). Ren et al., "Faster R-CNN" (NeurIPS 2015). Long, Shelhamer and Darrell, "Fully convolutional networks" (CVPR 2015). Bolya et al., "TIDE" ([arXiv:2008.08115](https://arxiv.org/abs/2008.08115)). Li et al., DN-DETR ([arXiv:2203.01305](https://arxiv.org/abs/2203.01305)). Lin et al., "Feature pyramid networks" (CVPR 2017) and "Focal loss for dense object detection" (ICCV 2017). He et al., "Mask R-CNN" (ICCV 2017). Redmon et al., "YOLO" (CVPR 2016). Tian et al., "FCOS" (ICCV 2019). Carion et al., "End-to-end object detection with Transformers" (ECCV 2020). Zhu et al., "Deformable DETR" (ICLR 2021). Rezatofighi et al., "Generalized IoU" (CVPR 2019). Ronneberger, Fischer, and Brox, "U-Net" (MICCAI 2015). Chen et al., "DeepLab" (TPAMI 2018). Kirillov et al., "Panoptic segmentation" (CVPR 2019) and "Segment Anything" (ICCV 2023). Cheng et al., "Mask2Former" (CVPR 2022). Dosovitskiy et al., "An image is worth 16x16 words" (ICLR 2021). Liu et al., "Swin Transformer" (ICCV 2021). Oquab et al., "DINOv2" (2024). Wightman, Touvron, and Jégou, "ResNet strikes back" (2021). Bewley et al., "SORT" (2016). Menon et al., "Long-tail learning via logit adjustment" ([arXiv:2007.07314](https://arxiv.org/abs/2007.07314)). Cui et al., class-balanced loss ([arXiv:1901.05555](https://arxiv.org/abs/1901.05555)). Müller, Kornblith and Hinton, "When does label smoothing help?" ([arXiv:1906.02629](https://arxiv.org/abs/1906.02629)). Zhang et al., mixup ([arXiv:1710.09412](https://arxiv.org/abs/1710.09412)). Zhang et al., ATSS ([arXiv:1912.02424](https://arxiv.org/abs/1912.02424)). Ge et al., OTA ([arXiv:2103.14259](https://arxiv.org/abs/2103.14259)). Cuturi, "Sinkhorn distances" ([arXiv:1306.0895](https://arxiv.org/abs/1306.0895)). Sun et al., "Rethinking transformer-based set prediction" ([arXiv:2011.10881](https://arxiv.org/abs/2011.10881)). Zhang et al., DINO-DETR ([arXiv:2203.03605](https://arxiv.org/abs/2203.03605)). Zong et al., Co-DETR ([arXiv:2211.12860](https://arxiv.org/abs/2211.12860)). Chen et al., Group DETR ([arXiv:2207.13085](https://arxiv.org/abs/2207.13085)). Zhao et al., RT-DETR ([arXiv:2304.08069](https://arxiv.org/abs/2304.08069)). Wang et al., YOLOv10 ([arXiv:2405.14458](https://arxiv.org/abs/2405.14458)). Peng et al., D-FINE ([arXiv:2410.13842](https://arxiv.org/abs/2410.13842)). Robinson et al., RF-DETR ([arXiv:2511.09554](https://arxiv.org/abs/2511.09554)). Zheng et al., DIoU and CIoU ([arXiv:1911.08287](https://arxiv.org/abs/1911.08287)). Li et al., generalized focal loss ([arXiv:2006.04388](https://arxiv.org/abs/2006.04388)). Berman, Triki and Blaschko, Lovász-softmax ([arXiv:1705.08790](https://arxiv.org/abs/1705.08790)). Wang and Blaschko, Dice semimetric losses ([arXiv:2303.16296](https://arxiv.org/abs/2303.16296)). Lipton, Elkan and Narayanaswamy, "Thresholding classifiers to maximize F1 score" ([arXiv:1402.1892](https://arxiv.org/abs/1402.1892)). Minderer et al., OWL-ViT ([arXiv:2205.06230](https://arxiv.org/abs/2205.06230)). Liu et al., Grounding DINO ([arXiv:2303.05499](https://arxiv.org/abs/2303.05499)). Cheng et al., YOLO-World ([arXiv:2401.17270](https://arxiv.org/abs/2401.17270)). Ravi et al., SAM 2 ([arXiv:2408.00714](https://arxiv.org/abs/2408.00714)). Carion et al., SAM 3 ([arXiv:2511.16719](https://arxiv.org/abs/2511.16719)). Zhang et al., ByteTrack ([arXiv:2110.06864](https://arxiv.org/abs/2110.06864)). Luiten et al., HOTA ([arXiv:2009.07736](https://arxiv.org/abs/2009.07736)). Bernardin and Stiefelhagen, CLEAR MOT metrics (2008). Siméoni et al., DINOv3 ([arXiv:2508.10104](https://arxiv.org/abs/2508.10104)). The vision chapters of [D2L](source:B02) and [UDL](source:B01) provide implementations and figures.
