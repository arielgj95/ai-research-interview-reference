# Frameworks: PyTorch, JAX, TensorFlow, and compilation

To translate a training step between frameworks, you need to know where it stores parameters, when it updates them, and what its differentiation function returns. A model can produce matching predictions in two frameworks and still take different optimizer steps. We will use small examples where we can compute the derivatives by hand, then compare how frameworks represent state, randomness, compiled operations, and parallel work.

## Common foundations

### Tensors, storage, strides, and views

A tensor is a view of a flat storage buffer described by a shape, strides (how many elements to skip in storage to advance by one along each dimension), an offset, and a data type. A contiguous row-major $3\times4$ matrix has strides $(4,1)$. Its transpose shares the same storage with strides $(1,4)$, so no data is copied. Slicing, transposing, `view`, `expand` (stride 0 for broadcast dimensions), and `narrow` create views. Operations that need contiguous memory, such as `view` with incompatible strides or many kernels, either fail or require `.contiguous()` or `reshape`, which copy when necessary. Views have two consequences. First, an in-place write through a view modifies the base and all other views. Second, a small view keeps its whole storage alive, so saving a slice of a large activation retains the large buffer. Memory layout also determines performance: channels-last convolution layouts and transposed GEMM operands change which kernels run (Chapter 38). JAX arrays are immutable values, so views are an implementation detail of the compiler, and "in-place" updates are expressed functionally (`x.at[i].set(v)`) and turned into in-place buffer updates by XLA when safe.

### Reverse-mode automatic differentiation

Suppose a step of a computation maps an input vector $x\in\mathbb R^n$ to $y=g(x)\in\mathbb R^m$. Its Jacobian $J_g$ has $m$ rows for outputs and $n$ columns for inputs. Write $\bar y=\nabla_y L$ as a column of loss derivatives arriving from later steps. For a small perturbation $dx$, the loss changes by $\bar y^\top dy=\bar y^\top J_g\thinspace dx$. The column derivative with respect to the input is therefore $\bar x=J_g^\top\bar y$. An autodiff rule can compute that product directly without materializing the Jacobian. For common scalar-loss programs whose primitives have efficient derivative rules, a reverse pass costs a small multiple of the forward arithmetic. Saved intermediate values can still be a substantial memory cost.

For example, take $g(x)=(2x_1+x_2,3x_2)^\top$ and incoming gradient $(4,-1)^\top$. The first output sends $2\cdot4=8$ to $x_1$ and $4$ to $x_2$. The second sends $3\cdot(-1)=-3$ to $x_2$. Adding contributions gives $(8,1)^\top$. Forward mode instead starts with an input direction $v$ and propagates $J_gv$ in the same order as the original computation. Forward mode is useful when there are few directions to check. To get a Hessian–vector product for a scalar loss, differentiate its gradient in direction $v$ using a forward pass through the gradient computation.

**PyTorch** builds the graph dynamically as operations execute. Each output tensor with `requires_grad` points to a `grad_fn` node that holds references to saved tensors and its inputs' nodes. `backward()` traverses the graph in reverse topological order, accumulating gradients into the `.grad` of leaf tensors, and frees the graph unless `retain_graph=True`. A version counter on each tensor detects in-place modification of a tensor saved for backward and raises an error. **JAX** transforms functions: `jax.grad(f)` returns a new function computing the gradient. It traces `f` with abstract values into a jaxpr (an intermediate representation of primitive operations), linearizes it, and transposes the linear map. `jax.vjp` and `jax.jvp` expose the primitives, and transformations compose (`jax.jit(jax.vmap(jax.grad(f)))`). **TensorFlow** records operations on a `tf.GradientTape` during eager execution. A non-persistent tape is consumed by one `gradient` call, a persistent tape allows several, and nested tapes give higher derivatives. `tf.Variable` objects are watched automatically, and plain tensors must be watched explicitly.

**Custom gradients.** A numerically stable or fused implementation sometimes needs a hand-written backward: a fused kernel, a straight-through estimator, or gradient clipping inside the graph. PyTorch uses `torch.autograd.Function` with `forward` and `backward` static methods and `ctx.save_for_backward`. JAX uses `jax.custom_vjp` (or `custom_jvp`, which is then transposed automatically). TensorFlow uses `tf.custom_gradient`. Custom gradients must be checked against finite differences in float64 (`torch.autograd.gradcheck`, `jax.test_util.check_grads`).

### Eager, traced, and compiled execution

**Eager execution** runs each operation immediately in Python. It is easy to debug, and data-dependent control flow is ordinary Python, but each operation pays interpreter and launch overhead, and no cross-operation optimization is possible. **Tracing** records array operations so a compiler can optimize or replay them. What happens to Python branches depends on the tracer. A tracer running on example values can record only the branch those examples took. A tracer working with abstract values cannot take a Python branch whose condition requires the concrete value of a tensor. For instance, a JIT-compiled JAX function that uses `if x.sum() > 0` needs a graph conditional such as `jax.lax.cond`. TensorFlow AutoGraph can convert some supported Python constructs, and PyTorch Dynamo can break the graph when it cannot capture one. Log ordinary Python side effects separately from runtime tensor computations when debugging captured code.

**Compiled execution** lowers a graph into executable operations. Depending on the framework and settings, new shapes or static values can cause a new compilation, or one graph can cover a range of shapes. Time the first call separately from the warmed-up calls. Fusion often saves launches and intermediate memory traffic. A compiler can also change the algorithm used for a particular operation, so verify the work and output when explaining a speedup.

### State and randomness

Frameworks differ most in where state lives. PyTorch modules own their parameters and buffers (such as BatchNorm running statistics) as mutable attributes, and optimizers own their states. A `state_dict` maps names to tensors for checkpointing, parameters are registered automatically when assigned as `nn.Parameter` attributes, and buffers are registered with `register_buffer`, which may be persistent or not. JAX programs are pure functions: parameters, optimizer states, and random keys are explicit inputs and outputs, usually organized as **pytrees** (nested containers of arrays that transformations map over). Randomness in JAX is explicit and splittable: `key, sub = jax.random.split(key)` assigns pseudorandom streams deterministically according to the specified key operations. Results remain dependent on how logical draws are assigned to keys; changing splitting, batching or device layout can change that assignment. PyTorch and TensorFlow use stateful global or per-device generators, which makes reproducibility depend on call order. In distributed training, the right seed discipline (the same initialization seed across replicas, different data and dropout seeds per rank) must be arranged explicitly (Chapter 41).

## PyTorch

**Modules and functional programming.** `nn.Module` organizes parameters, buffers, and submodules, with `forward` defining computation, `train()` and `eval()` switching behaviour such as dropout and BatchNorm, and hooks for inspecting activations and gradients. `torch.func` provides JAX-like transformations on functions of parameters: `functional_call` runs a module with a given parameter dictionary, and `grad`, `vmap`, `jacrev`, and `jvp` compose. A standard use is **per-sample gradients**: `vmap(grad(loss_fn), in_dims=(None, 0, 0))` computes one gradient per example in a single vectorized pass, which is used for differential privacy (Chapter 57) and influence estimates.

**torch.compile.** TorchDynamo hooks CPython's frame evaluation to capture PyTorch operations from Python bytecode into FX graphs, guarded by conditions on the inputs (shapes, data types, Python constants). When guards fail, it recompiles, up to a cache limit. Unsupported constructs cause **graph breaks**: Dynamo compiles the graph so far, runs the unsupported code eagerly, and starts a new graph. Common causes are data-dependent Python control flow (`if x.sum() > 0`), `.item()` and `.tolist()`, printing tensors, unsupported third-party calls, and some in-place tricks. Each break costs launch overhead and prevents fusion across it. `torch._dynamo.explain` reports them, and `fullgraph=True` turns them into errors. AOTAutograd traces the backward pass ahead of time into a joint graph, and the min-cut partitioner decides which activations to save and which to recompute. TorchInductor fuses and generates Triton or C++ code. Dynamic shapes can be marked to avoid recompiling for every sequence length. `mode="max-autotune"` searches GEMM configurations, and `mode="reduce-overhead"` uses CUDA graphs.

**Distributed abstractions.** `DeviceMesh` names the dimensions of a grid of devices (for example `("dp", "tp")`). `DTensor` represents a global tensor whose placement on each mesh dimension is `Shard(dim)`, `Replicate()`, or `Partial()` (pending reduction), and redistribution between placements emits the necessary collectives. FSDP2 shards parameters as DTensors along dimension 0. Tensor parallelism uses `parallelize_module` with column-wise and row-wise styles (Chapter 42). Pipeline schedules, context parallelism, and distributed checkpointing (which writes sharded state with metadata so that it can be resharded on load) complete the stack. TorchTitan composes them into a reference implementation for LLM pre-training, combining FSDP2, tensor, pipeline, and context parallelism, `torch.compile`, Float8 training, and distributed checkpointing, which makes it a useful case study of how the pieces interact.

## JAX

**Transformations.** `jit` traces and compiles with XLA, `grad` differentiates, `vmap` vectorizes over a batch dimension by rewriting operations to batched ones, and `pmap` (older) or sharding-based `jit` (modern) parallelize across devices. Transformations compose because each operates on jaxprs.

**Control flow under jit.** Python control flow on traced values is not allowed. `jax.lax.cond`, `switch`, `while_loop`, `fori_loop`, and `scan` express data-dependent control flow in the graph. `scan` is the idiom for recurrences and for applying the same layer repeatedly, which also keeps compile time low by compiling the body once. Gradients through `while_loop` with a dynamic trip count are not supported in reverse mode. `associative_scan` computes prefix results of an associative operator in $O(\log n)$ parallel depth, which is how linear recurrences and state-space models are parallelized (Chapter 19). For the affine recurrence $h_t=a_th_{t-1}+b_t$, define $f_t(h)=a_th+b_t$. Applying step 1 and then step 2 gives the ordinary composition $f_2\circ f_1$. Its coefficients are $(a_2a_1,a_2b_1+b_2)$. In an ordered scan, the left element denotes the earlier step. Thus combining an earlier pair $(2,1)$ with a later pair $(3,4)$ gives $(6,7)$. Reversing them gives $(6,9)$. The combine is associative, which lets a scan regroup adjacent segments. It is not commutative, so the scan must preserve their order.

**Recompilation traps.** `jit` caches compiled programs by input shapes, data types, and the values of static arguments. Calling a jitted function with a new sequence length, a Python scalar marked static that changes each step, or a different pytree structure triggers recompilation, which can take seconds to minutes and silently dominates run time. Remedies include padding to a few bucketed shapes, passing changing scalars as arrays rather than static arguments, and keeping pytree structures fixed.

**Sharding.** Modern JAX expresses parallelism with global arrays laid out on a `Mesh` of devices with named axes. A `NamedSharding(mesh, PartitionSpec("data", None))` shards the first dimension over the "data" axis and replicates the second. Under `jit`, the XLA SPMD partitioner propagates shardings from annotated inputs and outputs (and from `with_sharding_constraint` hints) to all intermediate values and inserts collectives automatically. `shard_map` gives explicit per-device code with manual collectives when automatic partitioning is not good enough. Data, FSDP-style, tensor, and sequence parallelism are all expressed as choices of partition specifications.

**Ecosystem.** Flax (NNX or Linen) and Equinox provide modules, Optax provides optimizers as pure gradient transformations (`optax.chain(clip_by_global_norm(1.0), adamw(lr))`), and Orbax handles checkpointing.

## TensorFlow

TensorFlow 2 executes eagerly by default. `tf.function` traces Python functions into graphs, using AutoGraph to convert Python `if` and `while` statements on tensors into graph control flow (`tf.cond`, `tf.while_loop`). It retraces for new input signatures unless an `input_signature` is fixed, and repeated retracing is a common slowdown. `tf.Variable` holds mutable state, and Keras layers create variables lazily on first call, when input shapes are known. Keras provides `Model.fit` and custom training loops with `GradientTape`. Mixed-precision policies (`mixed_float16`, `mixed_bfloat16`) set compute and variable data types separately and wrap optimizers with loss scaling when needed. XLA compilation is enabled with `jit_compile=True`. Distribution strategies separate the training code from the parallel layout: `MirroredStrategy` (synchronous data parallelism on one host), `MultiWorkerMirroredStrategy`, `TPUStrategy`, and parameter-server strategies. DTensor in TensorFlow and Keras 3's multi-backend distribution API offer mesh-based sharding. TensorFlow remains common in production systems (TF Serving, TFLite and LiteRT for mobile, TFX pipelines), and Keras 3 runs on JAX, PyTorch, or TensorFlow backends.

## Choosing and translating

PyTorch dominates research and much of production training because of its eager-first debugging, its ecosystem, and `torch.compile` for performance. JAX is favoured for large-scale TPU training, for research that needs composable transformations (per-example gradients, meta-learning, and scientific ML; Chapter 56), and for its explicit functional state and randomness. TensorFlow persists in established production pipelines and mobile deployment. The choice depends on hardware, existing infrastructure, team expertise, and deployment targets more than on modelling capability.

**Translating a training loop between frameworks** is a source of subtle bugs. Check default initializations (PyTorch's `Linear` uses Kaiming-uniform with $a=\sqrt5$, Flax uses LeCun-normal), layer-norm epsilons (PyTorch $10^{-5}$, Flax $10^{-6}$, Keras $10^{-3}$), weight-decay conventions (AdamW decoupled against L2 in the loss; Optax applies decay after the Adam scaling and multiplies it by the learning rate), Adam's $\epsilon$ placement (inside or outside the square root), BatchNorm momentum conventions (PyTorch's momentum of 0.1 corresponds to Keras's 0.9), dropout scaling, padding conventions in convolutions, layouts (NCHW against NHWC), random-number semantics, and precision defaults (TF32 matmuls on Ampere in PyTorch are off by default for matmuls but on for cuDNN convolutions; JAX's default matmul precision on GPU and TPU may use reduced precision).

**A cross-framework equivalence test** loads identical weights, feeds identical inputs, and compares outputs, losses, gradients, and one optimizer step in float64 or float32 with tolerances justified by the precision. Mismatches are bisected layer by layer. The laboratory does this for several primitives.

## A debugging protocol

When a job is wrong or slow in any framework, proceed in order. Reproduce on one device with a fixed seed and small shapes. Check data and labels. Compare against a trusted reference implementation, layer by layer, in high precision. Check gradients with finite differences. Check that the parameter count and the number of trainable parameters are as intended, since frozen or unregistered parameters are a common silent bug. For performance, profile before optimizing, look for recompilations, graph breaks, host synchronizations, and long gaps between kernels (input starvation or Python overhead), and compare the achieved FLOP/s and bandwidth with the roofline (Chapters 38 and 43).

## Mechanisms in depth: what the framework computes for you

The questions that separate research engineers from API users ask the candidate to reconstruct a mechanism: implement reverse-mode differentiation, say which mode computes a Jacobian more cheaply, explain why a gradient of a broadcast operation needs a sum, compute per-example gradient norms without a loop, or explain why two runs of the same program differ in the last digits. This section derives those mechanisms and checks them against PyTorch.

### Forward mode, reverse mode and the cost of a Jacobian

Let $f:\mathbb R^n\to\mathbb R^m$ be a differentiable function and $J$ its Jacobian at the current input. Row $i$ of $J$ contains the derivatives of output coordinate $i$ with respect to the $n$ inputs. An automatic differentiation tool can multiply by this matrix without storing it.

In forward mode we choose an input direction $v\in\mathbb R^n$. The output changes to first order by $Jv$ when we make a small move along $v$. Each intermediate operation propagates its own directional derivative, so the final result is the **Jacobian-vector product**. If $v$ is the $j$-th input coordinate vector, $Jv$ is the $j$-th column of $J$. Taking every input coordinate vector recovers the full Jacobian in $n$ such passes.

In reverse mode we choose an output weight vector $u\in\mathbb R^m$. Take the derivative of the scalar $u^\top f(x)$ with respect to the input. The chain rule gives the column $J^\top u$. This is the transpose of the row $u^\top J$, called the **vector-Jacobian product**. Choosing $u$ equal to the $i$-th output coordinate vector selects the $i$-th row of $J$. The full Jacobian therefore takes $m$ such passes, although the forward intermediates can often be reused. For a scalar training loss, one reverse pass gives a derivative for every parameter.

**Worked example.** Let $f(x,y)=(xy,x+y^2)$ and evaluate at $(2,3)$. Differentiating the outputs gives $`J=\begin{bmatrix}3&2\cr 1&6\end{bmatrix}`$. An input direction $(1,-1)^\top$ gives $Jv=(1,-5)^\top$. An output weight $(1,-1)^\top$ gives $J^\top u=(2,-4)^\top$, the gradient of $xy-x-y^2$ at the same point. With two inputs and two outputs these are both length-two vectors, but they answer different derivative questions.

For a twice-differentiable scalar function $g$, the derivative of its gradient is the Hessian $H$. This makes $Hv$ a forward-mode directional derivative of the reverse-mode gradient of $g$. Forward-over-reverse can compute it without materializing $H$. That saves storage when $n$ is large, because a dense Hessian has $n^2$ entries. Workspace and checkpoint requirements still depend on the execution strategy.

### Check the two products against each other

A rectangular example makes it harder to confuse the input and output directions. Let $f(x,y,z)=(xy,x+y^2)$ at $(2,3,7)$. The function does not use $z$, so the Jacobian has two rows and three columns, with zeros in the last column. Take input direction $v=(1,-1,2)^\top$ and output weight $u=(4,-2)^\top$. The forward product is $(3-2,1-6)^\top=(1,-5)^\top$. The reverse product is $(3\cdot4+1\cdot(-2),2\cdot4+6\cdot(-2),0)^\top=(10,-4,0)^\top$.

Now contract each result with the direction on the opposite side. Both calculations give 14:

```math
u^\top(Jv)=4\cdot1+(-2)\cdot(-5)
         =v^\top(J^\top u)=1\cdot10+(-1)\cdot(-4)+2\cdot0.
```

The equality follows by expanding the double sum $\sum_{i,j} u_iJ_{ij}v_j$ in either order. This checks that the two implementations are adjoints of each other. It can miss a shared error in both derivative rules, so compare at least one side with a known Jacobian or an independently computed finite difference too. [JAX, Forward- and reverse-mode autodiff](https://docs.jax.dev/en/latest/jacobian-vector-products.html).

### A reverse-mode tape in a few lines

Reverse mode needs three ingredients: each operation records its inputs and a function that maps the output's adjoint to input adjoints; the backward pass visits nodes in reverse topological order; and adjoints *accumulate* when a value is used more than once. The last point follows from the multivariable chain rule: if $x$ feeds two operations producing $a$ and $b$, then $\bar x=\bar a\thinspace\partial a/\partial x+\bar b\thinspace\partial b/\partial x$. An implementation that assigns rather than adds silently drops one path. The executable section implements this in about twenty lines for scalars and checks it on $f(x,y)=xy+\sin(x)$, where $x$ is used twice and $\partial f/\partial x=y+\cos x$.

PyTorch's `.grad` accumulation across calls to `backward()` is the same rule applied across iterations, which is why training loops call `zero_grad()`. Forgetting it adds gradients from earlier parameter values to the current one. This can change the update direction as well as its magnitude. Deliberate accumulation usually holds the parameters fixed while processing several microbatches and makes one optimizer step at the end.

### Gradients of broadcast operations must be reduced

If $b\in\mathbb R^{d}$ is added to every row of $X\in\mathbb R^{B\times d}$, then $b$ is used $B$ times, and by the accumulation rule its gradient is the sum of the upstream gradient over the broadcast dimension: $\bar b=\sum_i\bar Y_{i,:}$. In general, the gradient of a broadcast input is the upstream gradient summed over every dimension that was broadcast, including dimensions of size one that were expanded, and reshaped back to the input's shape (`sum_to_size` in PyTorch). Built-in operations do this automatically. A hand-written `autograd.Function` that returns the upstream gradient without reducing it produces a gradient of the wrong shape, which PyTorch rejects, or worse, a gradient of a broadcastable but wrong shape when the input happened to match.

### Strides, views and when `view` fails

A contiguous tensor of shape $(2,3,4)$ has strides $(12,4,1)$. Transposing the last two dimensions gives shape $(2,4,3)$ with strides $(12,1,4)$, a view of the same storage. Flattening that view to shape $(2,12)$ would require a single stride for the merged dimension, but consecutive elements of the merged dimension are not equally spaced in storage (the storage offsets run 0, 4, 8, 1, 5, 9, ..., with steps of 4, 4 and then $-7$), so no strided view exists; `view` raises an error, while `reshape` silently copies. Two dimensions can be merged into one view exactly when the outer dimension's stride equals the inner stride times the inner size. `expand` uses stride 0, so an expanded tensor of shape $(1000,512)$ may occupy the memory of one row; writing into it in place would write one storage location many times, which is why in-place operations on expanded tensors are rejected. Knowing these rules explains when `.contiguous()` triggers a copy and why a transposed operand can make a matrix multiplication slower: the kernel may need a layout it does not support and materialize a copy.

### Per-example gradient norms without per-example gradients

Differential privacy and some data-selection methods need the norm of each example's gradient. For a linear layer $y_i=Wx_i$ applied to one vector per example, the per-example weight gradient is the outer product $\delta_ix_i^\top$, where $\delta_i=\partial\ell_i/\partial y_i$. Its Frobenius norm factorizes:

```math
\Vert\delta_ix_i^\top\Vert_F^2=\Vert\delta_i\Vert^2\Vert x_i\Vert^2.
```

The norms of all $B$ per-example gradients therefore cost $O(B(d_{\text{in}}+d_{\text{out}}))$ from quantities the ordinary backward pass already computes, instead of materializing $B$ matrices of size $d_{\text{out}}\times d_{\text{in}}$ (Goodfellow, 2015). With a sequence dimension, the per-example gradient is a sum of outer products over positions, and its squared norm becomes $\sum_{s,t}(\delta_s^\top\delta_t)(x_s^\top x_t)$, which costs $O(T^2)$ per example but still avoids the $d_{\text{out}}d_{\text{in}}$ factor. `vmap` over `grad` computes full per-example gradients generically, at a memory cost proportional to $B$ times the parameter count, which is what such tricks avoid.

### Counter-based random numbers

JAX's explicit keys and PyTorch's Philox-based CUDA generator are counter-based generators: a random value is a deterministic function of a key and a counter, $u=h(\text{key},\text{counter})$, where $h$ is a cryptographically inspired mixing function. Any element of the random stream can be generated independently of the others, which suits parallel hardware: each thread computes its own values from its index, with no shared mutable state. Splitting a key derives new keys by applying the same function, so independent streams can be created deterministically for each layer, device or step. This is why JAX requires explicit splitting: reusing a key reproduces exactly the same numbers, a common bug that makes, for example, the dropout mask identical across layers. Reproducibility across different numbers of devices requires that random values be indexed by global position rather than by local position on each device; otherwise resharding a job changes its random numbers.

### Floating-point addition is not associative

In exact arithmetic the order of a sum does not matter; in floating point it does. In float64, $(10^{16}+1)-10^{16}=0$ but $(10^{16}-10^{16})+1=1$, because $10^{16}+1$ is not representable and rounds to $10^{16}$. In float32 the same effect appears at magnitudes near $10^8$. GPU reductions that use atomic additions accumulate partial results in whatever order threads finish, so the result can differ between runs in the last bits. Over many training steps these differences grow, through the chaotic sensitivity of training, into visibly different loss curves. Deterministic algorithms (`torch.use_deterministic_algorithms(True)`) fix the reduction order at some cost in speed; they make runs reproducible on the same hardware and software, not across different GPUs or library versions, where kernels and their reduction orders can differ. Bitwise equality is therefore the wrong test of correctness across systems; comparison within tolerances justified by the precision, followed by statistical comparison over seeds for training outcomes, is the right one.

### When gradient accumulation is not equivalent to a larger batch

Accumulating gradients over $k$ microbatches of size $b$ reproduces the gradient of a batch of size $kb$ exactly when the loss is an average over examples and each microbatch loss is scaled by $1/k$. Three common situations break the equivalence. BatchNorm computes statistics over each microbatch, so normalization depends on $b$ rather than $kb$. A loss averaged over tokens, with microbatches containing different numbers of valid tokens, gives each microbatch equal weight instead of each token, unless the reduction is a global sum divided by the total token count (Chapter 43). And any per-step operation applied inside the loop, such as gradient clipping per microbatch or a learning-rate update, changes the result. A test that compares one accumulated step with one large-batch step on identical data, in float64, catches all three.

### A worked investigation: `torch.compile` made training slower

A team wraps its model in `torch.compile` and finds the first epoch twice as slow and later epochs no faster. The interviewer asks how to investigate. The first epoch includes compilation; if later epochs are not faster, either the compiled graphs are being rebuilt, or graph breaks fragment the model so that little is fused. Logging recompilations shows whether guards fail, typically because sequence lengths change every batch or because a Python scalar that varies each step is captured as a constant; bucketing sequence lengths or marking dimensions as dynamic addresses the first, passing the scalar as a tensor the second. Logging graph breaks shows constructs that Dynamo cannot trace, such as data-dependent Python control flow or calls into unsupported libraries; moving them out of the hot path or rewriting them with tensor operations reduces the breaks. Finally, a profiler trace of a steady-state step shows whether the time goes to kernels, to the Python interpreter, or to host-device synchronization from calls such as `.item()` inside the step. Only after these checks does it make sense to compare compilation modes or kernel choices.

### Executable framework checks

```python
# Framework derivation checks: tape autodiff, HVP, broadcasting, strides, per-example norms.
def framework_derivation_checks():
    import math, numpy as np, torch
    class Var:
        def __init__(self, value, parents=()):
            self.value, self.parents, self.grad = value, parents, 0.
        def __mul__(self, other): return Var(self.value * other.value, ((self, other.value), (other, self.value)))
        def __add__(self, other): return Var(self.value + other.value, ((self, 1.), (other, 1.)))
    def sin(v): return Var(math.sin(v.value), ((v, math.cos(v.value)),))
    def backward(out):
        order, seen = [], set()
        def visit(v):
            if id(v) in seen: return
            seen.add(id(v))
            for parent, _ in v.parents: visit(parent)
            order.append(v)
        visit(out); out.grad = 1.
        for v in reversed(order):
            for parent, local in v.parents: parent.grad += v.grad * local   # accumulate, never assign
    x, y = Var(.7), Var(-1.3)
    f = x * y + sin(x); backward(f)
    assert math.isclose(x.grad, y.value + math.cos(.7)) and math.isclose(y.grad, .7)
    torch.manual_seed(0)
    w, v = torch.randn(5, dtype=torch.float64), torch.randn(5, dtype=torch.float64)
    loss = lambda w: (w.sin() * w).sum() + (w @ w)**2
    hvp = torch.func.jvp(torch.func.grad(loss), (w,), (v,))[1]
    assert torch.allclose(hvp, torch.func.hessian(loss)(w) @ v)
    X = torch.randn(4, 3, dtype=torch.float64); b = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    G = torch.randn(4, 3, dtype=torch.float64)
    ((X + b) * G).sum().backward()
    assert torch.allclose(b.grad, G.sum(0))
    t = torch.arange(24).reshape(2, 3, 4); tt = t.transpose(1, 2)
    assert t.stride() == (12, 4, 1) and tt.stride() == (12, 1, 4)
    try:
        tt.view(2, 12); raise AssertionError('view should fail')
    except RuntimeError:
        pass
    assert torch.equal(tt.reshape(2, 12)[0, :3], torch.tensor([0, 4, 8]))
    W = torch.randn(2, 3, dtype=torch.float64, requires_grad=True); xs = torch.randn(6, 3, dtype=torch.float64)
    targets = torch.randn(6, 2, dtype=torch.float64)
    per = []
    for i in range(6):
        g, = torch.autograd.grad(((xs[i] @ W.T - targets[i])**2).sum(), W); per.append(g.norm()**2)
    delta = 2 * (xs @ W.T - targets)
    trick = (delta**2).sum(1) * (xs**2).sum(1)
    assert torch.allclose(torch.stack(per), trick.detach())
    assert (1e16 + 1.) - 1e16 == 0. and (1e16 - 1e16) + 1. == 1.
    print('Frameworks: tape gradient', x.grad, 'HVP error', (hvp - torch.func.hessian(loss)(w) @ v).abs().max().item(),
          'per-example norm error', (torch.stack(per) - trick).abs().max().item())
framework_derivation_checks()
```

The checks compare each derivation with PyTorch's own autograd or with an exact identity. They test the stated rules on small examples; they do not test any particular framework's implementation exhaustively.

## Framework engineering: preserve the objective across implementations

![The global denominator belongs to the objective, even when execution is split into unequal microbatches.](../diagrams/framework-objective.pdf)


A framework is more than an API for multiplying tensors. It defines how a mathematical program becomes a graph, how that graph refers to mutable state, how derivatives are accumulated, and how work is scheduled. Porting a model therefore requires preserving a *training transition*: parameters, optimizer state, running statistics and random state enter a step; updated versions and measured losses leave it. Two implementations that match one forward pass can still train differently because their reductions, random draws or state updates differ.

### Derive the loss reduction before calling backward

Consider a batch of variable-length sequences. Example $i$ has $m_i$ valid targets and token losses $\ell_{it}$. The token-average objective is

```math
L_{\mathrm{token}}=\frac{\sum_i\sum_{t=1}^{m_i}\ell_{it}}{\sum_i m_i}.
```

The example-average objective is $L_{\mathrm{example}}=B^{-1}\sum_i m_i^{-1}\sum_t\ell_{it}$. They coincide only under special conditions, such as equal lengths or equal per-example mean loss. If one sequence has one target of loss 1 and another has three targets each of loss 3, token average is 2.5 and example average is 2. The derivative changes with the weighting, not merely the printed loss.

For gradient accumulation over microbatches with unequal valid counts, dividing every microbatch mean by the number of accumulation steps optimizes the mean of microbatch means. To obtain the token mean, accumulate gradients of the token-loss *sums* and divide once by the total valid-token count, or scale each local mean by its count divided by that total. If counts are known only after accumulation, accumulate unnormalized gradients and rescale before clipping and stepping. Mixed-precision loss scaling is an additional numerical factor: undo it before operations whose thresholds refer to the real gradient.

For distributed training where the gradient reducer averages across $r$ ranks, rank $j$ can backpropagate $rS_j/M$, where $S_j$ is its loss sum and $M$ is the global valid-token count. The averaged gradients then equal $\sum_j\nabla S_j/M$. Using $S_j/M$ with an averaging reducer introduces an extra $1/r$. With a sum reducer, omit the $r$. Confirm the reducer's semantics rather than inferring them from the collective's name. Chapter 41 develops the distributed execution; this derivation specifies its statistical objective.

### Parameters, buffers and optimizer references

A PyTorch module can contain trainable parameters, persistent nontrainable buffers and ordinary Python attributes. Moving or saving the module does not treat all three alike. Running normalization statistics and masks that belong to model state should have an explicit persistence and device policy. A tensor created inside a forward method can accidentally stay on the CPU or use an unintended dtype if it is not derived from an input's device and dtype.

Optimizers refer to parameter objects. Replacing a parameter after optimizer construction can leave the optimizer updating an old object. Replacing an entire model while reusing the optimizer is a stronger version of the same bug. Restore or construct the model and its distributed representation in the order required by the selected framework API, then restore an optimizer whose state matches those parameters. State compatibility includes shape, dtype, parameter identity and sharding layout. A successful deserialization call alone proves little.

The current [FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) uses `fully_shard` and `DTensor`; its optimizer is constructed after sharding. This differs from treating FSDP merely as an interchangeable wrapper name. Record the installed API version in runnable distributed experiments. The single-device checks below verify objective scaling, not a multi-rank FSDP2 run.

### An unused parameter can still move in a translated optimizer

Let $w$ be a trainable scalar and $b$ another trainable scalar. If this batch computes only $w^2$, the recorded computation has no path to $b$. PyTorch can leave $b$'s gradient as `None`. If the loss includes $0\cdot b$, there is a path and autograd produces a numerical zero. A third case is a frozen parameter: it can contribute to the forward result while the optimizer deliberately excludes it. Inspect the graph and the trainable set before trying to make framework outputs look identical.

The distinction affects the next state. For decoupled weight decay with rate $\lambda$ and step size $\eta$, the shrink alone changes a parameter $b$ to $(1-\eta\lambda)b$ on a step in which it participates. AdamW can also move it using the moments left from earlier nonzero gradients. In PyTorch, a `None` gradient skips that parameter's step, including decay and moment updates. A zero gradient can advance both. If a translation materializes every disconnected derivative as zero, the current losses and connected gradients may match while the parameters and step counters drift. The lab tests all three cases and compares the optimizer's state after a second step. [PyTorch, `zero_grad` semantics](https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html) · [AdamW update](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW).

### Transformation order and randomness in JAX

A JAX training step commonly makes state explicit: `(parameters, optimizer_state, key, batch)` maps to new state and metrics. The random key is data. Reusing it intentionally reproduces a draw; forgetting to advance it can unintentionally apply identical dropout masks at every step. Split a step key into keys for logically independent draws, and decide whether examples or devices need independent streams. Merely changing a seed at process startup does not define a portable random-state transition for checkpoint recovery.

`vmap(grad(loss_one_example))` produces per-example gradients, whereas `grad(mean(vmap(loss_one_example)))` produces the gradient of an average. The former can require memory proportional to batch size times parameter count. Use per-example gradients when the algorithm requires them, such as certain clipping procedures, and avoid allocating them just to compute an ordinary minibatch gradient. Transformations compose, but their outputs and memory costs need not be the same.

The official [JIT guide](https://docs.jax.dev/en/latest/jit-compilation.html) explains that tracing records array operations rather than ordinary Python side effects. A print during tracing is not evidence that every device execution took that branch. Use supported runtime debugging, explicit state and shape-aware compilation boundaries. Compilation cache misses often reflect changing static arguments, shapes or function identities; measuring total wall time without separating compilation can conceal good steady-state execution or exaggerate it.

For a concrete restart contract, derive a key from a root seed, a stable global step, an example ID and a draw identifier such as the layer index. Folding in those integers in the same order gives the same logical example the same draw after the batch is reordered or split across devices. A replica identifier belongs in the key only if the intended algorithm calls for a different draw on each replica of the example. Multiple occurrences of the same example can use an occurrence or view ID to distinguish their draws. Use fixed-width IDs or a deliberate encoding for larger IDs and keep the PRNG implementation and shape of each draw part of the contract. The lab checks keyed values after reversing the batch order. [JAX pseudorandom numbers](https://docs.jax.dev/en/latest/random-numbers.html).

### TensorFlow graphs, retracing and input pipelines

A `tf.function` can build different concrete graphs for different signatures. Tensor inputs representing changing values and Python values controlling graph structure play different roles. The official [function guide](https://www.tensorflow.org/guide/function) explains retracing and input signatures; use it when diagnosing repeated tracing rather than assuming that a decorator compiles exactly once.

Keep dataset semantics visible. Caching before stochastic augmentation reuses decoded inputs while allowing fresh augmentation; caching after augmentation can freeze the first augmented view. Shuffling before repeating and repeating before shuffling define different stream boundaries. Dropping the final incomplete batch can silently remove examples or make a distributed epoch's denominator differ from the dataset size. Prefetching changes overlap and memory pressure; it does not repair a statistically wrong sampling pipeline. Equivalent questions apply to PyTorch data loaders and JAX host input pipelines.

### Custom derivatives require an independent reference

When implementing a custom backward rule, list which inputs are differentiable, the output shapes and broadcasting reductions, behavior at nondifferentiable points, and whether higher-order derivatives are supported. A VJP consumes an output cotangent and returns one input cotangent per differentiable input. It does not return a full Jacobian unless asked to do so. For $y=Ax+b$, upstream $g$ gives $\bar x=A^\top g$, $\bar A=gx^\top$, and $\bar b=g$ for one example; batching adds reductions over the shared parameter axes.

Test directional derivatives in float64 on small inputs away from kinks. Compare $v^\top\nabla f(x)$ with a central difference along $v$, sweeping the step size to expose truncation and rounding error. Compare the custom rule against an unfused framework implementation as well. Agreement with itself through two code paths sharing the same formula is weaker evidence than an independent reference. Complex differentiation, integer inputs and discontinuous selection need explicit conventions.

### Executable objective-equivalence check

```python
# Unequal microbatches must preserve valid-target weighting.
import torch

def fw47_sum_loss(w, x, y):
    return ((w*x-y)**2).sum()

x47 = torch.tensor([1., 2., 3., 4.], dtype=torch.float64)
y47 = torch.tensor([0., 1., 0., 2.], dtype=torch.float64)
w47 = torch.tensor(.7, dtype=torch.float64, requires_grad=True)
full47 = fw47_sum_loss(w47, x47, y47) / x47.numel()
grad47 = torch.autograd.grad(full47, w47)[0]
w47_acc = w47.detach().clone().requires_grad_()
for sl47 in (slice(0, 1), slice(1, 4)):
    (fw47_sum_loss(w47_acc, x47[sl47], y47[sl47]) / x47.numel()).backward()
assert torch.allclose(w47_acc.grad, grad47, atol=1e-12, rtol=1e-12)
w47_wrong = w47.detach().clone().requires_grad_()
for sl47 in (slice(0, 1), slice(1, 4)):
    (fw47_sum_loss(w47_wrong, x47[sl47], y47[sl47]) / (2*len(x47[sl47]))).backward()
assert not torch.allclose(w47_wrong.grad, grad47)
# A directional derivative validates a scalar differentiable reference.
v47 = torch.tensor([.3, -.4], dtype=torch.float64)
z47 = torch.tensor([.7, -.2], dtype=torch.float64, requires_grad=True)
f47 = lambda z: torch.logsumexp(z, 0) + (z*z).sum()
d47 = torch.dot(torch.autograd.grad(f47(z47), z47)[0], v47)
eps47 = 1e-5
fd47 = (f47(z47.detach()+eps47*v47)-f47(z47.detach()-eps47*v47))/(2*eps47)
assert torch.allclose(d47, fd47, atol=1e-9, rtol=1e-8)
print('Token weighting, unequal accumulation counterexample, directional derivative: pass')
```

**Exercise 47.R1 (distributed denominator).** Two ranks contain 2 and 6 valid tokens, and the reducer averages gradients. Each rank uses its token-loss sum. What scale should it apply? **Solution.** Both multiply their sum by $r/M=2/8=1/4$. The reducer's final division by two gives the desired global sum divided by eight. Local means followed by averaging would give equal weight to ranks instead of tokens.

**Exercise 47.R2 (clipping order).** Can you clip every microbatch gradient and sum the clipped vectors to obtain clipping of the total gradient? **Solution.** No. Clipping is nonlinear. In one dimension, gradients 10 and −9 with threshold 1 give clipped sum zero, while the total gradient is 1 and remains 1. Accumulate under the intended objective, undo numerical loss scaling, then apply the specified global clipping rule.

**Exercise 47.R3 (cached augmentation).** Training becomes reproducible after adding a dataset cache, but generalization degrades. What changed? **Solution.** If the cache stores outputs after random augmentation, subsequent epochs reuse those same views. Place the cache before augmentation when fresh views are intended, and check shuffle, repeat and distributed sampling semantics independently. Reproducibility alone does not establish equivalence to the original training distribution.

**Exercise 47.R4 (graph parity).** Eager and compiled outputs agree, but only eager training updates a Python counter in the expected way. Is the compiler necessarily wrong? **Solution.** No. Ordinary Python effects may occur during tracing rather than at each graph execution. Represent required training state with supported explicit state or framework variables, and use a runtime check appropriate to the execution model. Output parity on one call does not validate state-transition parity.


## Build one training transition in three frameworks

A useful cross-framework exercise begins with a small objective whose derivative can be computed independently. If the first implementation uses a large Transformer, disagreement can come from attention masks, initialization, optimizer defaults, dropout, tensor layout or normalization. A two-feature regression isolates the execution model from those architectural choices. Once its transition is correct, add one source of state at a time.

Let $X\in\mathbb{R}^{n\times d}$, $w\in\mathbb{R}^d$ and

```math
L(w)=\frac1{2n}\lVert Xw-y\rVert_2^2+\frac\lambda2\lVert w\rVert_2^2.
```

With $r=Xw-y$, differentiation gives $\nabla L=X^\top r/n+\lambda w$. A gradient step maps $w$ to $w-\eta\nabla L$. The factor one half eliminates the factor two from differentiating a squared residual. Specify this normalization before comparing a framework's default MSE, whose reduction and missing one-half factor can otherwise produce an apparently mysterious learning-rate mismatch.

The code below compares each framework against this NumPy reference in float64. It verifies both the loss and the next parameter vector. Matching the loss alone is weak: a detached term can produce the right number and the wrong gradient. Matching one gradient does not validate an entire optimizer, checkpoint or distributed reduction. Each extension needs its own contract and reference.

### PyTorch: mutable state with explicit update boundaries

PyTorch builds a dynamic autograd graph during the forward computation. A leaf parameter accumulates gradients in `.grad` when `backward()` is called. The optimizer consumes those accumulated gradients and changes the parameter under its update rule. The training transition therefore has three separate boundaries: clear the previous accumulation, differentiate the intended loss, and perform exactly one optimizer step. Clearing gradients inside every microbatch loop destroys intended accumulation; stepping inside that loop changes the sequence of parameter values and therefore the gradient evaluation points.

For an interview implementation, make `train()`/`eval()` and gradient recording explicit. `model.eval()` changes the behavior of modules such as dropout and BatchNorm but does not disable graph recording. `no_grad()` disables ordinary reverse-mode recording but does not itself switch a model into evaluation behavior. An evaluation loop may need both. A model using stateless normalization may show no difference, which can hide an omitted mode switch until the architecture changes.

A complete checkpoint for exact same-environment continuation includes model parameters and buffers, optimizer accumulators, schedule position, mixed-precision scaler where applicable, random-generator state, data position and any sampler state. With prefetching, the next batch may already have been drawn; saving only the number of optimizer steps does not identify the next example. Worker-specific augmentation generators and distributed sampler epochs must follow an explicit reproducibility policy. Loading an optimizer state after constructing different parameter groups can silently mismatch semantics even if shapes happen to fit.

### JAX: explicit state transformed as a program

A JAX function computes a new value rather than mutating a captured module by ordinary Python assignment. An optimizer is often expressed as a pair of pure functions: initialize state, then map `(gradient, state, parameters)` to `(updates, new_state)`. A training step returns new parameters, optimizer state, key and metrics. JIT compilation transforms the array program; its input/output structure is the boundary at which state is explicit and inspectable.

JAX random keys make deterministic stream assignment possible, but **do not automatically make a program invariant to execution order or device count**. Reusing a key intentionally repeats a draw. Splitting a key differently after changing batch layout or rank count changes the streams. If reproducibility across repartitioning is required, derive per-example/per-step randomness from stable logical identifiers, with a specified collision and replica policy, rather than from whichever device happened to process the example. “Explicit randomness” is a mechanism for defining that contract, not the contract itself.

`jit(grad(loss))` compiles differentiation of a scalar loss. `vmap(grad(loss_one_example))` produces per-example derivatives. A product such as a Jacobian-vector product can be much cheaper than storing a full Jacobian. Check transformation support for dynamic loops and custom primitives: mathematical differentiability does not guarantee that the selected compiler transformation supports that program representation. A Python list append during tracing is not an optimizer-state update at every runtime call.

### TensorFlow: tapes, variables and concrete signatures

A `GradientTape` records differentiable operations inside its scope and computes derivatives with respect to watched inputs or trainable variables. A tensor computed outside the tape may not be connected to the desired parameter inside the recorded graph. A `None` gradient and a zero tensor have different meanings: the former can indicate no recorded path; the latter can be a valid derivative. Replacing every missing gradient by zero can hide a disconnected model branch.

Create persistent variables and optimizer state at a defined initialization boundary. Repeatedly creating new variables inside a traced training function is different from updating existing variables and can violate tracing restrictions. An input signature can stabilize graph reuse over compatible shapes, but allowing a dimension to vary does not guarantee the backend chooses one equally efficient kernel for all sizes. Separate trace counts, compile time and steady-state execution when measuring.

When translating a loss between frameworks, compare label conventions and axis semantics. A logits-based cross-entropy applies normalization internally; feeding already normalized probabilities into it changes the result. Sparse integer labels and one-hot labels select different interfaces. A batch/time reduction may average only examples while a hand-written mask intends to average valid tokens. These are objective changes, not innocuous API differences.

### Laboratory: compare loss and parameter transitions

```python
import numpy as np
import torch

p47_x = np.array([[1., 2.], [2., -1.], [0., 3.]], dtype=np.float64)
p47_y = np.array([1., -2., .5], dtype=np.float64)
p47_w = np.array([.2, -.3], dtype=np.float64)
p47_lam, p47_eta = .1, .05
p47_r = p47_x @ p47_w - p47_y
p47_loss = float((p47_r @ p47_r)/(2*len(p47_y)) + p47_lam*(p47_w @ p47_w)/2)
p47_gradient = p47_x.T @ p47_r/len(p47_y) + p47_lam*p47_w
p47_next = p47_w-p47_eta*p47_gradient

p47_tw = torch.tensor(p47_w, requires_grad=True)
p47_tx, p47_ty = torch.tensor(p47_x), torch.tensor(p47_y)
p47_tloss = ((p47_tx@p47_tw-p47_ty)**2).mean()/2 + p47_lam*(p47_tw**2).sum()/2
p47_tloss.backward()
assert np.allclose(p47_tw.grad.numpy(), p47_gradient, rtol=1e-11, atol=1e-11)
with torch.no_grad():
    p47_tw -= p47_eta*p47_tw.grad
assert np.allclose(p47_tw.detach().numpy(), p47_next, rtol=1e-11, atol=1e-11)
assert np.isclose(p47_tloss.item(), p47_loss)
print('PyTorch objective and gradient transition match analytic reference')
```

```python
import jax
import jax.numpy as jnp
jax.config.update('jax_enable_x64', True)

@jax.jit
def p47_jax_step(w, x, y):
    def loss(parameters):
        residual = x@parameters-y
        return jnp.mean(residual**2)/2 + p47_lam*jnp.sum(parameters**2)/2
    value, gradient = jax.value_and_grad(loss)(w)
    return w-p47_eta*gradient, value

p47_jnext, p47_jloss = p47_jax_step(jnp.array(p47_w), jnp.array(p47_x), jnp.array(p47_y))
assert np.allclose(np.asarray(p47_jnext), p47_next, rtol=1e-11, atol=1e-11)
assert np.isclose(float(p47_jloss), p47_loss)
print('JAX transformed objective and transition match analytic reference')
```

```python
import tensorflow as tf

p47_fw = tf.Variable(p47_w, dtype=tf.float64)
@tf.function(input_signature=[tf.TensorSpec([None, 2], tf.float64),
                             tf.TensorSpec([None], tf.float64)])
def p47_tf_step(x, y):
    with tf.GradientTape() as tape:
        residual = tf.linalg.matvec(x, p47_fw)-y
        value = tf.reduce_mean(residual**2)/2 + p47_lam*tf.reduce_sum(p47_fw**2)/2
    gradient = tape.gradient(value, p47_fw)
    p47_fw.assign_sub(p47_eta*gradient)
    return value

p47_floss = p47_tf_step(tf.constant(p47_x), tf.constant(p47_y))
assert np.allclose(p47_fw.numpy(), p47_next, rtol=1e-11, atol=1e-11)
assert np.isclose(float(p47_floss), p47_loss)
print('TensorFlow tape objective and variable transition match analytic reference')
```

### Laboratory: derivative and state contracts across frameworks

```python
import numpy as np
import torch
import jax
import jax.numpy as jnp
import tensorflow as tf

def pair(stack, x):
    return stack((x[0] * x[1], x[0] + x[1] ** 2))

point = [2., 3., 7.]
direction = [1., -1., 2.]
weights = [4., -2.]
t = torch.tensor(point, dtype=torch.float64)
v = t.new_tensor(direction)
u = t.new_tensor(weights)
tf_t = tf.constant(point, dtype=tf.float64)
tf_v = tf.constant(direction, dtype=tf.float64)
jf = lambda x: pair(jnp.stack, x)
ptf = lambda x: pair(torch.stack, x)

_, t_jvp = torch.func.jvp(ptf, (t,), (v,))
_, t_pullback = torch.func.vjp(ptf, t)
_, j_jvp = jax.jvp(jf, (jnp.asarray(point),), (jnp.asarray(direction),))
_, j_pullback = jax.vjp(jf, jnp.asarray(point))
with tf.autodiff.ForwardAccumulator(tf_t, tf_v) as forward:
    output = pair(tf.stack, tf_t)
with tf.GradientTape() as tape:
    tape.watch(tf_t)
    weighted = tf.reduce_sum(pair(tf.stack, tf_t) * tf.constant(weights, tf.float64))

for tangent, cotangent in (
    (t_jvp, t_pullback(u)[0]),
    (j_jvp, j_pullback(jnp.asarray(weights))[0]),
    (forward.jvp(output), tape.gradient(weighted, tf_t)),
):
    np.testing.assert_allclose(np.asarray(tangent), [1., -5.])
    np.testing.assert_allclose(np.asarray(cotangent), [10., -4., 0.])
    np.testing.assert_allclose(np.dot(weights, tangent), np.dot(direction, cotangent))

# The frozen scalar contributes to forward but is outside the optimizer.
active = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
skipped = torch.nn.Parameter(active.detach().clone())
zero_grad = torch.nn.Parameter(active.detach().clone())
frozen = torch.nn.Parameter(active.detach().clone(), requires_grad=False)
opt = torch.optim.AdamW([active, skipped, zero_grad], lr=.1, weight_decay=.2)
(active + skipped + zero_grad + frozen).backward()
opt.step()
opt.zero_grad(set_to_none=True)
before = skipped.detach().clone()
(active.square() + 0 * zero_grad + frozen).backward()
assert skipped.grad is None and zero_grad.grad.item() == 0
opt.step()
assert torch.equal(skipped, before) and not torch.equal(zero_grad, before)
assert opt.state[skipped]["step"].item() == 1
assert opt.state[zero_grad]["step"].item() == 2
assert frozen.item() == 1.0 and frozen not in opt.state

root = jax.random.fold_in(jax.random.key(47), 3)  # fixed logical step
def draw(example_id):
    return jax.random.uniform(jax.random.fold_in(root, example_id), (4,))
ids = jnp.array([17, 81, 3], dtype=jnp.uint32)
draws = jax.vmap(draw)(ids)
permuted = jax.vmap(draw)(ids[::-1])
np.testing.assert_array_equal(np.asarray(draws), np.asarray(permuted[::-1]))
print("Rectangular adjoints, optimizer skip semantics and reordered keyed draws passed.")
```

### Compare momentum state before measuring compilation

A training step has more outputs than its loss. For a small weighted squared-error example, let the parameter be $w$, input row $x_i$, label $y_i$, and keep flag $m_i$. Use the loss

```math
L=\frac{\sum_i m_i(x_i^\top w-y_i)^2}{2\sum_i m_i}.
```

Here $m_i$ says whether the position contributes to the objective. Apply the same stochastic input perturbation in all three frameworks. Write the new momentum buffer as $v_{\mathrm{next}}=\beta v+g$, with $g=\nabla_w L$, and update $w_{\mathrm{next}}=w-\eta v_{\mathrm{next}}$. This convention puts no extra $1-\beta$ on the new gradient. A different momentum implementation can use a different parameterization. Starting with nonzero $v$ exposes a disagreement that would disappear on the first step from zero.

A shape test answers a separate question. Run the same training function twice at one batch shape, then change the size of the first dimension. In default JAX specialization this often traces a new program. A TensorFlow function with an input signature that leaves that dimension open can keep the same trace. Trace counts are distinct from backend compilation, device execution and warm-up time. [JAX, ahead-of-time lowering and compilation](https://docs.jax.dev/en/latest/aot.html)

```python
import numpy as np
import torch
import jax
import jax.numpy as jnp
import tensorflow as tf

inputs = np.array([[1., 2.], [2., -1.], [1., 0.]])
labels = np.array([3., 7., -2.])
perturbation = np.array([[.25, 0.], [0., -.5], [0., .5]])
mask = np.array([1., 0., 1.])
weight = np.array([.5, -.25])
velocity = np.array([.75, -.5])
beta, eta = 0.8, 0.1
used = inputs + perturbation
residual = used @ weight - labels
grad = used.T @ (mask * residual) / mask.sum()
expected_velocity = beta * velocity + grad
expected_weight = weight - eta * expected_velocity
expected_loss = np.sum(mask * residual**2) / (2 * mask.sum())

tw = torch.tensor(weight, requires_grad=True)
tr = (torch.tensor(inputs) + torch.tensor(perturbation)) @ tw - torch.tensor(labels)
tloss = (torch.tensor(mask) * tr.square()).sum() / (2 * mask.sum())
tg, = torch.autograd.grad(tloss, tw)
tv = beta * torch.tensor(velocity) + tg
tnext = tw.detach() - eta * tv

jax_shapes = []
@jax.jit
def jstep(w, v, x, y, noise, m):
    jax_shapes.append(x.shape)
    def loss(a):
        return jnp.sum(m * ((x + noise) @ a - y)**2) / (2 * jnp.sum(m))
    value, g = jax.value_and_grad(loss)(w)
    next_v = beta * v + g
    return value, g, next_v, w - eta * next_v

args = (weight, velocity, inputs, labels, perturbation, mask)
jax_result = jstep(*map(jnp.asarray, args))
jstep(*map(jnp.asarray, args))
changed = args[:2] + tuple(a[:2] for a in args[2:])
jstep(*map(jnp.asarray, changed))
assert jax_shapes == [(3, 2), (2, 2)]

vec = tf.TensorSpec([2], tf.float64)
seq = tf.TensorSpec([None], tf.float64)
matrix = tf.TensorSpec([None, 2], tf.float64)

@tf.function(input_signature=[vec, vec, matrix, seq, matrix, seq])
def tstep(w, v, x, y, noise, m):
    with tf.GradientTape() as tape:
        tape.watch(w)
        residual = tf.linalg.matvec(x + noise, w) - y
        value = tf.reduce_sum(m * residual**2) / (2 * tf.reduce_sum(m))
    g = tape.gradient(value, w)
    next_v = beta * v + g
    return value, g, next_v, w - eta * next_v

tf_result = tstep(*map(tf.constant, args))
tstep(*map(tf.constant, changed))
assert tstep.experimental_get_tracing_count() == 1
for result in ((tloss.detach(), tg, tv, tnext), jax_result, tf_result):
    for actual, expected in zip(result, (expected_loss, grad, expected_velocity, expected_weight)):
        np.testing.assert_allclose(np.asarray(actual), expected, atol=1e-12, rtol=1e-12)
```

### Extend parity to AdamW and checkpoint recovery

Adam maintains first and second moments, conventionally $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ and $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$. Bias correction divides by $1-\beta_1^t$ and $1-\beta_2^t$. The placement of $\epsilon$ relative to the square root, weight-decay semantics, clipping order, step numbering and treatment of missing gradients must match before two implementations can be compared. A framework default can differ without either framework having a calculus error.

For decoupled weight decay, the shrinkage of the parameter is separate from including an L2 term in the adaptive gradient. Under SGD these can coincide after matching coefficients; under adaptive preconditioning they generally do not. If the scalar objective above includes $\lambda\lVert w\rVert^2/2$ and an AdamW optimizer also applies decay, the implementation imposes both operations. State whether that is intended.

A checkpoint parity test should run several steps, save all required state, continue to a reference result, restore into fresh objects and replay the same subsequent batches and randomness. Compare parameters, optimizer moments, schedule state and outputs. Comparing a restored forward pass alone does not exercise optimizer recovery. With distributed resharding or a different number of devices, specify whether equivalence means matching global mathematical updates, numerical tolerance, bitwise values or only final quality; these are distinct goals.

### TorchTitan as a composition case study

Read a large training stack from the training-step boundary outward. Identify the token objective and masks, data iterator, parameter initialization, mesh dimensions, parameter/activation layout, optimizer state, checkpoint transaction and profiler boundaries. Then trace one layer's forward, backward and update. A list of enabled parallelisms does not establish that their product equals the device count or that their collectives occur in a compatible order.

For a hypothetical mesh of data parallel 8, tensor parallel 4 and pipeline parallel 2, the world has 64 ranks if those dimensions are independent. Adding context parallelism of two without reducing another dimension creates a 128-rank design; it is not a free flag in the original fleet. Conversely, reusing one physical dimension for two logically different operations requires a precise schedule and layout argument. Trace one parameter shard, one activation slice and one target-token denominator before quoting a memory saving.

Activation checkpointing changes what forward computation is repeated in backward. If dropout or another stochastic operation is recomputed, a randomness policy must reproduce the intended computation or account for the changed estimator. Compiling first and then checkpointing can expose a different partitioning problem from checkpointing a region and then compiling it. Fused optimizers, low-precision paths and distributed checkpoint APIs have version-specific constraints, so use the installed version's documentation and record it with the experiment.

**Exercise 47.P1 (the missing gradient).** A tape returns `None` for a parameter. Is replacing it with zero always valid? **Solution.** No. It may indicate the parameter was read outside the tape, converted to a nondifferentiable type, detached or never used. A true zero derivative is possible, but must be established from the graph and objective. Diagnose connectivity before hiding it.

**Exercise 47.P2 (determinism across devices).** A JAX program splits a seed into one key per rank. The job changes from four ranks to eight. Must each logical example receive the same mask? **Solution.** No. Rank-based stream assignment changed. Deterministic logical-example randomness requires a mapping from stable step/example identifiers to keys, including rules for replication and augmentation. A reproducible four-rank run and an invariant resharded run are different properties.

**Exercise 47.P3 (one matching forward pass).** After checkpoint restoration, logits match exactly but the next optimizer update differs. Name state that may be missing. **Solution.** Adam moments or step count, learning-rate schedule, numerical loss scaler, accumulation count, data position or random state. The model parameters alone identify the forward function at that point, not the future training transition.

**Exercise 47.P4 (two regularizers).** A loss includes an L2 term and AdamW decay is also nonzero. Is the decay term merely a faster implementation of the loss term? **Solution.** Generally no. The L2 gradient is preconditioned along with other gradients; decoupled decay shrinks the parameter separately. Using both changes the algorithm unless that combination was explicitly intended and analyzed.


## Theory in depth: the cost of reverse mode, tracing as staging, and what a compiler does with a program

The earlier sections describe what each framework does. An expert is also expected to say why reverse mode costs a constant multiple of the forward pass and how much memory it needs, how that memory can be traded for recomputation optimally, why JAX can obtain reverse mode from forward mode, what exactly a trace captures and when a compiled function must be recompiled, what AOTAutograd decides when it splits a joint graph into forward and backward, how sharding annotations determine communication, and what an exported program guarantees. This section derives these points and tests them on CPU with PyTorch 2.8 and JAX 0.4.30.

### The cost and memory of reverse mode

Let a scalar function be computed by a straight-line program of elementary operations. Each operation's vector–Jacobian product can be evaluated at a cost bounded by a small constant multiple of the operation itself (for the usual arithmetic and elementary functions, see [Griewank, Cheap Gradient Principle](https://www.zib.de/userpage/groetschel/publications/OptimizationStories.pdf)). Summing over the program, the gradient costs at most a constant multiple of the function, independently of the number of inputs: the *cheap gradient principle*. The price is memory. The backward sweep visits operations in reverse order and needs each operation's inputs (or whatever its VJP uses), so a tape for a chain of $n$ steps holds $O(n)$ intermediate states. For a deep network this is the activation memory of Chapter 40.

Memory can be traded for recomputation. Store only every $k$-th state of a chain of $n$ steps, and during the backward sweep recompute each segment from its stored start before reversing it. Peak memory is about $n/k+k$ states, minimized at $k=\sqrt n$, and the extra cost is one additional forward sweep: Chen et al. (2016, abstract) give this $O(\sqrt n)$ scheme for network training. Allowing recursion does better. Suppose $S$ states can be held at once (the input included) and no step may be evaluated more than $r$ times. Reverse the chain by advancing from the stored start to a position $m$, storing the state there, reversing the tail with $S-1$ free checkpoints, then reversing the head with all $S$ checkpoints again. The head's steps have already been evaluated once, so they have $r-1$ evaluations left, and the tail has $r$. The longest chain that can be reversed, $\beta(S,r)$, therefore satisfies

```math
\beta(S,r)=\beta(S,r-1)+\beta(S-1,r),\qquad \beta(S,0)=\beta(0,r)=1,
```

whose solution is the binomial coefficient $\beta(S,r)=\binom{S+r}{S}$. With $S$ checkpoints the length grows like $r^S/S!$, so a chain of $n$ steps needs only $O(\log n)$ checkpoints for $O(n\log n)$ total work, or a fixed number of checkpoints for a cost growing like $n^{1+1/S}$. Griewank's binomial schedule ([Griewank and Walther, Algorithm 799](https://doi.org/10.1145/347837.347846)) attains the minimal number of extra forward steps, $rn-\binom{S+r}{S+1}$, where $r$ is the smallest integer with $\binom{S+r}{S}\ge n$; the laboratory checks this formula against a dynamic program. Activation checkpointing in frameworks applies the same idea with whole layers as steps, usually with the simple $\sqrt n$-style segmenting, while compilers decide at the level of individual operations which values to save (below).

### Reverse mode as linearize, then transpose

Forward mode propagates a tangent through each operation and produces the Jacobian–vector product $\dot y=J\dot x$, a function that is linear in $\dot x$. The reverse-mode product $\bar x=J^\top\bar y$ is the transpose of that linear map. JAX's design (Frostig et al., 2021; Radul et al., 2022, abstracts) makes this an implementation strategy: differentiate forward to obtain a jaxpr that is linear in the tangent inputs, separate ("unzip") the linear part from the nonlinear primal computation, and transpose the linear part by reversing its operations and replacing each linear primitive by its transpose (a matrix multiplication by multiplication with the transposed matrix, a broadcast by a sum, a slice by a padding). Radul et al. prove that the three steps conserve cost and size and together recover reverse mode. Two practical consequences follow. A primitive needs only a forward-mode rule and, if it is linear, a transposition rule; this is why a `custom_jvp` suffices for reverse mode in JAX as long as the rule is linear in the tangents, while `custom_vjp` is needed when the backward should not be derived from the forward rule (for numerical stability or for non-differentiable operations). And the primal values the linear part depends on are exactly the residuals that must be stored or recomputed, which connects the transposition view to checkpointing.

### Tracing as staging with abstract values

A tracer runs the Python function once with stand-in values and records the array operations it performs. JAX's `jit` substitutes *abstract values* for the dynamic arguments, records the operations into a jaxpr, compiles the jaxpr with XLA and caches the result. The values in a traced function therefore fall into two classes. *Static* values are known at trace time: Python numbers, shapes, dtypes, arguments declared static, and anything computed only from them. *Dynamic* values are tracers whose abstract value is a shape and a dtype. Python code runs on both: arithmetic on tracers is recorded, while a Python `if` on a tracer needs a concrete Boolean and fails with a conversion error, so value-dependent control flow must be written with `jnp.where`, `lax.cond` or `lax.while_loop`. Side effects in Python (printing, appending to a list, reading a global) happen once per trace, not once per call. The cache key of a compiled function is the function identity, the pytree structure of the arguments, the abstract values of the dynamic arguments and the values of the static ones, Changes in those inputs can invalidate reuse. Trace counts and actual backend compilations can differ, especially when compiled artifacts are reused from a persistent cache. This is staging, or partial evaluation: the program is split into a part evaluated now (Python, static values) and a part evaluated later (the compiled graph).

TorchDynamo stages at a different level. It intercepts CPython bytecode, runs it symbolically, records PyTorch operations into an FX graph and records *guards*: predicates on the inputs and on Python state (tensor sizes, dtypes, devices, the values of Python constants and globals that were read) under which the captured graph is equivalent to the Python code. On each call the guards are checked; if any fails, Dynamo recompiles for the new condition, up to a cache limit. Code it cannot capture causes a graph break: the graph so far is compiled, the unsupported code runs in Python, and capture restarts. Shapes are handled by *automatic dynamic shapes*: the first call specializes to concrete sizes, and when a later call fails a guard only because a size changed, Dynamo recompiles with that dimension marked symbolic, so later sizes reuse the graph under symbolic guards. Sizes 0 and 1 are specialized separately ("0/1 specialization"), because broadcasting and contiguity semantics differ for them. A dimension whose size depends on data (the number of nonzeros, say) becomes an *unbacked* symbol, and a branch on it cannot be guarded; in compiled training it causes a graph break, in export it is an error.

The cost model for dynamic inputs follows. Padding variable-length batches to a few bucket sizes trades wasted compute on padding against a bounded number of compilations; marking a dimension dynamic trades compilation count against kernels that cannot specialize on the size. The right choice depends on how much compilation costs relative to the run and on how much padding the bucket boundaries waste (Chapter 46 computes the padding side).

### What AOTAutograd and the partitioner decide

`torch.compile` traces the forward and, through AOTAutograd, the backward ahead of time into one *joint graph*. Before partitioning, the graph is *functionalized*: views and in-place updates are rewritten as pure operations on fresh values, with a final `copy_` into the original input where the program mutated it, so that later passes may reorder and fuse operations without reasoning about aliasing. The joint graph is then cut into a forward graph and a backward graph. Every value that crosses the cut must be saved after the forward pass, so the choice of cut *is* the choice of what to store. The default partition saves whatever the backward reads. The min-cut partitioner allows cheap operations (pointwise and reductions) to be recomputed in the backward and forbids recomputing expensive ones (matrix multiplications); it assigns each candidate tensor a capacity equal to its size and solves a minimum $s$–$`t`$ cut, so that the total size of saved tensors is minimal among the cuts that never recompute a banned operation. Recomputing a chain of pointwise operations in the backward costs little, because the compiler fuses it into the backward kernels that read the saved inputs anyway. This is the operation-level version of checkpointing.

### Placement algebra for sharded programs

PyTorch's DTensor and JAX's sharded arrays describe a global tensor by its placement on each axis of a device mesh: sharded along a tensor dimension (`Shard(d)`, or a named axis in a `PartitionSpec`), replicated, or *partial*, meaning that each device holds a summand and the global value is their sum. Each operation has rules that map input placements to output placements and the communication they require. For a matrix product $C=AB$ on a one-dimensional mesh of $R$ devices: rows of $A$ sharded and $B$ replicated give rows of $C$ sharded with no communication; $A$ replicated and columns of $B$ sharded give columns of $C$ sharded with no communication; the contraction dimension sharded on both operands gives a partial $C$, which becomes replicated by an all-reduce or row-sharded by a reduce-scatter; and rows of $A$ with columns of $B$ sharded is incompatible without first all-gathering one operand. With the ring costs of Chapter 41, an all-reduce moves $2(R-1)/R$ of the output per device and a reduce-scatter half that. GSPMD propagates such placements from a few annotations through the whole graph and inserts the collectives (Xu et al., 2021, abstract); `shard_map` lets the programmer write the per-device program and its collectives explicitly; PartIR composes partitioning tactics separately from the model code, and Alpa searches over inter- and intra-operator parallelism (abstracts). Chapter 42 derives the tensor-parallel layouts that these rules produce.

### Export: what an exported program guarantees

`torch.export` captures a *whole* program into an ATen-level graph with no graph breaks: anything Dynamo would run in Python must instead be captured or the export fails. Its output records the input shapes as symbols with declared ranges and the guards under which the graph is valid, operates on functionalized operations, and carries no Python. A branch on a data-dependent value cannot be guarded and is rejected; the program must express it with `torch.cond`, which stores both branches in the graph. The exported program can then be compiled ahead of time or run by another runtime. [JAX export](https://docs.jax.dev/en/latest/export/export.html) serializes the lowered StableHLO module with metadata, including constraints where symbolic dimensions are used. In both cases the guarantee is semantic equivalence to the traced program for inputs that satisfy the recorded constraints; behaviour outside the declared ranges, and numerical equality across backends and kernel choices, are not guaranteed.

### Laboratory: checkpointing schedules on a real chain

The laboratory reverses a chain of 64 steps $x_{i+1}=\tanh(W_ix_i)$ in dimension 16 with a full tape, with segments of $\sqrt{64}=8$, and with binomial checkpointing for 2 to 9 checkpoints, counting every forward step and the peak number of stored states, and checks every gradient against the full tape. A dynamic program computes the minimal number of extra forward steps for every chain length and checkpoint count, and the closed form above is compared with it.

```python
# Reverse mode under a memory budget: full tape, sqrt(n) segments and binomial checkpointing
# on a real chain x_{i+1} = tanh(W_i x_i), with every forward step counted.
import math, numpy as np
from functools import lru_cache

s47_rng = np.random.default_rng(4700)
s47_n, s47_d = 64, 16
s47_W = [s47_rng.normal(size=(s47_d, s47_d)) / np.sqrt(s47_d) for _ in range(s47_n)]
s47_x0 = s47_rng.normal(size=s47_d)
class s47_Counter:
    def __init__(self): self.forward = 0; self.stored = 0; self.peak = 0
    def step(self, i, x): self.forward += 1; return np.tanh(s47_W[i] @ x)
    def store(self, k=1): self.stored += k; self.peak = max(self.peak, self.stored)
    def free(self, k=1): self.stored -= k
def s47_vjp(i, x, gbar):                     # adjoint of x_{i+1} = tanh(W_i x_i) at x_i (does not count as a forward)
    y = np.tanh(s47_W[i] @ x); return s47_W[i].T @ (gbar * (1 - y * y))
def s47_loss_grad(xn): return 2 * xn                      # loss = ||x_n||^2
def s47_full_tape():
    c = s47_Counter(); xs = [s47_x0]; c.store()
    for i in range(s47_n): xs.append(c.step(i, xs[-1])); c.store()
    g = s47_loss_grad(xs[-1])
    for i in range(s47_n - 1, -1, -1): g = s47_vjp(i, xs[i], g)
    return g, c
def s47_segments(k):
    c = s47_Counter(); bounds = {0: s47_x0}; c.store(); x = s47_x0
    for i in range(s47_n):
        x = c.step(i, x)
        if (i + 1) % k == 0 and i + 1 < s47_n: bounds[i + 1] = x; c.store()
    g = s47_loss_grad(x)
    for start in sorted(bounds, reverse=True):
        end = min(start + k, s47_n); seg = [bounds[start]]
        for i in range(start, end - 1): seg.append(c.step(i, seg[-1])); c.store()   # recompute the segment
        for i in range(end - 1, start - 1, -1): g = s47_vjp(i, seg[i - start], g)
        c.free(len(seg) - 1)
    return g, c
@lru_cache(maxsize=None)
def s47_cost(n, s):
    """Minimal number of forward steps to reverse n steps from a stored start with s free slots."""
    if n == 1: return 0
    if s == 0: return n * (n - 1) // 2
    return min(m + s47_cost(n - m, s - 1) + s47_cost(m, s) for m in range(1, n))
@lru_cache(maxsize=None)
def s47_split(n, s):
    return min(range(1, n), key=lambda m: m + s47_cost(n - m, s - 1) + s47_cost(m, s))
def s47_binomial(slots):
    c = s47_Counter(); c.store(); g = [None]
    def reverse(i, xi, n, s):                                 # adjoint of steps i..i+n-1, x_i in hand
        if n == 1:
            if g[0] is None: g[0] = s47_loss_grad(c.step(i, xi))   # the last step: compute the loss once
            g[0] = s47_vjp(i, xi, g[0]); return
        if s == 0:
            for k in range(n - 1, -1, -1):
                xk = xi
                for j in range(k): xk = c.step(i + j, xk)
                reverse(i + k, xk, 1, 0)
            return
        m = s47_split(n, s); xm = xi
        for j in range(m): xm = c.step(i + j, xm)
        c.store(); reverse(i + m, xm, n - m, s - 1); c.free()
        reverse(i, xi, m, s)
    reverse(0, s47_x0, s47_n, slots)
    return g[0], c
s47_gref, s47_cref = s47_full_tape()
print(f"full tape: {s47_cref.forward} forward steps, peak {s47_cref.peak} stored states")
s47_k = int(math.sqrt(s47_n))
s47_gs, s47_cs = s47_segments(s47_k)
assert np.allclose(s47_gs, s47_gref)
print(f"segments of {s47_k}: {s47_cs.forward} forward steps, peak {s47_cs.peak} stored states")
for s47_slots in (1, 2, 3, 5, 8):
    gb, cb = s47_binomial(s47_slots)
    S = s47_slots + 1                                         # checkpoints including the stored input
    r = next(r for r in range(1, 100) if math.comb(S + r, S) >= s47_n)
    assert np.allclose(gb, s47_gref) and cb.forward == 1 + s47_cost(s47_n, s47_slots) and cb.peak == S
    print(f"binomial, {S} checkpoints: {cb.forward} forward steps ({cb.forward / s47_n:.2f} x n), peak {cb.peak} stored states; "
          f"repetition number r={r}, C(S+r,S) = {math.comb(S + r, S)} >= {s47_n}")
# Griewank's closed form: with S checkpoints, reversing n steps needs r n - C(S+r, S+1) extra forward steps,
# where r is the smallest integer with C(S+r, S) >= n.
for S in range(2, 10):
    for s47_len in range(2, 101):
        r = next(r for r in range(0, 200) if math.comb(S + r, S) >= s47_len)
        assert s47_cost(s47_len, S - 1) == r * s47_len - math.comb(S + r, S + 1), (S, s47_len)
print("dynamic program agrees with r n - C(S+r, S+1) for S = 2..9 checkpoints and n = 2..100")
```

**Measured results.** The full tape used 64 forward steps and held 65 states. Segments of 8 used 120 forward steps and at most 15 states. Binomial checkpointing with 2, 3, 4, 6 and 9 checkpoints used 421, 259, 201, 157 and 127 forward steps (6.58, 4.05, 3.14, 2.45 and 1.98 times $n$) and held exactly that many states, with repetition numbers 10, 6, 4, 3 and 3. Every gradient matched the full tape. The forward-step counts equalled one plus the dynamic program's minimum, and the dynamic program agreed with $rn-\binom{S+r}{S+1}$ for every $S$ from 2 to 9 and every $n$ from 2 to 100. Nine checkpoints cost about the same recomputation as the $\sqrt n$ scheme with fifteen states.

### Laboratory: tracing, guards, partitioning, export and placements

```python
# Tracing and compilation semantics: JAX linearize/transpose, jaxprs, trace-time effects and
# cache keys; torch.compile guards and dynamic shapes; AOTAutograd's saved tensors under two
# partitioners; functionalization; torch.export; and the placement algebra of sharded matmuls.
import logging, warnings, numpy as np, torch, jax, jax.numpy as jnp
from functools import partial
warnings.filterwarnings("ignore")
jax.config.update("jax_enable_x64", True)

# 1. Reverse mode = linearize, then transpose the linear map.
s47b_f = lambda x: jnp.sum(jnp.sin(x) * x ** 2)
s47b_x = jnp.arange(3.0)
_, s47b_lin = jax.linearize(s47b_f, s47b_x)
s47b_vjp = jax.linear_transpose(s47b_lin, s47b_x)(1.0)[0]
assert np.allclose(s47b_vjp, jax.grad(s47b_f)(s47b_x))
print("transpose(linearize(f)) equals grad(f):", np.asarray(s47b_vjp).round(6).tolist())
print("jaxpr of f:", " ".join(str(jax.make_jaxpr(s47b_f)(s47b_x)).split()))

# 2. Python runs at trace time; the cache key is (shapes, dtypes, static values).
s47b_log = []
@jax.jit
def s47b_g(x): s47b_log.append(tuple(x.shape)); return x * 2
for n in (3, 3, 4, 3): s47b_g(jnp.ones(n))
s47b_static = []
@partial(jax.jit, static_argnums=1)
def s47b_h(x, k): s47b_static.append(k); return x ** k
for k in (2, 2, 3, 3, 4): s47b_h(jnp.ones(2), k)
print(f"jit traces for shapes (3,3,4,3): {s47b_log}; static values (2,2,3,3,4) traced: {s47b_static}")
try:
    jax.jit(lambda x: x if x.sum() > 0 else -x)(jnp.ones(2)); s47b_err = "none"
except Exception as e:
    s47b_err = type(e).__name__
print("Python branch on a traced value:", s47b_err, "| jnp.where version:", jax.jit(lambda x: jnp.where(x.sum() > 0, x, -x))(jnp.ones(2)).tolist())

# 3. torch.compile: guards and automatic dynamic shapes, counted with a custom backend.
logging.getLogger("torch").setLevel(logging.ERROR)
s47b_graphs = []
def s47b_backend(gm, example_inputs):
    s47b_graphs.append(tuple(tuple(t.shape) for t in example_inputs if isinstance(t, torch.Tensor))); return gm.forward
for s47b_dyn in (False, None):
    s47b_graphs.clear(); torch._dynamo.reset()
    fc = torch.compile(lambda x: torch.sin(x) * 2 + 1, backend=s47b_backend, dynamic=s47b_dyn)
    for n in (8, 8, 16, 32, 1, 64): fc(torch.ones(n))
    print(f"torch.compile dynamic={s47b_dyn}: {len(s47b_graphs)} compilations for sizes 8,8,16,32,1,64 -> {s47b_graphs}")
torch._dynamo.reset()

# 4. AOTAutograd: which forward values are saved for backward, default vs min-cut partitioner.
from functorch.compile import aot_function, min_cut_rematerialization_partition, default_partition
def s47b_chain(x, w):
    y = x @ w
    z = torch.nn.functional.gelu(y); a = torch.sin(z); b = torch.cos(a) * z; c = torch.exp(-b * b) + a
    return (c * y).sum()
s47b_xc = torch.randn(256, 128, requires_grad=True); s47b_wc = torch.randn(128, 128, requires_grad=True)
s47b_ref = torch.autograd.grad(s47b_chain(s47b_xc, s47b_wc), (s47b_xc, s47b_wc))
for s47b_name, s47b_part in (("default", default_partition), ("min-cut", min_cut_rematerialization_partition)):
    saved = []
    def fw(gm, ins):
        outs = [nd for nd in gm.graph.nodes if nd.op == "output"][0].args[0]
        saved.extend((str(o), o.meta["val"].numel()) for o in outs[1:]); return gm
    gfn = aot_function(s47b_chain, fw_compiler=fw, bw_compiler=lambda gm, ins: gm, partition_fn=s47b_part)
    grads = torch.autograd.grad(gfn(s47b_xc, s47b_wc), (s47b_xc, s47b_wc))
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(grads, s47b_ref))
    print(f"{s47b_name:8s} partition saves {len(saved)} tensors, {sum(n for _, n in saved):,} elements: {[s for s, _ in saved]}")

# 5. Functionalization: views and in-place updates become pure ops plus a final copy_.
from torch.fx.experimental.proxy_tensor import make_fx
def s47b_mut(x):
    y = x.view(-1); y.add_(1); return x * 2
s47b_ops = lambda gm: [str(nd.target).split(".")[-2] for nd in gm.graph.nodes if nd.op == "call_function"]
print("traced with mutation:", s47b_ops(make_fx(s47b_mut)(torch.zeros(2, 3))),
      "| functionalized:", s47b_ops(make_fx(torch.func.functionalize(s47b_mut))(torch.zeros(2, 3))))

# 6. torch.export: a symbolic batch dimension, a refused data-dependent branch, and torch.cond.
from torch.export import export, Dim
class s47b_M(torch.nn.Module):
    def forward(self, x): return torch.relu(x @ torch.ones(4, 4))
s47b_ep = export(s47b_M(), (torch.randn(3, 4),), dynamic_shapes={"x": {0: Dim("batch", min=1, max=1024)}})
class s47b_B(torch.nn.Module):
    def forward(self, x):
        return x + 1 if x.sum() > 0 else x - 1
logging.disable(logging.CRITICAL)
try:
    export(s47b_B(), (torch.randn(3),)); s47b_exp = "exported"
except Exception as e:
    s47b_exp = type(e).__name__
logging.disable(logging.NOTSET)
class s47b_C(torch.nn.Module):
    def forward(self, x): return torch.cond(x.sum() > 0, lambda x: x + 1, lambda x: x - 1, (x,))
s47b_ec = export(s47b_C(), (torch.randn(3),))
s47b_t = torch.tensor([-2.0, 0.5, 0.1])
assert torch.equal(s47b_ec.module()(s47b_t), s47b_t - 1) and torch.equal(s47b_ec.module()(-s47b_t), -s47b_t + 1)
print("export range constraints:", {str(k): str(v) for k, v in s47b_ep.range_constraints.items()},
      "| data-dependent Python branch:", s47b_exp, "| torch.cond exports and runs both branches correctly")

# 7. Placement algebra for C = A B on a 1-D mesh of 4 ranks, simulated with NumPy shards.
s47b_rng = np.random.default_rng(4710); s47b_R = 4
s47b_A = s47b_rng.normal(size=(8, 12)); s47b_Bm = s47b_rng.normal(size=(12, 16)); s47b_C = s47b_A @ s47b_Bm
def s47b_shard(M, dim): return np.split(M, s47b_R, axis=dim)
rule1 = [a @ s47b_Bm for a in s47b_shard(s47b_A, 0)]                       # Shard(0) x Replicate -> Shard(0)
rule2 = [s47b_A @ b for b in s47b_shard(s47b_Bm, 1)]                        # Replicate x Shard(1) -> Shard(1)
rule3 = [a @ b for a, b in zip(s47b_shard(s47b_A, 1), s47b_shard(s47b_Bm, 0))]   # Shard(1) x Shard(0) -> Partial
assert np.allclose(np.concatenate(rule1, 0), s47b_C) and np.allclose(np.concatenate(rule2, 1), s47b_C)
assert np.allclose(sum(rule3), s47b_C) and not np.allclose(rule3[0], s47b_C)
s47b_rs = np.split(sum(rule3), s47b_R, axis=0)                             # reduce-scatter Partial -> Shard(0)
rule4 = [a @ np.concatenate(s47b_shard(s47b_Bm, 1), 1) for a in s47b_shard(s47b_A, 0)]   # Shard(0) x Shard(1): all-gather B
assert np.allclose(np.concatenate(s47b_rs, 0), s47b_C) and np.allclose(np.concatenate(rule4, 0), s47b_C)
s47b_out = s47b_C.size; s47b_bsz = s47b_Bm.size
print(f"placements verified; per-rank communication: Shard(0)xReplicate 0, ReplicatexShard(1) 0, "
      f"Shard(1)xShard(0) -> Partial: all-reduce {2 * (s47b_R - 1) / s47b_R * s47b_out:.0f} or reduce-scatter {(s47b_R - 1) / s47b_R * s47b_out:.0f} elements, "
      f"Shard(0)xShard(1): all-gather of B {(s47b_R - 1) / s47b_R * s47b_bsz:.0f} elements")
```

**Measured results.** Transposing JAX's linearization of $f(x)=\sum\sin(x)x^2$ gave the same gradient as `jax.grad`, $(0, 2.223244, 1.972602)$, and the jaxpr of $f$ contained four primitives (`sin`, `integer_pow`, `mul`, `reduce_sum`). A jitted function called with shapes 3, 3, 4, 3 was traced twice, once per shape, and a function with a static argument called with values 2, 2, 3, 3, 4 was traced three times; a Python branch on a traced value raised `TracerBoolConversionError`, while the `jnp.where` version compiled. With a counting backend, `torch.compile` with `dynamic=False` compiled five graphs for sizes 8, 8, 16, 32, 1, 64 (one per new size), and with automatic dynamic shapes three: one static graph for size 8, one symbolic graph created when size 16 failed the guard and reused for 32 and 64, and one for size 1. For the chain $\mathrm{sum}(c\odot y)$ built from a matrix product and five pointwise operations, the default partition saved 10 tensors with 311,296 elements and the min-cut partition 4 tensors with 114,688 elements (the matrix product, one pointwise result and two transposed views), with gradients identical to eager autograd. Tracing a function that writes through a view gave the operations `view`, `add_`, `mul`; functionalizing it gave `view`, `add`, `view`, `view`, `mul`, `copy_`. Exporting a model with a symbolic batch dimension recorded the range $[1, 1024]$; exporting a Python branch on `x.sum()` failed with `GuardOnDataDependentSymNode`, and the `torch.cond` version exported and computed both branches correctly. The simulated placements reproduced $C$ in all four cases, with per-device communication of zero, zero, 192 elements for the all-reduce of the partial result (or 96 for a reduce-scatter) and 144 elements for all-gathering $B$.

### Research state, 2024–2026

The PyTorch 2 compiler stack (Dynamo, AOTAutograd, Inductor; [Ansel et al., ASPLOS 2024](https://pytorch.org/assets/pytorch2-2.pdf)) made graph capture the default path to performance in PyTorch, and much of 2024–2026 work builds on it: FlexAttention expresses attention variants (ALiBi, document masks, paged attention) as small score-modification and mask functions that the compiler turns into fused kernels (Dong et al., 2024, abstract); TorchTitan composes FSDP2, tensor, pipeline and context parallelism with compilation and Float8 for pretraining (Liang et al., 2024); and libraries of hand-fused Triton kernels such as Liger target the operations compilers still handle poorly. On the JAX side, sharding has moved toward explicit, composable partitioning (GSPMD, `shard_map`, PartIR). The theory of differentiation as linearization and transposition is settled; open problems lie in compiling programs with data-dependent shapes without recompilation, in choosing what to rematerialize jointly with parallel layout and memory limits, and in guaranteeing numerical equivalence between eager, compiled and exported versions of the same model.

## Implementation laboratory

```python
import numpy as np, torch, torch.nn.functional as F, math, os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import jax, jax.numpy as jnp, tensorflow as tf
tf.config.set_visible_devices([], "GPU")      # CPU is enough for equivalence checks (and avoids a CUDA toolkit dependency)
jax.config.update("jax_enable_x64", True); torch.manual_seed(0); rng = np.random.default_rng(0)

# 1. Strides and views.
a = torch.arange(12.).view(3, 4); t = a.T
print("strides", a.stride(), t.stride(), "| shares storage:", t.untyped_storage().data_ptr() == a.untyped_storage().data_ptr(),
      "| contiguous:", t.is_contiguous())
try: t.view(12)
except RuntimeError: print("t.view(12) fails (non-contiguous); t.reshape(12) copies:", t.reshape(12)[:4].tolist())
t[0, 1] = 100.; print("write through the view changed the base:", a[1, 0].item())

# 2. The same primitives in three frameworks: cross-entropy, layer norm, AdamW, and segment-sum message passing.
B, C, D = 8, 5, 6
z_np, y_np = rng.normal(size=(B, C)) * 4, rng.integers(0, C, B)
x_np, g_np, b_np = rng.normal(size=(B, D)), rng.normal(size=D), rng.normal(size=D)
def ce_torch(z, y): return (torch.logsumexp(z, 1) - z.gather(1, y[:, None])[:, 0]).mean()
def ce_jax(z, y): return (jax.nn.logsumexp(z, 1) - jnp.take_along_axis(z, y[:, None], 1)[:, 0]).mean()
def ce_tf(z, y): return tf.reduce_mean(tf.reduce_logsumexp(z, 1) - tf.gather(z, y, batch_dims=1))
def ln_torch(x, g, b, eps=1e-5): m = x.mean(-1, keepdim=True); v = ((x - m) ** 2).mean(-1, keepdim=True); return (x - m) / torch.sqrt(v + eps) * g + b
def ln_jax(x, g, b, eps=1e-5): m = x.mean(-1, keepdims=True); v = ((x - m) ** 2).mean(-1, keepdims=True); return (x - m) / jnp.sqrt(v + eps) * g + b
def ln_tf(x, g, b, eps=1e-5): m = tf.reduce_mean(x, -1, keepdims=True); v = tf.reduce_mean((x - m) ** 2, -1, keepdims=True); return (x - m) / tf.sqrt(v + eps) * g + b
zt = torch.tensor(z_np, requires_grad=True); lt = ce_torch(zt, torch.tensor(y_np)); lt.backward()
lj, gj = jax.value_and_grad(ce_jax)(jnp.array(z_np), jnp.array(y_np))
ztf = tf.Variable(z_np)
with tf.GradientTape() as tape: ltf = ce_tf(ztf, tf.constant(y_np))
gtf = tape.gradient(ltf, ztf)
ref_grad = (np.exp(z_np) / np.exp(z_np).sum(1, keepdims=True) - np.eye(C)[y_np]) / B
print(f"cross-entropy: torch {lt.item():.12f} jax {float(lj):.12f} tf {float(ltf):.12f}; max grad error vs softmax-onehot: "
      f"{max(np.abs(zt.grad.numpy() - ref_grad).max(), np.abs(np.array(gj) - ref_grad).max(), np.abs(gtf.numpy() - ref_grad).max()):.1e}")
w = rng.normal(size=(D,))
xt = torch.tensor(x_np, requires_grad=True); (ln_torch(xt, torch.tensor(g_np), torch.tensor(b_np)) @ torch.tensor(w)).sum().backward()
gj = jax.grad(lambda x: (ln_jax(x, g_np, b_np) @ w).sum())(jnp.array(x_np))
xtf = tf.Variable(x_np)
with tf.GradientTape() as tape: s = tf.reduce_sum(tf.linalg.matvec(ln_tf(xtf, g_np, b_np), w))
print("layer-norm input gradient max difference torch-jax", np.abs(xt.grad.numpy() - np.array(gj)).max(),
      "torch-tf", np.abs(xt.grad.numpy() - tape.gradient(s, xtf).numpy()).max())
def adamw_np(p, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.1):
    m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
    return p - lr * ((m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps) + wd * p), m, v
p0, grads = rng.normal(size=10), [rng.normal(size=10) for _ in range(3)]
pt = torch.tensor(p0, requires_grad=True); opt = torch.optim.AdamW([pt], lr=1e-3, weight_decay=0.1)
p, m, v = p0.copy(), np.zeros(10), np.zeros(10)
for t_, g in enumerate(grads, 1):
    pt.grad = torch.tensor(g); opt.step(); p, m, v = adamw_np(p, g, m, v, t_)
print("AdamW: max |torch - from-primitives| after 3 steps:", np.abs(pt.detach().numpy() - p).max(),
      "(torch multiplies p by 1 - lr*wd, then applies the Adam step: algebraically the same update)")
n_nodes, src, dst = 5, np.array([0, 1, 2, 3, 4, 0]), np.array([1, 2, 3, 4, 0, 2])
feat = rng.normal(size=(n_nodes, 3))
agg_t = torch.zeros(n_nodes, 3, dtype=torch.float64).index_add_(0, torch.tensor(dst), torch.tensor(feat[src]))
agg_j = jax.ops.segment_sum(jnp.array(feat[src]), jnp.array(dst), num_segments=n_nodes)
agg_tf = tf.math.unsorted_segment_sum(feat[src], dst, n_nodes)
print("segment-sum aggregation agrees:", np.allclose(agg_t.numpy(), np.array(agg_j)) and np.allclose(agg_t.numpy(), agg_tf.numpy()))

# 3. Custom autograd function with a stable backward, checked by gradcheck.
class LogSumExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        m = x.max(-1, keepdim=True).values; out = m[..., 0] + (x - m).exp().sum(-1).log()
        ctx.save_for_backward(x, out); return out
    @staticmethod
    def backward(ctx, g):
        x, out = ctx.saved_tensors; return g[..., None] * (x - out[..., None]).exp()   # softmax(x) * g
print("gradcheck custom logsumexp:", torch.autograd.gradcheck(LogSumExp.apply, (torch.randn(4, 7, dtype=torch.float64, requires_grad=True),)))

# 4. Per-sample gradients with torch.func.
from torch.func import functional_call, grad, vmap
model = torch.nn.Linear(D, C).double(); params = {k: v.detach() for k, v in model.named_parameters()}
def loss_one(prm, x, y): return F.cross_entropy(functional_call(model, prm, (x[None],)), y[None])
ps = vmap(grad(loss_one), in_dims=(None, 0, 0))(params, torch.tensor(x_np), torch.tensor(y_np))
loop = torch.stack([torch.autograd.grad(F.cross_entropy(model(torch.tensor(x_np[i:i + 1])), torch.tensor(y_np[i:i + 1])), model.weight)[0] for i in range(B)])
print("per-sample gradients vmap vs loop:", (ps["weight"] - loop).abs().max().item())

# 5. Graph breaks under torch.compile.
import torch._dynamo as dynamo
def f(x):
    y = torch.sin(x) * 2
    if y.sum() > 0: y = y + 1                 # data-dependent Python branch -> graph break
    return torch.cos(y)
exp = dynamo.explain(f)(torch.randn(16))
print("torch.compile graphs:", exp.graph_count, "graph breaks:", exp.graph_break_count)

# 6. JAX recompilation: a new shape (or a changing static argument) recompiles.
traces = []
@jax.jit
def g(x): traces.append(x.shape); return jnp.tanh(x).sum()
for n in (8, 8, 16, 8, 32): g(jnp.ones(n))
print("jit traced for shapes:", traces, "(5 calls, 3 compilations)")

# 7. Parallel associative scan for h_t = a_t h_{t-1} + b_t.
T = 1000; a_ = rng.uniform(0.5, 1.0, T); b_ = rng.normal(size=T)
def combine(e1, e2): a1, b1 = e1; a2, b2 = e2; return a2 * a1, a2 * b1 + b2
A_, Bv = jax.lax.associative_scan(combine, (jnp.array(a_), jnp.array(b_)))
h, seq = 0.0, []
for t_ in range(T): h = a_[t_] * h + b_[t_]; seq.append(h)
print("associative scan vs sequential recurrence:", np.abs(np.array(Bv) - np.array(seq)).max())
```

**Measured results.** The run used PyTorch 2.8, JAX 0.4.30 (CPU), and TensorFlow 2.20 (CPU), all in float64. The transpose had strides $(1,4)$, shared storage with its base, and could not be viewed as a flat vector. `reshape` copied, and a write through the view changed the base. The three cross-entropy implementations gave identical losses to 12 decimals, and their gradients matched $\mathrm{softmax}(z)-\mathrm{onehot}(y)$, divided by the batch size, to $4\times10^{-17}$. Layer-norm input gradients agreed across frameworks to $2.2\times10^{-16}$. PyTorch's AdamW agreed with the from-primitives implementation to $1.1\times10^{-16}$ after three steps. Decoupled decay applied as $p\leftarrow p(1-\eta\lambda)$ before the Adam step is algebraically the same as subtracting $\eta\lambda p$ alongside it, since both use the pre-update $p$. Segment-sum aggregation agreed across all three frameworks. The custom log-sum-exp passed `gradcheck`. Per-sample gradients from `vmap(grad(...))` matched a Python loop to $2.2\times10^{-16}$. `torch._dynamo.explain` reported 2 graphs and 1 graph break for the function with a data-dependent branch. The jitted JAX function was traced three times in five calls, once per new shape. The associative scan matched the sequential recurrence to $9\times10^{-16}$.

## Interview questions with model answers

**"What is a view, and why does `x.T.view(-1)` fail?"** A view shares storage with different shape and strides. The transpose's strides are not compatible with a flat contiguous view, so `view` refuses. `reshape` copies, or `.contiguous()` first.

**"How does PyTorch autograd know what to save?"** Each operation's backward formula specifies the tensors it needs. They are saved on the `grad_fn` node during the forward pass, and version counters detect illegal in-place modification.

**"Why does my jitted JAX function run slowly?"** It is probably recompiling. New shapes, changing static arguments, or changing pytree structures each trigger compilation. Also check for host transfers and for Python loops that should be `lax.scan`.

**"What is a graph break, and how do you find them?"** It is a point where TorchDynamo cannot capture an operation (data-dependent control flow, `.item()`, unsupported calls). It splits the graph and runs that code eagerly. Find breaks with `torch._dynamo.explain` or `TORCH_LOGS=graph_breaks`, and enforce their absence with `fullgraph=True`.

**"How would you compute per-example gradients efficiently?"** Use `vmap(grad(loss))` from `torch.func`, or `jax.vmap(jax.grad(loss))` in JAX, which vectorize the backward pass over the batch, instead of a Python loop.

**"Why does JAX use explicit random keys?"** Explicit keys make functions pure, so results are reproducible and independent of execution order, parallelism, and compilation. Splitting gives statistically independent streams deterministically.

**"You ported a model from TensorFlow to PyTorch and results differ. What do you check?"** Check initialization, epsilons, weight-decay and Adam conventions, BatchNorm momentum, padding and layout, dropout, precision defaults, and data preprocessing. Then load identical weights and compare layer by layer.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Live coding rounds for ML roles often include reading or debugging PyTorch code; the questions below collect the bugs that interviewers like because they produce no error message.

**Q1 (debugging). "This regression loss trains, but badly: `loss = F.mse_loss(model(x), y)` where the model outputs shape `(N, 1)` and `y` has shape `(N,)`. What is wrong?"** Broadcasting. Subtracting a tensor of shape $(N,)$ from one of shape $(N,1)$ produces an $(N,N)$ matrix of all pairwise differences, so the loss averages $(\hat y_i-y_j)^2$ over all pairs and its minimizer predicts the mean of $y$ for every input. PyTorch emits a warning for `mse_loss` with mismatched shapes, which is easy to miss, and custom losses written with arithmetic operators get no warning at all. The fix is to make shapes match explicitly (`model(x).squeeze(-1)` or `y.unsqueeze(-1)`) and to assert shapes in the training code. The same bug class appears in masks of shape $(B,S)$ broadcast against scores of shape $(B,h,S,S)$ along the wrong axis (Chapter 16, Q3) and in per-example weights. The laboratory shows that the broadcast loss is minimized by a constant predictor.

**Q2 (debugging). "Memory grows every iteration in this evaluation loop: `total += loss` inside a loop over batches. Why?"** If `loss` requires gradient, `total += loss` creates a new tensor that depends on `loss`, and the autograd graph of every batch is kept alive through the chain of additions, with all the activations it saved, until `total` is freed. Use `total += loss.item()` (which also synchronizes with the GPU, so do it sparingly in training) or `loss.detach()`, and wrap evaluation in `torch.no_grad()` or `torch.inference_mode()` so that no graph is built at all. Note that `model.eval()` does not disable gradient tracking; it only switches layers such as dropout and batch normalization to evaluation behaviour, so both `eval()` and a no-grad context are needed. `inference_mode` is stricter and faster than `no_grad`, but tensors created under it cannot later be used in autograd.

**Q3 (debugging). "With four data-loader workers, your random augmentations look identical across workers. Why?"** Each worker process is forked from the main process and inherits the state of any random generators that the dataset uses. PyTorch seeds its own generator and Python's `random` differently in each worker, but older PyTorch versions did not reseed NumPy's global generator, so code that called `np.random` in `__getitem__` produced the same sequence in every worker, duplicating "random" crops and flips. This was a widespread bug in public code before PyTorch 1.9 changed the default seeding. The robust practice is to use a `worker_init_fn` that seeds every generator from `torch.initial_seed()`, or to use `torch` random functions or a per-worker NumPy `Generator` in the dataset. Seeding must also differ across epochs and, in distributed training, across ranks, while remaining reproducible from a base seed.

**Q4 (math). "Write a custom autograd function for $y=\mathrm{softplus}(x)$ with a numerically stable backward, and check it."** The forward is $\log(1+e^x)$, computed stably as $\max(x,0)+\mathrm{log1p}(e^{-\vert x\vert})$ (Chapter 6, Q3). Its derivative is $\sigma(x)$, computed stably by `torch.sigmoid`. In PyTorch, subclass `torch.autograd.Function`, compute the output in `forward`, save the input with `ctx.save_for_backward`, and return `grad_output * torch.sigmoid(x)` in `backward`. Verify with `torch.autograd.gradcheck` on double-precision inputs, including large positive and negative values, where a naive implementation overflows or loses precision. Saving the output instead of the input would also work here, using $\sigma(x)=-\mathrm{expm1}(-y)$. The algebraically equal expression $1-e^{-y}$ suffers cancellation for tiny $y$: at $x=-50$ it rounds to zero in float64 although the derivative is about $1.93\times10^{-22}$. Relative-error checks at negative inputs catch this; an absolute tolerance alone can miss it. This illustrates a general memory trade-off in custom functions: save whichever tensors make the backward cheap and stable, and nothing else.

**Q5 (debugging). "Your jitted JAX training step is fast for the first batches and then very slow for some. Why?"** `jax.jit` traces and compiles the function for each new combination of input shapes and dtypes, and for each new value of arguments marked static. If batch shapes vary, for example the last batch of an epoch is smaller or sequences are not padded to a fixed set of lengths, every new shape triggers a recompilation that can take seconds. Python control flow that depends on values (not shapes) is evaluated during tracing and fixed into the compiled function, or raises an error if the value is traced. Remedies are padding to a small set of bucket sizes, dropping or padding the last batch, marking only genuinely static configuration as static, using `jax.lax` control-flow primitives for value-dependent branches, and logging compilations (`jax.config.update("jax_log_compiles", True)`). The same issues arise with `torch.compile` as recompilations and graph breaks (the short questions above).

**Q6 (debugging). "After fine-tuning, the model's accuracy is lower than before, but the training loss decreased. The model contains BatchNorm layers and you trained with batch size 4. What happened?"** Batch statistics from four examples are very noisy, so training-mode normalization adds noise and the running averages are updated with poor estimates; at evaluation time the running statistics, now drifted away from the pre-trained ones, do not match the features. The training loss can fall because the model adapts to the noisy batch statistics while evaluation-mode behaviour degrades (Chapter 13, Q4). Fixes are to freeze BatchNorm layers during fine-tuning (keep them in eval mode and do not update their parameters, which requires setting the modules' mode after calling `model.train()`), to use larger batches or gradient accumulation (which does not help batch statistics, Chapter 40, Q7), or to replace BatchNorm with GroupNorm. Checking evaluation-mode accuracy periodically during fine-tuning detects the problem early.


**Q7 (math). "You have memory for only a handful of activations in a 64-layer chain. How much recomputation does backpropagation need, and what schedule achieves it?"** With $S$ states held at once and each step evaluated at most $r$ times, the longest chain that can be reversed satisfies $\beta(S,r)=\beta(S,r-1)+\beta(S-1,r)$, so $\beta(S,r)=\binom{S+r}{S}$: place a checkpoint, reverse the tail with one checkpoint fewer, then reverse the head with one evaluation fewer. The minimal number of extra forward steps is $rn-\binom{S+r}{S+1}$ with $r$ the smallest integer such that $\binom{S+r}{S}\ge n$ (Griewank's revolve). For $n=64$ the laboratory's executed schedules used 421, 259, 201, 157 and 127 forward steps with 2, 3, 4, 6 and 9 checkpoints, against 64 for a full tape with 65 states and 120 for $\sqrt n$ segments with 15 states. The cost grows logarithmically in the number of checkpoints needed, so a few more checkpoints buy a large reduction in recomputation.

**Q8 (depth). "Why did `torch.compile` compile three times for six calls, and how do you control it?"** Dynamo specializes a captured graph to the properties it observed and protects it with guards. With automatic dynamic shapes, the first call (size 8) produced a static graph; size 16 failed the size guard, so Dynamo recompiled with the dimension symbolic, and sizes 32 and 64 reused that graph; size 1 compiled separately because sizes 0 and 1 are specialized, broadcasting behaving differently for them. With `dynamic=False` every new size compiled, five graphs for the same six calls. Control it by marking dimensions dynamic up front, by padding to a few buckets when kernels benefit from static sizes, by avoiding Python values that change every step (pass them as tensors), and by logging recompilations to find which guard failed.

**Q9 (depth). "What does AOTAutograd's min-cut partitioner minimize, and why is recomputing in the backward cheap?"** The joint forward–backward graph must be cut into two graphs; whatever crosses the cut is saved between them. The partitioner chooses the cut of minimum total size subject to never recomputing expensive operations such as matrix multiplications, by an $s$–$`t`$ minimum cut with tensor sizes as capacities. For a matrix product followed by five pointwise operations, the laboratory's default partition saved 10 tensors (311,296 elements) and the min-cut partition 4 (114,688 elements). Recomputation is cheap because the recomputed pointwise chain is fused into backward kernels that read the saved inputs anyway, so it adds arithmetic but almost no memory traffic.

```python
# Checks for the interview answers of this section.
import torch, torch.nn.functional as F, warnings
torch.manual_seed(0)

# Q1: the broadcast MSE is minimized by predicting the mean for every input.
x = torch.randn(256, 1); y = 3 * x[:, 0] + 0.1 * torch.randn(256)
for broadcast in (True, False):
    w = torch.zeros(1, 1, requires_grad=True); b = torch.zeros(1, requires_grad=True); opt = torch.optim.SGD([w, b], lr=0.1)
    for _ in range(500):
        opt.zero_grad(); pred = x @ w + b
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); loss = F.mse_loss(pred, y) if broadcast else F.mse_loss(pred.squeeze(-1), y)
        loss.backward(); opt.step()
    print(f"Q1 broadcast={broadcast}: learned slope {w.item():.3f}, intercept {b.item():.3f} (true slope 3, mean of y {y.mean().item():.3f})")

# Q2: accumulating a loss tensor keeps the graph alive.
model = torch.nn.Linear(10, 1); total = 0
for _ in range(3): total = total + model(torch.randn(4, 10)).pow(2).mean()
print("Q2 accumulated total still has a graph:", total.grad_fn is not None, "; with .item() it is a float:", type(sum(model(torch.randn(4, 10)).pow(2).mean().item() for _ in range(3))).__name__)
with torch.no_grad(): out_ng = model(torch.randn(4, 10))
out_eval = model.eval()(torch.randn(4, 10))
print("Q2 requires_grad of output under no_grad:", out_ng.requires_grad, "; with model.eval() alone:", out_eval.requires_grad)

# Q3: forked workers sharing a NumPy global generator produce identical streams (simulated by copying the state).
import numpy as np
np.random.seed(123); state = np.random.get_state(); streams = []
for worker in range(4):
    np.random.set_state(state); streams.append(np.random.randint(0, 1000, 3).tolist())
print("Q3 'random' crops per worker without reseeding:", streams)
streams = [np.random.default_rng(1000 + worker).integers(0, 1000, 3).tolist() for worker in range(4)]
print("Q3 with per-worker generators:", streams)

# Q4: custom softplus with a stable forward and backward passes gradcheck at extreme values.
class Softplus(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x); return torch.clamp(x, min=0) + torch.log1p(torch.exp(-x.abs()))
    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors; return g * torch.sigmoid(x)
xs = torch.tensor([-50.0, -3.0, 0.0, 2.0, 50.0], dtype=torch.float64, requires_grad=True)
print("Q4 gradcheck:", torch.autograd.gradcheck(Softplus.apply, (xs,)), " forward at 1000 (naive log(1+e^x) overflows):", Softplus.apply(torch.tensor([1000.0])).item())
```

### A relative-error check for an output-based backward

```python
import math
for p47_negative in [-50., -20., -5., 0., 5.]:
    p47_output = max(p47_negative, 0) + math.log1p(math.exp(-abs(p47_negative)))
    p47_derivative = -math.expm1(-p47_output)
    p47_reference = (1/(1+math.exp(-p47_negative)) if p47_negative >= 0 else
                     math.exp(p47_negative)/(1+math.exp(p47_negative)))
    assert math.isclose(p47_derivative, p47_reference, rel_tol=1e-14, abs_tol=0.)
p47_tiny_output = math.log1p(math.exp(-50.))
assert 1-math.exp(-p47_tiny_output) == 0.
assert -math.expm1(-p47_tiny_output) > 0.
print('Output-based softplus backward retains tiny nonzero derivatives')
```

## Exercises

**Exercise 47.1.** A contiguous tensor has shape $(2,3,4)$. Give its strides, and the strides after `permute(2,0,1)`.

*Solution.* The strides are $(12,4,1)$. After the permutation they are $(1,12,4)$, which is not contiguous.

**Exercise 47.2.** Show that the combine operation for affine recurrences is associative.

*Solution.* $((a_1,b_1)\circ(a_2,b_2))\circ(a_3,b_3)=(a_3a_2a_1,\ a_3(a_2b_1+b_2)+b_3)$, and $(a_1,b_1)\circ((a_2,b_2)\circ(a_3,b_3))=(a_3a_2a_1,\ a_3a_2b_1+a_3b_2+b_3)$. These are equal. The combine is composition of the affine maps $h\mapsto ah+b$, and function composition is associative.

**Exercise 47.3.** Why can two calls to a jitted function with the same argument shapes show only one Python `print(x)`? How can you print both runtime values?

*Solution.* The function body runs only during tracing, where `x` is an abstract tracer, so the print shows a tracer when Python stages the function. A subsequent call can reuse the staged program without running that print statement. `jax.debug.print` inserts a print operation into the compiled program.

**Exercise 47.4.** Write the VJP rule for $y=\mathrm{logsumexp}(x)$.

*Solution.* $\bar x=\bar y\cdot\mathrm{softmax}(x)=\bar y\thinspace e^{x-y}$, which is the form used in the custom function above, computed stably from the saved output.


**Exercise 47.5.** Show that $\beta(S,r)=\binom{S+r}{S}$ solves $\beta(S,r)=\beta(S,r-1)+\beta(S-1,r)$ with $\beta(S,0)=\beta(0,r)=1$.

*Solution.* The boundary values hold since $\binom{S}{S}=\binom{r}{0}=1$, and Pascal's rule gives $\binom{S+r}{S}=\binom{S+r-1}{S}+\binom{S+r-1}{S-1}$, which is the recurrence.

**Exercise 47.6.** On a mesh of $R$ devices, $A$ is sharded along its contraction dimension and so is $B$. What is the placement of $C=AB$, and what does it cost to make $C$ row-sharded?

*Solution.* Each device computes $A_{:,k}B_{k,:}$ over its slice of the contraction, so $C$ is partial (a sum over devices). A reduce-scatter along rows makes it row-sharded, moving $(R-1)/R$ of $C$'s size per device under the ring model; an all-reduce, which makes it replicated, moves twice that.

**Exercise 47.7.** A jitted JAX function takes a learning rate declared static and called with a new value every step. What happens, and how do you fix it?

*Solution.* Static values are part of the cache key, so every step traces and compiles a new program. Pass the learning rate as a traced array (an ordinary argument), so that one compiled program serves all values.

**Exercise 47.8.** You port a training step and its first PyTorch and JAX calls take 80 ms and 400 ms. A second measurement reports 8 ms for PyTorch and 0.3 ms for JAX. What would let you decide which device program has lower steady-state latency?

*Solution.* Use the same input shapes, device, parameter values, precision and loss reduction. Check that the gradient and one parameter update agree. Decide whether input transfers belong in the metric, then put them on the same side of both timing boundaries. Warm each program for the shapes it will see. Synchronize before starting a measurement and wait for the output update before stopping it, for example by calling `jax.block_until_ready` on the JAX result or synchronizing CUDA on the PyTorch device. The host can enqueue work and return before the device has finished, so 0.3 ms could describe dispatch. Report first-call and warmed latency separately. If shapes vary in production, also measure how often they trigger a new trace or compile.

## Fundamentals and follow-up

### Transformations and compiled shapes

**Fundamentals.** A compiled function is specialized to an input shape $(8,128)$. Which dimension changes if the batch becomes 16?

**Follow-up.** Training uses batch size 8 and the final batch often has fewer examples. Propose a fixed-shape strategy that preserves the average supervised loss and explain when it may change behavior.

### Worked solutions

**Fundamentals.** The first dimension changes from 8 to 16. The feature dimension stays 128.

**Follow-up.** Pad the final batch to eight, give padding zero loss weight, sum genuine losses and divide by the number of genuine examples. This preserves the per-example mean when each example's computation is independent of padding. Batch-dependent layers or cross-example attention also need masks or statistics that exclude the padding.

## Further reading

For the theory sections: Griewank and Walther, *Evaluating Derivatives* (2nd edition, 2008), and Griewank, "Achieving logarithmic growth of temporal and spatial complexity in reverse automatic differentiation" (1992); Chen et al., "Training deep nets with sublinear memory cost" ([arXiv:1604.06174](https://arxiv.org/abs/1604.06174)); Radul et al., "You only linearize once" ([2204.10923](https://arxiv.org/abs/2204.10923)); Frostig et al., "Decomposing reverse-mode automatic differentiation" ([2105.09469](https://arxiv.org/abs/2105.09469)); Alabed et al., "PartIR" ([2401.11202](https://arxiv.org/abs/2401.11202)); Zheng et al., "Alpa" ([2201.12023](https://arxiv.org/abs/2201.12023)); Suhan et al., "LazyTensor" ([2102.13267](https://arxiv.org/abs/2102.13267)); Dong et al., "Flex Attention" ([2412.05496](https://arxiv.org/abs/2412.05496)); Hsu et al., "Liger kernel" ([2410.10989](https://arxiv.org/abs/2410.10989)); and the PyTorch 2.8 documentation for `torch.compile`, dynamic shapes, `torch.export` and DTensor.

Paszke et al., "PyTorch: an imperative style, high-performance deep learning library" (NeurIPS 2019). Ansel et al., "PyTorch 2" (ASPLOS 2024). Liang et al., "TorchTitan" (2024). Bradbury et al., JAX (2018), and Frostig, Johnson, and Leary, "Compiling machine learning programs via high-level tracing" (2018). Xu et al., "GSPMD" (2021) for automatic sharding. Abadi et al., "TensorFlow" (OSDI 2016). Agrawal et al., "TensorFlow Eager" (2019). Baydin et al., "Automatic differentiation in machine learning: a survey" (JMLR 2018). Blelloch, "Prefix sums and their applications" (1990). The official PyTorch, JAX, and TensorFlow documentation should be consulted for current APIs, which change between versions. [D2L](source:B02) provides parallel implementations in several frameworks.
