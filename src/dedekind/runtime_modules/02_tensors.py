def random_vector(size):
    return torch.randn(size)

def random_matrix(rows, cols):
    return torch.randn(rows, cols)

def shuffle(x, dim=0):
    """
    Random shuffle along axis dim. x: Tensor. dim: axis (default 0).
    Returns: Tensor of same shape (permutation along dim). Uses current random state.
    """
    t = _to_tensor(x).clone()
    idx = torch.randperm(t.shape[dim], device=t.device)
    return t.index_select(dim, idx)

def permutation(n):
    """
    Random permutation of indices 0 .. n-1. n: integer. Returns: 1D Long tensor.
    """
    n_int = int(n)
    if n_int < 0:
        raise ValueError("permutation: n must be non-negative.")
    return torch.randperm(n_int)

def choice(a, size=1, replace=True):
    """
    Random sample from a. a: 1D tensor or list. size: number of draws (default 1).
    replace: True = with replacement, False = without. Returns: Tensor of length size.
    """
    a_t = _to_tensor(a).float().flatten()
    n = a_t.numel()
    if n == 0:
        raise ValueError("choice: a must not be empty.")
    size_int = int(size)
    if not replace and size_int > n:
        raise ValueError("choice: size must not exceed len(a) when replace=False.")
    idx = torch.randint(0, n, (size_int,), device=a_t.device) if replace else torch.randperm(n, device=a_t.device)[:size_int]
    return a_t[idx]

def autocorr(x, max_lag=None):
    """
    Autocorrelation (normalized, lag 0 = 1). x: 1D tensor. max_lag: optional (default len(x)-1).
    Returns: 1D tensor of length max_lag+1.
    """
    x_t = _to_tensor(x).float().flatten()
    n = x_t.numel()
    if n < 2:
        return torch.ones(1, device=x_t.device, dtype=x_t.dtype)
    x_centered = x_t - x_t.mean()
    c0 = (x_centered * x_centered).sum()
    if c0 < 1e-14:
        return torch.ones(_builtin_min(n, max_lag or n) if max_lag is not None else n, device=x_t.device, dtype=x_t.dtype)
    max_lag = _builtin_min(max_lag if max_lag is not None else n - 1, n - 1)
    out = []
    for k in range(max_lag + 1):
        c = (x_centered[:-k] * x_centered[k:]).sum() if k > 0 else c0
        out.append((c / c0).item())
    return torch.tensor(out, device=x_t.device, dtype=x_t.dtype)

def moving_mean(x, window):
    """
    Moving average. x: 1D tensor. window: window width (odd recommended).
    Returns: 1D tensor (length len(x)-window+1); no boundary handling (reduced length).
    """
    x_t = _to_tensor(x).float().flatten()
    w = _builtin_max(1, int(window))
    if w > x_t.numel():
        return x_t.mean().unsqueeze(0)
    kernel = torch.ones(w, device=x_t.device, dtype=x_t.dtype) / w
    return convolve1d(x_t, kernel, mode="valid")

# --- Standard Library: Matrix Operations ---

def transpose(data):
    data = _to_tensor(data)
    return data.t()

def inverse(data):
    data = _to_tensor(data)
    return torch.inverse(data)

def dot_product(a, b):
    a = _to_tensor(a)
    b = _to_tensor(b)
    return torch.dot(a.flatten(), b.flatten())

def cross(a, b):
    """
    Cross product (3D). a, b: 1D tensors of length 3. Returns: 1D tensor of length 3.
    """
    a_t = _to_tensor(a).float().flatten()
    b_t = _to_tensor(b).float().flatten()
    if a_t.numel() != 3 or b_t.numel() != 3:
        raise ValueError("cross: a and b must have length 3.")
    return torch.linalg.cross(a_t, b_t)

def _ozaki_normalize(matrix, dim):
    """Scale each row or column by its largest power-of-two exponent."""
    fractions, exponents = torch.frexp(matrix)
    _, scale = torch.frexp(matrix.abs().amax(dim=dim, keepdim=True))
    offsets = (exponents - scale).masked_fill(fractions == 0, 0)
    spread = int(-offsets.amin().item())
    return torch.ldexp(fractions, offsets), scale, spread


def _ozaki_slices(normalized, spread, dtype, bits):
    import math

    precision = 53
    if dtype.is_floating_point:
        _, exponent = math.frexp(torch.finfo(dtype).eps)
        precision = 2 - exponent
    count = (precision + spread + bits - 1) // bits
    base = 1 << bits
    slices = []
    for _ in range(count):
        shifted = normalized * base
        digit = shifted.trunc()
        slices.append(digit.float())
        normalized = shifted - digit
    return slices


class _OzakiMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, left, right):
        ctx.save_for_backward(left, right)
        k = left.shape[1]
        # Each digit product and every partial sum fit the FP32 significand.
        # An eight-bit cap also makes the digits exactly representable in BF16.
        bits = _builtin_min(8, (24 - (_builtin_max(k, 1) - 1).bit_length()) // 2)
        a = left.double()
        b = right.double()
        if not a.numel() or not b.numel() or bits < 1:
            return torch.mm(a, b)
        if not (a.isfinite().all() & b.isfinite().all()).item():
            return torch.mm(a, b)

        a_normalized, a_scale, a_spread = _ozaki_normalize(a, dim=1)
        b_normalized, b_scale, b_spread = _ozaki_normalize(b, dim=0)
        output_scale = a_scale + b_scale
        # Bound the number of slices and keep power-of-two rescaling in range.
        if _builtin_max(a_spread, b_spread) > 128 or output_scale.abs().amax().item() > 1022:
            return torch.mm(a, b)
        a_slices = _ozaki_slices(a_normalized, a_spread, left.dtype, bits)
        b_slices = _ozaki_slices(b_normalized, b_spread, right.dtype, bits)

        total = a.new_zeros((a.shape[0], b.shape[1]))
        correction = torch.zeros_like(total)
        with torch.autocast(device_type=a.device.type, enabled=False):
            for order in range(len(a_slices) + len(b_slices) - 1):
                start = _builtin_max(0, order - len(b_slices) + 1)
                stop = _builtin_min(len(a_slices), order + 1)
                # Products with the same scale are integers and sum exactly in FP64.
                group = torch.mm(a_slices[start], b_slices[order - start]).double()
                for i in range(start + 1, stop):
                    group.add_(torch.mm(a_slices[i], b_slices[order - i]))
                term = group * (2.0 ** (-bits * (order + 2)))
                # Neumaier summation retains small terms even if large terms cancel.
                updated = total + term
                correction += torch.where(
                    total.abs() >= term.abs(), (total - updated) + term, (term - updated) + total
                )
                total = updated
        return torch.ldexp(total + correction, output_scale)

    @staticmethod
    def backward(ctx, grad_output):
        left, right = ctx.saved_tensors
        grad_left = grad_right = None
        if ctx.needs_input_grad[0]:
            grad_left = torch.mm(grad_output, right.double().transpose(0, 1)).to(left.dtype)
        if ctx.needs_input_grad[1]:
            grad_right = torch.mm(left.double().transpose(0, 1), grad_output).to(right.dtype)
        return grad_left, grad_right


def ozaki_matmul(left, right):
    """Multiply dense real matrices with Ozaki I splitting and return FP64."""
    left = _to_tensor(left)
    right = _to_tensor(right)
    for matrix in (left, right):
        if not isinstance(matrix, torch.Tensor) or matrix.ndim != 2 or matrix.layout != torch.strided:
            raise TypeError("ozaki_matmul expects two dense two-dimensional matrices")
        if matrix.is_complex() or matrix.is_quantized:
            raise TypeError("ozaki_matmul requires real, non-quantized matrices")
    if left.device != right.device:
        raise ValueError("ozaki_matmul requires both matrices on the same device")
    if left.shape[1] != right.shape[0]:
        raise ValueError("ozaki_matmul requires matching inner dimensions")
    return _OzakiMatmul.apply(left, right)


# --- Standard Library: Machine Learning ---

def relu(data):
    data = _to_tensor(data)
    return torch.relu(data)

def _softmax_logits(data):
    logits = _to_tensor(data)
    if not logits.is_floating_point() and not logits.is_complex():
        return logits.to(torch.get_default_dtype())
    return logits


def _log_softmax(logits, dim):
    if logits.ndim == 0 or logits.numel() == 0:
        return torch.log_softmax(logits, dim=dim)

    maximum, index = logits.max(dim=dim, keepdim=True)
    shifted = logits - maximum
    # Keep the largest logit's contribution separate so log1p retains small tails.
    # Its gradient then comes only from the shifts of the other logits.
    peak = torch.zeros_like(maximum).masked_fill(~maximum.isfinite(), float("nan"))
    shifted = shifted.scatter(dim, index, peak)
    tail = shifted.exp().scatter(dim, index, 0.0).sum(dim=dim, keepdim=True)
    return shifted - tail.log1p()


def _softmax_working_precision(logits):
    if logits.dtype in (torch.float16, torch.bfloat16):
        return logits.float()
    return logits


def _softmax_tensor(logits, dim):
    return _log_softmax(_softmax_working_precision(logits), dim).exp().to(logits.dtype)


def softmax(data, dim=-1):
    """Normalize logits along dim with stable gradients at high confidence."""
    return _softmax_tensor(_softmax_logits(data), dim)


def log_softmax(data, dim=-1):
    """Return log probabilities along dim with stable normalization."""
    logits = _softmax_logits(data)
    return _log_softmax(_softmax_working_precision(logits), dim).to(logits.dtype)


def _reduce_classification_loss(loss, reduction):
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return loss.mean()
    raise ValueError("reduction must be 'none', 'sum', or 'mean'")


def cross_entropy(logits, target, dim=-1, reduction="mean"):
    """Compute cross-entropy from logits and integer class indices."""
    logits = _softmax_logits(logits)
    if logits.ndim == 0:
        raise ValueError("logits must have a class axis")
    dim = range(logits.ndim)[dim]
    target = torch.as_tensor(target, device=logits.device)
    if target.shape != logits.shape[:dim] + logits.shape[dim + 1:]:
        raise ValueError("target must match the shape of logits with the class axis removed")
    if target.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise TypeError("target must contain integer class indices")
    log_probs = _log_softmax(_softmax_working_precision(logits), dim)
    loss = -log_probs.gather(dim, target.long().unsqueeze(dim)).squeeze(dim)
    return _reduce_classification_loss(loss, reduction)


class _SoftTargetCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student, teacher, dim):
        ctx.save_for_backward(student, teacher)
        ctx.dim = dim
        teacher_probs = _log_softmax(teacher, dim).exp()
        student_log_probs = _log_softmax(student, dim)
        student_log_probs = student_log_probs.masked_fill(teacher_probs == 0, 0.0)
        return -(teacher_probs * student_log_probs).sum(dim=dim)

    @staticmethod
    def backward(ctx, upstream):
        student, teacher = ctx.saved_tensors
        dim = ctx.dim
        student_probs = _log_softmax(student, dim).exp()
        teacher_probs = _log_softmax(teacher, dim).exp()

        # Cancel a common shift in logit space, then compute q - p with expm1
        # while the logit differences are small (Barron et al., arXiv:2610.31642).
        delta = (student - teacher).masked_fill(student.isneginf() & teacher.isneginf(), 0.0)
        anchor = teacher.argmax(dim=dim, keepdim=True)
        delta = delta - delta.gather(dim, anchor)
        near = delta.abs().amax(dim=dim, keepdim=True) < 0.5
        small_delta = delta.masked_fill(~near, 0.0)
        normalizer = (teacher_probs * small_delta.expm1()).sum(dim=dim, keepdim=True).log1p()
        relative_change = (small_delta - normalizer).expm1()
        difference = torch.where(near, teacher_probs * relative_change, student_probs - teacher_probs)
        gradient = difference - student_probs * difference.sum(dim=dim, keepdim=True)
        return upstream.unsqueeze(dim) * gradient, None, None


def soft_target_cross_entropy(student_logits, teacher_logits, dim=-1, reduction="mean"):
    """Compute distillation cross-entropy from student and fixed teacher logits."""
    student = _softmax_logits(student_logits)
    teacher = _softmax_logits(teacher_logits).detach()
    if student.ndim == 0 or student.shape != teacher.shape or student.shape[dim] == 0:
        raise ValueError("student and teacher logits must have matching shapes and a nonempty class axis")
    loss = _SoftTargetCrossEntropy.apply(
        _softmax_working_precision(student), _softmax_working_precision(teacher), dim
    )
    return _reduce_classification_loss(loss, reduction)

def convolution(input, kernel, padding=0, stride=1):
    input = _to_tensor(input)
    kernel = _to_tensor(kernel)
    # Basic 2D convolution assumption for now
    if input.dim() == 2: input = input.unsqueeze(0).unsqueeze(0)
    if kernel.dim() == 2: kernel = kernel.unsqueeze(0).unsqueeze(0)
    return torch.nn.functional.conv2d(input, kernel, padding=padding, stride=stride)

def pooling(input, kernel_size=2):
    input = _to_tensor(input)
    if input.dim() == 2: input = input.unsqueeze(0).unsqueeze(0)
    return torch.nn.functional.max_pool2d(input, kernel_size=kernel_size)

# --- Standard Library: Signal Processing ---

def _to_complex_tensor(data):
    """Convert list of Quaternions (w+xi) or numbers to 1D complex tensor for FFT."""
    if isinstance(data, torch.Tensor):
        return data if data.is_complex() else data.to(torch.complex64)
    if isinstance(data, (list, tuple)) and data:
        first = data[0]
        if isinstance(first, Quaternion):
            return torch.tensor([complex(q.w, q.x) for q in data], dtype=torch.complex64)
        if isinstance(first, (int, float)):
            return torch.tensor(data, dtype=torch.complex64)
    data = _to_tensor(data)
    return data if data.is_complex() else data.to(torch.complex64)

def fft(data):
    data = _to_complex_tensor(data)
    return torch.fft.fft(data)

def ifft(data):
    data = _to_complex_tensor(data)
    return torch.fft.ifft(data)

def fftfreq(n, d=1.0):
    """
    Frequency bins for FFT. n: number of points (int). d: sample spacing (scalar, default 1).
    Returns: 1D tensor of length n with frequencies (unit 1/d); for interpretation of fft(x).
    """
    n_int = int(n)
    d_val = float(_to_tensor(d).float().squeeze().item()) if d != 1.0 else 1.0
    return torch.fft.fftfreq(n_int, d=d_val)

def diff(x, n=1, dim=-1):
    """
    Discrete derivative (differences): diff(x) = x[1:] - x[:-1].
    x: Tensor. n: order (default 1). dim: axis (default -1). Returns: Tensor (length reduced by n along dim).
    """
    t = _to_tensor(x).float()
    for _ in range(n):
        t = torch.diff(t, dim=dim)
    return t

def cumsum(x, dim=None):
    """
    Cumulative sum along axis. x: Tensor. dim: axis (None = over all, then flat).
    Returns: Tensor of same shape as x (or 1D if dim is None).
    """
    t = _to_tensor(x).float()
    if dim is None:
        return t.flatten().cumsum(0)
    return t.cumsum(dim=dim)

# --- Standard Library: Differentiable ODE Solvers ---

def linspace(start, stop, steps):
    """Creates a 1D tensor with `steps` equally spaced values from start to stop."""
    s = _to_tensor(start).float().squeeze()
    e = _to_tensor(stop).float().squeeze()
    n = int(steps)
    return torch.linspace(float(s.item()) if s.numel() == 1 else float(s.item()),
                          float(e.item()) if e.numel() == 1 else float(e.item()),
                          n)

def logspace(start, stop, steps, base=10.0):
    """Creates a 1D tensor with `steps` logarithmically spaced values from base^start to base^stop."""
    s = _to_tensor(start).float().squeeze()
    e = _to_tensor(stop).float().squeeze()
    b = float(_to_tensor(base).float().squeeze().item())
    n = int(steps)
    return torch.logspace(float(s.item()) if s.numel() == 1 else float(s.item()),
                          float(e.item()) if e.numel() == 1 else float(e.item()),
                          n, base=b)


# --- Mathematical Sequences (arithmetic, geometric, general) ---

def arange(start_or_stop, stop=None, step=None):
    """
    Integer sequence like numpy.arange.
    arange(n) -> [0, 1, 2, ..., n-1]
    arange(start, stop) -> [start, start+1, ..., stop-1]
    arange(start, stop, step) -> [start, start+step, ...] (stop exclusive)

    Return dtype: int64 for pure integer calls (suitable for indexing),
    float32 as soon as an explicit `step` (even integer) is given (consistency
    with `linspace`). Tensor arithmetic promotes automatically when mixed with floats.
    """
    if stop is None and step is None:
        return torch.arange(int(start_or_stop), dtype=torch.int64)
    if step is None:
        return torch.arange(int(start_or_stop), int(stop), dtype=torch.int64)
    return torch.arange(float(start_or_stop), float(stop), float(step))


def arithmetic(a0, d, n):
    """
    Arithmetic sequence: a_n = a0 + n*d for n = 0, 1, ..., n-1.
    a0: start value, d: common difference, n: number of terms.
    Returns: 1D tensor [a0, a0+d, a0+2d, ..., a0+(n-1)d]; differentiable in a0, d.
    """
    a0_t = _to_tensor(a0).float().squeeze()
    d_t = _to_tensor(d).float().squeeze()
    n_val = int(n)
    k = torch.arange(n_val, dtype=torch.float32, device=a0_t.device if a0_t.dim() > 0 else None)
    return a0_t + d_t * k


def geometric(a0, r, n):
    """
    Geometric sequence: a_n = a0 * r^n for n = 0, 1, ..., n-1.
    a0: start value, r: common ratio, n: number of terms.
    Returns: 1D tensor [a0, a0*r, a0*r^2, ..., a0*r^(n-1)]; differentiable in a0, r.
    """
    a0_t = _to_tensor(a0).float().squeeze()
    r_t = _to_tensor(r).float().squeeze()
    n_val = int(n)
    k = torch.arange(n_val, dtype=torch.float32, device=a0_t.device if a0_t.dim() > 0 else None)
    return a0_t * torch.pow(r_t, k)


def sequence(f, n):
    """
    General sequence: [f(0), f(1), ..., f(n-1)].
    f: function with one argument (index n); n: number of terms.
    Usage: fn term(k) { return k * k }; seq = sequence(term, 10)
    Returns: 1D tensor; f must return a scalar or 0D tensor.
    """
    n_val = int(n)
    out = []
    for k in range(n_val):
        val = f(k)
        out.append(_to_tensor(val).float().squeeze())
    return torch.stack(out)




def labeled_tensor(data, dims, coords=None, name=None, attrs=None):
    """Creates an xarray.DataArray for climate/geo/earth science workflows.

    Unlike bare tensors, labeled tensors carry the *names* of their
    axes ('lat', 'lon', 'time', ...), and xarray operations can
    work name-based (instead of index-based). This prevents the classic
    confusion 'mean over lat vs. mean over time'.

    Parameters:
      data:   Tensor/numpy array/list — the values.
      dims:   List/tuple of strings — axis names, same order as data.shape.
      coords: Optional dict {dim_name: 1D values} — coordinate axes.
      name:   Optional name for the DataArray.
      attrs:  Optional dict — metadata (e.g. {"units": "K", "crs": "EPSG:4326"}).

    Returns: xarray.DataArray.
    """
    try:
        import xarray as _xr  # type: ignore[import-untyped]
    except ImportError:
        raise RuntimeError("labeled_tensor requires xarray. Installation: pip install xarray")
    import numpy as _np  # type: ignore[reportMissingImports]
    if hasattr(data, "detach"):
        arr = data.detach().cpu().numpy()
    else:
        arr = _np.asarray(data)
    dims_t = tuple(str(d) for d in dims)
    if len(dims_t) != arr.ndim:
        raise ValueError(
            f"labeled_tensor: data has {arr.ndim} axes, dims has {len(dims_t)} "
            f"({dims_t!r}). Counts must match."
        )
    coords_dict = dict(coords) if coords else {}
    return _xr.DataArray(arr, dims=dims_t, coords=coords_dict if coords_dict else None,
                          name=name, attrs=attrs or {})
