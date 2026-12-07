"""Host-staged two-column block Lanczos and explicit column-residency helpers."""
import cupy as cp
import numpy as np

from .block2 import _factor, _poles


# Each block reads a contiguous 4096-element tile once. Shared memory holds
# one FP64 partial per warp and scalar, independent of the sector size.
_reductions = cp.RawModule(code=r"""
template<int mode>
__device__ void tile_products(const double *x, const double *y, double *residual,
                              long long n, double a, double b, double *partials) {
    constexpr int count = mode == 0 ? 1 : 3;
    double sum[count] = {};
    const long long start = (long long)blockIdx.x * 4096;
    for (long long i = start + threadIdx.x; i < n && i < start + 4096; i += 256) {
        const double v = x[i], w = y[i];
        if (mode == 0) {
            sum[0] += v*w;
        } else if (mode == 1) {
            sum[0] += v*v;
            sum[1] += v*w;
            sum[2] += w*w;
        } else {
            const double t = residual[i] - (a*v + b*w);
            residual[i] = t;
            sum[0] += t*t;
            sum[1] += v*t;
            sum[2] += w*t;
        }
    }
    __shared__ double shared[count][8];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int k = 0; k < count; ++k) {
        for (int d = 16; d; d /= 2)
            sum[k] += __shfl_down_sync(0xffffffff, sum[k], d);
        if (lane == 0)
            shared[k][warp] = sum[k];
    }
    __syncthreads();
    if (threadIdx.x < count) {
        double total = 0.;
        for (int w = 0; w < 8; ++w)
            total += shared[threadIdx.x][w];
        partials[(long long)blockIdx.x * count + threadIdx.x] = total;
    }
}

extern "C" __global__ void product(const double *x, const double *y,
                                   long long n, double *out) {
    tile_products<0>(x, y, nullptr, n, 0., 0., out);
}
extern "C" __global__ void gram(const double *x, const double *y,
                                long long n, double *out) {
    tile_products<1>(x, y, nullptr, n, 0., 0., out);
}
extern "C" __global__ void residual(const double *x, const double *y, double *r,
                                    long long n, double a, double b, double *out) {
    tile_products<2>(x, y, r, n, a, b, out);
}
""")


def products(name, x, y, r=None, a=0., b=0.):
    """Return device scalars for contiguous FP64 columns on the current stream."""
    blocks = (len(x) + 4095) // 4096
    partials = cp.empty((blocks, 1 if name == 'product' else 3), dtype=cp.float64)
    args = (x, y, np.int64(len(x))) if r is None else (
        x, y, r, np.int64(len(x)), np.float64(a), np.float64(b))
    _reductions.get_function(name)((blocks,), (256,), (*args, partials))
    return partials.sum(axis=0)


def inner_product(x, y):
    return products('product', x, y).reshape(())


_swap = cp.ElementwiseKernel('', 'float64 a, float64 b', 'double t=a; a=b; b=t', 'page_swap')


class ColumnWorkspace:
    """Keep a prefix on the GPU and swap the remainder through two host buffers."""

    def __init__(self, n, pinned, fraction, host_limit):
        pool = cp.get_default_memory_pool()
        pool.free_all_blocks()
        free, total = cp.cuda.runtime.memGetInfo()
        limit = pool.get_limit() or total
        # Leave room for reduction workspace, device libraries and the dot tile.
        budget = max(0, min(free, limit-pool.used_bytes()) - 256*2**20)
        self.cut = min(n, int(budget//8), n if fraction is None else int(fraction*n))
        while True:
            try:
                self.prefix = cp.zeros(self.cut, dtype=cp.float64)
                break
            except cp.cuda.memory.OutOfMemoryError:
                if self.cut == 0:
                    raise
                self.cut //= 2
                pool.free_all_blocks()
        rest = n-self.cut
        if host_limit is not None and 16*rest > host_limit:
            raise MemoryError(f'two host buffers need {16*rest/2**30:.2f} GiB')
        self.pinned = False
        if rest and pinned:
            try:
                buffers = []
                for _ in range(2):
                    buffers.append(cp.cuda.alloc_pinned_memory(rest*8))
                self.previous, self.residual = [np.frombuffer(b, dtype=np.float64, count=rest) for b in buffers]
                self.pinned = True
            except (cp.cuda.memory.OutOfMemoryError, cp.cuda.runtime.CUDARuntimeError, MemoryError) as exc:
                if isinstance(exc,cp.cuda.runtime.CUDARuntimeError) and exc.status not in (2,801):
                    raise
                buffers.clear()
                cp.get_default_pinned_memory_pool().free_all_blocks()
                self.previous, self.residual = np.empty(rest), np.empty(rest)
        else:
            self.previous, self.residual = np.empty(rest), np.empty(rest)
        self.previous.fill(0.)
        self.streams = [cp.cuda.Stream(non_blocking=True) for _ in range(2)]
        self.tile = cp.empty(min(4*2**20,rest), dtype=cp.float64)
        self.parts = cp.empty((rest+len(self.tile)-1)//len(self.tile)) if rest else None

    def swap(self, vector, outgoing, incoming):
        if self.cut:
            _swap(vector[:self.cut],self.prefix)
        if not len(incoming):
            return
        tail = vector[self.cut:]
        if not self.pinned:
            tail.get(out=outgoing)
            tail.set(incoming)
            return
        current = cp.cuda.get_current_stream()
        ready = current.record()
        for stream in self.streams:
            stream.wait_event(ready)
        width = 8*2**20
        for j,start in enumerate(range(0,len(tail),width)):
            stream = self.streams[j%2]
            end = min(len(tail),start+width)
            with stream:
                v = tail[start:end]
                v.get(out=outgoing[start:end],stream=stream,blocking=False)
                v.set(incoming[start:end],stream=stream)
        for stream in self.streams:
            current.wait_event(stream.record())

    def cross(self, vector, dot):
        value = dot(self.prefix,vector[:self.cut]) if self.cut else 0.
        if self.parts is not None:
            for j,start in enumerate(range(0,len(self.residual),len(self.tile))):
                end = min(len(self.residual),start+len(self.tile))
                v = self.tile[:end-start]
                v.set(self.residual[start:end])
                self.parts[j] = inner_product(v,vector[self.cut+start:self.cut+end])
            value += float(self.parts.sum())
        return value


_weight_old = cp.ElementwiseKernel('float64 b00, float64 b01, float64 b11', 'float64 x, float64 y',
                                  'x = b00*x + b01*y; y *= b11', 'page_weight_old')
_normalize = cp.ElementwiseKernel('float64 b00, float64 b01, float64 b11', 'float64 x, float64 y',
                                 'x /= b00; y = (y-b01*x)/b11', 'page_factor')


def paged_block(mv, q0, q1, points, tol=1e-12, every=10, nmax=600, pinned=True, fraction=None, host_limit=None):
    """Advance the real, full-rank two-column block with host-staged FP64 vectors.

    The fast-engine matrix-vector product remains on device. The previous block
    column and residual tail can be swapped through host memory; set fraction=0
    to force all of that column through the host or fraction in (0, 1] to cap
    its device-resident prefix. host_limit is in bytes.
    """
    def dot(x, y):
        return float(inner_product(x, y))

    def gram(x, y):
        xx, xy, yy = cp.asnumpy(products('gram', x, y))
        return np.array([[xx, xy], [xy, yy]])

    initial = gram(q0,q1)
    b0, _, _ = _factor(initial, 1e-10*np.sqrt(max(initial.diagonal())))
    _normalize(b0[0,0],b0[0,1],b0[1,1],q0,q1)
    # previous0 is the first column of Qprev Bprev.T; host_previous is the second.
    previous0 = cp.zeros_like(q0)
    workspace = ColumnWorkspace(len(q0), pinned=pinned, fraction=fraction, host_limit=host_limit)
    diagonal, lower = [], []
    old_values = None
    corrections = 0
    scale = 1.
    for step in range(1,nmax+1):
        if not np.max(abs(gram(q0,q1)-np.eye(2))) <= 1e-12:
            raise ArithmeticError('paged block normalization lost')
        cross_old = dot(q1,previous0)
        a00 = mv.residual(q0,previous0,1.,1.)
        a10 = cross_old + dot(q1,previous0)

        def residual(column, a, b):
            nonlocal corrections
            norm2, ox, oy = cp.asnumpy(products('residual', q0, q1, column, a, b))
            if max(abs(ox),abs(oy)) > 1e-14*np.sqrt(norm2):
                norm2, ox, oy = cp.asnumpy(products('residual', q0, q1, column, ox, oy))
                corrections += 1
                if max(abs(ox),abs(oy)) > 1e-12*np.sqrt(norm2):
                    raise ArithmeticError('paged residual lost orthogonality')
            return norm2

        rr00 = residual(previous0,a00,a10)
        workspace.swap(previous0, workspace.residual, workspace.previous)
        cross_old = dot(q0,previous0)
        a11 = mv.residual(q1,previous0,1.,1.)
        a01 = cross_old + dot(q0,previous0)
        if abs(a10-a01) > 1e-11*max(1.,abs(a00),abs(a11)):
            raise ArithmeticError('asymmetric projected Hamiltonian')
        rr11 = residual(previous0,a10,a11)
        rr01 = workspace.cross(previous0,dot)
        a = np.array([[a00,a10],[a10,a11]])
        diagonal.append(a)
        scale = max(scale,np.max(abs(np.linalg.eigvalsh(a))))
        if step%every==0 or step==nmax:
            lam, weights = _poles(diagonal, lower, b0)
            values = np.array([(weights.T/(z-lam))@weights for z in points])
            change = np.inf if old_values is None else np.max(abs(values-old_values))/np.max(abs(values))
            if change <= tol:
                return dict(lam=lam,q=weights,steps=step,converged=True,exhausted=False,
                            two_blocks=True,paged=True,corrections=corrections,
                            host_buffer_bytes=workspace.previous.nbytes+workspace.residual.nbytes,
                            cached_bytes=workspace.prefix.nbytes,pinned=workspace.pinned)
            old_values=values
        b, _, _ = _factor(np.array([[rr00,rr01],[rr01,rr11]]),1e-10*scale)
        lower.append(b)
        d0, cross, d1 = b[0,0],b[0,1],b[1,1]
        _weight_old(d0,cross,d1,q0,q1)
        workspace.swap(q1,workspace.previous,workspace.residual)
        _normalize(d0,cross,d1,q1,previous0)
        q0, q1, previous0 = q1, previous0, q0
    raise RuntimeError('paged block failed the frequency-grid convergence test')
