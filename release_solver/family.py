"""Corrected CPU evaluation kernel for the final spectrally normalized model.
Adapted from experiments/train_family_pinn.py and the final checkpoint architecture
in experiments/unified_model.py. Historical source and results are unchanged.
The deposited 5x9 activation tensor is retained; only its first four logits are active.
"""
import math
import numpy as np
import torch
from scipy.special import j0 as _j0, j1 as _j1, jn_zeros
A, Q, PI, CTR = .5, 1., math.pi, .5
device = torch.device('cpu')
def cube_exact(P, N=41, chunk=256):
    """Куб [0,1]^3: ряд Фурье по нечётным модам. Считается блоками по chunk точек."""
    odd = np.arange(1, N + 1, 2); n, m, p = np.meshgrid(odd, odd, odd, indexing="ij")
    n, m, p = n.ravel(), m.ravel(), p.ravel()
    lam = A * PI**2 * (n**2 + m**2 + p**2); amp = 64.0 * Q / (A * PI**5 * n * m * p * (n**2 + m**2 + p**2))
    out = np.empty(len(P))
    for s in range(0, len(P), chunk):
        x, y, z, t = P[s:s + chunk, 0], P[s:s + chunk, 1], P[s:s + chunk, 2], P[s:s + chunk, 3]
        tr = 1.0 - np.exp(-lam[None, :] * t[:, None])
        sp = (np.sin(n[None, :] * PI * x[:, None]) * np.sin(m[None, :] * PI * y[:, None])
              * np.sin(p[None, :] * PI * z[:, None]))
        out[s:s + chunk] = np.sum(amp[None, :] * tr * sp, axis=1)
    return out.reshape(-1, 1)


_N_BESSEL, _N_AXIAL, _N_SPH = 24, 16, 150
_ALPHA = jn_zeros(0, _N_BESSEL); _J1A = _j1(_ALPHA)


def cyl_exact(P, R, H):
    """Цилиндр r <= R, 0 <= z <= H: ряд Фурье–Бесселя J0(α_m r/R) sin(nπz/H)."""
    r = np.sqrt((P[:, 0] - CTR)**2 + (P[:, 1] - CTR)**2); z = P[:, 2]; t = P[:, 3]
    al = _ALPHA; nn = np.arange(1, 2 * _N_AXIAL, 2)
    lam = A * ((al[:, None] / R)**2 + (nn[None, :] * PI / H)**2)
    qmn = 8 * Q / (nn[None, :] * PI * al[:, None] * _J1A[:, None])
    Jr = _j0(np.outer(r, al / R)); Zz = np.sin(np.outer(z, nn * PI / H))
    E = 1 - np.exp(-lam[None, :, :] * t[:, None, None])
    return np.einsum('pm,pmn,pn->p', Jr, qmn[None] / lam[None] * E, Zz).reshape(-1, 1)


def sph_exact(P, R):
    """Шар r <= R: подстановка v = r*u сводит задачу к одномерной, ряд по sin(nπr/R)."""
    r = np.sqrt((P[:, 0] - CTR)**2 + (P[:, 1] - CTR)**2 + (P[:, 2] - CTR)**2); t = P[:, 3]
    n = np.arange(1, _N_SPH + 1); lam = A * (n * PI / R)**2
    bn = 2 * Q * R * ((-1)**(n + 1)) / (n * PI)
    tr = bn / lam * (1 - np.exp(-np.outer(t, lam)))
    return np.sum(tr * np.sinc(np.outer(r, n/R)) * (n*PI/R), axis=1).reshape(-1,1)


# ---------------------------------------------------------------- области
J01 = 2.404825558                 # первый нуль J0


def tt(a): return torch.as_tensor(np.asarray(a, dtype=np.float64), device=device, dtype=torch.float64)


class Geom:
    """Область: функция w и её градиент (torch и numpy), λ1, точное решение, выборки."""

    def __init__(self, name, lam1, w_t, w_grad_t, w_np, exact, inside):
        self.name, self.lam1 = name, lam1
        self.w, self.w_grad, self.w_np, self.exact = w_t, w_grad_t, w_np, exact
        self._inside = inside

    def inside(self, C):
        return self._inside(np.asarray(C)[:, :3])

    def colloc(self, n):
        """n случайных точек внутри области; у половины время возводится в квадрат,
        что сгущает точки к t = 0."""
        pts = []; got = 0
        while got < n:
            C = np.random.rand(int(n * 2.5), 3); ok = C[self.inside(C)]
            pts.append(ok); got += len(ok)
        C = np.concatenate(pts)[:n]
        t = np.random.rand(n, 1); k = n // 2; t[:k] = t[:k]**2
        return tt(np.concatenate([C, t], 1))

    def eval_cloud(self, n, seed):
        """Воспроизводимое облако из n точек внутри области (для оценки)."""
        rng = np.random.default_rng(seed); pts = []; got = 0
        while got < n:
            C = rng.random((int(n * 2.5), 3)); ok = C[self.inside(C)]
            pts.append(ok); got += len(ok)
        return np.concatenate(pts)[:n]


def cube():
    def w(X):
        x, y, z = X[:, 0:1], X[:, 1:2], X[:, 2:3]
        return 64.0 * x * (1 - x) * y * (1 - y) * z * (1 - z)
    def w_grad(X):
        x, y, z = X[:, 0:1], X[:, 1:2], X[:, 2:3]
        return torch.cat([64.0 * (1 - 2 * x) * y * (1 - y) * z * (1 - z),
                          64.0 * x * (1 - x) * (1 - 2 * y) * z * (1 - z),
                          64.0 * x * (1 - x) * y * (1 - y) * (1 - 2 * z)], 1)
    def w_np(P):
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        return 64.0 * x * (1 - x) * y * (1 - y) * z * (1 - z)
    return Geom("куб", 3 * PI**2, w, w_grad, w_np, cube_exact, lambda C: np.all((C > 0) & (C < 1), axis=1))


def cylinder(R, H=1.0):
    def w(X):
        rr2 = (X[:, 0:1] - CTR)**2 + (X[:, 1:2] - CTR)**2; zz = X[:, 2:3]
        return (1.0 - rr2 / R**2) * 4.0 * zz * (H - zz) / H**2
    def w_grad(X):
        x, y, zz = X[:, 0:1], X[:, 1:2], X[:, 2:3]
        B = 4.0 * zz * (H - zz) / H**2; Ar = 1.0 - ((x - CTR)**2 + (y - CTR)**2) / R**2
        return torch.cat([(-2 * (x - CTR) / R**2) * B, (-2 * (y - CTR) / R**2) * B, Ar * (4.0 * (H - 2 * zz) / H**2)], 1)
    def w_np(P):
        rr2 = (P[:, 0] - CTR)**2 + (P[:, 1] - CTR)**2; zz = P[:, 2]
        return (1.0 - rr2 / R**2) * 4.0 * zz * (H - zz) / H**2
    name = "цилиндр R=%.2f" % R + ("" if H == 1.0 else " H=%.1f" % H)
    return Geom(name, (J01 / R)**2 + (PI / H)**2, w, w_grad, w_np, lambda P: cyl_exact(P, R, H), lambda C: (np.sum((C[:, :2]-CTR)**2,axis=1)<R**2) & (C[:,2]>0) & (C[:,2]<H))


def sphere(R):
    def w(X):
        return 1.0 - ((X[:, 0:1] - CTR)**2 + (X[:, 1:2] - CTR)**2 + (X[:, 2:3] - CTR)**2) / R**2
    def w_grad(X):
        return torch.cat([-2 * (X[:, 0:1] - CTR) / R**2, -2 * (X[:, 1:2] - CTR) / R**2, -2 * (X[:, 2:3] - CTR) / R**2], 1)
    def w_np(P):
        return 1.0 - ((P[:, 0] - CTR)**2 + (P[:, 1] - CTR)**2 + (P[:, 2] - CTR)**2) / R**2
    return Geom("шар R=%.2f" % R, (PI / R)**2, w, w_grad, w_np, lambda P: sph_exact(P, R), lambda C: np.sum((C-CTR)**2,axis=1)<R**2)


TRAIN = [cube(), cylinder(0.5), cylinder(0.4), cylinder(0.3), sphere(0.5), sphere(0.42), sphere(0.35)]
# вне обучающего диапазона λ1; последний цилиндр отличается отношением высоты к радиусу
TRANSFER = [sphere(0.30), sphere(0.25), sphere(0.22), cylinder(0.25), cylinder(0.20), cylinder(0.5, 0.7)]


# дескрипторы формы: объём V, среднее w по области, V^(1/3) (Монте-Карло),
# нормированные средним и разбросом по обучающему семейству
def descriptors(g):
    P = np.random.default_rng(0).random((300000, 4)); ins = g.inside(P)
    V = float(ins.mean()); wv = g.w_np(P)[ins]
    return np.array([V, float(wv.mean()), V**(1. / 3.)], dtype=np.float64)


for g in TRAIN + TRANSFER: g.desc = descriptors(g)
D_MEAN = np.mean([g.desc for g in TRAIN], 0); D_STD = np.std([g.desc for g in TRAIN], 0) + 1e-9
for g in TRAIN + TRANSFER: g.gfeat = tt(((g.desc - D_MEAN) / D_STD).reshape(1, -1))
IN_DIM = 4 + 1 + 3 + 3            # (x, y, z, t), w, ∇w/sqrt(λ1), дескрипторы


# ---------------------------------------------------------------- сеть
F = torch.nn.functional


class Net(torch.nn.Module):
    """Полносвязная сеть -> (M, p_x, p_y, p_z). Первый слой с активацией sin; в каждом
    скрытом слое активация — выпуклая комбинация sin, cos, tanh, GELU с обучаемыми
    весами. Начальные веса смеси смещены к sin."""

    def __init__(self, in_dim, out_dim=4, width=128, depth=5):
        super().__init__()
        L = lambda i,o: torch.nn.Linear(i,o,dtype=torch.float64)
        self.lin = torch.nn.ModuleList([L(in_dim, width)] + [L(width, width) for _ in range(depth)] + [L(width, out_dim)])
        self.w = torch.nn.Parameter(torch.zeros(depth, 9,dtype=torch.float64))
        for m in self.modules():
            if isinstance(m, torch.nn.Linear): torch.nn.init.xavier_normal_(m.weight); torch.nn.init.zeros_(m.bias)
        with torch.no_grad(): self.w[:, 0] = 2.0
        self.double()

    def mix(self, z, k):
        a = torch.softmax(self.w[k, :4], 0)
        return a[0] * torch.sin(z) + a[1] * torch.cos(z) + a[2] * torch.tanh(z) + a[3] * F.gelu(z)

    def forward(self, X):
        H = torch.sin(self.lin[0](X))
        for k, l in enumerate(self.lin[1:-1]): H = self.mix(l(H), k)
        return self.lin[-1](H)


def net_input(X, g):
    gw = g.w_grad(X) / math.sqrt(g.lam1)          # у подобных областей не зависит от размера
    return torch.cat([X, g.w(X), gw, g.gfeat.expand(X.shape[0], -1)], 1)


def compose(net, X, g):
    """Температура u = q/(a*λ1) * (1 - exp(-a*λ1*t)) * w * M и поток (p_x, p_y, p_z)."""
    raw = net(net_input(X, g))
    rise = 1.0 - torch.exp(-A * g.lam1 * X[:, 3:4])
    u = (Q / (A * g.lam1)) * rise * g.w(X) * raw[:, 0:1]
    return u, raw[:, 1:2], raw[:, 2:3], raw[:, 3:4]




def residual(net, X, g, h=1e-4):
    """Невязки e1..e3 = p - ∇u и e4 = u_t - a*div(p) - q; производные — центральные
    разности, сеть вычисляется один раз на точках X и их восьми сдвигах."""
    if not math.isfinite(h) or h <= 0: raise ValueError("h must be finite and positive")
    eye = torch.eye(4, device=X.device, dtype=X.dtype) * h
    N = X.shape[0]; parts = [X]
    for d in range(4): parts.append(X + eye[d]); parts.append(X - eye[d])
    u_b, px_b, py_b, pz_b = compose(net, torch.cat(parts, 0), g)
    def bl(a, i): return a[i * N:(i + 1) * N]
    inv = 1.0 / (2 * h)
    u_x = (bl(u_b, 1) - bl(u_b, 2)) * inv; u_y = (bl(u_b, 3) - bl(u_b, 4)) * inv
    u_z = (bl(u_b, 5) - bl(u_b, 6)) * inv; u_t = (bl(u_b, 7) - bl(u_b, 8)) * inv
    pxx = (bl(px_b, 1) - bl(px_b, 2)) * inv; pyy = (bl(py_b, 3) - bl(py_b, 4)) * inv; pzz = (bl(pz_b, 5) - bl(pz_b, 6)) * inv
    px, py, pz = bl(px_b, 0), bl(py_b, 0), bl(pz_b, 0)
    return px - u_x, py - u_y, pz - u_z, u_t - A * (pxx + pyy + pzz) - Q


def backward_all(net, batches):
    """Потери по областям считаются и дифференцируются по очереди: в памяти
    держится граф только одной области. Возвращает суммарные потери."""
    tot = 0.0
    for g, Xc in zip(TRAIN, batches):
        e1, e2, e3, e4 = residual(net, Xc, g)
        L = (e1**2).mean() + (e2**2).mean() + (e3**2).mean() + (e4**2).mean()
        L.backward(); tot += float(L.detach())
    return tot


# ---------------------------------------------------------------- оценка
@torch.no_grad()
def rel_l2(net, g, P, U, *, validation=False):
    u = compose(net, tt(P), g)[0].cpu().numpy().ravel(); U = np.asarray(U).ravel()
    norm = np.linalg.norm(U)
    if norm == 0 and not validation: raise ValueError("Relative error undefined for zero reference norm")
    return float(np.linalg.norm(u - U) / (norm + (1e-12 if validation else 0)))


def cloud_with_time(g, n, seed, t_seed):
    C = g.eval_cloud(n, seed)
    return np.column_stack([C, np.random.default_rng(t_seed).random((len(C), 1))])


