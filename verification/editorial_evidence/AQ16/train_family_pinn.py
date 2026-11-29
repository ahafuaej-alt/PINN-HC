# -*- coding: utf-8 -*-
# SPDX-License-Identifier: MIT
#
# MIT License
#
# Copyright (c) 2026 Daniil S. Belkin, Adnan F. Alhaj Hasan, Anastasia P. Koroleva
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Единая PINN-модель для семейства трёхмерных областей со спектральной нормировкой.

Задача: u_t = a*Δu + q в области Ω, t в [0, 1], a = 0.5, q = 1,
        u = 0 на ∂Ω,  u(x, 0) = 0.

Одна сеть обучается сразу на семи областях: куб [0,1]^3, цилиндры R = 0.5, 0.4, 0.3
(H = 1) и шары R = 0.5, 0.42, 0.35. Решение ищется в виде

    u = q/(a*λ1) * (1 - exp(-a*λ1*t)) * w(x) * M(x, t),

где λ1 — первое собственное число задачи Дирихле для -Δ в Ω, w — гладкая функция,
обращающаяся в ноль на ∂Ω, M — выход сети. Множитель q/(a*λ1) задаёт масштаб
амплитуды, 1 - exp(-a*λ1*t) — темп прогрева первой моды, w — граничное условие;
начальное условие выполняется за счёт временного множителя.

Вход сети: (x, y, z, t), w, ∇w/sqrt(λ1) и три дескриптора формы (объём V, среднее w
по области, V^(1/3)), нормированные по обучающему семейству. Выход: M и поток
p = ∇u. Невязка — уравнение u_t = a*div(p) + q и связь p = ∇u, производные
первого порядка — центральные разности. Эталонные температуры в обучении не
используются. Оптимизация: Adam, затем L-BFGS порциями; после каждой порции
считается средняя ошибка по отложенным точкам обучающих областей, сохраняется
лучшее состояние, обучение останавливается, если улучшения нет PATIENCE порций.

Проверка: относительная L2 по точным рядам (куб — ряд Фурье, цилиндр — ряд
Фурье–Бесселя, шар — ряд по sin(nπr/R)/r) на обучающих областях и на областях
вне обучающего диапазона λ1 (шары и цилиндры меньшего размера).

Запуск:      python pinn3d_spectral_itog.py
Результаты:  папка save_spectral_itog рядом со скриптом
    model_final.pt        веса сети
    results.json          конфигурация, ошибки по областям, диапазон M, время
    spec_mastercurve.png  средняя температура в безразмерном времени τ = a*λ1*t
    spec_transfer.png     ошибка в зависимости от λ1 внутри и вне обучающего диапазона
    spec_heating.png      максимальная температура во времени для куба, цилиндра и шара
    spec_fields.png       поля на срезе z = 0.5 при t = 0.5: сеть, точный ряд, разность
    spec_M.png            профиль M на срезе z = 0.5 при t = 1
"""
import json, math, os, sys, time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import j0 as _j0, j1 as _j1, jn_zeros

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

torch.set_default_dtype(torch.float64)
SEED = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, flush=True)
A, Q, PI = 0.5, 1.0, math.pi
CTR = 0.5                         # центр областей
FD_H = 1e-4                       # шаг центральных разностей в невязке

WIDTH, DEPTH = 128, 5
N_COLLOC = 2500                   # коллокационных точек на каждую область
ADAM_ITERS, LR = 2000, 1.6e-3
RESAMPLE = 250                    # обновление коллокационных точек, итераций Adam
LBFGS_CHUNK, LBFGS_MAX_CHUNKS = 300, 20
PATIENCE = 5                      # порций L-BFGS без улучшения до остановки
MIN_GAIN = 1e-4                   # минимальное улучшение средней ошибки

HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE = os.environ.get("K1_SMOKE") == "1"
if SMOKE:
    WIDTH, DEPTH, N_COLLOC = 16, 2, 128
    ADAM_ITERS, LBFGS_CHUNK, LBFGS_MAX_CHUNKS = 20, 5, 1
SAVE_DIR = os.environ.get("K1_OUT", os.path.join(HERE, "save_spectral_itog"))
os.makedirs(SAVE_DIR, exist_ok=True)


# ---------------------------------------------------------------- точные решения при u(x, 0) = 0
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


def tt(a): return torch.as_tensor(np.asarray(a, dtype=np.float64), device=device)


class Geom:
    """Область: функция w и её градиент (torch и numpy), λ1, точное решение, выборки."""

    def __init__(self, name, lam1, w_t, w_grad_t, w_np, exact):
        self.name, self.lam1 = name, lam1
        self.w, self.w_grad, self.w_np, self.exact = w_t, w_grad_t, w_np, exact

    def inside(self, C):
        return self.w_np(np.column_stack([C, np.zeros(len(C))])) > 0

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
    return Geom("куб", 3 * PI**2, w, w_grad, w_np, cube_exact)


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
    return Geom(name, (J01 / R)**2 + (PI / H)**2, w, w_grad, w_np, lambda P: cyl_exact(P, R, H))


def sphere(R):
    def w(X):
        return 1.0 - ((X[:, 0:1] - CTR)**2 + (X[:, 1:2] - CTR)**2 + (X[:, 2:3] - CTR)**2) / R**2
    def w_grad(X):
        return torch.cat([-2 * (X[:, 0:1] - CTR) / R**2, -2 * (X[:, 1:2] - CTR) / R**2, -2 * (X[:, 2:3] - CTR) / R**2], 1)
    def w_np(P):
        return 1.0 - ((P[:, 0] - CTR)**2 + (P[:, 1] - CTR)**2 + (P[:, 2] - CTR)**2) / R**2
    return Geom("шар R=%.2f" % R, (PI / R)**2, w, w_grad, w_np, lambda P: sph_exact(P, R))


TRAIN = [cube(), cylinder(0.5), cylinder(0.4), cylinder(0.3), sphere(0.5), sphere(0.42), sphere(0.35)]
# вне обучающего диапазона λ1; последний цилиндр отличается отношением высоты к радиусу
TRANSFER = [sphere(0.30), sphere(0.25), sphere(0.22), cylinder(0.25), cylinder(0.20), cylinder(0.5, 0.7)]


# дескрипторы формы: объём V, среднее w по области, V^(1/3) (Монте-Карло),
# нормированные средним и разбросом по обучающему семейству
def descriptors(g):
    P = np.random.default_rng(0).random((300000, 4)); ins = g.w_np(P) > 0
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
        L = torch.nn.Linear
        self.lin = torch.nn.ModuleList([L(in_dim, width)] + [L(width, width) for _ in range(depth)] + [L(width, out_dim)])
        self.w = torch.nn.Parameter(torch.zeros(depth, 4))
        for m in self.modules():
            if isinstance(m, torch.nn.Linear): torch.nn.init.xavier_normal_(m.weight); torch.nn.init.zeros_(m.bias)
        with torch.no_grad(): self.w[:, 0] = 2.0

    def mix(self, z, k):
        a = torch.softmax(self.w[k], 0)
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


_EYE = torch.eye(4, device=device) * FD_H


def residual(net, X, g):
    """Невязки e1..e3 = p - ∇u и e4 = u_t - a*div(p) - q; производные — центральные
    разности, сеть вычисляется один раз на точках X и их восьми сдвигах."""
    N = X.shape[0]; parts = [X]
    for d in range(4): parts.append(X + _EYE[d]); parts.append(X - _EYE[d])
    u_b, px_b, py_b, pz_b = compose(net, torch.cat(parts, 0), g)
    def bl(a, i): return a[i * N:(i + 1) * N]
    inv = 1.0 / (2 * FD_H)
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
def rel_l2(net, g, P, U):
    u = compose(net, tt(P), g)[0].cpu().numpy().ravel(); U = np.asarray(U).ravel()
    return float(np.linalg.norm(u - U) / (np.linalg.norm(U) + 1e-12))


def cloud_with_time(g, n, seed, t_seed):
    C = g.eval_cloud(n, seed)
    return np.column_stack([C, np.random.default_rng(t_seed).random((len(C), 1))])


# отложенные точки для выбора лучшего состояния при L-BFGS
HELD = []
for g in TRAIN:
    P4 = cloud_with_time(g, 256 if SMOKE else 4000, 321, 9); HELD.append((g, P4, g.exact(P4)))


def held_error(net):
    return float(np.mean([rel_l2(net, g, P, U) for g, P, U in HELD]))


# ---------------------------------------------------------------- обучение
print("обучающие области:", flush=True)
for g in TRAIN: print("  %-16s λ1 = %6.2f   q/(a λ1) = %.4f" % (g.name, g.lam1, Q / (A * g.lam1)), flush=True)

torch.manual_seed(SEED); np.random.seed(SEED)
net = Net(IN_DIM, width=WIDTH, depth=DEPTH).to(device)
def sample(): return [g.colloc(N_COLLOC) for g in TRAIN]
t0 = time.time()

opt = torch.optim.Adam(net.parameters(), lr=LR)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ADAM_ITERS)
for it in range(ADAM_ITERS):
    if it % RESAMPLE == 0: batches = sample()
    opt.zero_grad(); backward_all(net, batches); opt.step(); sch.step()
    if it and it % 500 == 0: print("  Adam %4d: средняя ошибка %.4f  (%.0f c)" % (it, held_error(net), time.time() - t0), flush=True)
print("  Adam готов: средняя ошибка %.4f  (%.0f c)" % (held_error(net), time.time() - t0), flush=True)

batches = sample()
opt2 = torch.optim.LBFGS(net.parameters(), max_iter=LBFGS_CHUNK, history_size=100, line_search_fn="strong_wolfe",
                         tolerance_grad=1e-16, tolerance_change=1e-16)
def closure(): opt2.zero_grad(); return torch.tensor(backward_all(net, batches))
best, best_state, bad = float("inf"), None, 0
for ci in range(LBFGS_MAX_CHUNKS):
    opt2.step(closure); hv = held_error(net)
    if hv < best - MIN_GAIN:
        best, bad = hv, 0; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}; mark = " *"
    else:
        bad += 1; mark = ""
    print("  L-BFGS +%d: средняя ошибка %.4f%s  (%.0f c)" % (LBFGS_CHUNK * (ci + 1), hv, mark, time.time() - t0), flush=True)
    if bad >= PATIENCE: break
if best_state is not None: net.load_state_dict(best_state)
train_time = time.time() - t0
torch.save(net.state_dict(), os.path.join(SAVE_DIR, "model_final.pt"))

# ---------------------------------------------------------------- результаты
err_train = {}
for g in TRAIN:
    P4 = cloud_with_time(g, 256 if SMOKE else 15000, 777, 77); err_train[g.name] = rel_l2(net, g, P4, g.exact(P4))
err_transfer = {}
for g in TRANSFER:
    P4 = cloud_with_time(g, 256 if SMOKE else 8000, 777, 77); err_transfer[g.name] = rel_l2(net, g, P4, g.exact(P4))

print("\nобучающие области (относительная L2):")
for g in TRAIN: print("  %-22s %.4f" % (g.name, err_train[g.name]))
print("  среднее                 %.4f" % np.mean(list(err_train.values())))
print("вне обучающего диапазона λ1:")
for g in TRANSFER: print("  %-22s λ1 = %6.1f   %.4f" % (g.name, g.lam1, err_transfer[g.name]))

# ---------------------------------------------------------------- рисунки
def out(name): return os.path.join(SAVE_DIR, name)


@torch.no_grad()
def u_curve(g, ts, n, seed, reduce):
    C = g.eval_cloud(n, seed); vals = []
    for t in ts:
        u = compose(net, tt(np.column_stack([C, np.full(len(C), t)])), g)[0].cpu().numpy().ravel()
        vals.append(reduce(u))
    return np.array(vals)


ts = np.linspace(0.01, 1.0, 45)
REPS = [g for g in TRAIN if g.name in ("куб", "цилиндр R=0.50", "шар R=0.50")]

# средняя температура в τ = a*λ1*t, нормированная на значение при t = 1
plt.figure(figsize=(7, 5))
for g in TRAIN:
    um = u_curve(g, ts, 3000, 5, np.mean); plt.plot(A * g.lam1 * ts, um / um[-1], lw=1.4, label=g.name)
tg = np.linspace(0, 6, 200); plt.plot(tg, 1 - np.exp(-tg), "k--", lw=2, label="1 − exp(−τ), первая мода")
plt.xlim(0, 6); plt.xlabel("τ = a λ1 t"); plt.ylabel("⟨u⟩(t) / ⟨u⟩(1)")
plt.title("Прогрев в безразмерном времени"); plt.legend(fontsize=8); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(out("spec_mastercurve.png"), dpi=150); plt.close()

# ошибка в зависимости от λ1; цилиндр с иным отношением H/R на кривую по размеру не наносится
plt.figure(figsize=(7, 5))
for pref, mk, col in (("шар", "o", "tab:blue"), ("цилиндр", "s", "tab:orange")):
    tr = sorted((g.lam1, err_train[g.name]) for g in TRAIN if g.name.startswith(pref))
    ex = sorted((g.lam1, err_transfer[g.name]) for g in TRANSFER if g.name.startswith(pref) and "H=" not in g.name)
    if tr: xs, ys = zip(*tr); plt.plot(xs, [y * 100 for y in ys], mk + "-", color=col, label=pref + ", обучение")
    if ex: xs, ys = zip(*ex); plt.plot(xs, [y * 100 for y in ys], mk + "--", color=col, mfc="none", label=pref + ", вне диапазона")
lam_max = max(g.lam1 for g in TRAIN); plt.axvspan(0, lam_max, alpha=.08, color="green")
plt.axvline(lam_max, color="green", ls=":", lw=1)
plt.xlabel("λ1"); plt.ylabel("Относительная L2, %")
plt.title("Точность внутри и вне обучающего диапазона λ1"); plt.legend(fontsize=8); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(out("spec_transfer.png"), dpi=150); plt.close()

# максимальная температура во времени; в подписи оценка t95 ≈ 3/(a λ1)
plt.figure(figsize=(7, 5))
for g in REPS:
    plt.plot(ts, u_curve(g, ts, 5000, 7, np.max), lw=1.6,
             label="%s (λ1 = %.1f, t95 ≈ %.3f)" % (g.name, g.lam1, 3 / (A * g.lam1)))
plt.xlabel("t"); plt.ylabel("max u")
plt.title("Прогрев из нулевого состояния"); plt.legend(fontsize=8); plt.grid(alpha=.3)
plt.tight_layout(); plt.savefig(out("spec_heating.png"), dpi=150); plt.close()

# поля на срезе z = 0.5 при t = 0.5
ng = 140; xs = np.linspace(0, 1, ng); Xg, Yg = np.meshgrid(xs, xs, indexing="ij")
P = np.column_stack([Xg.ravel(), Yg.ravel(), np.full(Xg.size, 0.5), np.full(Xg.size, 0.5)])
fig, axes = plt.subplots(len(REPS), 3, figsize=(9.5, 3.0 * len(REPS)))
for ri, g in enumerate(REPS):
    mask = g.w_np(P) > 0
    with torch.no_grad(): up = compose(net, tt(P), g)[0].cpu().numpy().ravel()
    ur = g.exact(P).ravel()
    rl = float(np.linalg.norm((up - ur)[mask]) / np.linalg.norm(ur[mask]))
    UP = np.where(mask, up, np.nan).reshape(ng, ng); UR = np.where(mask, ur, np.nan).reshape(ng, ng)
    vmax = np.nanmax(UR)
    for ci, (Dm, ttl, vm) in enumerate(((UP, "PINN", vmax), (UR, "точный ряд", vmax), (np.abs(UP - UR), "|разность|", None))):
        ax = axes[ri, ci]; im = ax.imshow(Dm.T, origin="lower", extent=[0, 1, 0, 1], cmap="viridis", vmin=0, vmax=vm)
        ax.set_title("%s (L2 = %.2f%%): %s" % (g.name, rl * 100, ttl) if ci == 0 else ttl, fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([]); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.suptitle("Срез z = 0.5, t = 0.5", fontsize=11)
plt.tight_layout(); plt.savefig(out("spec_fields.png"), dpi=150); plt.close()

# профиль M на срезе z = 0.5 при t = 1; точки у самой границы исключены
ng = 200; xs = np.linspace(0, 1, ng); Xg, Yg = np.meshgrid(xs, xs, indexing="ij")
P = np.column_stack([Xg.ravel(), Yg.ravel(), np.full(Xg.size, 0.5), np.full(Xg.size, 1.0)])
M_stats = {}
fig, axes = plt.subplots(1, len(REPS), figsize=(4.6 * len(REPS), 4.6))
for k, g in enumerate(REPS):
    mask = g.w_np(P) > 1e-3
    with torch.no_grad(): M = net(net_input(tt(P), g))[:, 0].cpu().numpy()
    Mm = np.where(mask, M, np.nan).reshape(ng, ng)
    M_stats[g.name] = dict(min=float(np.nanmin(Mm)), max=float(np.nanmax(Mm)), mean=float(np.nanmean(Mm)))
    lo, hi = np.nanpercentile(Mm, 1), np.nanpercentile(Mm, 99)
    ax = axes[k]; im = ax.imshow(Mm.T, origin="lower", extent=[0, 1, 0, 1], cmap="magma")
    ax.set_title("%s\nM: %.2f … %.2f" % (g.name, lo, hi), fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    print("  M, %-16s min = %.3f  max = %.3f  среднее = %.3f" % (g.name, *M_stats[g.name].values()))
plt.suptitle("Профиль M, срез z = 0.5, t = 1", fontsize=11)
plt.tight_layout(); plt.savefig(out("spec_M.png"), dpi=150); plt.close()

json.dump({"config": dict(width=WIDTH, depth=DEPTH, n_colloc=N_COLLOC, adam_iters=ADAM_ITERS, lr=LR,
                          resample=RESAMPLE, lbfgs_chunk=LBFGS_CHUNK, lbfgs_max_chunks=LBFGS_MAX_CHUNKS,
                          patience=PATIENCE, min_gain=MIN_GAIN, fd_h=FD_H, seed=SEED),
           "device": str(device), "train_time_s": train_time, "best_held_error": best,
           "lambda1": {g.name: g.lam1 for g in TRAIN + TRANSFER},
           "rel_l2_train": err_train, "rel_l2_train_mean": float(np.mean(list(err_train.values()))),
           "rel_l2_transfer": err_transfer, "M_profile_t1": M_stats},
          open(out("results.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("готово, результаты в", SAVE_DIR, flush=True)
