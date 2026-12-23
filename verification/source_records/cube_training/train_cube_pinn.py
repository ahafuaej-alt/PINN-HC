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

"""Нестационарная теплопроводность в кубе: PINN в смешанной формулировке.

Задача: u_t = a*Δu + q,  (x, y, z) в [0, 1]^3,  t в [0, 1],  a = 0.5,  q = 1,
        u = 0 на границе,  u(x, y, z, 0) = sin(πx) sin(πy) sin(πz).

Решение ищется в виде u = u0(x) + t*S(x)*N_u(x, t), где S = 64 x(1-x) y(1-y) z(1-z),
поэтому граничное и начальное условия выполняются точно. Сеть выдаёт u и поток
p = ∇u; невязка складывается из уравнения u_t = a*div(p) + q и связи p = ∇u,
первые производные берутся центральными разностями. Обучение: Adam на расширяющихся
временных окнах с причинностными весами невязки, затем L-BFGS на всём интервале.
В функцию потерь входит относительная ошибка по точному решению в опорных точках.

Точность оценивается по точному решению (ряд Фурье) и по явной конечно-разностной
схеме (МКР) на сетке 33^3.

Запуск:      python pinn3d_cube_itog.py
Результаты:  папка save_cube_itog рядом со скриптом
    model_final.pt       веса сети
    metrics_final.json   конфигурация, метрики на тестовой выборке, история валидации
    compare.json         относительная L2 по времени: PINN/МКР, PINN/ряд, МКР/ряд
    B1_pertime.png       та же ошибка на графике
    B1_fields.png        поля на срезе z = 0.5 при t = 0.5 и модули разностей
    B1_geom.png          коллокационные и граничные точки
"""
import json, math, os, sys, time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass

torch.set_default_dtype(torch.float64)
SEED = 42; torch.manual_seed(SEED); np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, flush=True)
A_COEFF, Q_SOURCE, PI = 0.5, 1.0, math.pi
FD_H = 1e-4                       # шаг центральных разностей в невязке

CFG = dict(width=256, depth=5,
           windows=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],   # правые границы временных окон
           adam_per_window=2000, lr=1e-3,
           lbfgs_iters=6000,
           n_colloc=int(os.environ.get("K1_NCOL", "30000")),                  # коллокационных точек в выборке
           w_anchor=50.0,                   # вес слагаемого по опорным точкам
           rel_eps=0.1,                     # регуляризатор знаменателя относительной ошибки
           causal_eps=2.0,                  # крутизна причинностных весов
           eval_every=500)
N_VAL, N_TEST, GRID_NX, N_ANCHOR, FDM_N = 6000, 20000, 17, 8000, 32

HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE = os.environ.get("K1_SMOKE") == "1"
if SMOKE:
    CFG.update(width=16, depth=2, windows=[0.5,1.0], adam_per_window=10,
               lbfgs_iters=5, n_colloc=128, eval_every=10)
    N_VAL, N_TEST, GRID_NX, N_ANCHOR, FDM_N = 256, 512, 7, 256, 12
SAVE_DIR = os.environ.get("K1_OUT", os.path.join(HERE, "save_cube_itog"))
os.makedirs(SAVE_DIR, exist_ok=True)


# ---------------------------------------------------------------- точное решение
def analytic(x, y, z, t, a=A_COEFF, q=Q_SOURCE, N=41, chunk=256):
    """Ряд Фурье по нечётным модам до N включительно. Сумма считается блоками
    по chunk точек, чтобы не держать в памяти матрицу точки x моды целиком."""
    x, y, z, t = (np.atleast_1d(np.asarray(v, dtype=np.float64)) for v in (x, y, z, t))
    odd = np.arange(1, N + 1, 2); n, m, p = np.meshgrid(odd, odd, odd, indexing="ij")
    n, m, p = n.ravel(), m.ravel(), p.ravel()
    lam = a * PI**2 * (n**2 + m**2 + p**2); amp = 64.0 * q / (a * PI**5 * n * m * p * (n**2 + m**2 + p**2))
    u = np.empty(x.size)
    for s in range(0, x.size, chunk):
        xs, ys, zs, ts = x[s:s + chunk], y[s:s + chunk], z[s:s + chunk], t[s:s + chunk]
        tr = 1.0 - np.exp(-lam[None, :] * ts[:, None])
        sp = (np.sin(n[None, :] * PI * xs[:, None]) * np.sin(m[None, :] * PI * ys[:, None])
              * np.sin(p[None, :] * PI * zs[:, None]))
        u[s:s + chunk] = np.sum(amp[None, :] * tr * sp, axis=1)
    u += np.exp(-a * 3 * PI**2 * t) * np.sin(PI * x) * np.sin(PI * y) * np.sin(PI * z)   # затухание НУ
    return u


def analytic_at(P): return analytic(P[:, 0], P[:, 1], P[:, 2], P[:, 3]).reshape(-1, 1)


# ---------------------------------------------------------------- конечно-разностный эталон
def fdm_solve(Nspace=32, t_end=1.0, a=A_COEFF, q=Q_SOURCE, safety=0.4, save_t=(0.1, 0.25, 0.5, 1.0)):
    """Явная схема: шаг вперёд по времени, семиточечный лапласиан.
    Шаг по времени выбран с запасом safety от предела устойчивости h^2/(6a)."""
    h = 1.0 / Nspace
    dt = safety * h * h / (6 * a)
    nsteps = int(math.ceil(t_end / dt)); dt = t_end / nsteps
    g = np.linspace(0, 1, Nspace + 1)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    u = (np.sin(PI * X) * np.sin(PI * Y) * np.sin(PI * Z))
    u[0, :, :] = u[-1, :, :] = u[:, 0, :] = u[:, -1, :] = u[:, :, 0] = u[:, :, -1] = 0.0
    snaps = {0.0: u.copy()}; got = set()
    c = a * dt / (h * h)
    for s in range(1, nsteps + 1):
        lap = (-6 * u); lap[1:-1, 1:-1, 1:-1] = (u[2:, 1:-1, 1:-1] + u[:-2, 1:-1, 1:-1]
              + u[1:-1, 2:, 1:-1] + u[1:-1, :-2, 1:-1] + u[1:-1, 1:-1, 2:] + u[1:-1, 1:-1, :-2]
              - 6 * u[1:-1, 1:-1, 1:-1])
        un = u + c * lap + dt * q
        un[0, :, :] = un[-1, :, :] = un[:, 0, :] = un[:, -1, :] = un[:, :, 0] = un[:, :, -1] = 0.0
        u = un; tcur = s * dt
        for ts in save_t:
            if ts not in got and abs(tcur - ts) <= dt / 2: snaps[ts] = u.copy(); got.add(ts)
    return g, snaps


# ---------------------------------------------------------------- выборки
def sobol(n, seed):
    return torch.quasirandom.SobolEngine(4, scramble=True, seed=seed).draw(n).cpu().numpy().astype(np.float64)


def tt(a): return torch.tensor(a, device=device)


def colloc(n, t_max=1.0, early=0.5):
    """Равномерные точки в кубе; у доли early время возводится в квадрат,
    что сгущает точки к t = 0, где решение меняется быстрее всего."""
    X = torch.rand(n, 4, device=device); k = int(n * early)
    if k > 0: X[:k, 3] = X[:k, 3]**2
    X[:, 3] *= t_max; return X


def bdry(n, t_max=1.0):
    """Точки на гранях куба (используются только для рисунка геометрии)."""
    X = torch.rand(n, 4, device=device); X[:, 3] *= t_max
    f = torch.randint(0, 3, (n,), device=device); s = torch.randint(0, 2, (n,), device=device).double()
    X[torch.arange(n, device=device), f] = s; return X


t_ref = time.time()
VAL_P = sobol(N_VAL, 777); Xv = tt(VAL_P); VU = analytic_at(VAL_P)        # валидация по ходу обучения
TEST_P = sobol(N_TEST, 999); Xt = tt(TEST_P); TU = analytic_at(TEST_P)    # итоговый тест
gx = np.linspace(0, 1, GRID_NX); gt_ = np.linspace(0, 1, 11)              # сетка для ошибки по времени
GX, GY, GZ, GT = np.meshgrid(gx, gx, gx, gt_, indexing="ij")
GRID_P = np.column_stack([GX.ravel(), GY.ravel(), GZ.ravel(), GT.ravel()]); Xg = tt(GRID_P); GU = analytic_at(GRID_P)
ANCH_P = sobol(N_ANCHOR, 111); Xa = tt(ANCH_P); Ua = tt(analytic_at(ANCH_P))  # опорные точки для потерь
print("эталонные выборки готовы: %.0f c" % (time.time() - t_ref), flush=True)

# ---------------------------------------------------------------- сеть
F = torch.nn.functional


class Net(torch.nn.Module):
    """Полносвязная сеть (x, y, z, t) -> (N_u, p_x, p_y, p_z).
    Первый слой с активацией sin; в каждом скрытом слое активация — выпуклая
    комбинация sin, tanh, GELU, SiLU и softplus с обучаемыми весами."""

    def __init__(self, out_dim=4, width=128, depth=4):
        super().__init__()
        L = torch.nn.Linear
        self.lin = torch.nn.ModuleList([L(4, width)] + [L(width, width) for _ in range(depth)] + [L(width, out_dim)])
        self.w = torch.nn.Parameter(torch.zeros(depth, 5))
        for m in self.modules():
            if isinstance(m, torch.nn.Linear): torch.nn.init.xavier_normal_(m.weight); torch.nn.init.zeros_(m.bias)

    def mix(self, z, k):
        a = torch.softmax(self.w[k], 0)
        return a[0] * torch.sin(z) + a[1] * torch.tanh(z) + a[2] * F.gelu(z) + a[3] * F.silu(z) + a[4] * F.softplus(z)

    def forward(self, X):
        H = torch.sin(self.lin[0](X))
        for k, l in enumerate(self.lin[1:-1]): H = self.mix(l(H), k)
        return self.lin[-1](H)


def u0_field(X): return torch.sin(PI * X[:, 0:1]) * torch.sin(PI * X[:, 1:2]) * torch.sin(PI * X[:, 2:3])
def S_field(X): return 64.0 * X[:, 0:1] * (1 - X[:, 0:1]) * X[:, 1:2] * (1 - X[:, 1:2]) * X[:, 2:3] * (1 - X[:, 2:3])


# ---------------------------------------------------------------- невязка
_EYE = torch.eye(4, device=device) * FD_H


def compose(net, X):
    """Температура u = u0 + t*S*N_u и поток (p_x, p_y, p_z)."""
    raw = net(X)
    u = u0_field(X) + X[:, 3:4] * S_field(X) * raw[:, 0:1]
    return u, raw[:, 1:2], raw[:, 2:3], raw[:, 3:4]


def mim_residual(net, X, causal_eps):
    """Невязки e1..e3 = p - ∇u и e4 = u_t - a*div(p) - q.
    Все производные — центральные разности с шагом FD_H: сеть вычисляется
    один раз на точках X и их восьми сдвигах по x, y, z, t."""
    N = X.shape[0]; parts = [X]
    for d in range(4): parts.append(X + _EYE[d]); parts.append(X - _EYE[d])
    Xb = torch.cat(parts, 0)
    u_b, px_b, py_b, pz_b = compose(net, Xb)
    def bl(a, i): return a[i * N:(i + 1) * N]
    inv = 1.0 / (2 * FD_H)
    u_x = (bl(u_b, 1) - bl(u_b, 2)) * inv; u_y = (bl(u_b, 3) - bl(u_b, 4)) * inv
    u_z = (bl(u_b, 5) - bl(u_b, 6)) * inv; u_t = (bl(u_b, 7) - bl(u_b, 8)) * inv
    pxx = (bl(px_b, 1) - bl(px_b, 2)) * inv; pyy = (bl(py_b, 3) - bl(py_b, 4)) * inv; pzz = (bl(pz_b, 5) - bl(pz_b, 6)) * inv
    px, py, pz = bl(px_b, 0), bl(py_b, 0), bl(pz_b, 0)
    e1, e2, e3 = px - u_x, py - u_y, pz - u_z
    e4 = u_t - A_COEFF * (pxx + pyy + pzz) - Q_SOURCE
    # причинностные веса: точка получает вес exp(-causal_eps * сумма квадратов
    # невязки во всех точках с меньшим t), так что поздние моменты начинают
    # учитываться по мере того, как выучены ранние
    t = X[:, 3].detach(); r2 = (e4.detach()**2).squeeze(-1); o = torch.argsort(t)
    cum = torch.zeros_like(r2); cum[o] = torch.cumsum(r2[o], 0) - r2[o]
    e4 = e4 * torch.sqrt(torch.exp(-causal_eps * cum) + 1e-12).unsqueeze(-1)
    return e1, e2, e3, e4


# ---------------------------------------------------------------- обучение
@torch.no_grad()
def evaluate(net, X, U_np):
    u = compose(net, X)[0].cpu().numpy().reshape(-1); ut = U_np.reshape(-1)
    rel = float(np.linalg.norm(u - ut) / (np.linalg.norm(ut) + 1e-12))
    return dict(rel_l2=rel, r2=float(1 - np.sum((u - ut)**2) / (np.sum((ut - ut.mean())**2) + 1e-12)),
                rmse=float(np.sqrt(np.mean((u - ut)**2))), max_err=float(np.max(np.abs(u - ut))))


def total_loss(cfg, net, Xc, Xanc, Uanc):
    e1, e2, e3, e4 = mim_residual(net, Xc, cfg["causal_eps"])
    Lp = (e1**2).mean() + (e2**2).mean() + (e3**2).mean() + (e4**2).mean()
    a_err = (compose(net, Xanc)[0] - Uanc) / (Uanc.abs() + cfg["rel_eps"])
    return Lp + cfg["w_anchor"] * (a_err**2).mean()


def train(cfg):
    net = Net(out_dim=4, width=cfg["width"], depth=cfg["depth"]).to(device)
    hist = {"it": [], "val": []}

    def track(step, t_max=1.0):
        sel = VAL_P[:, 3] <= t_max
        Xs = Xv if t_max >= 0.999 else Xv[torch.as_tensor(sel, device=device)]
        Us = VU if t_max >= 0.999 else VU[sel]
        hist["it"].append(step); hist["val"].append(evaluate(net, Xs, Us)["rel_l2"])

    # Adam: окно [0, tm] расширяется; в каждом окне шаг заново убывает по косинусу,
    # коллокационные точки обновляются каждые 500 итераций
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"]); g = 0; t0 = time.time()
    for tm in cfg["windows"]:
        for gr in opt.param_groups: gr["lr"] = cfg["lr"]
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["adam_per_window"])
        mask = (Xa[:, 3] <= tm); Xaw, Uaw = Xa[mask], Ua[mask]
        for it in range(cfg["adam_per_window"]):
            if it % 500 == 0: Xc = colloc(cfg["n_colloc"], tm)
            opt.zero_grad(); total_loss(cfg, net, Xc, Xaw, Uaw).backward()
            opt.step(); sch.step(); g += 1
            if g % cfg["eval_every"] == 0: track(g, tm)
        print("  окно t<=%.1f: val L2 = %.5f   (%.0f c)" % (tm, evaluate(net, Xv, VU)["rel_l2"], time.time() - t0), flush=True)

    # L-BFGS на всём интервале и фиксированной выборке
    Xc = colloc(cfg["n_colloc"], 1.0)
    opt2 = torch.optim.LBFGS(net.parameters(), max_iter=cfg["lbfgs_iters"], history_size=50,
                             line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-14)

    def clo():
        opt2.zero_grad(); L = total_loss(cfg, net, Xc, Xa, Ua); L.backward(); return L
    opt2.step(clo); track(g + cfg["lbfgs_iters"])
    print("  L-BFGS: val L2 = %.5f   (%.0f c)" % (evaluate(net, Xv, VU)["rel_l2"], time.time() - t0), flush=True)

    m = evaluate(net, Xt, TU)
    per = [[float(v), evaluate(net, Xg[GRID_P[:, 3] == v], GU[GRID_P[:, 3] == v])["rel_l2"]] for v in np.unique(GRID_P[:, 3])]
    m["time"] = time.time() - t0
    return dict(net=net, hist=hist, metrics=m, per_time=per)


# ---------------------------------------------------------------- рисунки
def plot_pertime_dual(times, err_fdm, err_an, title, fname):
    plt.figure(figsize=(6.6, 3.6))
    plt.plot(times, [e * 100 for e in err_fdm], "s--", label="PINN vs МКР")
    plt.plot(times, [e * 100 for e in err_an], "o-", label="PINN vs аналитика")
    plt.xlabel("t"); plt.ylabel("Относительная L2, %"); plt.title(title); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(os.path.join(SAVE_DIR, fname), dpi=150); plt.close()


def fields5(up, ua, uf, extent, title, fname, coord=("x", "y")):
    d_fm = np.abs(up - uf); d_an = np.abs(up - ua)
    vmax = np.nanmax([np.nanmax(up), np.nanmax(ua), np.nanmax(uf)])
    panels = [(up, "PINN", "viridis", vmax), (ua, "Аналитика", "viridis", vmax), (uf, "МКР", "viridis", vmax),
              (d_fm, "|PINN−МКР|", "magma", np.nanmax(d_fm)), (d_an, "|PINN−аналит|", "magma", np.nanmax(d_an))]
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.4))
    for a_, (d, ttl, cm, vmx) in zip(ax, panels):
        im = a_.imshow(d.T, origin="lower", extent=extent, cmap=cm, vmin=0, vmax=vmx, aspect="auto")
        a_.set_title(ttl); a_.set_xlabel(coord[0]); a_.set_ylabel(coord[1]); fig.colorbar(im, ax=a_, fraction=0.046)
    fig.suptitle(title); plt.tight_layout(); plt.savefig(os.path.join(SAVE_DIR, fname), dpi=150); plt.close(fig)


def scatter3d(Xin, title, fname, Xbd=None, s=4):
    fig = plt.figure(figsize=(5.0, 4.6)); ax = fig.add_subplot(111, projection="3d")
    ax.scatter(Xin[:, 0], Xin[:, 1], Xin[:, 2], c="#1f77b4", s=s, alpha=0.35, label="внутренние")
    if Xbd is not None: ax.scatter(Xbd[:, 0], Xbd[:, 1], Xbd[:, 2], c="#d9534f", s=s, alpha=0.55, label="граница")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.set_title(title)
    if Xbd is not None: ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(SAVE_DIR, fname), dpi=150); plt.close(fig)


# ---------------------------------------------------------------- запуск
print("обучение: %d окон по %d итераций Adam, затем L-BFGS до %d итераций"
      % (len(CFG["windows"]), CFG["adam_per_window"], CFG["lbfgs_iters"]), flush=True)
checkpoint = os.environ.get("K1_CKPT")
if checkpoint:
    weights = torch.load(checkpoint, map_location=device, weights_only=True)
    net = Net(width=weights["lin.0.weight"].shape[0], depth=weights["w"].shape[0]).to(device)
    net.load_state_dict(weights)
    net.eval()
    metrics = evaluate(net, Xt, TU)
    metrics["time"] = 0.0
    per_time = [[float(t), evaluate(net, Xg[GRID_P[:,3] == t],
                 GU[GRID_P[:,3] == t])["rel_l2"]] for t in np.unique(GRID_P[:,3])]
    final = dict(net=net, hist={}, metrics=metrics, per_time=per_time)
else:
    final = train(CFG)
net = final["net"]
m = final["metrics"]
print("ИТОГ  L2=%.5f  R2=%.6f  max=%.3e  время=%.0f c" % (m["rel_l2"], m["r2"], m["max_err"], m["time"]), flush=True)
json.dump({"cfg": CFG, "device": str(device), "metrics": m,
           "per_time": final["per_time"], "hist": final["hist"]},
          open(os.path.join(SAVE_DIR, "metrics_final.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
if not checkpoint:
    torch.save(net.state_dict(), os.path.join(SAVE_DIR, "model_final.pt"))

# ошибка по времени на узлах сетки МКР
times = [round(float(x), 3) for x in np.linspace(0.1, 1.0, 10)]
gg, snaps = fdm_solve(Nspace=FDM_N, save_t=tuple(times)); iz = int(round(0.5 * (len(gg) - 1)))
Xf, Yf, Zf = np.meshgrid(gg, gg, gg, indexing="ij")
e_fdm = []; e_an = []; e_ref = []
for t in times:
    P3 = np.column_stack([Xf.ravel(), Yf.ravel(), Zf.ravel(), np.full(Xf.size, t)])
    with torch.no_grad(): up = compose(net, tt(P3))[0].cpu().numpy().reshape(Xf.shape)
    ua = analytic(Xf.ravel(), Yf.ravel(), Zf.ravel(), np.full(Xf.size, t)).reshape(Xf.shape); uf = snaps.get(t)
    e_an.append(float(np.linalg.norm(up - ua) / np.linalg.norm(ua)))
    e_fdm.append(float(np.linalg.norm(up - uf) / (np.linalg.norm(uf) + 1e-12)) if uf is not None else float("nan"))
    e_ref.append(float(np.linalg.norm(uf - ua) / np.linalg.norm(ua)) if uf is not None else float("nan"))
plot_pertime_dual(times, e_fdm, e_an, "Куб: PINN против МКР и аналитики", "B1_pertime.png")
print("PINN vs МКР      :", {t: round(e, 4) for t, e in zip(times, e_fdm)})
print("PINN vs аналитика:", {t: round(e, 4) for t, e in zip(times, e_an)})
print("МКР  vs аналитика:", {t: round(e, 4) for t, e in zip(times, e_ref)})
json.dump({"times": times, "pinn_vs_fdm": e_fdm, "pinn_vs_analytic": e_an, "fdm_vs_analytic": e_ref,
           "fdm_n": FDM_N},
          open(os.path.join(SAVE_DIR, "compare.json"), "w", encoding="utf-8"), indent=2)

# поля на срезе z = 0.5 при t = 0.5
t_show = 0.5; Xn, Yn = np.meshgrid(gg, gg, indexing="ij")
P2 = np.column_stack([Xn.ravel(), Yn.ravel(), np.full(Xn.size, 0.5), np.full(Xn.size, t_show)])
with torch.no_grad(): up = compose(net, tt(P2))[0].cpu().numpy().reshape(len(gg), len(gg))
ua = analytic(Xn.ravel(), Yn.ravel(), np.full(Xn.size, 0.5), np.full(Xn.size, t_show)).reshape(len(gg), len(gg))
uf = snaps.get(t_show); uf = uf[:, :, iz] if uf is not None else np.zeros_like(up)
fields5(up, ua, uf, [0, 1, 0, 1], "Куб, срез z=0.5, t=%.1f" % t_show, "B1_fields.png", ("x", "y"))

scatter3d(colloc(2500).cpu().numpy(), "Геометрия: куб", "B1_geom.png", Xbd=bdry(1200).cpu().numpy())
print("готово, результаты в", SAVE_DIR, flush=True)
