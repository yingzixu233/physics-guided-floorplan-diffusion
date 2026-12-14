"""Physics-guided diffusion for warmer floor plans.

Script export of notebooks/floorplan_diffusion.ipynb (same code, same order).
Run: python src/floorplan_diffusion.py   (CPU is fine; ~20 min training + a few min sampling)
"""


# # Performance-driven floor-plan generation with a physics-guided diffusion model
#
# **Idea.** A denoising diffusion model (lecture 12, generative models) learns what a plausible floor plan looks like.
# A differentiable finite-difference heat solver (lectures 3 and 5, PDEs and differentiable physics) scores each plan's
# winter thermal performance. During sampling, the gradient of that score steers the denoising steps, so the model
# generates plans that look like floor plans *and* keep the house warmer.
#
# **Pipeline.** (1) procedural dataset of floor plans → (2) differentiable steady heat solver →
# (3) DDPM trained on plans only (no physics) → (4) physics-guided sampling → (5) evaluation with the exact solver.

import os, sys, math, time
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

print(sys.version.split()[0], "torch", torch.__version__)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, "| threads:", torch.get_num_threads())

QUICK = False            # True = tiny run for debugging
N = 32                   # grid cells per side; one cell = 0.4 m -> 12.8 m x 12.8 m house
SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED)


# ## 1. Procedural floor-plan dataset
# Each plan is a 32 × 32 grid with an exterior wall ring, interior partitions from a random binary space partition
# (3–8 rooms, every partition has a 2-cell door), and 1–2 windows per room on its facade sides.
# A plan is stored as two binary channels: **wall** and **window**; everything else is indoor air.

def _split(rect, rng, depth, walls, min_room=7):
    r0, r1, c0, c1 = rect
    h, w = r1 - r0, c1 - c0
    can_h, can_v = h >= 2 * min_room + 1, w >= 2 * min_room + 1
    if depth == 0 or not (can_h or can_v):
        return [rect]
    horiz = (rng.random() < h / (h + w)) if (can_h and can_v) else can_h
    if horiz:
        r = rng.integers(r0 + min_room, r1 - min_room)
        walls.append(("h", r, c0, c1))
        parts = [(r0, r, c0, c1), (r + 1, r1, c0, c1)]
    else:
        c = rng.integers(c0 + min_room, c1 - min_room)
        walls.append(("v", c, r0, r1))
        parts = [(r0, r1, c0, c), (r0, r1, c + 1, c1)]
    return sum((_split(p, rng, depth - 1, walls, min_room) for p in parts), [])

def random_plan(rng):
    wall = np.zeros((N, N), np.uint8); win = np.zeros((N, N), np.uint8)
    wall[0, :] = wall[-1, :] = wall[:, 0] = wall[:, -1] = 1
    walls = []
    rooms = _split((1, N - 1, 1, N - 1), rng, rng.integers(2, 4), walls)
    for kind, pos, a, b in walls:                       # partitions with a 2-cell door
        d = rng.integers(a + 1, b - 3)
        if kind == "h":
            wall[pos, a:b] = 1; wall[pos, d:d + 2] = 0
        else:
            wall[a:b, pos] = 1; wall[d:d + 2, pos] = 0
    for r0, r1, c0, c1 in rooms:                        # windows on facade sides of each room
        sides = []
        if r0 == 1: sides.append(("top", c0, c1))
        if r1 == N - 1: sides.append(("bottom", c0, c1))
        if c0 == 1: sides.append(("left", r0, r1))
        if c1 == N - 1: sides.append(("right", r0, r1))
        rng.shuffle(sides)
        for side, a, b in sides[: rng.integers(1, 3)]:
            L = rng.integers(2, min(6, b - a - 3) + 1)
            s = rng.integers(a + 1, b - L)
            if side == "top": win[0, s:s + L] = 1
            elif side == "bottom": win[-1, s:s + L] = 1
            elif side == "left": win[s:s + L, 0] = 1
            else: win[s:s + L, -1] = 1
    wall[win == 1] = 0
    return wall, win

def make_dataset(n, seed):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, 2, N, N), np.float32)
    for i in range(n):
        w, g = random_plan(rng)
        k = rng.integers(4)
        X[i, 0], X[i, 1] = np.rot90(w, k), np.rot90(g, k)
    return torch.tensor(X)

N_TRAIN = 800 if QUICK else 8000
t0 = time.time()
X_train = make_dataset(N_TRAIN, seed=1)            # {0,1} masks, shape (n, 2, 32, 32)
print(f"dataset: {tuple(X_train.shape)} built in {time.time()-t0:.1f} s; "
      f"mean wall cells {X_train[:,0].sum((1,2)).mean():.1f}, mean window cells {X_train[:,1].sum((1,2)).mean():.1f}")

PLAN_CMAP = ListedColormap(["white", "#222222", "#4a90d9"])
def show_plan(ax, x, title=None):
    """x: (2, N, N) binary masks -> image with air white, wall black, window blue."""
    img = np.zeros((N, N)); img[x[0] > 0.5] = 1; img[x[1] > 0.5] = 2
    ax.imshow(img, cmap=PLAN_CMAP, vmin=0, vmax=2); ax.set_xticks([]); ax.set_yticks([])
    if title: ax.set_title(title, fontsize=9)

fig, axs = plt.subplots(2, 8, figsize=(16, 4.2))
for i, ax in enumerate(axs.flat):
    show_plan(ax, X_train[i].numpy())
fig.suptitle("Training floor plans (black = wall, blue = window, white = indoor air)"); plt.tight_layout(); plt.show()


# ## 2. Differentiable steady heat solver (the "performance" PDE)
# Winter steady state in plan view: $-\nabla\cdot\big(k(x)\nabla T\big) = q(x)$ with outdoor temperature $T=0\,^\circ$C
# outside the footprint. Conductivity $k$: indoor air 1 (well mixed), wall 0.03 (insulated), window 0.3 (glazing).
# Floor heating supplies a **fixed total power** $Q$ to the house, spread evenly over the air cells, so a plan cannot look
# warmer just by having more heated floor area. Faces use the harmonic mean of the two cell
# conductivities. **Performance metric:** mean indoor air temperature $\bar T$ at that fixed power. Since $Q = UA\,\Delta T$, a higher $\bar T$
# means a smaller envelope heat-loss coefficient $UA$, i.e. a better-insulated plan.
#
# The solver accepts *soft* masks (probabilities), so $\bar T$ is differentiable with respect to the plan; this is what the
# guidance in section 4 needs. The linear system (1024 unknowns per plan) is solved with a batched dense solve.

K_AIR, K_WALL, K_WIN = 1.0, 0.03, 0.3
Q_TOTAL = 95.0                                   # total heating power (nondimensional), typical plans sit near 20 degC
IDX = torch.arange(N * N).view(N, N)
EDGE = torch.zeros(N, N); EDGE[0, :] += 1; EDGE[-1, :] += 1; EDGE[:, 0] += 1; EDGE[:, -1] += 1

def heat_solve(p_air, p_wall, p_win):
    """Soft occupancies (B, N, N) -> temperature T (B, N, N) and mean indoor temperature (B,)."""
    B = p_air.shape[0]
    k = K_AIR * p_air + K_WALL * p_wall + K_WIN * p_win
    kx = 2 * k[:, :, :-1] * k[:, :, 1:] / (k[:, :, :-1] + k[:, :, 1:])     # faces between columns
    ky = 2 * k[:, :-1, :] * k[:, 1:, :] / (k[:, :-1, :] + k[:, 1:, :])     # faces between rows
    diag = EDGE.to(k) * k                                                   # conductance to the outdoors
    diag = diag + F.pad(kx, (0, 1)) + F.pad(kx, (1, 0)) + F.pad(ky, (0, 0, 0, 1)) + F.pad(ky, (0, 0, 1, 0))
    A = torch.diag_embed(diag.reshape(B, -1))
    b = torch.arange(B)[:, None]
    I, J = IDX[:, :-1].reshape(-1), IDX[:, 1:].reshape(-1)
    A = A.index_put((b, I[None], J[None]), -kx.reshape(B, -1)).index_put((b, J[None], I[None]), -kx.reshape(B, -1))
    I, J = IDX[:-1, :].reshape(-1), IDX[1:, :].reshape(-1)
    A = A.index_put((b, I[None], J[None]), -ky.reshape(B, -1)).index_put((b, J[None], I[None]), -ky.reshape(B, -1))
    src = (Q_TOTAL * p_air / p_air.sum((1, 2), keepdim=True)).reshape(B, -1, 1)
    T = torch.linalg.solve(A, src).reshape(B, N, N)
    Tmean = (T * p_air).sum((1, 2)) / p_air.sum((1, 2))
    return T, Tmean

def hard_masks(x):
    """{0,1} masks (B, 2, N, N) -> occupancies."""
    w, g = x[:, 0].clamp(0, 1), x[:, 1].clamp(0, 1)
    return 1 - w - g, w, g

def evaluate(x, batch=50):
    out = []
    for i in range(0, x.shape[0], batch):
        with torch.no_grad():
            out.append(heat_solve(*hard_masks(x[i:i + batch].double()))[1])
    return torch.cat(out)

t0 = time.time()
_ = torch.linalg.solve(torch.eye(N * N, dtype=torch.float64)[None] * 2, torch.ones(1, N * N, 1, dtype=torch.float64))
print(f"dense 1024x1024 solve warm-up: {time.time()-t0:.2f} s")

# physics check: energy balance (heat injected = heat leaving through the envelope)
x0 = X_train[:4].double()
pa, pw, pg = hard_masks(x0)
T, Tm = heat_solve(pa, pw, pg)
k = K_AIR * pa + K_WALL * pw + K_WIN * pg
q_in = torch.full((pa.shape[0],), Q_TOTAL, dtype=pa.dtype); q_out = (EDGE * k * T).sum((1, 2))
print("energy balance  |in - out| / in =", ((q_in - q_out).abs() / q_in).numpy())

t0 = time.time()
J_train = evaluate(X_train[:1000])
win_train = X_train[:1000, 1].sum((1, 2))
print(f"mean indoor temperature over 1000 training plans: {J_train.mean():.2f} +/- {J_train.std():.2f} degC "
      f"(range {J_train.min():.2f} to {J_train.max():.2f}), {time.time()-t0:.1f} s")
print(f"correlation between mean temperature and window cells: {np.corrcoef(J_train, win_train)[0,1]:.3f}")

fig, axs = plt.subplots(2, 6, figsize=(15, 5.2))
for i in range(6):
    show_plan(axs[0, i], X_train[i].numpy())
    T, Tm = heat_solve(*hard_masks(X_train[i:i+1].double()))
    im = axs[1, i].imshow(T[0].detach(), cmap="inferno", vmin=0, vmax=30); axs[1, i].set_xticks([]); axs[1, i].set_yticks([])
    axs[1, i].set_title(f"mean T = {Tm.item():.1f} °C", fontsize=9)
fig.colorbar(im, ax=axs[1].tolist(), shrink=0.8, label="T [°C]")
fig.suptitle("Plans and their steady winter temperature fields (outdoor 0 °C, same heating power)"); plt.show()


# ## 3. Denoising diffusion model (DDPM) trained on plans only
# The two masks are mapped to $[-1, 1]$. A small U-Net predicts the noise $\varepsilon$; cosine noise schedule with
# $T_d$ steps; loss $\|\varepsilon - \varepsilon_\theta(x_t, t)\|^2$. Training never sees the heat solver.

TD = 250                                                         # diffusion steps
def cosine_alphas_bar(T, s=0.008):
    t = torch.linspace(0, T, T + 1) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return (f / f[0])[1:].clamp(1e-5, 1)
AB = cosine_alphas_bar(TD).float()                               # alpha_bar_t, t = 1..TD (index 0..TD-1)
AB_PREV = torch.cat([torch.ones(1), AB[:-1]])
BETA = (1 - AB / AB_PREV).clamp(max=0.999)

def time_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], 1)

class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(self, x, te):
        h = self.c1(F.silu(self.n1(x))) + self.t(te)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)

class UNet(nn.Module):
    def __init__(self, ch=(32, 64, 128), tdim=128):
        super().__init__()
        self.tdim = tdim
        self.tmlp = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inc = nn.Conv2d(2, ch[0], 3, padding=1)
        self.d1, self.d2 = ResBlock(ch[0], ch[0], tdim), ResBlock(ch[0], ch[1], tdim)
        self.d3 = ResBlock(ch[1], ch[2], tdim)
        self.mid = ResBlock(ch[2], ch[2], tdim)
        self.u3 = ResBlock(ch[2] + ch[2], ch[1], tdim)
        self.u2 = ResBlock(ch[1] + ch[1], ch[0], tdim)
        self.u1 = ResBlock(ch[0] + ch[0], ch[0], tdim)
        self.out = nn.Sequential(nn.GroupNorm(8, ch[0]), nn.SiLU(), nn.Conv2d(ch[0], 2, 3, padding=1))
    def forward(self, x, t):
        te = self.tmlp(time_embedding(t, self.tdim))
        h0 = self.inc(x)
        h1 = self.d1(h0, te)                              # 32x32
        h2 = self.d2(F.avg_pool2d(h1, 2), te)             # 16x16
        h3 = self.d3(F.avg_pool2d(h2, 2), te)             # 8x8
        m = self.mid(h3, te)
        u = self.u3(torch.cat([m, h3], 1), te)
        u = self.u2(torch.cat([F.interpolate(u, scale_factor=2), h2], 1), te)
        u = self.u1(torch.cat([F.interpolate(u, scale_factor=2), h1], 1), te)
        return self.out(u)

model = UNet().to(DEVICE)
print("U-Net parameters:", sum(p.numel() for p in model.parameters()))

def to_pm1(x): return x * 2 - 1
EPOCHS = 2 if QUICK else 25
BATCH = 64
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
steps = EPOCHS * (N_TRAIN // BATCH)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.05)
data = to_pm1(X_train).to(DEVICE)
losses = []
t0 = time.time()
model.train()
for ep in range(EPOCHS):
    perm = torch.randperm(N_TRAIN)
    for b in range(N_TRAIN // BATCH):
        x0 = data[perm[b * BATCH:(b + 1) * BATCH]]
        x0 = torch.rot90(x0, int(torch.randint(4, (1,))), dims=(2, 3))          # rotation augmentation
        t = torch.randint(0, TD, (x0.shape[0],), device=DEVICE)
        eps = torch.randn_like(x0)
        ab = AB.to(DEVICE)[t][:, None, None, None]
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        loss = F.mse_loss(model(xt, t), eps)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        losses.append(loss.item())
    if ep % 5 == 0 or ep == EPOCHS - 1:
        print(f"epoch {ep+1:3d}/{EPOCHS}  loss {np.mean(losses[-(N_TRAIN // BATCH):]):.4f}  ({time.time()-t0:.0f} s)")
model.eval()
TRAIN_TIME = time.time() - t0
torch.save(model.state_dict(), "ddpm_floorplan.pt")
print(f"training time: {TRAIN_TIME/60:.1f} min for {steps} steps")

plt.figure(figsize=(6, 3.2)); plt.semilogy(np.convolve(losses, np.ones(50) / 50, mode="valid"))
plt.xlabel("step"); plt.ylabel("noise-prediction MSE (50-step avg)"); plt.title("DDPM training"); plt.tight_layout(); plt.show()


# ## 4. Sampling, with and without physics guidance
# At each reverse step the network gives $\hat x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\varepsilon_\theta)/\sqrt{\bar\alpha_t}$.
# For guidance, $\hat x_0$ is turned into soft occupancies $(p_{air}, p_{wall}, p_{win}) = \mathrm{softmax}(0,\, 4\hat x_0^{wall},\, 4\hat x_0^{win})$,
# the differentiable heat solver returns $J(\hat x_0) = \bar T$, and $\hat x_0$ is nudged up the gradient,
# $\hat x_0 \leftarrow \hat x_0 + s\,\nabla J/\max|\nabla J|$, before the usual DDPM posterior step (guidance on the last 90 % of steps).
# $s = 0$ is the unguided model. Every setting starts from the **same noise**, so differences are caused by the guidance.
#
# * **full guidance**: the gradient may change walls and windows;
# * **layout-only guidance**: the gradient is masked to interior wall cells, so windows and the facade are left to the
#   diffusion model; this separates "better layout" from "less glazing".

def soft_occupancy(x0hat, temp=4.0):
    logits = torch.stack([torch.zeros_like(x0hat[:, 0]), temp * x0hat[:, 0], temp * x0hat[:, 1]], 1)
    p = logits.softmax(1)
    return p[:, 0], p[:, 1], p[:, 2]

def objective(x0hat):
    _, Tm = heat_solve(*soft_occupancy(x0hat))
    return Tm

LAYOUT_MASK = torch.zeros(1, 2, N, N); LAYOUT_MASK[:, 0, 1:-1, 1:-1] = 1      # interior wall channel only

@torch.no_grad()
def sample(n, s=0.0, mode="full", seed=0, guide_from=0.9):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2, N, N, generator=g).to(DEVICE)
    for i in reversed(range(TD)):
        t = torch.full((n,), i, device=DEVICE, dtype=torch.long)
        ab, ab_prev, beta = AB[i].item(), AB_PREV[i].item(), BETA[i].item()
        eps = model(x, t)
        x0 = ((x - math.sqrt(1 - ab) * eps) / math.sqrt(ab)).clamp(-1, 1)
        if s > 0 and i < guide_from * TD:
            with torch.enable_grad():
                xg = x0.detach().cpu().requires_grad_(True)
                grad = torch.autograd.grad(objective(xg).sum(), xg)[0]
            if mode == "layout":
                grad = grad * LAYOUT_MASK
            grad = grad / (grad.abs().amax((1, 2, 3), keepdim=True) + 1e-12)
            x0 = (x0 + s * grad.to(DEVICE)).clamp(-1, 1)
        c0 = math.sqrt(ab_prev) * beta / (1 - ab)                     # DDPM posterior q(x_{t-1} | x_t, x0)
        ct = math.sqrt(1 - beta) * (1 - ab_prev) / (1 - ab)
        mean = c0 * x0 + ct * x
        if i > 0:
            x = mean + math.sqrt(beta * (1 - ab_prev) / (1 - ab)) * torch.randn(x.shape, generator=g).to(DEVICE)
        else:
            x = mean
    return (x > 0).float().cpu()                                  # back to {0,1} masks

RING = torch.zeros(N, N, dtype=torch.bool); RING[0, :] = RING[-1, :] = RING[:, 0] = RING[:, -1] = True
def validity(x):
    """Valid plan: closed exterior ring (every ring cell is wall or window), windows only on the ring,
    no wall/window overlap, and no stray wall specks (interior wall cells with no wall/window neighbour)."""
    w, g = x[:, 0], x[:, 1]
    closed = ((w + g)[:, RING] >= 1).all(1)
    win_ring = (g[:, ~RING] == 0).all(1)
    no_overlap = ((w * g) == 0).all((1, 2))
    solid = (w + g).clamp(0, 1)
    nb = F.conv2d(solid[:, None], torch.tensor([[[[0, 1, 0], [1, 0, 1], [0, 1, 0.]]]]), padding=1)[:, 0]
    specks = ((w > 0) & (nb == 0) & ~RING).sum((1, 2)) == 0
    return closed & win_ring & no_overlap & specks

def clean(x):
    """Resolve wall/window overlaps (keep the window) so the exact solver sees a proper plan."""
    w, g = x[:, 0].clone(), x[:, 1].clone()
    w[(w > 0) & (g > 0)] = 0
    return torch.stack([w, g], 1)

N_SAMPLES = 8 if QUICK else 48
settings = [("unguided", 0.0, "full"), ("full, s=0.5", 0.5, "full"), ("full, s=1", 1.0, "full"),
            ("full, s=2", 2.0, "full"), ("layout-only, s=2", 2.0, "layout")]
runs = {}
for name, s, mode in settings:
    t0 = time.time()
    xs = sample(N_SAMPLES, s=s, mode=mode, seed=123)
    xs_c = clean(xs)
    runs[name] = dict(x=xs_c, J=evaluate(xs_c), valid=validity(xs), win=xs_c[:, 1].sum((1, 2)),
                      walls=xs_c[:, 0].sum((1, 2)), t=time.time() - t0)
    r = runs[name]
    print(f"{name:<18} valid {r['valid'].float().mean()*100:5.1f}%   mean T {r['J'].mean():6.2f} degC   "
          f"window cells {r['win'].mean():5.1f}   wall cells {r['walls'].mean():6.1f}   sampling {r['t']:.0f} s")


# ## 5. Results
# All temperatures below come from the **exact** finite-difference solver applied to the final binary plans
# (not from the soft version used for guidance).

base = runs["unguided"]
print(f"{'setting':<18}{'valid %':>8}{'mean T':>9}{'dT vs unguided (paired)':>26}{'improved':>10}{'windows':>9}{'walls':>8}")
print(f"{'training data':<18}{100.0:>8.1f}{J_train.mean().item():>9.2f}{'':>26}{'':>10}{win_train.float().mean().item():>9.1f}"
      f"{X_train[:1000,0].sum((1,2)).float().mean().item():>8.1f}")
for name, r in runs.items():
    d = r["J"] - base["J"]
    dstr = f"{d.mean().item():+.2f} +/- {d.std().item():.2f}" if name != "unguided" else "-"
    imp = f"{(d > 0).float().mean().item()*100:.0f}%" if name != "unguided" else "-"
    print(f"{name:<18}{r['valid'].float().mean().item()*100:>8.1f}{r['J'].mean().item():>9.2f}{dstr:>26}{imp:>10}"
          f"{r['win'].mean().item():>9.1f}{r['walls'].mean().item():>8.1f}")
print(f"\ntraining time {TRAIN_TIME/60:.1f} min; sampling {N_SAMPLES} plans takes about "
      f"{runs['full, s=1']['t']:.0f} s with guidance vs {runs['unguided']['t']:.0f} s without")

names = list(runs.keys())
fig, axs = plt.subplots(len(names), 8, figsize=(16, 2.15 * len(names)))
for r_i, name in enumerate(names):
    for j in range(8):
        show_plan(axs[r_i, j], runs[name]["x"][j].numpy(), f"{runs[name]['J'][j]:.1f} °C")
    axs[r_i, 0].set_ylabel(name, fontsize=10)
fig.suptitle("Same 8 noise seeds under each setting (title = exact mean indoor temperature at fixed heating power)")
plt.tight_layout(); plt.show()

svals = [0, 0.5, 1, 2]
keys = ["unguided", "full, s=0.5", "full, s=1", "full, s=2"]
fig, axs = plt.subplots(1, 3, figsize=(15, 3.8))
axs[0].plot(svals, [(runs[k]["J"] - base["J"]).mean().item() for k in keys], "o-", label="full guidance")
axs[0].plot([2], [(runs["layout-only, s=2"]["J"] - base["J"]).mean().item()], "s", ms=9, label="layout-only, s=2")
axs[0].set_xlabel("guidance scale s"); axs[0].set_ylabel("mean ΔT vs unguided [°C]"); axs[0].legend(); axs[0].grid(alpha=0.3)
axs[1].plot(svals, [runs[k]["valid"].float().mean().item() * 100 for k in keys], "o-", c="C2")
axs[1].set_ylim(0, 105); axs[1].set_xlabel("guidance scale s"); axs[1].set_ylabel("valid plans [%]"); axs[1].grid(alpha=0.3)
axs[2].scatter(win_train.numpy(), J_train.numpy(), s=6, c="gray", alpha=0.3, label="training plans")
for name in names:
    axs[2].scatter(runs[name]["win"].numpy(), runs[name]["J"].numpy(), s=14, label=name)
axs[2].set_xlabel("window cells"); axs[2].set_ylabel("mean indoor T [°C]"); axs[2].legend(fontsize=7)
plt.tight_layout(); plt.show()

# one seed in detail (seed 0 of the batch, not cherry-picked): unguided vs full s=2 vs layout-only s=2
j = 0
fig, axs = plt.subplots(2, 3, figsize=(12, 7.5))
for c, name in enumerate(["unguided", "full, s=2", "layout-only, s=2"]):
    x = runs[name]["x"][j:j + 1]
    T, Tm = heat_solve(*hard_masks(x.double()))
    show_plan(axs[0, c], x[0].numpy(), f"{name}\nwindow cells {int(x[0,1].sum())}, wall cells {int(x[0,0].sum())}")
    im = axs[1, c].imshow(T[0].detach(), cmap="inferno", vmin=0, vmax=35); axs[1, c].set_xticks([]); axs[1, c].set_yticks([])
    axs[1, c].set_title(f"mean T = {Tm.item():.2f} °C")
fig.colorbar(im, ax=axs[1].tolist(), shrink=0.8, label="T [°C]")
plt.show()


# ## 5b. Baseline: best-of-N at equal compute
# A guided sample costs several unguided samples (one heat solve and its backward pass per step). The natural baseline is
# therefore **best-of-N**: draw N unguided plans per slot from fresh noise, score each with the exact solver, and keep the
# warmest valid one, with N chosen so that the compute matches guided sampling.

# Baseline: best-of-N unguided sampling at (roughly) the same compute as guidance.
# Each guided plan costs about t_guided / t_unguided unguided plans; draw that many unguided plans per slot
# from fresh noise, score them with the exact solver, and keep the warmest *valid* one.
ratio = runs["full, s=2"]["t"] / runs["unguided"]["t"]
NB = max(1, round(ratio))
print(f"guided s=2 took {runs['full, s=2']['t']:.0f} s vs {runs['unguided']['t']:.0f} s unguided for {N_SAMPLES} plans "
      f"-> equal-compute budget N = {NB} unguided plans per slot")
t0 = time.time()
pool = sample(N_SAMPLES * NB, s=0.0, seed=777)                    # fresh noise, no guidance
pool_c = clean(pool); Jp = evaluate(pool_c); vp = validity(pool)
print(f"pool of {N_SAMPLES * NB} unguided plans: valid {vp.float().mean()*100:.1f}%, mean T {Jp.mean():.2f} "
      f"+/- {Jp.std():.2f} degC  ({time.time()-t0:.0f} s incl. scoring)")

Jg, vg = Jp.view(N_SAMPLES, NB), vp.view(N_SAMPLES, NB)
def best_of(n):
    """warmest valid plan among the first n of each slot"""
    J = torch.where(vg[:, :n], Jg[:, :n], torch.full_like(Jg[:, :n], -1e9))
    k = J.argmax(1)
    pick = torch.arange(N_SAMPLES) * NB + k
    ok = vg[torch.arange(N_SAMPLES), k]
    return Jp[pick], pool_c[pick], ok
print(f"\n{'method':<34}{'mean T':>8}{'vs unguided':>13}{'valid %':>9}{'windows':>9}{'walls':>8}")
ref = runs["unguided"]["J"].mean().item()
rows = []
for n in range(1, NB + 1):
    J, x, ok = best_of(n)
    rows.append((f"best-of-{n} (unguided, valid only)", J, x, ok))
for name in ["full, s=2", "layout-only, s=2"]:
    r = runs[name]; rows.append((f"guided {name}", r["J"], r["x"], r["valid"]))
for name, J, x, ok in rows:
    print(f"{name:<34}{J.mean().item():>8.2f}{J.mean().item()-ref:>+13.2f}{ok.float().mean().item()*100:>9.1f}"
          f"{x[:,1].sum((1,2)).float().mean().item():>9.1f}{x[:,0].sum((1,2)).float().mean().item():>8.1f}")

J_bon, x_bon, ok_bon = best_of(NB)
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
ns = list(range(1, NB + 1))
axs[0].plot(ns, [best_of(n)[0].mean().item() - ref for n in ns], "o-", c="gray", label="best-of-N, unguided")
axs[0].axhline(runs["full, s=2"]["J"].mean().item() - ref, c="C3", ls="--", label="guided, full s=2 (≈ cost of N = %d)" % NB)
axs[0].axhline(runs["layout-only, s=2"]["J"].mean().item() - ref, c="C0", ls=":", label="guided, layout-only s=2")
axs[0].set_xlabel("N (unguided plans per slot)"); axs[0].set_ylabel("mean ΔT vs unguided [°C]"); axs[0].legend(fontsize=8); axs[0].grid(alpha=0.3)
axs[1].scatter(win_train.numpy(), J_train.numpy(), s=6, c="gray", alpha=0.25, label="training plans")
axs[1].scatter(x_bon[:, 1].sum((1, 2)).numpy(), J_bon.numpy(), s=16, c="k", marker="^", label=f"best-of-{NB}")
axs[1].scatter(runs["full, s=2"]["win"].numpy(), runs["full, s=2"]["J"].numpy(), s=14, c="C3", label="guided full s=2")
axs[1].scatter(runs["layout-only, s=2"]["win"].numpy(), runs["layout-only, s=2"]["J"].numpy(), s=14, c="C0", label="guided layout-only s=2")
axs[1].set_xlabel("window cells"); axs[1].set_ylabel("mean indoor T [°C]"); axs[1].legend(fontsize=8)
plt.tight_layout(); plt.show()



# ## 6. Findings
#
# 1. **The diffusion model learns what a floor plan is.** A 0.98 M-parameter U-Net trained for 19.5 min on a laptop CPU, on 8000 procedural plans and with no physics in training, produces plans that pass the geometric validity check (closed facade, windows only on the facade, no stray wall specks) 89.6 % of the time.
# 2. **Physics guidance makes the houses warmer, steadily and reliably.** All settings start from the same noise. At fixed heating power, the mean indoor temperature rises by +1.64, +2.61 and +2.87 °C for guidance scales s = 0.5, 1 and 2, and 96–98 % of individual plans improve. Validity stays at 92–96 %, so the guidance does not break the plans.
# 3. **Where the gain comes from.** Full guidance mainly shrinks the glazing (window cells 25.7 → 20.2). This is the dominant physics: in the training data, mean temperature and window area are correlated at −0.94. With *layout-only* guidance the window area is unchanged (26.2 cells), yet the plans still gain +1.74 °C by rearranging interior walls. In the temperature-vs-window-area scatter, these plans sit above the training cloud, i.e. they are warmer than training plans with the same glazing. The price is a lower validity (87.5 %, more stray wall fragments).
# 4. **Cost.** Guidance needs one differentiable heat solve, plus its backward pass, per denoising step: 127 s instead of 22 s for 48 plans.
# 5. **Baseline: best-of-N at equal compute (section 5b).** A guided batch costs about 5× an unguided one, so the fair baseline keeps the warmest valid plan out of N = 5 unguided ones. It gains +3.18 °C, slightly more than full guidance (+2.87 °C), which matches best-of-4. Both get there mainly through fewer windows (19.8 and 20.2 window cells), i.e. by moving *along* the temperature–window trade-off of the training data. Selection cannot leave that trade-off: in the temperature-vs-window-area scatter, the layout-only guided plans sit *above* the training cloud (warmer at the same glazing), because guidance edits plans instead of picking among them. The honest conclusion at this scale: for the plain objective, cheap selection does as well as guidance. Guidance pays off when the objective is constrained (here, keep the windows) or when the target lies outside what the model normally samples.
#
# **Limitations and next steps.** The physics is 2-D steady conduction in plan view with uniform floor heating. Daylight, ventilation and room connectivity (doors) are not scored, so pure thermal guidance happily trades daylight for warmth. A daylight or connectivity term could be added to the objective, or used as a constraint. The dense solve could be replaced by a trained FNO surrogate (lecture 7) to make guidance cheaper.


# ## 7. References
#
# [1] M. A. Shabani, S. Hosseini, Y. Furukawa. *HouseDiffusion: Vector Floorplan Generation via a Diffusion Model with Discrete and Continuous Denoising.* CVPR 2023, pp. 5466–5475. arXiv:2211.13287.
# — Representative floor-plan diffusion model; evaluated on realism, diversity and compatibility with the input graph, not on building performance.
#
# [2] P. Zeng, Y. Dai, J. Yin, et al. *GreenPlanner: Practical Floorplan Layout Generation via an Energy-Aware and Function-Feasible Generative Framework.* arXiv:2512.00406, 2025 (preprint).
# — Notes that existing generators produce visually plausible layouts that often violate key constraints for lack of automated evaluation; uses a learned energy/feasibility evaluator. This project instead takes the gradient of a PDE solver directly.
#
# [3] P. Dhariwal, A. Nichol. *Diffusion Models Beat GANs on Image Synthesis.* NeurIPS 2021. arXiv:2105.05233.
# — Classifier guidance: steering diffusion sampling with the gradient of an external model.
#
# [4] H. Chung, J. Kim, M. T. McCann, M. L. Klasky, J. C. Ye. *Diffusion Posterior Sampling for General Noisy Inverse Problems.* ICLR 2023. arXiv:2209.14687.
# — Guidance through the gradient of a known forward model evaluated on the denoised estimate $\hat x_0$, closest to the guidance used here.
#
# [5] F. Mazé, F. Ahmed. *Diffusion Models Beat GANs on Topology Optimization.* AAAI 2023, 37(8), pp. 9108–9116. arXiv:2208.09591.
# — Performance- and constraint-guided diffusion for structural design: a precedent for physics-aware guidance in engineering.
#
# [6] J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020. arXiv:2006.11239.
# — The DDPM training objective and posterior step used in section 3–4.
