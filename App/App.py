import tkinter as tk
import customtkinter
from PIL import Image, ImageTk
import webbrowser
import numpy as np
import threading
import traceback

# =============================
# Utility: pretty formatting
# =============================
def _fmt_bounds(lb, ub):
    lb = np.asarray(lb)
    ub = np.asarray(ub)
    if lb.shape == () and ub.shape == ():
        return f"[{lb:.4g}, {ub:.4g}]"
    try:
        return "[" + ", ".join(f"{a:.4g}" for a in lb) + "] × [" + ", ".join(f"{b:.4g}" for b in ub) + "]"
    except Exception:
        return f"[{lb}, {ub}]"

# ==================================
# Objective functions (to MINIMIZE)
# GA will maximize fitness = -objective(x)
# PSO will minimize objective(x)
# ==================================
# ---- Unimodal (1..23) ----
def f_sphere(x):
    x = np.asarray(x)
    return np.sum(x**2)

def f_quartic(x):
    x = np.asarray(x)
    n = len(x)
    # classic noisy Quartic
    return np.sum((np.arange(1, n+1)) * (x**4)) + np.random.rand()

def f_powell_sum(x):
    x = np.asarray(x)
    return np.sum(np.abs(x)**(np.arange(1, len(x)+1)))

def f_schwefel_2_20(x):
    x = np.asarray(x)
    return np.sum(np.abs(x))

def f_schwefel_2_21(x):
    x = np.asarray(x)
    return np.max(np.abs(x))

def f_step(x):
    x = np.asarray(x)
    return np.sum(np.floor(np.abs(x)))

def f_stepint(x):
    x = np.asarray(x)
    return 25 + np.sum(np.floor(x))

def f_schwefel_1_2(x):
    x = np.asarray(x)
    c = np.cumsum(x)
    return np.sum(c**2)

def f_schwefel_2_22(x):
    x = np.asarray(x)
    return np.sum(np.abs(x)) + np.prod(np.abs(x))

def f_schwefel_2_23(x):
    x = np.asarray(x)
    return np.sum(x**10)

def f_rosenbrock(x, a=1.0, b=100.0):
    x = np.asarray(x)
    return np.sum(b * (x[1:] - x[:-1]**2)**2 + (a - x[:-1])**2)

def f_brown(x):
    x = np.asarray(x)
    s = 0.0
    for i in range(len(x)-1):
        s += (x[i]**2)**(x[i+1]**2 + 1) + (x[i+1]**2)**(x[i]**2 + 1)
    return s

def f_dixon_price(x):
    x = np.asarray(x)
    n = len(x)
    term1 = (x[0] - 1)**2
    term2 = np.sum([i * (2*x[i]**2 - x[i-1])**2 for i in range(1, n)])
    return term1 + term2

def f_powell_singular(x):
    x = np.asarray(x)
    # assumes len(x) >= 4
    return (x[0] + 10*x[1])**2 + 5*(x[2]-x[3])**2 + (x[1]-2*x[2])**4 + 10*(x[0]-x[3])**4

def f_zakharov(x):
    x = np.asarray(x)
    n = len(x)
    sum1 = np.sum(x**2)
    sum2 = np.sum(0.5*np.arange(1, n+1)*x)
    return sum1 + sum2**2 + sum2**4

def f_xin_she_yang(x):
    x = np.asarray(x)
    n = len(x)
    eps = np.random.uniform(0, 1, n)
    return np.sum(eps * np.abs(x)**(np.arange(1, n+1)))

def f_three_hump_camel(x):
    x = np.asarray(x)
    x1, x2 = x
    return 2*x1**2 - 1.05*x1**4 + (x1**6)/6 + x1*x2 + x2**2

def f_beale(x):
    x = np.asarray(x)
    x1, x2 = x
    return (1.5 - x1 + x1*x2)**2 + (2.25 - x1 + x1*x2**2)**2 + (2.625 - x1 + x1*x2**3)**2

def f_booth(x):
    x = np.asarray(x)
    x1, x2 = x
    return (x1 + 2*x2 - 7)**2 + (2*x1 + x2 - 5)**2

def f_brent(x):
    x = np.asarray(x)
    x1, x2 = x
    return (x1 + 10)**2 + (x2 + 10)**2 + np.exp(-x1**2 - x2**2)

def f_matyas(x):
    x = np.asarray(x)
    x1, x2 = x
    return 0.26*(x1**2 + x2**2) - 0.48*x1*x2

def f_schaffer_n4(x):
    x = np.asarray(x)
    x1, x2 = x
    num = np.cos(np.sin(abs(x1**2 - x2**2)))**2 - 0.5
    den = (1 + 0.001*(x1**2 + x2**2))**2
    return 0.5 + num/den

def f_leon(x):
    x = np.asarray(x)
    x1, x2 = x
    return 100*(x2 - x1**3)**2 + (1 - x1)**2

# ---- Multimodal (24..45) ----
def f_schwefel_226(x):
    x = np.asarray(x)
    # classic version uses 418.9829*n - sum(x*sin(sqrt(|x|)))
    # here we keep a common variant (no constant); still valid to optimize
    return -np.sum(x * np.sin(np.sqrt(np.abs(x))))

def f_rastrigin(x):
    x = np.asarray(x)
    n = len(x)
    return 10*n + np.sum(x**2 - 10*np.cos(2*np.pi*x))

def f_periodic(x):
    x = np.asarray(x)
    return 1 + np.sum(np.sin(x)**2) - 0.1*np.exp(np.sum(x**2))

def f_qing(x):
    x = np.asarray(x)
    return np.sum((x**2 - np.arange(1, len(x)+1))**2)

def f_alpine_n1(x):
    x = np.asarray(x)
    return np.sum(np.abs(x*np.sin(x) + 0.1*x))

def f_ackley(x, a=20, b=0.2, c=2*np.pi):
    x = np.asarray(x)
    n = len(x)
    return -a*np.exp(-b*np.sqrt(np.sum(x**2)/n)) - np.exp(np.sum(np.cos(c*x))/n) + a + np.e

def f_salomon(x):
    x = np.asarray(x)
    r = np.sqrt(np.sum(x**2))
    return 1 - np.cos(2*np.pi*r) + 0.1*r

def f_styblinski_tang(x):
    x = np.asarray(x)
    return 0.5*np.sum(x**4 - 16*x**2 + 5*x)

def f_griewank(x):
    x = np.asarray(x)
    return np.sum(x**2)/4000 - np.prod(np.cos(x/np.sqrt(np.arange(1, len(x)+1)))) + 1

def f_xin_she_yang_n4(x):
    x = np.asarray(x)
    term1 = np.sum(np.sin(x)**2) - np.exp(-np.sum(x**2))
    term2 = np.exp(-np.sum(np.sin(np.sqrt(np.abs(x)))**2))
    return term1 * term2

def f_xin_she_yang_n2(x):
    x = np.asarray(x)
    return np.sum(np.abs(x)) * np.exp(-np.sum(np.sin(x**2)))

def f_generalized_penalized(x):
    x = np.asarray(x)
    y = 1 + (x + 1)/4
    term1 = (np.sin(np.pi*y[0]))**2
    term2 = np.sum((y[:-1]-1)**2 * (1 + 10*(np.sin(np.pi*y[1:]))**2))
    term3 = (y[-1]-1)**2 * (1 + (np.sin(2*np.pi*y[-1]))**2)
    term4 = 10*np.sum(np.maximum(0, np.abs(x) - 1))
    return term1 + term2 + term3 + term4

def f_egg_crate(x):
    x = np.asarray(x)
    return x[0]**2 + x[1]**2 + 25*(np.sin(x[0])**2 + np.sin(x[1])**2)

def f_ackley_n3(x):
    x = np.asarray(x)
    x1, x2 = x
    return -200*np.exp(-0.2*np.sqrt(x1**2 + x2**2)) + 5*np.exp(np.cos(3*x1) + np.sin(3*x2))

def f_adjiman(x):
    x = np.asarray(x)
    x1, x2 = x
    return np.cos(x1)*np.sin(x2) - x1/(x2**2 + 1)

def f_bird(x):
    x = np.asarray(x)
    x1, x2 = x
    return np.sin(x1)*np.exp((1-np.cos(x2))**2) + np.cos(x2)*np.exp((1-np.sin(x1))**2) + (x1-x2)**2

def f_six_hump_camel_back(x):
    x = np.asarray(x)
    x1, x2 = x
    return (4 - 2.1*x1**2 + (x1**4)/3)*x1**2 + x1*x2 + (-4 + 4*x2**2)*x2**2

def f_branin_rcos(x):
    x = np.asarray(x)
    a = 1
    b = 5.1/(4*np.pi**2)
    c = 5/np.pi
    r = 6
    s = 10
    t = 1/(8*np.pi)
    x1, x2 = x
    return a*(x2 - b*x1**2 + c*x1 - r)**2 + s*(1-t)*np.cos(x1) + s

def f_hartman1(x):
    x = np.asarray(x)
    alpha = np.array([1.0, 1.2, 3.0, 3.2])
    A = np.array([[3.0, 10, 30],
                  [0.1, 10, 35],
                  [3.0, 10, 30],
                  [0.1, 10, 35]])
    P = 1e-4*np.array([[3689, 1170, 2673],
                       [4699, 4387, 7470],
                       [1091, 8732, 5547],
                       [381, 5743, 8828]])
    return -np.sum(alpha * np.exp(-np.sum(A*(x-P)**2, axis=1)))

def f_hartman2(x):
    x = np.asarray(x)
    alpha = np.array([1.0, 1.2, 3.0, 3.2])
    A = np.array([[10, 3, 17, 3.5, 1.7, 8],
                  [0.05, 10, 17, 0.1, 8, 14],
                  [3, 3.5, 1.7, 10, 17, 8],
                  [17, 8, 0.05, 10, 0.1, 14]])
    P = 1e-4*np.array([[1312, 1696, 5569, 124, 8283, 5886],
                       [2329, 4135, 8307, 3736, 1004, 9991],
                       [2348, 1451, 3522, 2883, 3047, 6650],
                       [4047, 8828, 8732, 5743, 1091, 381]])
    return -np.sum(alpha * np.exp(-np.sum(A*(x-P)**2, axis=1)))

def f_cross_in_tray(x):
    x = np.asarray(x)
    x1, x2 = x
    abs_term = np.abs(np.sin(x1)*np.sin(x2) * np.exp(np.abs(100 - np.sqrt(x1**2 + x2**2)/np.pi)))
    return -0.0001 * (abs_term + 1)**0.1

def f_bartels_conn(x):
    x = np.asarray(x)
    x1, x2 = x
    return np.abs(x1**2 + x2**2 + x1*x2) + np.abs(np.sin(x1)) + np.abs(np.cos(x2))

# =============================
# Registries (name, func, dim, bounds, target)
# =============================
UNIMODAL = {
    1:  {"name": "Sphere",                 "fn": f_sphere,              "dim": 30, "lb": -6,    "ub": 6,    "target": 1e-4},
    2:  {"name": "Quartic",                "fn": f_quartic,             "dim": 30, "lb": -1.28, "ub": 1.28, "target": 1e-4},
    3:  {"name": "Powell Sum",             "fn": f_powell_sum,          "dim": 30, "lb": -1,    "ub": 1,    "target": 1e-4},
    4:  {"name": "Schwefel 2.20",          "fn": f_schwefel_2_20,      "dim": 30, "lb": -100,  "ub": 100,  "target": 1e-4},
    5:  {"name": "Schwefel 2.21",          "fn": f_schwefel_2_21,      "dim": 30, "lb": -100,  "ub": 100,  "target": 1e-4},
    6:  {"name": "Step Function",          "fn": f_step,                "dim": 30, "lb": -100,  "ub": 100,  "target": 1e-4},
    7:  {"name": "Stepint Function",       "fn": f_stepint,             "dim": 30, "lb": -5.12, "ub": 5.12, "target": 1e-4},
    8:  {"name": "Schwefel 1.2",           "fn": f_schwefel_1_2,       "dim": 30, "lb": -100,  "ub": 100,  "target": 1e-4},
    9:  {"name": "Schwefel 2.22",          "fn": f_schwefel_2_22,      "dim": 30, "lb": -100,  "ub": 100,  "target": 1e-4},
    10: {"name": "Schwefel 2.23",          "fn": f_schwefel_2_23,      "dim": 30, "lb": -10,   "ub": 10,   "target": 1e-4},
    11: {"name": "Rosenbrock",             "fn": f_rosenbrock,          "dim": 30, "lb": -5,    "ub": 10,   "target": 1e-4},
    12: {"name": "Brown",                  "fn": f_brown,               "dim": 30, "lb": -1,    "ub": 4,    "target": 1e-4},
    13: {"name": "Dixon-Price",            "fn": f_dixon_price,        "dim": 30, "lb": -10,   "ub": 10,   "target": 1e-4},
    14: {"name": "Powell's Singular",      "fn": f_powell_singular,     "dim": 30, "lb": -10,   "ub": 10,   "target": 1e-4},
    15: {"name": "Zakharov",               "fn": f_zakharov,            "dim": 30, "lb": -5,    "ub": 10,   "target": 1e-4},
    16: {"name": "Xin-She Yang",           "fn": f_xin_she_yang,        "dim": 30, "lb": -20,   "ub": 20,   "target": 1e-4},
    17: {"name": "Three-Hump Camel-Back",  "fn": f_three_hump_camel,    "dim": 2,  "lb": -5,    "ub": 5,    "target": 1e-4},
    18: {"name": "Beale",                  "fn": f_beale,               "dim": 2,  "lb": -4.5,  "ub": 4.5,  "target": 1e-4},
    19: {"name": "Booth",                  "fn": f_booth,               "dim": 2,  "lb": -10,   "ub": 10,   "target": 1e-4},
    20: {"name": "Brent",                  "fn": f_brent,               "dim": 2,  "lb": -10,   "ub": 10,   "target": 1e-4},
    21: {"name": "Matyas",                 "fn": f_matyas,              "dim": 2,  "lb": -10,   "ub": 10,   "target": 1e-4},
    22: {"name": "Schaffer N.4",           "fn": f_schaffer_n4,         "dim": 2,  "lb": -100,  "ub": 100,  "target": 2.9257e-1},
    23: {"name": "Leon",                   "fn": f_leon,                "dim": 2,  "lb": -1.2,  "ub": 1.2,  "target": 1e-4},
}

MULTIMODAL = {
    24: {"name": "Schwefel's No.2.26",     "fn": f_schwefel_226,        "dim": 30, "lb": -500,  "ub": 500,  "target": 1e-3},
    25: {"name": "Rastrigin",              "fn": f_rastrigin,           "dim": 30, "lb": -5.12, "ub": 5.12, "target": 1e-3},
    26: {"name": "Periodic",               "fn": f_periodic,            "dim": 30, "lb": -10,   "ub": 10,   "target": 0.9},
    27: {"name": "Qing",                   "fn": f_qing,                "dim": 30, "lb": -500,  "ub": 500,  "target": 1e-3},
    28: {"name": "Alpine N.1",             "fn": f_alpine_n1,           "dim": 30, "lb": -10,   "ub": 10,   "target": 1e-3},
    29: {"name": "Ackley",                 "fn": f_ackley,              "dim": 30, "lb": -32,   "ub": 32,   "target": 1e-3},
    30: {"name": "Salomon",                "fn": f_salomon,             "dim": 30, "lb": -100,  "ub": 100,  "target": 1e-3},
    31: {"name": "Styblinski-Tang",        "fn": f_styblinski_tang,     "dim": 30, "lb": -5,    "ub": 5,    "target": None},
    32: {"name": "Griewank",               "fn": f_griewank,            "dim": 30, "lb": -100,  "ub": 100,  "target": 1e-3},
    33: {"name": "Xin-She Yang N.4",       "fn": f_xin_she_yang_n4,     "dim": 30, "lb": -10,   "ub": 10,   "target": -1.0},
    34: {"name": "Xin-She Yang N.2",       "fn": f_xin_she_yang_n2,     "dim": 30, "lb": -2*np.pi, "ub": 2*np.pi, "target": 1e-3},
    35: {"name": "Generalized Penalized",  "fn": f_generalized_penalized,"dim": 30, "lb": -50,   "ub": 50,   "target": 1e-3},
    36: {"name": "Egg Crate",              "fn": f_egg_crate,           "dim": 2,  "lb": -np.pi,"ub": np.pi, "target": 1e-3},
    37: {"name": "Ackley N.3",             "fn": f_ackley_n3,           "dim": 2,  "lb": -5,    "ub": 5,    "target": -195.629},
    38: {"name": "Adjiman",                "fn": f_adjiman,             "dim": 2,  "lb": -1,    "ub": 2,    "target": -2.02181},
    39: {"name": "Bird",                   "fn": f_bird,                "dim": 2,  "lb": -2*np.pi, "ub": 2*np.pi, "target": -106.7645},
    40: {"name": "Six-Hump Camel-Back",    "fn": f_six_hump_camel_back, "dim": 2,  "lb": -5,    "ub": 5,    "target": -1.0316},
    41: {"name": "Branin's RCOS",          "fn": f_branin_rcos,         "dim": 2,  "lb": np.array([-5, 0]), "ub": np.array([10, 15]), "target": 0.39788},
    42: {"name": "Hartman No.1",            "fn": f_hartman1,            "dim": 3,  "lb": 0,     "ub": 1,    "target": -3.8627},
    43: {"name": "Hartman No.2",            "fn": f_hartman2,            "dim": 6,  "lb": 0,     "ub": 1,    "target": -3.3223},
    44: {"name": "Cross-in-Tray",          "fn": f_cross_in_tray,       "dim": 2,  "lb": -10,   "ub": 10,   "target": -2.0626},
    45: {"name": "Bartels Conn",           "fn": f_bartels_conn,        "dim": 2,  "lb": -500,  "ub": 500,  "target": 1.0},
}

# =============================
# Genetic Algorithm (maximize fitness = -objective)
# =============================
def _ga_run(objective, dim, lb, ub, generations=500, pop_size=None, mutation_rate=0.01, elitism=2, repeats=3):
    lb = np.asarray(lb)
    ub = np.asarray(ub)
    if lb.shape == ():
        lb = np.full(dim, float(lb))
    if ub.shape == ():
        ub = np.full(dim, float(ub))
    if pop_size is None:
        pop_size = max(30, 2*dim)

    def create_chrom():
        return np.random.uniform(lb, ub)

    def fitness_of(pop):
        # fitness = -objective
        return -np.array([objective(ind) for ind in pop])

    def proportional_selection(pop, fit):
        # shift to positive
        m = fit.min()
        probs = (fit - m + 1e-9)
        probs /= probs.sum()
        idx = np.random.choice(len(pop), p=probs)
        return pop[idx]

    def crossover_wac(p1, p2, alpha=0.5):
        c1 = alpha*p1 + (1-alpha)*p2
        c2 = alpha*p2 + (1-alpha)*p1
        return c1, c2

    def mutate(ch):
        mask = np.random.rand(dim) < mutation_rate
        if np.any(mask):
            ch[mask] = np.random.uniform(lb[mask], ub[mask])
        return ch

    best_values = []
    best_points = []

    for _ in range(repeats):
        pop = np.array([create_chrom() for _ in range(pop_size)])
        best_fit = -np.inf
        stall = 0
        stall_limit = max(200, generations//4)

        for g in range(generations):
            fit = fitness_of(pop)
            # elitism
            elite_idx = np.argsort(fit)[-elitism:]
            elites = pop[elite_idx].copy()

            # track best
            if fit.max() > best_fit:
                best_fit = fit.max()
                stall = 0
            else:
                stall += 1

            # build next population
            next_pop = [*elites]
            while len(next_pop) < pop_size:
                p1 = proportional_selection(pop, fit)
                p2 = proportional_selection(pop, fit)
                if np.random.rand() < 0.75:
                    c1, c2 = crossover_wac(p1, p2, 0.5)
                else:
                    c1, c2 = p1.copy(), p2.copy()
                next_pop.append(mutate(c1))
                if len(next_pop) < pop_size:
                    next_pop.append(mutate(c2))
            pop = np.array(next_pop)

            if stall >= stall_limit:
                break

        # final best
        fit = fitness_of(pop)
        bi = np.argmax(fit)
        best_values.append(-fit[bi])  # back to objective value
        best_points.append(pop[bi].copy())

    best_values = np.array(best_values)
    best = best_values.min()
    mean = best_values.mean()
    std = best_values.std()
    # point with best (min) value
    bi = int(np.argmin(best_values))
    xbest = best_points[bi]
    return best, mean, std, xbest

# =============================
# Particle Swarm Optimization (minimize objective)
# =============================
def _pso_run(objective, dim, lb, ub, iterations=500, pop_size=None, repeats=5):
    lb = np.asarray(lb)
    ub = np.asarray(ub)
    if lb.shape == ():
        lb = np.full(dim, float(lb))
    if ub.shape == ():
        ub = np.full(dim, float(ub))
    if pop_size is None:
        pop_size = max(30, dim)

    w, c1, c2 = 0.74, 1.42, 1.42
    stall_limit = max(400, iterations//2)
    eps = 1e-6

    best_values = []
    best_points = []

    for _ in range(repeats):
        pos = np.random.uniform(lb, ub, size=(pop_size, dim))
        vel = np.random.uniform(-(ub-lb), (ub-lb), size=(pop_size, dim))

        pbest_pos = pos.copy()
        pbest_val = np.array([objective(p) for p in pos])

        gi = int(np.argmin(pbest_val))
        gbest_pos = pbest_pos[gi].copy()
        gbest_val = float(pbest_val[gi])
        stall = 0

        for it in range(iterations):
            r1 = np.random.rand(pop_size, dim)
            r2 = np.random.rand(pop_size, dim)
            vel = w*vel + c1*r1*(pbest_pos - pos) + c2*r2*(gbest_pos - pos)
            pos = pos + vel
            pos = np.minimum(np.maximum(pos, lb), ub)

            vals = np.array([objective(p) for p in pos])
            improved = vals < pbest_val
            pbest_val[improved] = vals[improved]
            pbest_pos[improved] = pos[improved]

            gi = int(np.argmin(pbest_val))
            new_best = float(pbest_val[gi])
            if new_best + eps < gbest_val:
                gbest_val = new_best
                gbest_pos = pbest_pos[gi].copy()
                stall = 0
            else:
                stall += 1

            if stall >= stall_limit:
                break

        best_values.append(gbest_val)
        best_points.append(gbest_pos.copy())

    best_values = np.array(best_values)
    best = best_values.min()
    mean = best_values.mean()
    std = best_values.std()
    bi = int(np.argmin(best_values))
    xbest = best_points[bi]
    return best, mean, std, xbest

# =============================
# Original Info/Contact (unchanged)
# =============================
class InfoPage(customtkinter.CTkToplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.image_references = []
        self.title("Info Page")
        sw = self.winfo_screenwidth(); sh = self.winfo_screenheight()
        self.geometry(f"{sw}x{sh}")
        self.text_widget = tk.Text(self, wrap="word", font=("Arial", 16), padx=10, pady=10)
        self.text_widget.pack(fill="both", expand=True, padx=10, pady=10)
        self.html_content = """
"""
        self.display_html_like_content(self.text_widget, self.html_content)
        self.text_widget.config(state="disabled")

    def display_html_like_content(self, text_widget, content):
        text_widget.config(state="normal")
        lines = content.strip().split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                text_widget.insert("end", "\n"); continue
            if "InsertImage1.1" in line:
                self.insert_image(text_widget, "./IMG_8565.jpg"); continue
            elif "InsertImage1.2" in line:
                self.insert_image(text_widget, "./IMG_8566.jpg"); continue
            text_widget.insert("end", line + "\n")
        text_widget.insert("end", "\n")
        text_widget.config(state="disabled")

    def insert_image(self, text_widget, path):
        try:
            img = Image.open(path).resize((400, 300))
            photo = ImageTk.PhotoImage(img)
            self.image_references.append(photo)
            text_widget.image_create("end", image=photo)
            text_widget.insert("end", "\n")
        except Exception as e:
            text_widget.insert("end", f"[Image not found: {path}] {e}\n")

class ContactCard(customtkinter.CTkFrame):
    def __init__(self, master, img_path, email, github, **kwargs):
        super().__init__(master, corner_radius=12, fg_color=("gray95", "#2b2b2b"), **kwargs)
        self.grid_columnconfigure(0, weight=1)
        img = customtkinter.CTkImage(light_image=Image.open(img_path), size=(200, 200))
        customtkinter.CTkLabel(self, image=img, text="").grid(row=0, column=0, padx=16, pady=(16, 8))
        link_font  = customtkinter.CTkFont(size=14, underline=True)
        link_color = ("#1D4ED8", "#93C5FD")
        email_lbl = customtkinter.CTkLabel(self, text=email, font=link_font,
                                 text_color=link_color, cursor="hand2",
                                 wraplength=260, anchor="center")
        email_lbl.grid(row=1, column=0, padx=16, pady=(0, 6), sticky="ew")
        email_lbl.bind("<Button-1>", lambda e: webbrowser.open_new(f"mailto:{email}"))
        gh_lbl = customtkinter.CTkLabel(self, text="GitHub profile", font=link_font,
                              text_color=link_color, cursor="hand2", anchor="center")
        gh_lbl.grid(row=2, column=0, padx=16, pady=(0, 16), sticky="ew")
        gh_lbl.bind("<Button-1>", lambda e, url=github: webbrowser.open_new(url))

class ContactPage(customtkinter.CTkToplevel):
    def __init__(self, parent):
        super().__init__(parent)
        sw = self.winfo_screenwidth(); sh = self.winfo_screenheight()
        self.geometry(f"{sw}x{sh}"); self.minsize(900, 600)
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)
        self.grid_rowconfigure(2, weight=0)
        self.grid_rowconfigure(3, weight=1)
        self.grid_columnconfigure(0, weight=1)
        container = customtkinter.CTkFrame(self, fg_color="transparent")
        container.grid(row=1, column=0, sticky="nsew", padx=24, pady=0)
        container.grid_rowconfigure(0, weight=1)
        container.grid_rowconfigure(1, weight=0)
        container.grid_rowconfigure(2, weight=1)
        container.grid_columnconfigure((0,1,2), weight=1, uniform="col")
        contacts = [
            {"img_path": "./kiarash.jpeg",           "email": "kiarash.dadpour@gmail.com", "github": "https://github.com/KiarashDadpour"},
            {"img_path": "./IMG_8581.JPG",           "email": "assalmahmodi82@gmail.com",  "github": "https://github.com/AssalMahmodi"},
            {"img_path": "./2025-01-25 01.33.56.jpg","email": "pari041503@gmail.com",      "github": "https://github.com/pari041503"},
        ]
        for col, c in enumerate(contacts):
            card = ContactCard(container, **c, width=300, height=320)
            card.grid(row=1, column=col, padx=12, pady=12, sticky="n")
        customtkinter.CTkButton(self, text="Close", width=160, command=self.destroy).grid(row=3, column=0, pady=(150, 24), sticky="n")

# =============================
# Main App with GA/PSO integration
# =============================
class MyApp(customtkinter.CTk):
    def __init__(self):
        super().__init__()
        sw = self.winfo_screenwidth(); sh = self.winfo_screenheight()
        self.geometry(f"{sw}x{sh}")
        self.title("Genetic / PSO Benchmarks")

        # ====== Root grid ======
        self.rowconfigure(0, weight=0)
        self.rowconfigure(1, weight=1)
        self.columnconfigure(0, weight=1)

        # ====== Top menu ======
        self.Menu_Frame = customtkinter.CTkFrame(self, height=40)
        self.Menu_Frame.grid(row=0, column=0, columnspan=2, padx=5, pady=(5, 2.5), sticky="nsew")
        self.Menu_Frame_Label = customtkinter.CTkLabel(
            self.Menu_Frame, text="GENETIC/PSO", text_color=("#495155", "#D3D8DB"),
            font=customtkinter.CTkFont(size=20, weight="bold"), corner_radius=5, fg_color="transparent"
        )
        self.Menu_Frame_Label.grid(row=0, column=0, padx=10, pady=5, sticky="nw")
        self.Menu_Frame.columnconfigure(0, weight=0, minsize=1200)
        self.Menu_Frame.columnconfigure(1, weight=1)
        self.Menu_Frame.columnconfigure(2, weight=1)
        customtkinter.CTkButton(self.Menu_Frame, text="INFO", command=self.InfoPage).grid(row=0, column=1, padx=5, pady=5, sticky="nse")
        customtkinter.CTkButton(self.Menu_Frame, text="CONTACT US", command=self.ContactPage).grid(row=0, column=2, padx=10, pady=5, sticky="nse")

        # ====== Main area ======
        self.frame = customtkinter.CTkFrame(self)
        self.frame.grid(row=1, column=0, padx=10, pady=10, sticky="nsew")
        self.frame.rowconfigure(0, weight=1)
        self.frame.columnconfigure(0, weight=0, minsize=270)
        self.frame.columnconfigure(1, weight=0, minsize=350)
        self.frame.columnconfigure(2, weight=1)

        # Left: select
        self.select_frame = customtkinter.CTkFrame(self.frame)
        self.select_frame.grid(row=0, column=0, padx=10, pady=10, sticky="nsew")
        # Middle: functions
        self.func_frame = customtkinter.CTkFrame(self.frame)
        self.func_frame.grid(row=0, column=1, padx=10, pady=10, sticky="nsew")
        # Right: result
        self.result_frame = customtkinter.CTkFrame(self.frame)
        self.result_frame.grid(row=0, column=2, padx=10, pady=10, sticky="nsew")

        # State
        self.algo_var = tk.StringVar(value="genetic")  # 'genetic' | 'pso'
        self.mode_var = tk.StringVar(value="multi")    # 'multi' | 'uni'
        self.iter_var = tk.StringVar(value="500")      # iterations/generations

        self.multimodal_options = [
            "24: Schwefel's No.2.26         [-500, 500]",
            "25: Rastrigin                  [-5.12, 5.12]",
            "26: Periodic                   [-10, 10]",
            "27: Qing                       [-500, 500]",
            "28: Alpine N.1                 [-10, 10]",
            "29: Ackley                     [-32, 32]",
            "30: Salomon                    [-100, 100]",
            "31: Styblinski-Tang            [-5, 5]",
            "32: Griewank                   [-100, 100]",
            "33: Xin-She Yang N.4           [-10, 10]",
            "34: Xin-She Yang N.2           [-2π, 2π]",
            "35: Generalized Penalized      [-50, 50]",
            "36: Egg Crate                  (n=2, range [-π, π])",
            "37: Ackley N.3                 (n=2, range [-5, 5])",
            "38: Adjiman                    (n=2, range [-1, 2])",
            "39: Bird                       (n=2, range [-2π, 2π])",
            "40: Six-Hump Camel-Back        (n=2, range [-5, 5])",
            "41: Branin's RCOS              (n=2, range [-5, 10])",
            "42: Hartman's  No.1            (n=3, range [0, 1])",
            "43: Hartman's  No.2            (n=6, range [0, 1])",
            "44: Cross-in-Tray              (n=2, range [-10, 10])",
            "45: Bartels Conn               (n=2, range [-500, 500])",
        ]
        self.unimodal_options = [
            "1 : Sphere                 [-6, 6]",
            "2 : Quartic                [-1.28, 1.28]",
            "3 : Powell Sum             [-1, 1]",
            "4 : Schwefel 2.20          [-100, 100]",
            "5 : Schwefel 2.21          [-100, 100]",
            "6 : Step Function          [-100, 100]",
            "7 : Stepint Function       [-5.12, 5.12]",
            "8 : Schwefel No.1.2        [-100, 100]",
            "9 : Schwefel 2.22          [-100, 100]",
            "10: Schwefel 2.23          [-10, 10]",
            "11: Rosenbrock             [-30, 30]",
            "12: Brown                  [-1, 4]",
            "13: Dixon-Price            [-10, 10]",
            "14: Powell's Singular      [-10, 10]",
            "15: Zakharov               [-5, 10]",
            "16: Xin-She Yang           [-20, 20]",
            "17: Three-Hump Camel-Back  [-5, 5]",
            "18: Beale                  [-4.5, 4.5]",
            "19: Booth                  [-10, 10]",
            "20: Brent                  [-10, 10]",
            "21: Matyas                 [-10, 10]",
            "22: Schaffer N.4           [-100, 100]",
            "23: Leon                   [-1.2, 1.2]",
        ]

        self._build_select_frame()
        self._build_func_frame()
        self._build_result_frame()

    # ---------- Pages ----------
    def InfoPage(self):
        InfoPage(self)

    def ContactPage(self):
        ContactPage(self)

    # ---------- UI builders ----------
    def _build_select_frame(self):
        f = self.select_frame
        f.grid_rowconfigure(0, weight=0)
        f.grid_rowconfigure(1, weight=0)
        f.grid_rowconfigure(2, weight=0)
        f.grid_rowconfigure(3, weight=1)
        f.grid_columnconfigure(0, weight=1)

        customtkinter.CTkLabel(f, text="SELECT", font=customtkinter.CTkFont(size=16, weight="bold")).grid(row=0, column=0, padx=8, pady=(8,4), sticky="w")

        algo_box = customtkinter.CTkFrame(f)
        algo_box.grid(row=1, column=0, padx=8, pady=8, sticky="new")
        algo_box.grid_columnconfigure((0,1,2), weight=1)
        customtkinter.CTkLabel(algo_box, text="Algorithm").grid(row=0, column=0, padx=6, pady=(6,2), sticky="w")
        customtkinter.CTkRadioButton(algo_box, text="Genetic", variable=self.algo_var, value="genetic").grid(row=1, column=0, padx=6, pady=6, sticky="w")
        customtkinter.CTkRadioButton(algo_box, text="PSO",     variable=self.algo_var, value="pso").grid(row=1, column=1, padx=6, pady=6, sticky="w")

        mode_box = customtkinter.CTkFrame(f)
        mode_box.grid(row=2, column=0, padx=8, pady=8, sticky="new")
        mode_box.grid_columnconfigure((0,1,2), weight=1)
        customtkinter.CTkLabel(mode_box, text="Problem Type").grid(row=0, column=0, padx=6, pady=(6,2), sticky="w")
        customtkinter.CTkRadioButton(mode_box, text="Multi-modal", variable=self.mode_var, value="multi", command=self._on_mode_change).grid(row=1, column=0, padx=6, pady=6, sticky="w")
        customtkinter.CTkRadioButton(mode_box, text="Uni-modal",   variable=self.mode_var, value="uni",   command=self._on_mode_change).grid(row=1, column=1, padx=6, pady=6, sticky="w")

        iter_box = customtkinter.CTkFrame(f)
        iter_box.grid(row=3, column=0, padx=8, pady=8, sticky="new")
        iter_box.grid_columnconfigure(0, weight=1)
        customtkinter.CTkLabel(iter_box, text="Iterations/Generations").grid(row=0, column=0, padx=6, pady=(6,2), sticky="w")
        vcmd = (self.register(self._validate_int), "%P")
        self.iter_entry = customtkinter.CTkEntry(iter_box, textvariable=self.iter_var, placeholder_text="Enter iterations", validate="key", validatecommand=vcmd)
        self.iter_entry.grid(row=1, column=0, padx=6, pady=(2,8), sticky="ew")

    def _build_func_frame(self):
        f = self.func_frame
        f.grid_columnconfigure(0, weight=1)
        for r in range(5): f.grid_rowconfigure(r, weight=(1 if r==3 else 0))
        customtkinter.CTkLabel(f, text="FITNESS FUNCTIONS", font=customtkinter.CTkFont(size=16, weight="bold")).grid(row=0, column=0, padx=8, pady=(8, 4), sticky="w")

        multi_box = customtkinter.CTkFrame(f); multi_box.grid(row=1, column=0, padx=8, pady=6, sticky="new")
        multi_box.grid_columnconfigure(0, weight=1)
        customtkinter.CTkLabel(multi_box, text="Multi-modal").grid(row=0, column=0, padx=6, pady=(6, 2), sticky="w")
        self.cb_multi = customtkinter.CTkComboBox(multi_box, values=self.multimodal_options, state="readonly", width=320)
        self.cb_multi.grid(row=1, column=0, padx=6, pady=(2, 8), sticky="ew")
        if self.multimodal_options:
            self.cb_multi.set(self.multimodal_options[0])

        uni_box = customtkinter.CTkFrame(f); uni_box.grid(row=2, column=0, padx=8, pady=6, sticky="new")
        uni_box.grid_columnconfigure(0, weight=1)
        customtkinter.CTkLabel(uni_box, text="Uni-modal").grid(row=0, column=0, padx=6, pady=(6, 2), sticky="w")
        self.cb_uni = customtkinter.CTkComboBox(uni_box, values=self.unimodal_options, state="readonly", width=320)
        self.cb_uni.grid(row=1, column=0, padx=6, pady=(2, 8), sticky="ew")
        if self.unimodal_options:
            self.cb_uni.set(self.unimodal_options[0])

        self._on_mode_change()

        btn_box = customtkinter.CTkFrame(f, fg_color="transparent")
        btn_box.grid(row=4, column=0, padx=8, pady=(6, 10), sticky="e")
        self.run_btn = customtkinter.CTkButton(btn_box, text="run", width=80, command=self._on_run)
        self.run_btn.grid(row=0, column=0, padx=4, pady=4, sticky="nsew")

    def _build_result_frame(self):
        f = self.result_frame
        f.grid_columnconfigure(0, weight=1)
        f.grid_rowconfigure(0, weight=0)
        f.grid_rowconfigure(1, weight=1)
        customtkinter.CTkLabel(f, text="RESULT", font=customtkinter.CTkFont(size=16, weight="bold")).grid(row=0, column=0, padx=8, pady=(8, 4), sticky="w")
        self.result_label = customtkinter.CTkLabel(f, text="", justify="left")
        self.result_label.grid(row=1, column=0, padx=8, pady=8, sticky="nw")

    # ---------- Helpers ----------
    def _on_mode_change(self):
        mode = self.mode_var.get()
        if mode == "multi":
            self.cb_multi.configure(state="readonly")
            self.cb_uni.configure(state="disabled")
        else:
            self.cb_multi.configure(state="disabled")
            self.cb_uni.configure(state="readonly")

    def _validate_int(self, proposed: str) -> bool:
        if proposed == "":
            return True
        return proposed.isdigit()

    def _parse_selected_id(self):
        text = self.cb_multi.get() if self.mode_var.get() == "multi" else self.cb_uni.get()
        try:
            # split before ':' and cast
            return int(text.split(":", 1)[0].strip())
        except Exception:
            return None

    def _on_run(self):
        algo = self.algo_var.get()
        mode = self.mode_var.get()
        iters_txt = self.iter_var.get().strip()
        if not iters_txt.isdigit() or int(iters_txt) <= 0:
            self.result_label.configure(text="⚠️ Iterations must be a positive integer.")
            return
        iterations = int(iters_txt)
        sel_id = self._parse_selected_id()
        registry = MULTIMODAL if mode == "multi" else UNIMODAL
        if sel_id not in registry:
            self.result_label.configure(text="⚠️ Could not recognize the selected function.")
            return
        settings = registry[sel_id]

        # UI feedback
        self.run_btn.configure(state="disabled")
        self.result_label.configure(text="Running… (this may take a moment for large iterations)")

        def worker():
            try:
                name = settings["name"]; fn = settings["fn"]; dim = settings["dim"]; lb = settings["lb"]; ub = settings["ub"]
                bounds_str = _fmt_bounds(lb, ub)
                # choose repeats conservatively
                repeats = 3 if dim <= 10 else 3
                if algo == "genetic":
                    best, mean, std, xbest = _ga_run(fn, dim, lb, ub, generations=iterations, repeats=repeats)
                else:
                    best, mean, std, xbest = _pso_run(fn, dim, lb, ub, iterations=iterations, repeats=repeats)
                # show only first few dims of xbest
                head = 6 if dim > 6 else dim
                xpreview = ", ".join(f"{v:.6g}" for v in xbest[:head]) + (" …" if dim > head else "")
                msg = (
                    f"Algorithm : {algo.upper()}\n"
                    f"Mode      : {'Multi-modal' if mode=='multi' else 'Uni-modal'}\n"
                    f"Function  : {sel_id} – {name}\n"
                    f"Dimension : {dim}\n"
                    f"Domain    : {bounds_str}\n"
                    f"Iterations: {iterations}, Repeats: {repeats}\n\n"
                    f"Best value: {best:.6f}\n"
                    f"Mean best : {mean:.6f}\n"
                    f"Std best  : {std:.6f}\n"
                    f"x* (head) : [{xpreview}]\n"
                )
            except Exception:
                msg = "❌ Error:\n" + traceback.format_exc()
            # marshal back to UI thread
            self.after(0, self._finish_run, msg)

        threading.Thread(target=worker, daemon=True).start()

    def _finish_run(self, message: str):
        self.result_label.configure(text=message)
        self.run_btn.configure(state="normal")

if __name__ == "__main__":
    app = MyApp()
    app.mainloop()
