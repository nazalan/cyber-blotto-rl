"""Finite, simultaneous allocation game with local observations."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog

# Tuple: attacker EPSS, defender EPSS, attacker history, defender history.
REGIMES = {"R0": (1, 1, 0, 0), "R1": (0, 1, 0, 1),
           "R2": (1, 0, 0, 0), "R3": (1, 1, 0, 1),
           "R4": (1, 0, 0, 1), "R5": (0, 1, 0, 0),
           "R6": (0, 0, 0, 0), "R7": (1, 1, 1, 0)}
ACTIONS = ("uniform", "proportional", "sqrt", "square", "top1", "top3",
           "top_half", "history_blend", "sticky", "sticky_value")
K = len(ACTIONS)


def share(values):
    x = np.asarray(values, dtype=float)
    total = x.sum()
    return x / total if total > 0 else np.full(len(x), 1 / len(x))


def integer_allocation(weights, budget):
    x = share(weights) * budget
    out = np.floor(x).astype(int)
    # Stable largest-remainder tie breaking using public slot order.
    order = np.argsort(-(x - out), kind="stable")
    out[order[:budget - int(out.sum())]] += 1
    assert (out >= 0).all() and out.sum() == budget
    return out


@dataclass(frozen=True)
class Day:
    date: object
    fields: tuple
    severity: np.ndarray
    raw: np.ndarray
    count: np.ndarray
    model: str
    source: str

    @property
    def weights(self):
        return share(self.raw)


def days_from_data(df, n, allow_gaps=False):
    days = []
    skipped = []
    for date, part in df.groupby("date", sort=True):
        if len(part) < n:
            skipped.append(str(date.date()))
            continue
        part = part.sort_values(["count", "field"], ascending=[False, True]).head(n)
        if part.risk.sum() <= 0:
            skipped.append(str(date.date()))
            continue
        days.append(Day(date, tuple(part.field), part.severity.to_numpy(float),
                        part.risk.to_numpy(float), part["count"].to_numpy(float),
                        str(part.model.iloc[0]), str(part.source.iloc[0])))
    if len(days) < 3:
        raise ValueError(f"Too few dates with {n} eligible fields")
    if not allow_gaps and (skipped or any((b.date-a.date).days != 1 for a,b in zip(days,days[1:]))):
        raise ValueError(f"Incomplete calendar ({len(skipped)} insufficient dates). Use --allow-gaps only for diagnostics.")
    return days, skipped


class History:
    def __init__(self):
        self.prev = [{}, {}]
        self.ema = [{}, {}]
        self.has_previous = False

    def aligned(self, role, fields, average=False):
        source = self.ema[role] if average else self.prev[role]
        return np.array([source.get(f, 0.) for f in fields])

    def update(self, fields, a, d, decay):
        for role, allocation in enumerate((a, d)):
            current = dict(zip(fields, map(float, allocation)))
            old = self.ema[role]
            self.ema[role] = {f: decay * old.get(f, 0.) + (1-decay)*current.get(f, 0.)
                              for f in old.keys() | current.keys()
                              if decay * old.get(f, 0.) + (1-decay)*current.get(f, 0.) > 1e-8}
            self.prev[role] = current
        self.has_previous = True


@dataclass(frozen=True)
class View:
    severity: np.ndarray
    count: np.ndarray
    value: np.ndarray
    opponent_history: np.ndarray
    own_prev: np.ndarray
    has_previous: bool
    epss: bool
    history: bool
    budget: int
    opponent_budget: int
    failure: float
    switching: float

    def features(self):
        # No hidden risk or opponent-allocation observation enters this vector.
        return np.concatenate([
            share(self.severity), share(self.count), self.value,
            self.opponent_history / max(1, self.opponent_budget),
            self.own_prev / self.budget,
            [self.epss, self.history, self.has_previous,
             self.budget/(self.budget+self.opponent_budget), self.failure, self.switching]
        ]).astype(np.float32)


def make_view(day, history, role, regime, budgets, failure, switching):
    sees_epss = bool(regime[role])
    sees_history = bool(regime[role + 2])
    return View(day.severity, day.count, share(day.raw if sees_epss else day.severity),
                history.aligned(1-role, day.fields, average=True) if sees_history else np.zeros(len(day.fields)),
                history.aligned(role, day.fields), history.has_previous,
                sees_epss, sees_history, budgets[role], budgets[1-role], failure, switching[role])


def candidates(view):
    w = view.value
    ranking = np.argsort(-w, kind="stable")
    n = len(w)

    def top(k):
        x = np.zeros(n)
        x[ranking[:min(k, n)]] = 1
        return x

    hist = view.opponent_history
    counter = 0.5*w + 0.5*share(hist) if view.history and hist.sum() else w
    # Retain as much existing allocation as possible; missing mass distributed by current value.
    previous = view.own_prev + max(0, view.budget-view.own_prev.sum()) * w
    sticky = share(previous) if view.has_previous else w
    pool = (np.ones(n), w, np.sqrt(w), w*w, top(1), top(3), top((n+1)//2),
            counter, sticky, 0.5*sticky + 0.5*w)
    return np.stack([integer_allocation(p, view.budget) for p in pool])


def turnover(pool, view):
    """Fraction of budget moved; include resources freed by departing fields."""
    if not view.has_previous:
        return np.zeros(len(pool))
    freed = max(0, view.budget - view.own_prev.sum())
    return (np.abs(pool-view.own_prev).sum(axis=1) + freed) / (2*view.budget)


def payoff_matrices(a, d, values, failure, a_cost, d_cost):
    won = a[:, None, :] > d[None, :, :]
    gross = (1-failure) * np.einsum("ijk,k->ij", won, values)
    potential = won.any(axis=2)
    real = 1 - failure ** won.sum(axis=2)  # includes 0**0 == 1
    # Strategic equivalence for a single stage only, with separable switching costs.
    matrix = gross - a_cost[:, None] + d_cost[None, :]
    return gross, potential, real, matrix, won


def solve(matrix):
    m, n = matrix.shape
    # A maximizes the guaranteed payoff; D minimizes the worst-case payoff.
    a = linprog(np.r_[np.zeros(m), -1.], A_ub=np.c_[-matrix.T, np.ones(n)],
                b_ub=np.zeros(n), A_eq=[np.r_[np.ones(m), 0.]], b_eq=[1.],
                bounds=[(0,None)]*m+[(None,None)], method="highs")
    d = linprog(np.r_[np.zeros(n), 1.], A_ub=np.c_[matrix, -np.ones(m)],
                b_ub=np.zeros(m), A_eq=[np.r_[np.ones(n), 0.]], b_eq=[1.],
                bounds=[(0,None)]*n+[(None,None)], method="highs")
    if not (a.success and d.success):
        raise RuntimeError(f"LP failed: {a.message}; {d.message}")
    p, q = share(np.maximum(a.x[:-1], 0)), share(np.maximum(d.x[:-1], 0))
    gap = float(np.max(matrix@q) - np.min(p@matrix))
    if gap > 1e-6:
        raise RuntimeError(f"Invalid LP saddle gap: {gap}")
    return p, q


def local_lp(view, own_pool, role):
    """Feasible subjective security policy, not a Bayesian Nash equilibrium.

    Its hypothetical opponent only has the observer's valuation and no private
    history or prior allocation. The actual hidden payoff matrix is NOT used.
    """
    proxy = View(view.severity, view.count, view.value, np.zeros(len(view.value)),
                 np.zeros(len(view.value)), False, view.epss, False,
                 view.opponent_budget, view.budget, view.failure, 0.)
    other = candidates(proxy)
    own_cost = view.switching*turnover(own_pool, view)
    if role == 0:
        matrix = payoff_matrices(own_pool, other, view.value, view.failure,
                                 own_cost, np.zeros(K))[3]
        return solve(matrix)[0]
    matrix = payoff_matrices(other, own_pool, view.value, view.failure,
                             np.zeros(K), own_cost)[3]
    return solve(matrix)[1]
