"""
Fast exact solver for the 2-D CBF-QP used by cbf.py.

The filter problem is

    minimize    1/2 || u - u_d ||^2
    subject to  a_i . u >= b_i      (i = 1..m, m small)
                || u ||  <= v_max

i.e. the Euclidean projection of u_d onto the intersection of m halfplanes
and a disc, in R^2. Because the decision variable is 2-D and m is small
(<= n_humans), this projection has a closed-form active-set characterisation
and never needs a general-purpose conic solver.

The projection onto a convex set is unique and lies either in the interior of
the set (u = u_d) or on its boundary. On the boundary it lies either in the
relative interior of one facet (one halfplane active, or the disc active) or
at a vertex (two halfplanes active, or the disc and one halfplane active).
Enumerating those candidate points and taking the feasible one closest to u_d
therefore returns the exact projection: the true projection is among the
candidates and is feasible, and no other feasible candidate can be closer.

If no candidate is feasible the hard-constrained set is empty, and we fall
back to the soft (slack-penalised) problem

    minimize  1/2 || u - u_d ||^2 + rho * sum_i max(0, b_i - a_i . u)^2
    subject to  || u || <= v_max

which is a smooth convex piecewise-quadratic in 2-D, solved by active-set
iteration on the violated index set.
"""
import numpy as np

_EPS = 1e-9


# --------------------------------------------------------------------- #
#  Hard problem: exact projection onto {Au >= b} ∩ {||u|| <= v_max}
# --------------------------------------------------------------------- #
def project_exact(u_d, A, b, v_max, tol=1e-9):
    """Exact Euclidean projection of u_d onto {Au >= b} ∩ {||u|| <= v_max}.

    Parameters
    ----------
    u_d   : (2,) desired command
    A     : (m, 2) constraint normals, or None for no halfplane constraints
    b     : (m,)   constraint offsets, or None
    v_max : scalar speed bound

    Returns
    -------
    (u, feasible) : u is the projection when feasible is True; when the
                    hard-constrained set is empty, feasible is False and u
                    is None.
    """
    u_d = np.asarray(u_d, dtype=np.float64).reshape(2)

    # No halfplanes: projection onto the disc is a plain rescale.
    if A is None or len(b) == 0:
        n = float(np.linalg.norm(u_d))
        return (u_d if n <= v_max else u_d * (v_max / n)), True

    A = np.asarray(A, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    m = A.shape[0]

    # Fast path: u_d already satisfies everything, so it is its own projection.
    # In dense-crowd rollouts this covers roughly 40-45% of control steps.
    if float(u_d @ u_d) <= v_max * v_max + tol and np.all(A @ u_d >= b - tol):
        return u_d, True

    cands = [u_d]

    # --- disc facet active ------------------------------------------------
    n_d = float(np.linalg.norm(u_d))
    if n_d > _EPS:
        cands.append(u_d * (v_max / n_d))

    # --- one halfplane active (vectorised over all m) ---------------------
    a_sq = np.einsum("ij,ij->i", A, A)
    ok = a_sq > _EPS
    if np.any(ok):
        resid = b[ok] - A[ok] @ u_d
        step = (resid / a_sq[ok])[:, None] * A[ok]
        cands.extend(list(u_d[None, :] + step))

    # --- two halfplanes active (vertex of the polygon) --------------------
    if m >= 2:
        jj, kk = np.triu_indices(m, k=1)
        Aj, Ak = A[jj], A[kk]
        bj, bk = b[jj], b[kk]
        det = Aj[:, 0] * Ak[:, 1] - Aj[:, 1] * Ak[:, 0]
        good = np.abs(det) > 1e-12
        if np.any(good):
            Aj, Ak, bj, bk, det = Aj[good], Ak[good], bj[good], bk[good], det[good]
            x = (bj * Ak[:, 1] - Aj[:, 1] * bk) / det       # Cramer's rule
            y = (Aj[:, 0] * bk - bj * Ak[:, 0]) / det
            cands.extend(list(np.stack([x, y], axis=1)))

    # --- disc + one halfplane active (circle-line intersection) -----------
    for j in range(m):
        a, bj = A[j], b[j]
        na = float(np.linalg.norm(a))
        if na < _EPS:
            continue
        d = bj / na                      # signed distance of the line from origin
        if abs(d) > v_max:
            continue                     # line misses the disc
        a_hat = a / na
        t = np.sqrt(max(v_max ** 2 - d ** 2, 0.0))
        perp = np.array([-a_hat[1], a_hat[0]])
        base = d * a_hat
        cands.append(base + t * perp)
        cands.append(base - t * perp)

    # --- feasibility filter + nearest ------------------------------------
    C = np.asarray(cands, dtype=np.float64)
    norms = np.linalg.norm(C, axis=1)
    feas = (norms <= v_max + tol) & np.all(C @ A.T >= b[None, :] - tol, axis=1)

    if not np.any(feas):
        return None, False

    Cf = C[feas]
    d2 = np.einsum("ij,ij->i", Cf - u_d, Cf - u_d)
    return Cf[int(np.argmin(d2))], True


# --------------------------------------------------------------------- #
#  Soft problem: slack-penalised fallback when the hard set is empty
# --------------------------------------------------------------------- #
def _soft_objective(U, u_d, A, b, rho):
    """Vectorised objective for a stack of candidate points U (k, 2)."""
    diff = U - u_d[None, :]
    viol = np.maximum(0.0, b[None, :] - U @ A.T)
    return 0.5 * np.einsum("ij,ij->i", diff, diff) + rho * np.sum(viol ** 2, axis=1)


def _soft_f(u, u_d, A, b, rho):
    r = b - A @ u
    r = r[r > 0.0]
    d = u - u_d
    return 0.5 * float(d @ d) + rho * float(r @ r)


def _soft_f_grad_hess(u, u_d, A, b, rho):
    r = b - A @ u
    J = r > 0.0
    d = u - u_d
    f = 0.5 * float(d @ d) + rho * float(r[J] @ r[J])
    if np.any(J):
        AJ = A[J]
        g = d - 2.0 * rho * (AJ.T @ r[J])
        H = np.eye(2) + 2.0 * rho * (AJ.T @ AJ)
    else:
        g = d
        H = np.eye(2)
    return f, g, H


def solve_soft(u_d, A, b, v_max, rho, max_iter=50, n_angles=256, n_refine=60):
    """Minimise 0.5||u-u_d||^2 + rho*sum max(0, b-Au)^2 s.t. ||u|| <= v_max.

    The objective is convex and C^1 (piecewise quadratic), so damped Newton
    with an Armijo backtracking line search converges globally. A plain
    active-set fixed-point iteration on the violated index set is NOT safe
    here: it can oscillate between two index sets and return a badly
    suboptimal point.
    """
    u_d = np.asarray(u_d, dtype=np.float64).reshape(2)
    A = np.asarray(A, dtype=np.float64).reshape(-1, 2)
    b = np.asarray(b, dtype=np.float64).reshape(-1)

    u = u_d.copy()
    for _ in range(max_iter):
        f, g, H = _soft_f_grad_hess(u, u_d, A, b, rho)
        gn = float(np.linalg.norm(g))
        if gn < 1e-11:
            break
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = -g / max(gn, 1e-12)
        slope = float(g @ step)
        if slope >= 0.0:                       # numerical safeguard
            step = -g
            slope = -float(g @ g)
        t = 1.0
        for _ in range(40):
            if _soft_f(u + t * step, u_d, A, b, rho) <= f + 1e-4 * t * slope:
                break
            t *= 0.5
        u_new = u + t * step
        if float(np.linalg.norm(u_new - u)) < 1e-13:
            u = u_new
            break
        u = u_new

    if float(np.linalg.norm(u)) <= v_max + 1e-12:
        slack = np.maximum(0.0, b - A @ u)
        return u, slack

    # Disc binds: the minimiser lies on the circle. Restricted to the circle
    # the objective is quasi-convex but can have a very narrow basin when rho
    # is large, so a plain uniform grid can bracket the wrong segment. We
    # therefore seed the search with the exact kink angles, where some
    # constraint switches between satisfied and violated:
    #     a_i . (v_max * [cos t, sin t]) = b_i
    # and refine every local minimum of the sampled sequence.
    na = np.linalg.norm(A, axis=1)
    ok = na > _EPS
    breaks = []
    if np.any(ok):
        ratio = b[ok] / (v_max * na[ok])
        good = np.abs(ratio) <= 1.0
        if np.any(good):
            phi = np.arctan2(A[ok][good][:, 1], A[ok][good][:, 0])
            dlt = np.arccos(np.clip(ratio[good], -1.0, 1.0))
            breaks = np.concatenate([phi + dlt, phi - dlt])

    grid = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    th = grid if len(breaks) == 0 else np.concatenate([grid, np.mod(breaks, 2 * np.pi)])
    th = np.sort(np.mod(th, 2.0 * np.pi))
    if len(th) > 1:                      # midpoints between adjacent samples
        mids = 0.5 * (th[:-1] + th[1:])
        th = np.sort(np.concatenate([th, mids]))

    U = v_max * np.stack([np.cos(th), np.sin(th)], axis=1)
    f = _soft_objective(U, u_d, A, b, rho)

    k = len(th)
    prev, nxt = np.roll(f, 1), np.roll(f, -1)
    local = np.where((f <= prev) & (f <= nxt))[0]
    if len(local) == 0:
        local = np.array([int(np.argmin(f))])

    best_u, best_f = None, np.inf
    for i in local:
        lo, hi = th[(i - 1) % k], th[(i + 1) % k]
        if hi < lo:
            hi += 2.0 * np.pi
        for _ in range(n_refine):
            m1 = lo + (hi - lo) / 3.0
            m2 = hi - (hi - lo) / 3.0
            P = v_max * np.array([[np.cos(m1), np.sin(m1)],
                                  [np.cos(m2), np.sin(m2)]])
            fv = _soft_objective(P, u_d, A, b, rho)
            if fv[0] < fv[1]:
                hi = m2
            else:
                lo = m1
        ts = 0.5 * (lo + hi)
        us = v_max * np.array([np.cos(ts), np.sin(ts)])
        fs = _soft_f(us, u_d, A, b, rho)
        if fs < best_f:
            best_f, best_u = fs, us

    u = best_u
    slack = np.maximum(0.0, b - A @ u)
    return u, slack


# --------------------------------------------------------------------- #
#  Combined entry point mirroring the semantics of cbf._solve_cvxpy
# --------------------------------------------------------------------- #
def solve_cbf_qp(u_d, A, b, v_max, rho, slack_enabled=True):
    """Return (u, status, slack). Status mirrors the cvxpy path's vocabulary."""
    u, feasible = project_exact(u_d, A, b, v_max)
    if feasible:
        m = 0 if A is None else len(b)
        return u, ("optimal" if m else "no_constraints"), np.zeros(0)

    if not slack_enabled:
        return None, "infeasible", None

    u, slack = solve_soft(u_d, A, b, v_max, rho)
    return u, "optimal_slack", slack
