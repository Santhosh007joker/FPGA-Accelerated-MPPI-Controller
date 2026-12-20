"""
Linear MPC for cart-pole balance (upright), condensed QP solved with OSQP.

State order x = [x, x_dot, theta, theta_dot]
theta = 0 is UPRIGHT. Input u = horizontal cart force in N.
Interface matches simulator.py:  reset(x0)  and  act(y) -> float force.
Scope: balance only. A linear model cannot swing up.
"""
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
import osqp

# --------------------------------------------------------------------------
# 1. Linearisation and discretisation
# --------------------------------------------------------------------------
def linearise_upright(params):
    """Continuous-time Ac, Bc of the plant at theta=0, all velocities 0, u=0.
    Uses sin(th)~th, cos(th)~1 and drops theta_dot^2 terms."""
    M, m, l, I = params["M"], params["m"], params["l"], params["I"]
    g, bx, bt = params["g"], params["bx"], params["btheta"]

    J = I + m * l**2                      # pole inertia about the pivot
    D0 = (M + m) * J - (m * l) ** 2       # determinant of the mass matrix at theta=0

    Ac = np.array([
        [0, 1,               0,                      0],
        [0, -J * bx / D0,    -m**2 * g * l**2 / D0,  m * l * bt / D0],
        [0, 0,               0,                      1],
        [0, m * l * bx / D0, (M + m) * m * g * l / D0, -(M + m) * bt / D0],
    ])
    Bc = np.array([0.0, J / D0, 0.0, -m * l / D0])
    return Ac, Bc


def zoh(Ac, Bc, dt):
    """Zero-order-hold discretisation (matches simulate(): u constant over a step).
    Uses one matrix exponential of the augmented matrix [[Ac, Bc],[0, 0]]."""
    n = Ac.shape[0]
    aug = np.zeros((n + 1, n + 1))
    aug[:n, :n] = Ac
    aug[:n, n] = Bc
    E = sl.expm(aug * dt)
    return E[:n, :n], E[:n, n]            # Ad (n x n), Bd (n,)


def wrap_angle(a):
    """Wrap an angle to (-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


# --------------------------------------------------------------------------
# 2. Controller
# --------------------------------------------------------------------------
class LinearMPC:
    """
    min  sum_{k=1}^{N-1} (x_k-xref)' Q (x_k-xref) + (x_N-xref)' P (x_N-xref)
         + sum_{k=0}^{N-1} R u_k^2 + rho * sum_{k=1}^{N} s_k^2
    s.t. x_{k+1} = Ad x_k + Bd u_k,  x_0 = measured
         |u_k| <= F_max
         |x_k[0]| <= x_max + s_k,  s_k >= 0      (soft rail limit, k = 1..N)
    The x_0 term is constant, so it is dropped from the cost.
    Decision variable z = [u_0..u_{N-1}, s_1..s_N]  (2N entries).
    """

    def __init__(self, params, dt=0.005, N=20,
                 Q=(8.1796, 0.2, 100.0, 0.25), R=0.1, rho=1e4,
                 x_ref=0.0, qp_tol=1e-6, shift_warm_start=True):
        # ---- plant and limits (taken from the params dict, SI units) ----
        self.F_max = float(params["F_max"])
        self.x_max = float(params["x_max"])
        self.N, self.dt = int(N), dt
        self.shift_warm_start = bool(shift_warm_start)

        # ---- model ----
        Ac, Bc = linearise_upright(params)
        self.Ad, self.Bd = zoh(Ac, Bc, dt)
        n = 4

        # ---- weights and terminal cost P from the DARE ----
        Qm = np.diag(np.asarray(Q, dtype=float))
        Rm = np.array([[float(R)]])
        # Terminal cost P: solution of the discrete Riccati equation. This is the
        # standard MPC terminal cost (it makes the finite horizon behave like an
        # infinite one near the upright).
        P = sl.solve_discrete_are(self.Ad, self.Bd.reshape(n, 1), Qm, Rm)
        self.P = P

        # ---- condensed prediction matrices: X = Phi x0 + Gamma U ----
        # X stacks x_1..x_N (N*4 entries), U stacks u_0..u_{N-1}
        Phi = np.zeros((N * n, n))
        Gam = np.zeros((N * n, N))
        Apow = [np.eye(n)]
        for k in range(1, N + 1):
            Apow.append(Apow[-1] @ self.Ad)            # Ad^k
        for k in range(1, N + 1):                      # block row k <-> x_k
            Phi[(k - 1) * n:k * n, :] = Apow[k]
            for j in range(k):                         # influence of u_j on x_k
                Gam[(k - 1) * n:k * n, j] = Apow[k - 1 - j] @ self.Bd
        self.Phi, self.Gam = Phi, Gam

        # Qbar = blockdiag(Q,...,Q,P) over x_1..x_N
        Qbar = sl.block_diag(*([Qm] * (N - 1) + [P]))
        self.Qbar = Qbar

        # ---- QP cost: 0.5 z'Hz + q'z ----
        H_u = 2.0 * (Gam.T @ Qbar @ Gam + float(R) * np.eye(N))
        H = sp.block_diag([sp.csc_matrix(H_u),
                           sp.identity(N, format="csc") * 2.0 * rho],
                          format="csc")
        self.Gam_QT = 2.0 * Gam.T @ Qbar               # reused every step for q

        # ---- constraints  l <= C z <= u ----
        # rows of Gamma / Phi that give the cart position x_k[0], k=1..N
        pos_rows = np.arange(N) * n
        self.Gp = Gam[pos_rows, :]                     # (N, N)
        self.Pp = Phi[pos_rows, :]                     # (N, 4)
        I_N = sp.identity(N, format="csc")
        C = sp.vstack([
            sp.hstack([I_N, sp.csc_matrix((N, N))]),   # u bounds
            sp.hstack([sp.csc_matrix((N, N)), I_N]),   # s >= 0
            sp.hstack([sp.csc_matrix(self.Gp), -I_N]), #  pos - s <=  x_max
            sp.hstack([sp.csc_matrix(-self.Gp), -I_N]),# -pos - s <=  x_max
        ], format="csc")

        # bounds that do not depend on the state
        self.l = np.concatenate([-self.F_max * np.ones(N), np.zeros(N),
                                 -np.inf * np.ones(2 * N)])
        self.u = np.concatenate([self.F_max * np.ones(N), np.inf * np.ones(N),
                                 np.zeros(2 * N)])  # last 2N filled each step

        # ---- build the solver once ----
        self.solver = osqp.OSQP()
        self.solver.setup(P=H, q=np.zeros(2 * N), A=C, l=self.l, u=self.u,
                          verbose=False, eps_abs=qp_tol, eps_rel=qp_tol,
                          max_iter=4000, polish=True, warm_starting=True)

        # ---- reference, built ONCE (rebuild only via set_x_ref) ----
        self.xref = np.zeros(N * n)
        self.set_x_ref(x_ref)

        # ---- bookkeeping ----
        self.n_fail = 0                                # count of solver failures
        self.z_prev = np.zeros(2 * N)                  # last solution [U, s]
        self.iter_total, self.n_solves = 0, 0          # ADMM iterations, for reporting

    def set_x_ref(self, x_ref):
        """Set the cart-position target and rebuild the stacked reference once."""
        self.x_ref = float(x_ref)
        self.xref[:] = 0.0
        self.xref[0::4] = self.x_ref                   # only cart position has a target

    # ----------------------------------------------------------------------
    def reset(self, x0):
        """Called once by simulate() before the loop. Clears the failure count,
        the stored plan AND OSQP's internal primal/dual warm start, so every
        episode starts from the same state (needed for reproducible sweeps)."""
        self.n_fail = 0
        self.iter_total, self.n_solves = 0, 0
        self.z_prev = np.zeros(2 * self.N)
        self.solver.warm_start(x=np.zeros(2 * self.N), y=np.zeros(4 * self.N))

    def act(self, y):
        """y = measured state [x, x_dot, theta, theta_dot]. Returns force in N."""
        N, n = self.N, 4
        x = np.array(y, dtype=float)
        x[2] = wrap_angle(x[2])                        # keep theta in (-pi, pi]

        # free response of the prediction and the reference trajectory
        free = self.Phi @ x                            # (N*4,)
        q_u = self.Gam_QT @ (free - self.xref)         # linear cost term for U
        q = np.concatenate([q_u, np.zeros(N)])         # slacks have no linear term

        # state-dependent rail bounds: +-(Gp U) - s <= x_max -+ free_pos
        free_pos = self.Pp @ x
        u_new = self.u.copy()
        u_new[2 * N:3 * N] = self.x_max - free_pos     #  pos - s <=  x_max
        u_new[3 * N:4 * N] = self.x_max + free_pos     # -pos - s <=  x_max

        self.solver.update(q=q, u=u_new)

        if self.shift_warm_start:
            # Shift the previous plan one step forward in time: drop u_0, move
            # u_1..u_{N-1} left, pad the end with 0.0. Same for the slacks s_1..s_N.
            # Only the primal x is set; OSQP keeps its own dual y from the last solve.
            z0 = np.zeros(2 * N)
            z0[:N - 1] = self.z_prev[1:N]
            z0[N:2 * N - 1] = self.z_prev[N + 1:2 * N]
            self.solver.warm_start(x=z0)

        res = self.solver.solve()
        self.iter_total += int(res.info.iter)
        self.n_solves += 1

        ok = res.info.status_val in (1, 2)             # solved / solved inaccurate
        if (not ok) or (res.x is None) or np.any(np.isnan(res.x)):
            # Fallback (should be rare, always counted in n_fail): play the next
            # element of the previous plan, then advance that plan one step.
            self.n_fail += 1
            z = np.zeros(2 * N)
            z[:N - 1] = self.z_prev[1:N]
            z[N:2 * N - 1] = self.z_prev[N + 1:2 * N]
            self.z_prev = z                            # zeros if no plan existed
            return float(np.clip(z[0], -self.F_max, self.F_max))

        self.z_prev = res.x.copy()                     # kept for the next shift
        return float(np.clip(res.x[0], -self.F_max, self.F_max))
