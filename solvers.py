import numpy as np
from scipy.integrate import solve_ivp
from multiprocessing import Pool

# ---- вспомогательные ----
def acc(pos, m, G):
    N = len(m)
    a = np.zeros_like(pos)
    for i in range(N):
        for j in range(N):
            if i == j: continue
            dr = pos[j] - pos[i]
            r3 = np.linalg.norm(dr)**3 + 1e-12
            a[i] += G * m[j] * dr / r3
    return a

def acc_single(i, pos, m, G):
    a_i = np.zeros(2)
    for j in range(len(m)):
        if i == j: continue
        dr = pos[j] - pos[i]
        r3 = np.linalg.norm(dr)**3 + 1e-12
        a_i += G * m[j] * dr / r3
    return a_i

def acc_par(pos, m, G, pool):
    N = len(m)
    args = [(i, pos, m, G) for i in range(N)]
    res = pool.starmap(acc_single, args)
    return np.array(res)

# odeint
def deriv(t, st, m, G):
    N = len(m)
    pos = st[:2*N].reshape(N,2)
    vel = st[2*N:].reshape(N,2)
    a = acc(pos, m, G)
    return np.concatenate([vel.ravel(), a.ravel()])

def odeint_solver(p0, v0, m, G, t_span, t_eval):
    N = len(m)
    st0 = np.concatenate([p0.ravel(), v0.ravel()])
    sol = solve_ivp(lambda t, y: deriv(t, y, m, G), t_span, st0, t_eval=t_eval, method='DOP853')
    pos = sol.y[:2*N].reshape(N,2,-1).transpose(2,0,1)
    vel = sol.y[2*N:].reshape(N,2,-1).transpose(2,0,1)
    return pos, vel

# Верле (последовательный)
def v_step(p, v, a, m, G, dt):
    v_h = v + 0.5*dt*a
    p_n = p + dt*v_h
    a_n = acc(p_n, m, G)
    v_n = v_h + 0.5*dt*a_n
    return p_n, v_n, a_n

def verlet(p0, v0, m, G, dt, n_steps):
    p = p0.copy()
    v = v0.copy()
    a = acc(p, m, G)
    traj = [p.copy()]
    for _ in range(n_steps):
        p, v, a = v_step(p, v, a, m, G, dt)
        traj.append(p.copy())
    return np.array(traj)

# Верле + multiprocessing
def verlet_mp(p0, v0, m, G, dt, n_steps, pool):
    p = p0.copy()
    v = v0.copy()
    a = acc_par(p, m, G, pool)
    traj = [p.copy()]
    for _ in range(n_steps):
        v_h = v + 0.5*dt*a
        p_n = p + dt*v_h
        a_n = acc_par(p_n, m, G, pool)
        v_n = v_h + 0.5*dt*a_n
        p, v, a = p_n, v_n, a_n
        traj.append(p.copy())
    return np.array(traj)