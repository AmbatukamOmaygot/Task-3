import numpy as np
cimport numpy as np
from cython.parallel import prange
from libc.math cimport sqrt

def acc_omp(double[:,:] p, double[:] m, double G):
    cdef int N = p.shape[0]
    cdef double[:,:] a = np.zeros((N,2), dtype=np.float64)
    cdef int i, j
    cdef double dx, dy, r3, r2, Gmj
    for i in prange(N, nogil=True, schedule='static'):
        for j in range(N):
            if i == j: continue
            dx = p[j,0] - p[i,0]
            dy = p[j,1] - p[i,1]
            r2 = dx*dx + dy*dy
            r3 = r2 * sqrt(r2) + 1e-12
            Gmj = G * m[j]
            a[i,0] += Gmj * dx / r3
            a[i,1] += Gmj * dy / r3
    return np.asarray(a)

def v_step_omp(double[:,:] p, double[:,:] v, double[:,:] a,
               double[:] m, double G, double dt):
    cdef int N = p.shape[0]
    cdef double[:,:] v_h = np.zeros((N,2))
    cdef double[:,:] p_n = np.zeros((N,2))
    for i in range(N):
        v_h[i,0] = v[i,0] + 0.5*dt*a[i,0]
        v_h[i,1] = v[i,1] + 0.5*dt*a[i,1]
        p_n[i,0] = p[i,0] + dt*v_h[i,0]
        p_n[i,1] = p[i,1] + dt*v_h[i,1]
    cdef double[:,:] a_n = acc_omp(p_n, m, G)
    cdef double[:,:] v_n = np.zeros((N,2))
    for i in range(N):
        v_n[i,0] = v_h[i,0] + 0.5*dt*a_n[i,0]
        v_n[i,1] = v_h[i,1] + 0.5*dt*a_n[i,1]
    return p_n, v_n, a_n

def verlet_cy(p0, v0, m, G, dt, n_steps):
    cdef double[:,:] p = p0.copy()
    cdef double[:,:] v = v0.copy()
    cdef double[:,:] a = acc_omp(p, m, G)
    traj = []
    traj.append(np.asarray(p).copy())
    for _ in range(n_steps):
        p, v, a = v_step_omp(p, v, a, m, G, dt)
        traj.append(np.asarray(p).copy())
    return np.array(traj)