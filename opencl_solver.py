import numpy as np
import pyopencl as cl

def init_cl():
    plat = cl.get_platforms()[0]
    dev = plat.get_devices()[0]
    ctx = cl.Context([dev])
    q = cl.CommandQueue(ctx)
    return ctx, q

def load_prg(ctx, fname):
    with open(fname, 'r') as f:
        src = f.read()
    return cl.Program(ctx, src).build()

def verlet_ocl(p0, v0, m, G, dt, n_steps, kern='opencl_kernel.cl'):
    ctx, q = init_cl()
    prg = load_prg(ctx, kern)
    N = len(m)
    p_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=p0.nbytes)
    v_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=v0.nbytes)
    m_buf = cl.Buffer(ctx, cl.mem_flags.READ_ONLY, size=m.nbytes)
    a_buf = cl.Buffer(ctx, cl.mem_flags.READ_WRITE, size=p0.nbytes)
    cl.enqueue_copy(q, p_buf, p0.astype(np.float64))
    cl.enqueue_copy(q, v_buf, v0.astype(np.float64))
    cl.enqueue_copy(q, m_buf, m.astype(np.float64))
    
    def comp_a(pb):
        prg.comp_acc(q, (N,), None, pb, m_buf, np.float64(G), a_buf)
        a = np.empty((N,2), dtype=np.float64)
        cl.enqueue_copy(q, a, a_buf)
        return a

    traj = []
    p = p0.copy()
    v = v0.copy()
    a = comp_a(p_buf)
    traj.append(p.copy())
    for _ in range(n_steps):
        v_h = v + 0.5*dt*a
        p_n = p + dt*v_h
        cl.enqueue_copy(q, p_buf, p_n.astype(np.float64))
        a_n = comp_a(p_buf)
        v_n = v_h + 0.5*dt*a_n
        p, v, a = p_n, v_n, a_n
        traj.append(p.copy())
    return np.array(traj)