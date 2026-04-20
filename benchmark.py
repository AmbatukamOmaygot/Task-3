import numpy as np
import time
import matplotlib.pyplot as plt
from multiprocessing import Pool
from solvers import verlet, verlet_mp

try:
    import verlet_cython as vc
    CY = True
except ImportError:
    CY = False
    print("Cython not available")

try:
    from opencl_solver import verlet_ocl
    OCL = True
except ImportError:
    OCL = False
    print("OpenCL not available")

def gen_sys(N, box=10.0):
    p = np.random.rand(N,2)*box
    v = np.random.randn(N,2)*0.1
    m = np.random.rand(N)+0.5
    return p, v, m

def bench(func, p, v, m, G, dt, n_steps, runs=3, **kw):
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        if kw:
            func(p, v, m, G, dt, n_steps, **kw)
        else:
            func(p, v, m, G, dt, n_steps)
        ts.append(time.perf_counter()-t0)
    return np.mean(ts)

def main():
    Ns = [50, 100, 150, 200, 250]
    dt = 0.01
    n_steps = 100
    runs = 3
    G = 1.0
    box = 10.0
    systems = [gen_sys(N, box) for N in Ns]
    res = {'seq': [], 'mp': []}
    if CY: res['cy'] = []
    if OCL: res['ocl'] = []
    
    print("Bench sequential...")
    for i,N in enumerate(Ns):
        p,v,m = systems[i]
        t = bench(verlet, p, v, m, G, dt, n_steps, runs)
        res['seq'].append(t)
        print(f"N={N}: seq={t:.3f}s")
    
    print("\nBench multiprocessing...")
    with Pool() as pool:
        for i,N in enumerate(Ns):
            p,v,m = systems[i]
            t = bench(verlet_mp, p, v, m, G, dt, n_steps, runs, pool=pool)
            res['mp'].append(t)
            print(f"N={N}: mp={t:.3f}s")
    
    if CY:
        print("\nBench Cython...")
        for i,N in enumerate(Ns):
            p,v,m = systems[i]
            t = bench(vc.verlet_cy, p, v, m, G, dt, n_steps, runs)
            res['cy'].append(t)
            print(f"N={N}: cy={t:.3f}s")
    
    if OCL:
        print("\nBench OpenCL...")
        for i,N in enumerate(Ns):
            p,v,m = systems[i]
            t = bench(verlet_ocl, p, v, m, G, dt, n_steps, runs)
            res['ocl'].append(t)
            print(f"N={N}: ocl={t:.3f}s")
    
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    for name, times in res.items():
        plt.plot(Ns, times, 'o-', label=name)
    plt.xlabel('N'); plt.ylabel('time (s)'); plt.yscale('log'); plt.grid(); plt.legend(); plt.title('Time')
    
    plt.subplot(1,2,2)
    seq = np.array(res['seq'])
    for name, times in res.items():
        if name == 'seq': continue
        sp = seq / np.array(times)
        plt.plot(Ns, sp, 's-', label=name)
    plt.xlabel('N'); plt.ylabel('speedup'); plt.grid(); plt.legend(); plt.title('Speedup vs seq')
    plt.tight_layout()
    plt.savefig('bench.png')
    plt.show()

if __name__ == '__main__':
    main()