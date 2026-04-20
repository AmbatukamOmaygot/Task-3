import numpy as np
import matplotlib.pyplot as plt
from multiprocessing import Pool
from solvers import odeint_solver, verlet, verlet_mp

# ---- Попытка импорта дополнительных модулей ----
try:
    import verlet_cython as vc
    CY_AVAIL = True
except ImportError:
    CY_AVAIL = False
    print("Cython module not found, skipping")

try:
    from opencl_solver import verlet_ocl
    OCL_AVAIL = True
except ImportError:
    OCL_AVAIL = False
    print("OpenCL solver not found, skipping")

# ---- Данные Солнечной системы ----
def solar_data():
    names = ['Sun', 'Mercury', 'Venus', 'Earth', 'Mars', 'Jupiter', 'Saturn', 'Uranus', 'Neptune']
    m = np.array([1.0, 1.659e-7, 2.447e-6, 3.002e-6, 3.213e-7, 9.542e-4, 2.857e-4, 4.366e-5, 5.152e-5])
    a = np.array([0.0, 0.387, 0.723, 1.0, 1.524, 5.203, 9.537, 19.191, 30.069])
    p = np.zeros((len(names), 2))
    for i, ai in enumerate(a):
        p[i, 0] = ai
    v = np.zeros((len(names), 2))
    for i in range(1, len(names)):
        v_circ = 2 * np.pi / np.sqrt(a[i])
        v[i, 1] = v_circ
    G = 4 * np.pi**2
    return names, m, p, v, G

# ---- Основная функция ----
def run_test():
    names, m, p0, v0, G = solar_data()
    t_span = (0, 1.0)
    t_eval = np.linspace(0, 1.0, 500)
    dt = t_eval[1] - t_eval[0]
    n_steps = len(t_eval) - 1

    print("Computing reference (odeint)...")
    p_ref, _ = odeint_solver(p0, v0, m, G, t_span, t_eval)
    print(f"Reference shape: {p_ref.shape}")

    results = {}

    print("\nRunning Verlet sequential...")
    try:
        traj = verlet(p0, v0, m, G, dt, n_steps)
        err = np.sqrt(np.mean((traj - p_ref)**2, axis=(1,2)))
        results['Верле (посл.)'] = err   # русское название
        print(f"  OK, shape={traj.shape}, err max={err.max():.2e}")
    except Exception as e:
        print(f"  FAILED: {e}")

    print("\nRunning Verlet + multiprocessing...")
    try:
        with Pool() as pool:
            traj = verlet_mp(p0, v0, m, G, dt, n_steps, pool)
            err = np.sqrt(np.mean((traj - p_ref)**2, axis=(1,2)))
            results['Верле + MP'] = err   # сокращённо
            print(f"  OK, shape={traj.shape}, err max={err.max():.2e}")
    except Exception as e:
        print(f"  FAILED: {e}")

    if CY_AVAIL:
        print("\nRunning Cython+OpenMP...")
        try:
            traj = vc.verlet_cy(p0, v0, m, G, dt, n_steps)
            err = np.sqrt(np.mean((traj - p_ref)**2, axis=(1,2)))
            results['Cython+MP'] = err   # сокращённо
            print(f"  OK, shape={traj.shape}, err max={err.max():.2e}")
        except Exception as e:
            print(f"  FAILED: {e}")
    else:
        print("\nCython+OpenMP skipped (module not available)")

    if OCL_AVAIL:
        print("\nRunning OpenCL...")
        try:
            traj = verlet_ocl(p0, v0, m, G, dt, n_steps)
            err = np.sqrt(np.mean((traj - p_ref)**2, axis=(1,2)))
            results['OpenCL'] = err
            print(f"  OK, shape={traj.shape}, err max={err.max():.2e}")
        except Exception as e:
            print(f"  FAILED: {e}")
    else:
        print("\nOpenCL skipped (module not available)")

    if not results:
        print("\nNo solvers produced results. Exiting.")
        return

    n_methods = len(results)
    if n_methods <= 2:
        nrows, ncols = 1, n_methods
    else:
        nrows, ncols = 2, 2

    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 8))
    if n_methods == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for idx, (label, err) in enumerate(results.items()):
        ax = axes[idx]
        ax.plot(t_eval, err, linewidth=2)
        ax.set_yscale('log')
        ax.set_xlabel('Время (годы)')
        ax.set_ylabel('СКО положения (а.е.)')   # среднеквадратичная ошибка
        ax.set_title(label)
        ax.grid(True, linestyle='--', alpha=0.7)

    for j in range(len(results), len(axes)):
        axes[j].set_visible(False)

    plt.suptitle('Сравнение решателей задачи N тел', fontsize=14)
    plt.tight_layout()
    plt.savefig('all_errors_subplots.png', dpi=150)
    plt.show()
    print("\nGraph saved as all_errors_subplots.png")

if __name__ == '__main__':
    run_test()

# import numpy as np
# import matplotlib.pyplot as plt
# from multiprocessing import Pool
# from solvers import odeint_solver, verlet, verlet_mp

# try:
#     import verlet_cython as vc
#     CY_AVAIL = True
# except ImportError:
#     CY_AVAIL = False
#     print("Cython module not found, skipping")

# def solar_data():
#     names = ['Sun', 'Mercury', 'Venus', 'Earth', 'Mars', 'Jupiter', 'Saturn', 'Uranus', 'Neptune']
#     m = np.array([1.0, 1.659e-7, 2.447e-6, 3.002e-6, 3.213e-7, 9.542e-4, 2.857e-4, 4.366e-5, 5.152e-5])
#     a = np.array([0.0, 0.387, 0.723, 1.0, 1.524, 5.203, 9.537, 19.191, 30.069])
#     p = np.zeros((len(names), 2))
#     for i, ai in enumerate(a):
#         p[i, 0] = ai
#     v = np.zeros((len(names), 2))
#     for i in range(1, len(names)):
#         v_circ = 2 * np.pi / np.sqrt(a[i])
#         v[i, 1] = v_circ
#     G = 4 * np.pi**2
#     return names, m, p, v, G

# def run_test():
#     names, m, p0, v0, G = solar_data()
#     t_span = (0, 1.0)
#     t_eval = np.linspace(0, 1.0, 500)
#     dt = t_eval[1] - t_eval[0]
#     n_steps = len(t_eval) - 1

#     print("Вычисление эталонного решения (odeint)...")
#     p_ref, _ = odeint_solver(p0, v0, m, G, t_span, t_eval)
#     print(f"Размер эталона: {p_ref.shape}")

#     results = {}

#     print("\nЗапуск последовательного Верле...")
#     try:
#         traj = verlet(p0, v0, m, G, dt, n_steps)
#         err = np.sqrt(np.mean((traj - p_ref)**2, axis=(1,2)))
#         results['Верле (посл.)'] = err
#         print(f"  OK, макс. ошибка = {err.max():.2e}")
#     except Exception as e:
#         print(f"  ОШИБКА: {e}")

#     print("\nЗапуск Верле + multiprocessing...")
#     try:
#         with Pool() as pool:
#             traj = verlet_mp(p0, v0, m, G, dt, n_steps, pool)
#             err = np.sqrt(np.mean((traj - p_ref)**2, axis=(1,2)))
#             results['Верле + MP'] = err
#             print(f"  OK, макс. ошибка = {err.max():.2e}")
#     except Exception as e:
#         print(f"  ОШИБКА: {e}")

#     if CY_AVAIL:
#         print("\nЗапуск Cython+OpenMP...")
#         try:
#             traj = vc.verlet_cy(p0, v0, m, G, dt, n_steps)
#             err = np.sqrt(np.mean((traj - p_ref)**2, axis=(1,2)))
#             results['Cython+MP'] = err
#             print(f"  OK, макс. ошибка = {err.max():.2e}")
#         except Exception as e:
#             print(f"  ОШИБКА: {e}")
#     else:
#         print("\nCython+OpenMP пропущен (модуль не найден)")

#     if not results:
#         print("\nНет результатов. Выход.")
#         return

#     n_methods = len(results)
#     if n_methods <= 2:
#         nrows, ncols = 1, n_methods
#     else:
#         nrows, ncols = 1, n_methods

#     fig, axes = plt.subplots(nrows, ncols, figsize=(5 * n_methods, 5))
#     if n_methods == 1:
#         axes = [axes]
#     else:
#         axes = axes.flatten()

#     for idx, (label, err) in enumerate(results.items()):
#         ax = axes[idx]
#         ax.plot(t_eval, err, linewidth=2)
#         ax.set_yscale('log')
#         ax.set_xlabel('Время (годы)')
#         ax.set_ylabel('СКО положения (а.е.)')
#         ax.set_title(label)
#         ax.grid(True, linestyle='--', alpha=0.7)

#     plt.suptitle('Сравнение решателей (ошибка относительно odeint)', fontsize=14)
#     plt.tight_layout()
#     plt.savefig('solar_system_cython_subplots.png', dpi=150)
#     plt.show()
#     print("\nГрафик сохранён как solar_system_cython_subplots.png")

# if __name__ == '__main__':
#     run_test()