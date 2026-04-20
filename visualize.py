import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from solvers import verlet
from opencl_solver import verlet_ocl
from test_solar_system import solar_data

def animate(traj, names, cols=None):
    if cols is None:
        cols = ['yellow','gray','orange','blue','red','brown','gold','lightblue','darkblue']
    fig, ax = plt.subplots(figsize=(10,10))
    ax.set_xlim(-35,35)
    ax.set_ylim(-35,35)
    ax.set_aspect('equal')
    ax.grid(alpha=0.3)
    points = []
    for i, name in enumerate(names):
        sz = 12 if i==0 else 5
        pt, = ax.plot([],[],'o',color=cols[i],label=name,markersize=sz)
        points.append(pt)
    ax.legend(loc='upper right', fontsize='small')
    def upd(frame):
        for i, pt in enumerate(points):
            pt.set_data([traj[frame,i,0]], [traj[frame,i,1]])
        return points
    ani = FuncAnimation(fig, upd, frames=len(traj), interval=20, blit=True)
    plt.show()
    return ani

def main():
    names, m, p0, v0, G = solar_data()
    dt = 0.005
    n_steps = 4000
    print(f"Integrating {len(names)} bodies...")
    traj = verlet_ocl(p0, v0, m, G, dt, n_steps)
    print("Traj shape:", traj.shape)
    animate(traj, names)

if __name__ == '__main__':
    main()