from manim import *
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)

N = 20 # number of particles
L = 8.0 # box side length
dt = 0.01 # time step
T = 1000 # number of steps to simulate
R = L/(N*10)
pos = np.random.uniform(-1,1,(N,2))*L/2
vel = np.random.uniform(-1,1,(N,2))*L/5
mass = np.ones(N)
k = 1 #stiffness
r0 = 2*R #Preferred spacing
rc = 3.5*R # cutoff distance

def particles_reflect(pos, vel, R):
    d = pos[None,:,:] - pos[:,None,:]
    r = np.linalg.norm(d, axis=2)
    touching = np.triu((r < 2*R) & (r > 1e-12), 1)
    for i, j in zip(*np.where(touching)):
        r_vec = pos[j]-pos[i]
        r_mag = np.linalg.norm(r_vec)
        if r_mag >= 2*R or r_mag < 1e-12:
            continue
        r_dir = r_vec / r_mag
        v_rel = np.dot(vel[i]-vel[j], r_dir)
        if v_rel <= 0:
            continue
        vel[i] -= v_rel*r_dir
        vel[j] += v_rel*r_dir
        overlap = 2*R - r_mag
        pos[i] -= 0.5*overlap*r_dir
        pos[j] += 0.5*overlap*r_dir
    return pos, vel

def walls_reflect(pos, vel, L, R):
    left_hits = pos[:,0] < R-L/2
    vel[left_hits, 0] *= -1
    pos[left_hits, 0] = R-L/2

    right_hits = pos[:,0] > L/2-R
    vel[right_hits, 0] *= -1
    pos[right_hits, 0] = L/2-R

    bottom_hits = pos[:,1] < R-L/2
    vel[bottom_hits, 1] *= -1
    pos[bottom_hits, 1] = R-L/2

    top_hits = pos[:,1] > L/2-R
    vel[top_hits, 1] *= -1
    pos[top_hits, 1] = L/2-R
    return pos, vel

def pair_forcesV(pos):
    d = pos[None,:,:] - pos[:,None,:]
    r = np.linalg.norm(d, axis=2)
    mask = (r < rc) & (r > 1e-12)
    u = d / (r[:,:,None] + 1e-12)
    fmag = k*(r - r0)*mask
    F_v = np.sum(fmag[:,:,None]*u, axis=1)
    return F_v

def step_smooth(pos, vel, mass, dt, L, R, F_prev=None):
    if F_prev is None:
        F_prev = pair_forcesV(pos)
    a_prev = F_prev/mass[:, None]

    vel_half = vel + 0.5*a_prev*dt

    pos_new = pos + vel_half*dt
    pos_new, vel_half = particles_reflect(pos_new, vel_half, R)
    pos_new, vel_half = walls_reflect(pos_new, vel_half, L, R)

    F_new = pair_forcesV(pos_new)
    a_new = F_new/mass[:, None]

    vel_new = vel_half + 0.5*a_new*dt

    return pos_new, vel_new, F_new

def kinetic_energy(vel, mass):
    return np.sum(mass*np.linalg.norm(vel, axis=1)**2 /2)

def potential_energy(pos, k, r0, rc):
    d = pos[None,:,:] - pos[:,None,:]
    r = np.linalg.norm(d, axis=2)
    mask = (r < rc) & (r > 1e-12)
    return 0.5*np.sum(mask*0.5*k*((r - r0)**2 - (rc - r0)**2))

traj = [pos.copy()]
ke_history = []
pe_history = []

F = None
for _ in range(T):
    pos, vel, F = step_smooth(pos, vel, mass, dt, L, R, F)
    traj.append(pos.copy())
    ke_history.append(kinetic_energy(vel, mass))
    pe_history.append(potential_energy(pos, k, r0, rc))

te_history = np.array(ke_history) + np.array(pe_history)

t = dt*np.arange(1, T+1)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6,5), sharex=True)
ax1.plot(t, ke_history, label="kinetic")
ax1.plot(t, pe_history, label="potential")
ax1.plot(t, te_history, "k--", label="total")
ax1.set_ylabel("energy")
ax1.legend()
ax2.plot(t, 100*(te_history - te_history[0])/te_history[0])
ax2.set_xlabel("time")
ax2.set_ylabel("total energy change (%)")
plt.tight_layout()
plt.savefig("energy_optimised.png", dpi=150)
plt.close()

class Animation(Scene):
    def construct(self):
        box = Square(side_length=L).set_color(WHITE)
        circles = [Circle(radius=R, color=BLUE, fill_opacity=1).move_to([p[0],p[1],0]) for p in traj[0]]
        self.add(box, *circles)

        for frame in traj[1:]:
            for c, p in zip(circles, frame):
                c.move_to([p[0],p[1],0])
            self.wait(1/config.frame_rate)
