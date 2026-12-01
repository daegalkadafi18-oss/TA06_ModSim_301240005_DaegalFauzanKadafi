"""TA-06 Pemodelan dan Simulasi - Sistem Dinamik: Dinamika Suhu Ruangan dengan Pemanas
Daegal Fauzan Kadafi (301240005)
Model ODE orde-1 dari neraca energi:  C dT/dt = Q_max*u(t) - (T - T_out)/R
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["axes.unicode_minus"] = False
OUT = "output"
os.makedirs(OUT, exist_ok=True)

# ---------------- Parameter ----------------
C = 2.0e5        # kapasitas termal efektif ruangan (J/K)
R = 0.006        # resistansi termal dinding (K/W)  -> UA = 1/R = 166,7 W/K
Q_MAX = 1500.0   # daya pemanas maksimum (W)
T_OUT = 22.0     # suhu luar / lingkungan (deg C)
T0 = 22.0        # suhu awal ruangan (deg C)
TAU = R * C      # konstanta waktu (s)
DT = 10.0        # langkah waktu (s)
T_END = 3 * 3600 # 3 jam

t = np.arange(0, T_END + DT, DT)

def simulasi(u_fun, T_awal=T0, t=t, dt=DT):
    """Metode Euler maju untuk dT/dt = (Q_MAX*u - (T-T_OUT)/R)/C"""
    T = np.zeros_like(t)
    T[0] = T_awal
    u = np.array([u_fun(tt) for tt in t])
    for i in range(1, len(t)):
        dTdt = (Q_MAX * u[i-1] - (T[i-1] - T_OUT) / R) / C
        T[i] = T[i-1] + dTdt * dt
    return T, u

# ---------------- Sinyal kontrol ----------------
def u_step(tt):  return 1.0 if tt >= 600 else 0.0
def u_pulse(tt): return 1.0 if 600 <= tt < 1800 else 0.0                 # impuls/pulsa 20 menit
def u_ramp(tt):  return min(max((tt - 600) / 3600.0, 0.0), 1.0)           # naik 0->100% selama 1 jam
def u_sin(tt):   return 0.5 + 0.5*np.sin(2*np.pi*tt/3600.0 - np.pi/2) if tt >= 0 else 0.0  # periode 1 jam

if __name__ == "__main__":
    print(f"Konstanta waktu tau = R*C = {TAU:.0f} s = {TAU/60:.1f} menit")
    for uu in (0.5, 1.0):
        print(f"Steady state u={uu*100:.0f}% : T_ss = {T_OUT + R*Q_MAX*uu:.2f} C")

    # 1. Steady state
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for uu, col in ((0.5, "tab:green"), (1.0, "tab:blue")):
        T, _ = simulasi(lambda tt, uu=uu: uu)
        ax.plot(t/60, T, color=col, label=f"u = {uu*100:.0f}%")
        ax.axhline(T_OUT + R*Q_MAX*uu, color=col, ls="--", lw=1)
    ax.axvline(TAU/60, color="gray", ls=":", label=f"tau = {TAU/60:.0f} menit")
    ax.set(xlabel="Waktu (menit)", ylabel="Suhu ruangan T (C)", title="Simulasi Steady State Suhu Ruangan")
    ax.grid(True); ax.legend(); fig.tight_layout(); fig.savefig(f"{OUT}/01_steady_state.png", dpi=120); plt.close(fig)

    # 2. Respon step + solusi analitik
    T, u = simulasi(u_step)
    Ta = np.where(t >= 600, T_OUT + R*Q_MAX*(1-np.exp(-(t-600)/TAU)), T_OUT)
    err = np.max(np.abs(T-Ta))
    print(f"Galat maksimum Euler vs analitik (step): {err:.4f} C")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    a1.plot(t/60, T, "b", label="Euler (dt = 10 s)"); a1.plot(t/60, Ta, "k--", lw=1, label="Solusi analitik")
    a1.axhline(T_OUT+R*Q_MAX, color="orange", ls=":", label="Steady state 31 C")
    a1.set(ylabel="Suhu T (C)", title="Respon Step"); a1.grid(True); a1.legend()
    a2.plot(t/60, u*100, "r--"); a2.set(xlabel="Waktu (menit)", ylabel="Daya pemanas u (%)"); a2.grid(True)
    fig.tight_layout(); fig.savefig(f"{OUT}/02_respon_step.png", dpi=120); plt.close(fig)

    # 3. Impuls, ramp, sinus
    fig, axs = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for row, (nama, f) in enumerate((("Impuls (pulsa 20 menit)", u_pulse), ("Ramp (1 jam)", u_ramp), ("Sinusoida (periode 1 jam)", u_sin))):
        T, u = simulasi(f)
        axs[row, 0].plot(t/60, T, "b"); axs[row, 0].set(ylabel="T (C)", title=f"Output - {nama}"); axs[row, 0].grid(True)
        axs[row, 1].plot(t/60, u*100, "r--"); axs[row, 1].set(ylabel="u (%)", title=f"Input - {nama}"); axs[row, 1].grid(True)
        print(f"{nama}: T maks = {T.max():.2f} C pada t = {t[T.argmax()]/60:.0f} menit; T akhir = {T[-1]:.2f} C")
    axs[2, 0].set_xlabel("Waktu (menit)"); axs[2, 1].set_xlabel("Waktu (menit)")
    fig.tight_layout(); fig.savefig(f"{OUT}/03_impuls_ramp_sinus.png", dpi=120); plt.close(fig)

    # 4. Tabel Euler manual (dt = 60 s, u = 100% sejak t=0)
    print("\nTabel Euler manual (dt=60 s, u=1):")
    Tm = 22.0
    for k in range(6):
        d = (Q_MAX - (Tm - T_OUT)/R)/C
        print(f"{k*60:4d} {Tm:8.4f} {d:.6f} {Tm + d*60:8.4f}")
        Tm = Tm + d*60
