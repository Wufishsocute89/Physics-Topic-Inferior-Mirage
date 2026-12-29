import numpy as np
import matplotlib.pyplot as plt

P_HPA = 1013.25
T_INF = 30.0
H_LAYER = 0.6
R_EARTH = 6.371e6

def temp_profile(y, T_inf=T_INF, delta_T=30.0, H=H_LAYER):
    y_arr = np.asarray(y, dtype=float)
    return T_inf + delta_T * np.exp(-y_arr / H)

def n_air(y, delta_T=30.0, H=H_LAYER, P_hpa=P_HPA):
    T = temp_profile(y, delta_T=delta_T, H=H)
    return 1.0 + 77.6e-6 * P_hpa / (T + 273.15)

def critical_ratio(y0, alpha0_deg, delta_T=30.0, H=H_LAYER, P_hpa=P_HPA):
    n0 = float(n_air(y0, delta_T=delta_T, H=H, P_hpa=P_hpa))
    n_surf = float(n_air(0.0, delta_T=delta_T, H=H, P_hpa=P_hpa))
    ratio = (n0 * np.cos(np.deg2rad(alpha0_deg))) / n_surf
    return ratio, n0, n_surf

def trace_ray_snell(y0=0.6, alpha0_deg=0.15, delta_T=30.0, H=H_LAYER,
                    x_max=1000.0, dx=1.0):
    alpha = np.deg2rad(alpha0_deg)
    n0 = float(n_air(y0, delta_T=delta_T, H=H))
    invariant = n0 * np.cos(alpha)

    direction = -1.0
    y_curr = float(y0)
    xs, ys = [0.0], [y_curr]

    turned = False
    hit_ground = False
    turn_pt = None

    for _ in range(int(x_max / dx)):
        x_next = xs[-1] + dx
        y_next = y_curr + direction * dx * np.tan(alpha)

        if y_next <= 0.0:
            xs.append(x_next)
            ys.append(0.0)
            hit_ground = True
            break

        n_next = float(n_air(y_next, delta_T=delta_T, H=H))
        cos_next = invariant / n_next

        if direction < 0 and cos_next >= 1.0:
            alpha = 0.0
            direction = 1.0
            turned = True
            turn_pt = (x_next, y_curr)
            y_next = y_curr
        else:
            alpha = np.arccos(np.clip(cos_next, -1.0, 1.0))

        xs.append(x_next)
        ys.append(y_next)
        y_curr = y_next

    return {
        "x": np.array(xs),
        "y": np.array(ys),
        "turned": turned,
        "hit_ground": hit_ground,
        "turn_pt": turn_pt,
        "y_min": float(np.min(ys)),
    }

y0 = 0.6
H = 0.6
x_max = 1000.0
dx = 1.0
curv_drop = (x_max ** 2) / (2.0 * R_EARTH)

angles = [0.05, 0.15, 0.30, 0.60]
delta_Ts = [10.0, 20.0, 35.0, 50.0]

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

print(f"=== x_max = {x_max:.0f} m (curv drop ≈ {curv_drop*100:.2f} cm) ===")
for a0 in angles:
    ratio, _, _ = critical_ratio(y0, a0, delta_T=30.0, H=H)
    res = trace_ray_snell(y0=y0, alpha0_deg=a0, delta_T=30.0, H=H, x_max=x_max, dx=dx)
    print(f"[α0={a0:.2f}°] R={ratio:.6f}, turned={res['turned']}, hit={res['hit_ground']}, y_min={res['y_min']:.3f}")
    line, = axes[0].plot(
        res["x"], res["y"],
        label=f"α0={a0:.2f}° (R={ratio:.5f}, {'turn' if res['turned'] else 'hit'})"
    )
    if res["turn_pt"] is not None:
        axes[0].scatter(*res["turn_pt"], color=line.get_color(), s=40, zorder=5)

axes[0].axhline(0, color="black", linewidth=2)
axes[0].set_ylim(-0.03, 0.75)
axes[0].set_title(f"[1000 m] Varying Grazing Angle (ΔT=30°C, curv≈{curv_drop*100:.1f} cm)")
axes[0].set_xlabel("Distance x (m)")
axes[0].set_ylabel("Height y (m)")
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].legend(fontsize=7.5, loc="upper right")

for dT in delta_Ts:
    ratio, _, _ = critical_ratio(y0, 0.20, delta_T=dT, H=H)
    res = trace_ray_snell(y0=y0, alpha0_deg=0.20, delta_T=dT, H=H, x_max=x_max, dx=dx)
    print(f"[ΔT={dT:.0f}°C] R={ratio:.6f}, turned={res['turned']}, hit={res['hit_ground']}, y_min={res['y_min']:.3f}")
    line, = axes[1].plot(
        res["x"], res["y"],
        label=f"ΔT={dT:.0f}°C (R={ratio:.5f}, {'turn' if res['turned'] else 'hit'})"
    )
    if res["turn_pt"] is not None:
        axes[1].scatter(*res["turn_pt"], color=line.get_color(), s=40, zorder=5)

axes[1].axhline(0, color="black", linewidth=2)
axes[1].set_ylim(-0.03, 0.75)
axes[1].set_title(f"[1000 m] Varying ΔT / Gradient (α0=0.20°, curv≈{curv_drop*100:.1f} cm)")
axes[1].set_xlabel("Distance x (m)")
axes[1].set_ylabel("Height y (m)")
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend(fontsize=7.5, loc="upper right")

plt.tight_layout()
plt.savefig("task1_1000m.png", dpi=200)
plt.show()
