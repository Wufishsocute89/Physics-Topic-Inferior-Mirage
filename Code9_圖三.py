import numpy as np
import matplotlib.pyplot as plt

P_HPA = 1013.25
T_INF = 30.0
H_LAYER = 0.6
R_EARTH = 6.371e6
Y_EYE = 1.7

def temp_profile(y, T_inf=T_INF, delta_T=30.0, H=H_LAYER):
    y_arr = np.asarray(y, dtype=float)
    return T_inf + delta_T * np.exp(-y_arr / H)

def n_air(y, delta_T=30.0, H=H_LAYER, P_hpa=P_HPA):
    T = temp_profile(y, delta_T=delta_T, H=H)
    return 1.0 + 77.6e-6 * P_hpa / (T + 273.15)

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

def fit_angle_to_eye(y0, delta_T=35.0, H=0.6, x_max=1000.0, dx=1.0, y_eye=Y_EYE):
    best = None
    for a0 in np.linspace(0.01, 2.5, 250):
        res = trace_ray_snell(y0=y0, alpha0_deg=a0, delta_T=delta_T, H=H, x_max=x_max, dx=dx)
        if not res["turned"] or res["hit_ground"]:
            continue
        turn_idx = int(np.argmin(res["y"]))
        sub_y = res["y"][turn_idx:]
        sub_x = res["x"][turn_idx:]
        idx = int(np.argmin(np.abs(sub_y - y_eye)))
        err = abs(sub_y[idx] - y_eye)
        if best is None or err < best["err"]:
            best = {"a0": a0, "err": err, "x_hit": float(sub_x[idx]), "res": res}
    return best

def fit_dT_to_eye(y0, alpha0_deg=0.25, H=0.6, x_max=1000.0, dx=1.0, y_eye=Y_EYE):
    best = None
    for dT in np.linspace(15.0, 80.0, 131):
        res = trace_ray_snell(y0=y0, alpha0_deg=alpha0_deg, delta_T=dT, H=H, x_max=x_max, dx=dx)
        if not res["turned"] or res["hit_ground"]:
            continue
        turn_idx = int(np.argmin(res["y"]))
        sub_y = res["y"][turn_idx:]
        sub_x = res["x"][turn_idx:]
        idx = int(np.argmin(np.abs(sub_y - y_eye)))
        err = abs(sub_y[idx] - y_eye)
        if best is None or err < best["err"]:
            best = {"dT": dT, "err": err, "x_hit": float(sub_x[idx]), "res": res}
    return best

def shift_to_eye_hit(fit, y_eye=Y_EYE):
    """以抵達 y_eye 的 x_hit 做線性插值對齊，讓所有曲線在 (0, y_eye) 重疊"""
    r = fit["res"]
    turn_idx = int(np.argmin(r["y"]))
    sub_x = r["x"][turn_idx:]
    sub_y = r["y"][turn_idx:]

    # 確保沿著 y 單調（若接近 y_eye 處有微小震盪則取最接近點）
    x_hit = fit["x_hit"]
    x_shifted = r["x"] - x_hit

    # 截斷到剛好抵達 y_eye（x_shifted <= 0）
    mask = x_shifted <= 0.0
    xs_s = np.append(x_shifted[mask], 0.0)
    ys_s = np.append(r["y"][mask], y_eye)
    return xs_s, ys_s, x_hit

y0_list = [0.4, 0.8, 1.2, 2.0]
H = 0.6
x_max = 1000.0
dx = 1.0

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

# 左圖：不同物體高度 y0，反解 α0 並對齊到同一眼位 (0, 1.7 m)
for y0 in y0_list:
    fit = fit_angle_to_eye(y0=y0, delta_T=35.0, H=H, x_max=x_max, dx=dx, y_eye=Y_EYE)
    if fit is not None:
        xs_s, ys_s, x_hit = shift_to_eye_hit(fit, y_eye=Y_EYE)
        line, = axes[0].plot(
            xs_s, ys_s,
            label=f"y0={y0:.1f}m (α0={fit['a0']:.2f}°, x_hit={x_hit:.0f}m)"
        )
        axes[0].scatter([xs_s[0]], [y0], color=line.get_color(), s=35, zorder=5)

axes[0].scatter([0.0], [Y_EYE], color="green", marker="*", s=160, zorder=7, label="Eye (0, 1.7 m)")
axes[0].axhline(Y_EYE, color="green", linestyle="--", linewidth=1.2)
axes[0].axhline(0, color="black", linewidth=2)
axes[0].set_ylim(-0.05, max(max(y0_list) + 0.5, Y_EYE + 0.8))
axes[0].set_title("Varying Object Height y0 -> Aligned Eye (ΔT=35°C)")
axes[0].set_xlabel("Relative Distance x - x_hit (m)")
axes[0].set_ylabel("Height y (m)")
axes[0].grid(True, linestyle="--", alpha=0.5)
axes[0].legend(
    fontsize=7.5,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.15),
    ncol=2,
    frameon=True,
)

# 右圖：不同物體高度 y0，固定 α0=0.25° 反解 ΔT 並對齊到同一眼位 (0, 1.7 m)
for y0 in y0_list:
    fit = fit_dT_to_eye(y0=y0, alpha0_deg=0.25, H=H, x_max=x_max, dx=dx, y_eye=Y_EYE)
    if fit is not None:
        xs_s, ys_s, x_hit = shift_to_eye_hit(fit, y_eye=Y_EYE)
        line, = axes[1].plot(
            xs_s, ys_s,
            label=f"y0={y0:.1f}m (ΔT={fit['dT']:.0f}°C, x_hit={x_hit:.0f}m)"
        )
        axes[1].scatter([xs_s[0]], [y0], color=line.get_color(), s=35, zorder=5)

axes[1].scatter([0.0], [Y_EYE], color="green", marker="*", s=160, zorder=7, label="Eye (0, 1.7 m)")
axes[1].axhline(Y_EYE, color="green", linestyle="--", linewidth=1.2)
axes[1].axhline(0, color="black", linewidth=2)
axes[1].set_ylim(-0.05, max(max(y0_list) + 0.5, Y_EYE + 0.8))
axes[1].set_title("Varying Object Height y0 -> Aligned Eye (α0=0.25°)")
axes[1].set_xlabel("Relative Distance x - x_hit (m)")
axes[1].set_ylabel("Height y (m)")
axes[1].grid(True, linestyle="--", alpha=0.5)
axes[1].legend(
    fontsize=7.5,
    loc="lower center",
    bbox_to_anchor=(0.5, 1.15),
    ncol=2,
    frameon=True,
)

plt.tight_layout(rect=[0, 0, 1, 0.86])
plt.savefig("task1_1000m_to_eye_aligned.png", dpi=200)
plt.show()
