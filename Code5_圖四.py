import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. 共用物理模型：溫度剖面、折射率與解析梯度
# ---------------------------------------------------------
P_HPA = 1013.25
T_INF = 30.0
H_LAYER = 0.6
R_EARTH = 6.371e6

def n_and_dndy(y, delta_T=30.0, H=H_LAYER, P=P_HPA):
    y_arr = np.asarray(y, dtype=float)
    exp_term = np.exp(-y_arr / H)
    T = T_INF + delta_T * exp_term
    dT_dy = -(delta_T / H) * exp_term

    coeff = 77.6e-6 * P
    denom = T + 273.15
    n = 1.0 + coeff / denom
    dn_dT = -coeff / (denom ** 2)
    dn_dy = dn_dT * dT_dy
    return n, dn_dy

def critical_ratio(y0, alpha0_deg, delta_T=30.0, H=H_LAYER, P_hpa=P_HPA):
    n0, _ = n_and_dndy(y0, delta_T=delta_T, H=H, P=P_hpa)
    n_surf, _ = n_and_dndy(0.0, delta_T=delta_T, H=H, P=P_hpa)
    return (float(n0) * np.cos(np.deg2rad(alpha0_deg))) / float(n_surf)

# ---------------------------------------------------------
# 2. 方法 A：離散分層 Snell 步進
# ---------------------------------------------------------
def trace_snell_step(y0=0.6, alpha0_deg=0.15, delta_T=30.0, H=H_LAYER,
                     x_max=1000.0, dx=10.0):
    alpha = np.deg2rad(alpha0_deg)
    n0, _ = n_and_dndy(y0, delta_T=delta_T, H=H)
    invariant = float(n0) * np.cos(alpha)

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

        n_next, _ = n_and_dndy(y_next, delta_T=delta_T, H=H)
        cos_next = invariant / float(n_next)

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
    }

# ---------------------------------------------------------
# 3. 方法 B：弧長參數化 RK4
# ---------------------------------------------------------
def trace_rk4(y0=0.6, alpha0_deg=0.15, delta_T=30.0, H=H_LAYER,
              x_max=1000.0, ds=0.25):
    x, y = 0.0, float(y0)
    alpha = -np.deg2rad(alpha0_deg)

    xs, ys = [x], [y]
    turned = False
    hit_ground = False
    turn_pt = None

    def rhs(y_val, alpha_val):
        n, dn_dy = n_and_dndy(max(y_val, 0.0), delta_T=delta_T, H=H)
        return np.cos(alpha_val), np.sin(alpha_val), (dn_dy / n) * np.cos(alpha_val)

    max_steps = int((x_max * 2.5) / ds)
    for _ in range(max_steps):
        k1x, k1y, k1a = rhs(y, alpha)
        k2x, k2y, k2a = rhs(y + 0.5 * ds * k1y, alpha + 0.5 * ds * k1a)
        k3x, k3y, k3a = rhs(y + 0.5 * ds * k2y, alpha + 0.5 * ds * k2a)
        k4x, k4y, k4a = rhs(y + ds * k3y, alpha + ds * k3a)

        x_next = x + (ds / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
        y_next = y + (ds / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)
        alpha_next = alpha + (ds / 6.0) * (k1a + 2 * k2a + 2 * k3a + k4a)

        if y_next <= 0.0:
            xs.append(x_next)
            ys.append(0.0)
            hit_ground = True
            break

        if (not turned) and (alpha < 0.0) and (alpha_next >= 0.0):
            turned = True
            turn_pt = (x_next, y_next)

        x, y, alpha = x_next, y_next, alpha_next
        xs.append(x)
        ys.append(y)

        if x >= x_max:
            break

    return {
        "x": np.array(xs),
        "y": np.array(ys),
        "turned": turned,
        "hit_ground": hit_ground,
        "turn_pt": turn_pt,
    }

# ---------------------------------------------------------
# 4. 1,000 m 疊合比較圖（上排軌跡 + 下排高度差 |y_RK4 - y_Snell|）
# ---------------------------------------------------------
y0 = 0.6
H = 0.6
x_max = 1000.0
snell_dx = 10.0  # 若想改回原本 1.0 m，改這裡即可

angles = [0.05, 0.15, 0.30, 0.60]
delta_Ts = [10.0, 20.0, 35.0, 50.0]

fig, axes = plt.subplots(2, 2, figsize=(14, 8.2), sharex=True,
                         gridspec_kw={"height_ratios": [2.2, 1.0]})

dash_style = (0, (8, 4))
x_eval = np.linspace(0.0, x_max, 2000)

# 左欄：固定 ΔT = 30 °C
for a0 in angles:
    ratio = critical_ratio(y0, a0, delta_T=30.0, H=H)
    rk = trace_rk4(y0=y0, alpha0_deg=a0, delta_T=30.0, H=H, x_max=x_max, ds=0.25)
    sn = trace_snell_step(y0=y0, alpha0_deg=a0, delta_T=30.0, H=H, x_max=x_max, dx=snell_dx)

    line_rk, = axes[0, 0].plot(
        rk["x"], rk["y"], linestyle="-", linewidth=0.5, alpha=0.8,
        label=f"α0={a0:.2f}° (R={ratio:.5f})"
    )
    color = line_rk.get_color()
    axes[0, 0].plot(
        sn["x"], sn["y"], linestyle=dash_style, linewidth=0.5, alpha=0.6, color=color
    )

    if rk["turn_pt"] is not None:
        axes[0, 0].scatter(*rk["turn_pt"], marker="o", facecolors="none",
                           edgecolors=color, s=55, linewidths=1.2, alpha=0.9, zorder=5)
    if sn["turn_pt"] is not None:
        axes[0, 0].scatter(*sn["turn_pt"], marker="D", s=26, color=color, alpha=0.75, zorder=6)

    y_rk_i = np.interp(x_eval, rk["x"], rk["y"])
    y_sn_i = np.interp(x_eval, sn["x"], sn["y"])
    axes[1, 0].plot(x_eval, np.abs(y_rk_i - y_sn_i), linewidth=0.8, alpha=0.85, color=color)

# 右欄：固定 α0 = 0.20°
for dT in delta_Ts:
    ratio = critical_ratio(y0, 0.20, delta_T=dT, H=H)
    rk = trace_rk4(y0=y0, alpha0_deg=0.20, delta_T=dT, H=H, x_max=x_max, ds=0.25)
    sn = trace_snell_step(y0=y0, alpha0_deg=0.20, delta_T=dT, H=H, x_max=x_max, dx=snell_dx)

    line_rk, = axes[0, 1].plot(
        rk["x"], rk["y"], linestyle="-", linewidth=0.5, alpha=0.8,
        label=f"ΔT={dT:.0f}°C (R={ratio:.5f})"
    )
    color = line_rk.get_color()
    axes[0, 1].plot(
        sn["x"], sn["y"], linestyle=dash_style, linewidth=0.5, alpha=0.6, color=color
    )

    if rk["turn_pt"] is not None:
        axes[0, 1].scatter(*rk["turn_pt"], marker="o", facecolors="none",
                           edgecolors=color, s=55, linewidths=1.2, alpha=0.9, zorder=5)
    if sn["turn_pt"] is not None:
        axes[0, 1].scatter(*sn["turn_pt"], marker="D", s=26, color=color, alpha=0.75, zorder=6)

    y_rk_i = np.interp(x_eval, rk["x"], rk["y"])
    y_sn_i = np.interp(x_eval, sn["x"], sn["y"])
    axes[1, 1].plot(x_eval, np.abs(y_rk_i - y_sn_i), linewidth=0.8, alpha=0.85, color=color)

# 軸設定與圖例線寬加粗（僅圖例，不影響曲線）
for col, title_top in enumerate([
    f"[1000 m] RK4 (-) vs Snell (dx={snell_dx:.0f}m) | ΔT=30°C",
    f"[1000 m] RK4 (-) vs Snell (dx={snell_dx:.0f}m) | α0=0.20°",
]):
    axes[0, col].axhline(0, color="black", linewidth=1.5)
    axes[0, col].set_xlim(0, x_max)
    axes[0, col].set_ylim(-0.03, 0.75)
    axes[0, col].set_title(title_top)
    axes[0, col].set_ylabel("Height y (m)")
    axes[0, col].grid(True, linestyle="--", alpha=0.5)
    leg = axes[0, col].legend(fontsize=8, loc="upper right")
    for h in leg.legend_handles:
        h.set_linewidth(2.0)

    axes[1, col].set_yscale("log")
    axes[1, col].set_xlabel("Distance x (m)")
    axes[1, col].set_ylabel("|y_RK4 - y_Snell| (m)")
    axes[1, col].grid(True, which="both", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("task1_1000m_overlay.png", dpi=200)
plt.show()
