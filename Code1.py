import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. 物理模型：溫度剖面、空氣折射率與臨界比值
# ---------------------------------------------------------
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
    """計算 n(y0)*cos(alpha0) / n(0)，>= 1.0 代表具備全反射/轉折條件"""
    n0 = float(n_air(y0, delta_T=delta_T, H=H, P_hpa=P_hpa))
    n_surf = float(n_air(0.0, delta_T=delta_T, H=H, P_hpa=P_hpa))
    ratio = (n0 * np.cos(np.deg2rad(alpha0_deg))) / n_surf
    return ratio, n0, n_surf

# ---------------------------------------------------------
# 2. 分層 Snell 光線追蹤（記錄精確轉折點與著陸點）
# ---------------------------------------------------------
def trace_ray_snell(y0=0.6, alpha0_deg=0.15, delta_T=30.0, H=H_LAYER,
                    x_max=150.0, dx=0.25):
    alpha = np.deg2rad(alpha0_deg)
    n0 = float(n_air(y0, delta_T=delta_T, H=H))
    invariant = n0 * np.cos(alpha)

    direction = -1.0  # -1: 向下, +1: 向上
    y_curr = float(y0)
    xs, ys = [0.0], [y_curr]

    turned = False
    hit_ground = False
    turn_pt = None

    steps = int(x_max / dx)
    for _ in range(steps):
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
            # 達到轉折點，反轉為向上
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

# ---------------------------------------------------------
# 3. 繪製 2x2 整合檢查圖：
#    上排：150 m 尺度（轉折點顏色對齊＋臨界條件）
#    下排：1,000 m 尺度對照（含曲率落差警示線）
# ---------------------------------------------------------
y0 = 0.6
H = 0.6
angles = [0.05, 0.15, 0.30, 0.60]
delta_Ts = [10.0, 20.0, 35.0, 50.0]

fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))

for row, (x_max, dx) in enumerate([(150.0, 0.25), (1000.0, 1.0)]):
    curv_drop = (x_max ** 2) / (2.0 * R_EARTH)
    print(f"\n=== 尺度 x_max = {x_max:.0f} m（曲率落差 ≈ {curv_drop*100:.2f} cm）===")

    # 左欄：固定 ΔT = 30 °C，改變掠射角 α0
    ax_left = axes[row, 0]
    for a0 in angles:
        ratio, _, _ = critical_ratio(y0, a0, delta_T=30.0, H=H)
        res = trace_ray_snell(y0=y0, alpha0_deg=a0, delta_T=30.0, H=H, x_max=x_max, dx=dx)
        line, = ax_left.plot(
            res["x"], res["y"],
            label=f"α0={a0:.2f}° (R={ratio:.5f}, {'turn' if res['turned'] else 'hit'})"
        )
        if res["turn_pt"] is not None:
            # 散點顏色與曲線完全一致
            ax_left.scatter(*res["turn_pt"], color=line.get_color(), s=40, zorder=5)

    ax_left.axhline(0, color="black", linewidth=2)
    ax_left.set_ylim(-0.03, 0.75)
    ax_left.set_title(f"[{x_max:.0f} m] Varying Grazing Angle (ΔT=30°C, curv≈{curv_drop*100:.1f} cm)")
    ax_left.set_xlabel("Distance x (m)")
    ax_left.set_ylabel("Height y (m)")
    ax_left.grid(True, linestyle="--", alpha=0.5)
    ax_left.legend(fontsize=7.5, loc="upper right")

    # 右欄：固定 α0 = 0.20°，改變 ΔT
    ax_right = axes[row, 1]
    for dT in delta_Ts:
        ratio, _, _ = critical_ratio(y0, 0.20, delta_T=dT, H=H)
        res = trace_ray_snell(y0=y0, alpha0_deg=0.20, delta_T=dT, H=H, x_max=x_max, dx=dx)
        line, = ax_right.plot(
            res["x"], res["y"],
            label=f"ΔT={dT:.0f}°C (R={ratio:.5f}, {'turn' if res['turned'] else 'hit'})"
        )
        if res["turn_pt"] is not None:
            ax_right.scatter(*res["turn_pt"], color=line.get_color(), s=40, zorder=5)

    ax_right.axhline(0, color="black", linewidth=2)
    ax_right.set_ylim(-0.03, 0.75)
    ax_right.set_title(f"[{x_max:.0f} m] Varying ΔT / Gradient (α0=0.20°, curv≈{curv_drop*100:.1f} cm)")
    ax_right.set_xlabel("Distance x (m)")
    ax_right.set_ylabel("Height y (m)")
    ax_right.grid(True, linestyle="--", alpha=0.5)
    ax_right.legend(fontsize=7.5, loc="upper right")

plt.tight_layout()
plt.savefig("task1_combined_check.png", dpi=200)
plt.show()