import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. 共用物理模型（定壓 + 指數熱邊界層）
# ---------------------------------------------------------
P_HPA = 1013.25
T_INF = 30.0
H_LAYER = 0.6

def n_and_dndy(y, delta_T=35.0, H=H_LAYER, P=P_HPA):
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

# ---------------------------------------------------------
# 2. 分層 Snell 追蹤（僅以分層解析度 dy 作為修正變因）
# ---------------------------------------------------------
def trace_snell_by_resolution(y0=0.6, alpha0_deg=0.20, delta_T=35.0, H=H_LAYER,
                              x_max=600.0, dy=0.05, dx_factor=4.0):
    alpha = np.deg2rad(alpha0_deg)
    n0, _ = n_and_dndy(y0, delta_T=delta_T, H=H)
    invariant = float(n0) * np.cos(alpha)

    dx = dy * dx_factor
    direction = -1.0  # -1: 向下, +1: 向上
    y_curr = float(y0)
    xs, ys = [0.0], [y_curr]

    y_min = y_curr
    x_turn = np.nan
    turned = False

    n_steps = int(x_max / dx)
    for _ in range(n_steps):
        x_next = xs[-1] + dx
        y_next = y_curr + direction * dx * np.tan(alpha)

        if y_next <= 0.0:
            xs.append(x_next)
            ys.append(0.0)
            y_min = 0.0
            break

        # 階梯化取樣：將 y 對應到分層網格中心
        y_layer = np.round(y_next / dy) * dy
        n_layer, _ = n_and_dndy(max(y_layer, 0.0), delta_T=delta_T, H=H)
        cos_next = invariant / float(n_layer)

        if direction < 0 and cos_next >= 1.0:
            alpha = 0.0
            direction = 1.0
            turned = True
            x_turn = x_next
            y_next = y_curr
        else:
            alpha = np.arccos(np.clip(cos_next, -1.0, 1.0))

        if y_next < y_min:
            y_min = y_next

        xs.append(x_next)
        ys.append(y_next)
        y_curr = y_next

    return np.array(xs), np.array(ys), y_min, x_turn, turned

# ---------------------------------------------------------
# 3. 參數設定：粗分層（修正前） vs. 細分層（修正後）
# ---------------------------------------------------------
y0 = 0.6
alpha0_deg = 0.20
delta_T = 35.0
H = 0.6
x_max = 600.0

dy_coarse = 0.20   # 修正前：較粗空氣分層
dy_fine   = 0.005  # 修正後：較細空氣分層

n0, _ = n_and_dndy(y0, delta_T=delta_T, H=H)
n_surf, _ = n_and_dndy(0.0, delta_T=delta_T, H=H)
crit_ratio = (float(n0) * np.cos(np.deg2rad(alpha0_deg))) / float(n_surf)
print(f"Critical ratio R = {crit_ratio:.6f} (>=1 才有機會折返)")

x_c, y_c, ymin_c, xturn_c, turned_c = trace_snell_by_resolution(
    y0=y0, alpha0_deg=alpha0_deg, delta_T=delta_T, H=H, x_max=x_max, dy=dy_coarse
)
x_f, y_f, ymin_f, xturn_f, turned_f = trace_snell_by_resolution(
    y0=y0, alpha0_deg=alpha0_deg, delta_T=delta_T, H=H, x_max=x_max, dy=dy_fine
)

# 共同 x 區間內插值計算殘差與 RMSE
x_common_max = min(x_c[-1], x_f[-1])
grid_x = np.linspace(0.0, x_common_max, 600)
y_c_i = np.interp(grid_x, x_c, y_c)
y_f_i = np.interp(grid_x, x_f, y_f)
dy_diff = y_f_i - y_c_i
rmse = np.sqrt(np.mean(dy_diff ** 2))

print(f"Coarse (dy={dy_coarse*100:.1f} cm): y_min={ymin_c:.4f} m, turned={turned_c}, x_turn={xturn_c}")
print(f"Fine   (dy={dy_fine*100:.2f} cm): y_min={ymin_f:.4f} m, turned={turned_f}, x_turn={xturn_f}")
print(f"RMSE (Fine - Coarse) = {rmse:.5f} m, |Δy_min| = {abs(ymin_f - ymin_c):.5f} m")

# ---------------------------------------------------------
# 4. 疊圖比較（上：軌跡疊合，下：高度差 Δy）
# ---------------------------------------------------------
fig, (ax_top, ax_bot) = plt.subplots(
    2, 1, figsize=(10.5, 6.8), sharex=True,
    gridspec_kw={"height_ratios": [2.4, 1.0]}
)

ax_top.plot(
    x_c, y_c, color="tab:red", linestyle="--", linewidth=1.7, alpha=0.80,
    label=f"Before (Coarse dy={dy_coarse*100:.1f} cm, y_min={ymin_c:.3f} m)"
)
ax_top.plot(
    x_f, y_f, color="tab:blue", linestyle="-", linewidth=2.0, alpha=0.95,
    label=f"After  (Fine   dy={dy_fine*100:.2f} cm, y_min={ymin_f:.3f} m)"
)

if turned_c and np.isfinite(xturn_c):
    ax_top.scatter([xturn_c], [ymin_c], marker="D", s=55, color="tab:red",
                   zorder=6, label="Coarse Turning Point")
if turned_f and np.isfinite(xturn_f):
    ax_top.scatter([xturn_f], [ymin_f], marker="o", s=65, facecolors="none",
                   edgecolors="tab:blue", linewidths=2.0, zorder=7,
                   label="Fine Turning Point")

ax_top.axhline(0, color="black", linewidth=1.6)
ax_top.set_ylabel("Height y (m)")
ax_top.set_ylim(-0.02, max(y0 * 1.15, 0.72))
ax_top.set_title(
    f"Ray Path Overlay by Layer Resolution: Before vs. After | RMSE = {rmse:.4f} m"
)
ax_top.grid(True, linestyle="--", alpha=0.45)
ax_top.legend(loc="upper right", fontsize=8.5)

ax_bot.plot(grid_x, dy_diff, color="teal", linewidth=1.4)
ax_bot.axhline(0, color="gray", linestyle=":", linewidth=1.2)
ax_bot.set_xlabel("Distance x (m)")
ax_bot.set_ylabel("Δy = y_fine - y_coarse (m)")
ax_bot.grid(True, linestyle="--", alpha=0.45)

plt.tight_layout()
plt.savefig("ray_overlay_resolution_before_after.png", dpi=220)
plt.show()
