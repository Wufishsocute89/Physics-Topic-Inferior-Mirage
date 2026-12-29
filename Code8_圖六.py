import numpy as np
import matplotlib.pyplot as plt

def n_air(y, delta_T=45.0, H=0.8, P_hpa=1013.25, T_inf=30.0):
    y_pos = np.maximum(y, 0.0)
    T_c = T_inf + delta_T * np.exp(-y_pos / H)
    return 1.0 + 77.6e-6 * P_hpa / (T_c + 273.15)

def trace_snell_by_dy(dy, y0=0.6, alpha0_deg=0.08, x_max=600.0, dx=0.5,
                      delta_T=45.0, H=0.8):
    x, y = 0.0, float(y0)
    alpha = np.deg2rad(alpha0_deg)
    direction = -1.0  # -1: 向下, +1: 向上

    def n_layered(y_val):
        idx = np.floor(max(y_val, 0.0) / dy)
        return n_air((idx + 0.5) * dy, delta_T=delta_T, H=H)

    invariant = n_layered(y) * np.cos(alpha)
    xs, ys = [x], [y]
    turned = False
    y_min = y

    for _ in range(int(x_max / dx)):
        x_next = x + dx
        y_next = y + direction * dx * np.tan(alpha)

        if y_next <= 0.0:
            xs.append(x_next)
            ys.append(0.0)
            y_min = 0.0
            break

        n_next = n_layered(y_next)
        cos_next = invariant / n_next

        if direction < 0 and cos_next >= 1.0:
            direction = 1.0
            alpha = 1e-4
            turned = True
            y_next = y + direction * dx * np.tan(alpha)
            invariant = n_layered(y_next) * np.cos(alpha)
        else:
            alpha = np.arccos(np.clip(cos_next, 0.0, 1.0))

        x, y = x_next, y_next
        xs.append(x)
        ys.append(y)
        if y < y_min:
            y_min = y

    return np.array(xs), np.array(ys), y_min, turned

# 測試組（數量級）與獨立參考基準（更細一層）
exps = [-1, -2, -3]
ref_exp = -4
all_exps = exps + [ref_exp]

x_grid = np.linspace(0.0, 600.0, 1201)
res = {}
for e in all_exps:
    xs, ys, y_min, turned = trace_snell_by_dy(dy=10.0**e)
    res[e] = {
        "dy": 10.0**e,
        "xs": xs,
        "ys": ys,
        "y_interp": np.interp(x_grid, xs, ys, left=np.nan, right=np.nan),
        "y_min": y_min,
        "turned": turned,
    }

ref = res[ref_exp]

fig = plt.figure(figsize=(11.5, 8))
gs = fig.add_gridspec(2, 1, height_ratios=[1.6, 1.0])
ax_top = fig.add_subplot(gs[0])
ax_bot = fig.add_subplot(gs[1])

colors = {-1: "#d62728", -2: "#ff7f0e", -3: "#1f77b4", -4: "#0b3c5d"}
styles = {-1: ":", -2: "--", -3: "-.", -4: "-"}

for e in all_exps:
    r = res[e]
    status = "turn" if r["turned"] else "hit"
    ax_top.plot(
        r["xs"], r["ys"],
        color=colors[e], linestyle=styles[e], linewidth=1.8,
        label=f"dy = 1e{e} m (y_min={r['y_min']:.3f} m, {status})"
    )

ax_top.axhline(0.0, color="black", linewidth=1.5)
ax_top.set_xlim(0, 600)
ax_top.set_ylim(-0.02, 0.75)
ax_top.set_xlabel("Distance x (m)")
ax_top.set_ylabel("Height y (m)")
ax_top.set_title("Layer Thickness Comparison Across Orders of Magnitude (with Inset)")
ax_top.grid(True, linestyle="--", alpha=0.4)
ax_top.legend(loc="upper right", fontsize=8.5)

# 以實際折返點（例如 dy=1e-4 的最低點 x）為中心自動放大
ref_xs, ref_ys = res[ref_exp]["xs"], res[ref_exp]["ys"]
x_turn = ref_xs[np.argmin(ref_ys)]

ax_ins = ax_top.inset_axes([0.55, 0.10, 0.42, 0.42])
for e in all_exps:
    r = res[e]
    ax_ins.plot(r["xs"], r["ys"], color=colors[e], linestyle=styles[e], linewidth=1.6)

ax_ins.set_xlim(max(0, x_turn - 80), min(600, x_turn + 120))
ax_ins.set_ylim(0.46, 0.68)
ax_ins.grid(True, linestyle=":", alpha=0.5)
ax_ins.set_title("Zoom: Turning Region", fontsize=8.5)
ax_top.indicate_inset_zoom(ax_ins, edgecolor="gray", alpha=0.6)

# 下圖：只畫 exps，對照獨立參考 ref_exp
dy_vals, rmse_vals, ymin_errs = [], [], []
for e in exps:
    r = res[e]
    mask = np.isfinite(r["y_interp"]) & np.isfinite(ref["y_interp"])
    rmse = np.sqrt(np.mean((r["y_interp"][mask] - ref["y_interp"][mask])**2)) if np.any(mask) else np.nan
    dy_err = abs(r["y_min"] - ref["y_min"])
    dy_vals.append(r["dy"])
    rmse_vals.append(rmse if rmse > 0 else np.nan)
    ymin_errs.append(dy_err if dy_err > 0 else np.nan)

dy_vals = np.array(dy_vals)
ax_bot.loglog(dy_vals, rmse_vals, "o-", color="#006d77", linewidth=2.0, label=f"RMSE vs dy=1e{ref_exp} m")
ax_bot.loglog(dy_vals, ymin_errs, "s--", color="#e29578", linewidth=1.8, label=f"|Δy_min| vs dy=1e{ref_exp} m")
# 參考斜率 O(dy)
ref_line = (rmse_vals[0] / dy_vals[0]) * dy_vals
ax_bot.loglog(dy_vals, ref_line, ":", color="gray", linewidth=1.3, label="O(dy) reference")

ax_bot.invert_xaxis()
ax_bot.set_xlabel("Layer Thickness dy (m, log scale; finer toward right)")
ax_bot.set_ylabel("Error (m, log scale)")
ax_bot.grid(True, which="both", linestyle="--", alpha=0.4)
ax_bot.legend(loc="best", fontsize=8.5)

plt.tight_layout()
plt.savefig("order_of_magnitude_comparison_fixed.png", dpi=220)
plt.show()
