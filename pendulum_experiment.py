import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

L_cm = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
T = np.array([0.63, 0.89, 1.09, 1.26, 1.41, 1.55, 1.67, 1.79, 1.90, 2.00])

L_m = L_cm / 100.0
T_squared = T ** 2

print("=" * 50)
print("数据准备完成")
print(f"摆长 L (m): {L_m}")
print(f"周期 T (s): {T}")
print(f"T² (s²): {T_squared}")
print("=" * 50)

print("\n【方法一：线性回归法】")
print("公式: T² = (4π²/g) × L")

coefficients = np.polyfit(L_m, T_squared, 1)
k = coefficients[0]
b = coefficients[1]

T_squared_pred = k * L_m + b
ss_res = np.sum((T_squared - T_squared_pred) ** 2)
ss_tot = np.sum((T_squared - np.mean(T_squared)) ** 2)
r2 = 1 - (ss_res / ss_tot)

g_linear = 4 * np.pi**2 / k

print(f"斜率 k = {k:.6f} s²/m")
print(f"截距 b = {b:.6f} s²")
print(f"重力加速度 g = {g_linear:.4f} m/s²")
print(f"R² = {r2:.6f}")

print("\n【方法二：非线性拟合法】")
print("公式: T = 2π√(L/g)")

def model(L, g):
    return 2 * np.pi * np.sqrt(L / g)

popt, pcov = curve_fit(model, L_m, T, p0=[9.8])
g_nonlinear = popt[0]
perr = np.sqrt(np.diag(pcov))

print(f"重力加速度 g = {g_nonlinear:.4f} ± {perr[0]:.4f} m/s²")

print("\n【结果对比】")
print(f"线性回归法: g = {g_linear:.4f} m/s²")
print(f"非线性拟合法: g = {g_nonlinear:.4f} m/s²")
print(f"标准值: g = 9.8067 m/s²")
print(f"线性回归相对误差: {abs(g_linear - 9.8067) / 9.8067 * 100:.2f}%")
print(f"非线性拟合相对误差: {abs(g_nonlinear - 9.8067) / 9.8067 * 100:.2f}%")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.scatter(L_m, T_squared, color='blue', s=80, label='实验数据', zorder=5)
L_fit = np.linspace(0, max(L_m) * 1.1, 100)
T_squared_fit = k * L_fit + b
ax1.plot(L_fit, T_squared_fit, 'r-', linewidth=2, label=f'拟合直线: T² = {k:.4f}L + {b:.4f}')
ax1.set_xlabel('摆长 L (m)', fontsize=12)
ax1.set_ylabel('T² (s²)', fontsize=12)
ax1.set_title(f'线性回归法: T² vs L\nR² = {r2:.6f}', fontsize=14)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, max(L_m) * 1.1)
ax1.set_ylim(0, max(T_squared) * 1.1)

ax2.scatter(L_m, T, color='green', s=80, label='实验数据', zorder=5)
L_curve = np.linspace(0.01, max(L_m) * 1.1, 100)
T_curve = model(L_curve, g_nonlinear)
ax2.plot(L_curve, T_curve, 'r-', linewidth=2, label=f'拟合曲线: T = 2π√(L/g)\ng = {g_nonlinear:.4f} m/s²')
ax2.set_xlabel('摆长 L (m)', fontsize=12)
ax2.set_ylabel('周期 T (s)', fontsize=12)
ax2.set_title('非线性拟合法: T vs L', fontsize=14)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, max(L_m) * 1.1)
ax2.set_ylim(0, max(T) * 1.1)

plt.tight_layout()
plt.savefig('pendulum_fit.png', dpi=150, bbox_inches='tight')
print("\n图片已保存为 pendulum_fit.png")

plt.show()
