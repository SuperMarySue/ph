import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import linregress

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 1. 数据准备 ====================
print("=" * 50)
print("单摆实验：重力加速度估算")
print("=" * 50)

# 原始数据（摆长单位：厘米）
L_cm = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100], dtype=float)
T = np.array([0.63, 0.89, 1.09, 1.26, 1.41, 1.55, 1.67, 1.79, 1.90, 2.00], dtype=float)

# 单位转换：厘米 → 米
L_m = L_cm / 100.0

# 计算 T²
T_squared = T ** 2

print("\n【数据准备】")
print(f"摆长 L (m): {L_m}")
print(f"周期 T (s): {T}")
print(f"T² (s²): {T_squared}")

# ==================== 2. 线性回归法 ====================
print("\n" + "=" * 50)
print("【线性回归法】")
print("=" * 50)

# 公式转换：T² = (4π²/g) * L
# 对 L_m 和 T_squared 做线性回归
slope, intercept, r_value, p_value, std_err = linregress(L_m, T_squared)

# 计算 g
g_linear = 4 * np.pi**2 / slope
r_squared = r_value ** 2

print(f"\n线性回归结果：")
print(f"  斜率 k = {slope:.4f} s²/m")
print(f"  截距 = {intercept:.6f} s²")
print(f"  R² = {r_squared:.6f}")
print(f"\n重力加速度 g = 4π²/k = {g_linear:.4f} m/s²")

# ==================== 3. 非线性拟合法 ====================
print("\n" + "=" * 50)
print("【非线性拟合法】")
print("=" * 50)

# 定义模型函数：T = 2π * sqrt(L/g)
def model(L, g):
    return 2 * np.pi * np.sqrt(L / g)

# 使用 curve_fit 拟合原始数据
popt, pcov = curve_fit(model, L_m, T, p0=[9.8])
g_nonlinear = popt[0]
g_error = np.sqrt(pcov[0, 0])

print(f"\n非线性拟合结果：")
print(f"  g = {g_nonlinear:.4f} ± {g_error:.4f} m/s²")

# ==================== 4. 可视化 ====================
print("\n" + "=" * 50)
print("【可视化】")
print("=" * 50)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# 左图：L_m vs T_squared 散点 + 拟合直线
ax1.scatter(L_m, T_squared, color='blue', s=80, label='实验数据', zorder=3)

# 绘制拟合直线
L_fit = np.linspace(0, max(L_m) * 1.1, 100)
T_squared_fit = slope * L_fit + intercept
ax1.plot(L_fit, T_squared_fit, 'r-', linewidth=2, label=f'线性拟合 (R²={r_squared:.4f})')

ax1.set_xlabel('摆长 L (m)', fontsize=12)
ax1.set_ylabel('周期平方 T² (s²)', fontsize=12)
ax1.set_title('线性回归法：T² vs L', fontsize=14)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# 添加公式和结果文本
textstr1 = f'$T^2 = \\frac{{4\\pi^2}}{{g}} L$\n'
textstr1 += f'斜率 $k = {slope:.4f}$ s²/m\n'
textstr1 += f'$g = {g_linear:.4f}$ m/s²\n'
textstr1 += f'$R^2 = {r_squared:.6f}$'
ax1.text(0.05, 0.95, textstr1, transform=ax1.transAxes, fontsize=10,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# 右图：L_m vs T 散点 + 拟合曲线
ax2.scatter(L_m, T, color='green', s=80, label='实验数据', zorder=3)

# 绘制拟合曲线
L_fit_curve = np.linspace(0.01, max(L_m) * 1.1, 100)
T_fit_curve = model(L_fit_curve, g_nonlinear)
ax2.plot(L_fit_curve, T_fit_curve, 'r-', linewidth=2, label=f'非线性拟合')

ax2.set_xlabel('摆长 L (m)', fontsize=12)
ax2.set_ylabel('周期 T (s)', fontsize=12)
ax2.set_title('非线性拟合法：T vs L', fontsize=14)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

# 添加公式和结果文本
textstr2 = f'$T = 2\\pi \\sqrt{{\\frac{{L}}{{g}}}}$\n'
textstr2 += f'$g = {g_nonlinear:.4f}$ m/s²'
ax2.text(0.05, 0.95, textstr2, transform=ax2.transAxes, fontsize=10,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

plt.tight_layout()
plt.savefig('pendulum_fit.png', dpi=150, bbox_inches='tight')
print("\n图片已保存为 pendulum_fit.png")

# ==================== 结果汇总 ====================
print("\n" + "=" * 50)
print("【结果汇总】")
print("=" * 50)
print(f"\n线性回归法：")
print(f"  g = {g_linear:.4f} m/s²")
print(f"  R² = {r_squared:.6f}")
print(f"\n非线性拟合法：")
print(f"  g = {g_nonlinear:.4f} m/s²")
print(f"\n标准重力加速度参考值：g₀ = 9.80665 m/s²")
print(f"线性回归相对误差：{abs(g_linear - 9.80665) / 9.80665 * 100:.2f}%")
print(f"非线性拟合相对误差：{abs(g_nonlinear - 9.80665) / 9.80665 * 100:.2f}%")
print("=" * 50)

plt.show()
