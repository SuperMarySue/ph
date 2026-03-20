import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score

# 1. 数据准备
# 实验数据：摆长(cm)和周期(s)
L_cm = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
T = np.array([0.63, 0.89, 1.09, 1.26, 1.41, 1.55, 1.67, 1.79, 1.90, 2.00])

# 单位转换：厘米→米
L_m = L_cm / 100.0

# 计算 T_squared = T²
T_squared = T ** 2

# 2. 线性回归法
# 公式转换：T² = (4π²/g) * L
# 使用 numpy 进行线性回归
coefficients = np.polyfit(L_m, T_squared, 1)
k = coefficients[0]  # 斜率
intercept = coefficients[1]  # 截距

# 计算 g = 4π²/k
g_linear = (4 * np.pi ** 2) / k

# 计算 R²
T_squared_pred = k * L_m + intercept
r2_linear = r2_score(T_squared, T_squared_pred)

print("=" * 50)
print("线性回归法结果：")
print(f"斜率 k = {k:.4f} s²/m")
print(f"截距 = {intercept:.4f} s²")
print(f"重力加速度 g = {g_linear:.4f} m/s²")
print(f"R² = {r2_linear:.4f}")
print("=" * 50)

# 3. 非线性拟合法
# 定义模型函数
def model(L, g):
    return 2 * np.pi * np.sqrt(L / g)

# 使用 curve_fit 拟合原始数据 (L_m, T)
popt, pcov = curve_fit(model, L_m, T, p0=[9.8])
g_nonlinear = popt[0]

# 计算非线性拟合的 R²
T_pred_nonlinear = model(L_m, g_nonlinear)
r2_nonlinear = r2_score(T, T_pred_nonlinear)

print("非线性拟合法结果：")
print(f"重力加速度 g = {g_nonlinear:.4f} m/s²")
print(f"R² = {r2_nonlinear:.4f}")
print("=" * 50)

# 4. 可视化
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# 左图：L_m vs T_squared 散点 + 拟合直线
ax1.scatter(L_m, T_squared, color='blue', label='实验数据')
ax1.plot(L_m, T_squared_pred, 'r-', label=f'拟合直线: y = {k:.4f}x + {intercept:.4f}')
ax1.set_xlabel('摆长 L (m)')
ax1.set_ylabel('周期平方 T² (s²)')
ax1.set_title('线性回归：L vs T²')
ax1.legend()
ax1.grid(True)

# 右图：L_m vs T 散点 + 拟合曲线
# 创建平滑曲线
L_smooth = np.linspace(min(L_m), max(L_m), 100)
T_smooth = model(L_smooth, g_nonlinear)

ax2.scatter(L_m, T, color='green', label='实验数据')
ax2.plot(L_smooth, T_smooth, 'r-', label=f'拟合曲线: g = {g_nonlinear:.4f} m/s²')
ax2.set_xlabel('摆长 L (m)')
ax2.set_ylabel('周期 T (s)')
ax2.set_title('非线性拟合：L vs T')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig('pendulum_fit.png', dpi=300, bbox_inches='tight')
plt.show()

print("图像已保存为 pendulum_fit.png")
