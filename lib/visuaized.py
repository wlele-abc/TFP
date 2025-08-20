import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei']  # 设置字体为黑体
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# 加载数据
y_true = np.load('PEMSD7_true.npy')  # 真实值
y_pred = np.load('PEMSD7_pred.npy')  # 预测值

# 选择第一个时间点和第一个节点
y_true_selected = y_true[:, 0, 0, 0]  # 真实值
y_pred_selected = y_pred[:, 0, 0, 0]  # 预测值

# 检查形状
print("y_true_selected shape:", y_true_selected.shape)
print("y_pred_selected shape:", y_pred_selected.shape)

# 绘制折线图
plt.figure(figsize=(12, 6))
plt.plot(y_true_selected, label='True Values', marker='o', linestyle='-', color='blue', linewidth=1, markersize=4)
plt.plot(y_pred_selected, label='Predicted Values', marker='x', linestyle='--', color='red', linewidth=1, markersize=4)
plt.xlabel('timestep')
plt.ylabel('Values')
plt.title('Comparison between True Values and Predicted Values')
plt.legend()
plt.grid(True)
plt.show()
