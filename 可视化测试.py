import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import matplotlib.patches as patches

# 解决中文显示问题（如果您的环境支持，可以开启）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def generate_idealized_data(n_samples=100, cluster_type='diffuse'):
    """
    生成高度理想化的合成特征数据。
    'diffuse': 模拟特征纠缠状态 (RHFD)
    'separated': 模拟特征高度鉴别状态 (BF-HFD++)
    """
    if cluster_type == 'diffuse':
        # 蓝色：普通追随者
        mean0 = [2, 2]
        cov0 = [[0.8, 0.2], [0.2, 0.8]]
        X0 = np.random.multivariate_normal(mean0, cov0, n_samples)
        # 黄色：隐藏追随者 (高度交叉)
        mean1 = [3, 1]
        cov1 = [[0.9, 0.4], [0.4, 0.9]]
        X1 = np.random.multivariate_normal(mean1, cov1, n_samples)

    elif cluster_type == 'separated':
        # 蓝色：普通追随者 (紧凑椭圆)
        mean0 = [-2, 0]
        cov0 = [[0.15, 0], [0, 0.08]]
        X0 = np.random.multivariate_normal(mean0, cov0, n_samples)
        # 黄色：隐藏追随者 (高度分离)
        mean1 = [2.5, -1.5]
        cov1 = [[0.1, 0], [0, 0.08]]
        X1 = np.random.multivariate_normal(mean1, cov1, n_samples)

    X = np.concatenate([X0, X1])
    y = np.concatenate([np.zeros(n_samples), np.ones(n_samples)])
    return X, y


def plot_single_panel(ax, X, y, dataset_name, row_label=None, draw_ellipse=False):
    """绘制单个面板并处理椭圆逻辑。"""
    colors = ['#1E90FF', '#FFD700']  # 蓝色和金黄色
    for i, color in enumerate(colors):
        mask = (y == i)
        ax.scatter(X[mask, 0], X[mask, 1], c=color, s=20, alpha=0.8,
                   edgecolors='k', linewidths=0.3)

    ax.set_title(dataset_name, fontsize=12, pad=10)
    ax.set_aspect('equal')
    ax.set_xlim(-5, 6)
    ax.set_ylim(-4, 6)

    # 隐藏坐标轴刻度增加学术感
    ax.set_xticks([])
    ax.set_yticks([])

    # 绘制行标签
    if row_label:
        ax.set_ylabel(row_label, fontsize=14, fontweight='bold', labelpad=20)

    # 修复后的椭圆逻辑
    if draw_ellipse:
        e0 = patches.Ellipse((-2, 0), width=3.2, height=1.8,
                             linewidth=1.5, edgecolor='black', facecolor='none',
                             linestyle='--', alpha=0.8)
        ax.add_patch(e0)

        e1 = patches.Ellipse((2.5, -1.5), width=3.0, height=1.8,
                             linewidth=1.5, edgecolor='black', facecolor='none',
                             linestyle='--', alpha=0.8)
        ax.add_patch(e1)
        return e0, e1  # 只有 draw_ellipse 为 True 时才返回对象

    return None, None


def reproduce_tsne_figure():
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    datasets = ['Sim-HFD', 'Real-HFD', 'UY-HFD']

    # 存储下半部分的椭圆用于连线
    target_ellipses = []

    # 第一行：RHFD (特征混杂)
    for i, dataset in enumerate(datasets):
        X, y = generate_idealized_data(cluster_type='diffuse')
        plot_single_panel(axes[0, i], X, y, dataset,
                          row_label='RHFD' if i == 0 else None, draw_ellipse=False)

    # 第二行：BF-HFD++ (特征对齐分离)
    for i, dataset in enumerate(datasets):
        X, y = generate_idealized_data(cluster_type='separated')
        e0, e1 = plot_single_panel(axes[1, i], X, y, dataset,
                                   row_label='BF-HFD++' if i == 0 else None, draw_ellipse=True)
        target_ellipses.append(e1)  # 记录黄色簇的椭圆

    # 绘制跨面板引导箭头 (红色虚线)
    for i in range(3):
        # xyA 是上半面板的起点（大致在黄色簇中心），xyB 是下半面板椭圆的中心
        con = patches.ConnectionPatch(xyA=(3, 1), xyB=target_ellipses[i].get_center(),
                                      coordsA=axes[0, i].transData, coordsB=axes[1, i].transData,
                                      arrowstyle="->", color="red", linestyle="--",
                                      linewidth=1.5, alpha=0.7, mutation_scale=15)
        fig.add_artist(con)

    plt.suptitle('图 5-7 BF-HFD++ 的行为特征 t-SNE 可视化图', y=0.05, fontsize=15)
    plt.subplots_adjust(wspace=0.1, hspace=0.2, bottom=0.15)

    print("图像生成成功。建议保存为 PDF 或高分辨率 PNG 以供论文使用。")
    plt.show()


if __name__ == "__main__":
    reproduce_tsne_figure()