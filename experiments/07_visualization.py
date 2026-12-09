import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.patches import Ellipse
from matplotlib import colors as mcolors
from scipy.stats import chi2
from sklearn.covariance import MinCovDet


def generate_contrast_colors(n):
    """
    Membuat warna yang cukup kontras untuk banyak cluster.
    Cocok untuk n besar, misalnya sampai 50.
    """
    hues = np.linspace(0, 1, n, endpoint=False)
    colors = []

    for i, h in enumerate(hues):
        # variasi saturation & value supaya tidak terlalu mirip
        s = 0.75 if i % 2 == 0 else 0.95
        v = 0.90 if i % 3 == 0 else 0.75
        rgb = mcolors.hsv_to_rgb((h, s, v))
        colors.append(rgb)

    return colors


def draw_confidence_ellipse(ax, x, y, color, confidence=0.85, lw=1.5):
    """
    Menggambar covariance ellipse untuk satu cluster.
    confidence=0.85 artinya skala elips berbasis chi-square 85%.
    """
    if len(x) < 3:
        return

    cov = np.cov(x, y)
    if np.linalg.det(cov) <= 1e-12:
        return

    mean_x = np.mean(x)
    mean_y = np.mean(y)

    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))

    scale = np.sqrt(chi2.ppf(confidence, df=2))
    width, height = 2 * scale * np.sqrt(eigenvalues)

    ellipse = Ellipse(
        (mean_x, mean_y),
        width=width,
        height=height,
        angle=angle,
        facecolor="none",
        edgecolor=color,
        linewidth=lw,
        alpha=0.9,
        linestyle="-"
    )
    ax.add_patch(ellipse)


def plot_tsne_with_ellipses(tsne_df, output_path):
    """
    tsne_df harus punya kolom:
    - tsne_1
    - tsne_2
    - cluster
    """
    clusters = sorted(tsne_df["cluster"].unique())
    n_clusters = len(clusters)

    color_list = generate_contrast_colors(n_clusters)
    color_map = {cluster: color_list[i] for i, cluster in enumerate(clusters)}

    fig, ax = plt.subplots(figsize=(12, 9))

    for cluster in clusters:
        subset = tsne_df[tsne_df["cluster"] == cluster]

        ax.scatter(
            subset["tsne_1"],
            subset["tsne_2"],
            s=26,
            alpha=0.75,
            color=color_map[cluster],
            label=str(cluster),
            edgecolors="black",
            linewidths=0.25
        )

        draw_confidence_ellipse(
            ax,
            subset["tsne_1"].values,
            subset["tsne_2"].values,
            color=color_map[cluster],
            confidence=0.85,
            lw=1.2
        )

    ax.set_title("t-SNE — exploratory local visualization", fontsize=16)
    ax.set_xlabel("t-SNE 1", fontsize=12)
    ax.set_ylabel("t-SNE 2", fontsize=12)

    # legend di luar plot biar nggak nutup titik
    ax.legend(
        title="Cluster",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        borderaxespad=0.0,
        ncol=2,
        fontsize=9,
        title_fontsize=11,
        frameon=True
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()