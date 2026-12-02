import numpy as np
import matplotlib.pyplot as plt

def discrete_scatter(x1, x2, y, ax=None, markers=None, s=25, alpha=0.75):
    if ax is None:
        ax = plt.gca()
    if markers is None:
        markers = ['o', '^', 's', 'D']
    for idx, cls in enumerate(np.unique(y)):
        mask = (y == cls)
        ax.scatter(
            x1[mask], x2[mask],
            marker=markers[idx % len(markers)],
            s=s, alpha=alpha, label=f"Class {cls}"
        )
    ax.legend()
    return ax

def plot_2d_separator(classifier, X, ax=None, eps=0.5, fill=True, alpha=0.25):
    if ax is None:
        ax = plt.gca()
    x_min, x_max = X[:, 0].min() - eps, X[:, 0].max() + eps
    y_min, y_max = X[:, 1].min() - eps, X[:, 1].max() + eps
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    if hasattr(classifier, "predict_proba"):
        zz = classifier.predict_proba(grid)[:, 1].reshape(xx.shape)
    else:
        zz = classifier.predict(grid).reshape(xx.shape)
    if fill:
        ax.contourf(xx, yy, zz, levels=20, cmap='RdBu_r', alpha=alpha)
    ax.contour(xx, yy, zz, levels=[0.5], colors='black', linewidths=1.5)
    return ax
