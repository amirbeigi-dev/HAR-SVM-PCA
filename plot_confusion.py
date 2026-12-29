"""Draw results/confusion_matrix.csv in a light and a dark version."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

THEMES = {
    "light": ("#ffffff", "#191919", ["#f4f8fe", "#84b9f3", "#1757ac"]),
    "dark": ("#191919", "#efefef", ["#232a33", "#1757ac", "#84b9f3"]),
}


def main():
    matrix = pd.read_csv("results/confusion_matrix.csv", index_col=0)
    share = matrix.div(matrix.sum(axis=1), axis=0)
    names = [name.replace("_", " ").capitalize() for name in matrix.index]
    for theme, (surface, ink, ramp) in THEMES.items():
        fig, ax = plt.subplots(figsize=(7.6, 5.6), facecolor=surface)
        ax.imshow(share, cmap=LinearSegmentedColormap.from_list("blue", ramp), vmin=0, vmax=1)
        for row in range(len(names)):
            for col in range(len(names)):
                strong = share.iat[row, col] > 0.5
                color = ("#ffffff" if theme == "light" else "#0b0b0b") if strong else ink
                ax.text(col, row, matrix.iat[row, col], ha="center", va="center", color=color, fontsize=12)
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right", color=ink)
        ax.set_yticks(range(len(names)), names, color=ink)
        ax.set_xlabel("Predicted", color=ink)
        ax.set_ylabel("Actual", color=ink)
        ax.set_xticks([i - 0.5 for i in range(1, len(names))], minor=True)
        ax.set_yticks([i - 0.5 for i in range(1, len(names))], minor=True)
        ax.grid(which="minor", color=surface, linewidth=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        fig.tight_layout()
        fig.savefig(f"results/confusion-{theme}.png", dpi=160, facecolor=surface)


if __name__ == "__main__":
    main()
