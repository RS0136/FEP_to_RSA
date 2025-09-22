# =============================================================================
# NOTE: This file has been annotated with high-level English comments.
# - Purpose: Explain what each small block of computation is doing.
# - Constraint: No algorithmic details are disclosed; comments stay at the level of I/O,
#               data preparation, simple summaries, plotting setup, and persistence.
# - Safety: The executable code (logic and parameters) is unchanged.
# =============================================================================

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cycler
matplotlib.rcParams['image.cmap'] = 'Greys'
matplotlib.rcParams['axes.prop_cycle'] = cycler(color=['0.25'])
matplotlib.rcParams['text.color'] = '0.0'
matplotlib.rcParams['axes.labelcolor'] = '0.0'
matplotlib.rcParams['xtick.color'] = '0.0'
matplotlib.rcParams['ytick.color'] = '0.0'
matplotlib.rcParams['grid.color'] = '0.5'
matplotlib.rcParams['patch.edgecolor'] = '0.5'

# Persist the figure to disk (PNG/PDF) so it can be embedded elsewhere.
def _save(fig, base: str):
    # If base indicates a skipped figure, do not persist files.
    if base is None:
        plt.close(fig)
        return
    fig.savefig(base + ".png", bbox_inches="tight", dpi=150)
    fig.savefig(base + ".pdf", bbox_inches="tight")
    # Release figure resources to avoid memory build-up.
    plt.close(fig)

def bar_series(values, labels, xlabel, ylabel, base, yerr=None, rotation=0):
    # Normalize values to a NumPy array and a consistent dtype.
    values = np.asarray(values, dtype=float)
    idx = np.arange(len(values))
    # Set up a fresh figure and axes for plotting (no style assumptions).
    fig, ax = plt.subplots(figsize=(6,4))
    # Render a bar chart to compare discrete categories.
    ax.bar(idx, values, yerr=yerr, capsize=3)
    # Label the horizontal axis for clarity.
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if labels is not None:
        ax.set_xticks(idx, labels, rotation=rotation)
    # Light grid for readability; does not affect data.
    ax.grid(axis="y", alpha=0.2, linestyle="--")
    # Persist the figure to disk (PNG/PDF) so it can be embedded elsewhere.
    _save(fig, base)

def bar_pairs(x, y, xlabel, ylabel, base, tick_labels=None, yerr=None, rotation=0):
    # Normalize values to a NumPy array and a consistent dtype.
    x = np.asarray(x); y = np.asarray(y, dtype=float)
    # Set up a fresh figure and axes for plotting (no style assumptions).
    fig, ax = plt.subplots(figsize=(6,4))
    # Render a bar chart to compare discrete categories.
    ax.bar(x, y, yerr=yerr, capsize=3)
    # Label the horizontal axis for clarity.
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if tick_labels is not None:
        ax.set_xticks(x, tick_labels, rotation=rotation)
    # Light grid for readability; does not affect data.
    ax.grid(axis="y", alpha=0.2, linestyle="--")
    # Persist the figure to disk (PNG/PDF) so it can be embedded elsewhere.
    _save(fig, base)

def line_xy(x, y, xlabel, ylabel, base, xerr=None, yerr=None, use_markers=True, linewidth=1.5):
    # Normalize values to a NumPy array and a consistent dtype.
    x = np.asarray(x); y = np.asarray(y, dtype=float)
    # Set up a fresh figure and axes for plotting (no style assumptions).
    fig, ax = plt.subplots(figsize=(6,4))
    fmt = "-o" if use_markers else "-"
    # Overlay per-point uncertainty as black error bars (caps and line only).
    ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt=fmt, markersize=3, capsize=3, linewidth=linewidth)
    # Label the horizontal axis for clarity.
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    # Light grid for readability; does not affect data.
    ax.grid(alpha=0.2, linestyle="--")
    # Persist the figure to disk (PNG/PDF) so it can be embedded elsewhere.
    _save(fig, base)

def line_ci(x, y, xlabel, ylabel, base, yerr_low=None, yerr_high=None, use_markers=True, linewidth=1.5):
    # Normalize values to a NumPy array and a consistent dtype.
    x = np.asarray(x); y = np.asarray(y, dtype=float)
    # Set up a fresh figure and axes for plotting (no style assumptions).
    fig, ax = plt.subplots(figsize=(6,4))
    # Draw a line series to visualize the central tendency.
    ax.plot(x, y, "-" + ("o" if use_markers else ""), linewidth=linewidth, markersize=3)
    if yerr_low is not None and yerr_high is not None:
        # Normalize values to a NumPy array and a consistent dtype.
        yerr_low = np.clip(np.asarray(yerr_low, dtype=float), 0.0, np.inf)
        yerr_high = np.clip(np.asarray(yerr_high, dtype=float), 0.0, np.inf)
        fmt = "o-" if use_markers else "-"
        yerr = np.vstack([yerr_low, yerr_high])
        ax.errorbar(x, y, yerr=yerr, fmt=fmt, markersize=3, capsize=3, linewidth=linewidth, ecolor="black")
    # Label the horizontal axis for clarity.
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    # Light grid for readability; does not affect data.
    ax.grid(alpha=0.2, linestyle="--")
    # Persist the figure to disk (PNG/PDF) so it can be embedded elsewhere.
    _save(fig, base)

def scatter_xy(x, y, xlabel, ylabel, base):
    # Normalize values to a NumPy array and a consistent dtype.
    x = np.asarray(x); y = np.asarray(y, dtype=float)
    # Set up a fresh figure and axes for plotting (no style assumptions).
    fig, ax = plt.subplots(figsize=(5.5,4.5))
    # Scatter individual observations for a point-wise view.
    ax.scatter(x, y, s=14, alpha=0.7)
    # Label the horizontal axis for clarity.
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    # Light grid for readability; does not affect data.
    ax.grid(alpha=0.2, linestyle="--")
    # Persist the figure to disk (PNG/PDF) so it can be embedded elsewhere.
    _save(fig, base)

def hist1d(vals, bins, xlabel, ylabel, base):
    # Normalize values to a NumPy array and a consistent dtype.
    vals = np.asarray(vals, dtype=float)
    # Set up a fresh figure and axes for plotting (no style assumptions).
    fig, ax = plt.subplots(figsize=(6,4))
    # Render a histogram to inspect the distribution of values.
    ax.hist(vals, bins=bins)
    # Label the horizontal axis for clarity.
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    # Light grid for readability; does not affect data.
    ax.grid(axis="y", alpha=0.2, linestyle="--")
    # Persist the figure to disk (PNG/PDF) so it can be embedded elsewhere.
    _save(fig, base)

# Prepare a ROC-style view relating false positive and true positive rates.
def roc_curve_plot(fpr, tpr, xlabel, ylabel, base):
    # Set up a fresh figure and axes for plotting (no style assumptions).
    fig, ax = plt.subplots(figsize=(6,4))
    # Draw a line series to visualize the central tendency.
    ax.plot(fpr, tpr, "-")
    ax.plot([0,1],[0,1],"--", alpha=0.4)
    # Label the horizontal axis for clarity.
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    # Clamp the horizontal display range.
    ax.set_xlim(0,1); ax.set_ylim(0,1)
    # Light grid for readability; does not affect data.
    ax.grid(alpha=0.2, linestyle="--")
    # Persist the figure to disk (PNG/PDF) so it can be embedded elsewhere.
    _save(fig, base)