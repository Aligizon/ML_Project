"""Feature-importance plots for nPrint features."""
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from nprint_encoding import IPV4_FIELDS, UDP_FIELDS, field_names

# single-hue sequential ramp: light = near zero, dark = most important
CMAP = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
TEXT = "#333333"
SHORT = {"rbit": "R", "dfbit": "DF", "mfbit": "MF"}


def _style(ax):
    ax.tick_params(colors=TEXT, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def _header_grid(bit_imp, names):
    vals = np.array([bit_imp.get(n, 0.0) for n in names])
    grid = np.full(int(np.ceil(len(vals) / 32)) * 32, np.nan)
    grid[:len(vals)] = vals
    return grid.reshape(-1, 32)


def plot_header_heatmap(imp, payload_bytes, title="Which header bits the model uses"):
    """Figure-8-style heatmap: one cell per header bit, 32 bits per row,
    importance summed over all packets of a sample."""
    bit_imp = imp.groupby("bit")["importance"].sum()
    ipv4 = [f for f in IPV4_FIELDS if f[0] != "opt"]  # options are empty in this dataset
    headers = [("IPv4 (options omitted: empty in all packets)", field_names("ipv4", ipv4), ipv4),
               ("UDP", field_names("udp", UDP_FIELDS), UDP_FIELDS),
               (f"Payload (first {payload_bytes} bytes)",
                [f"payload_bit_{i}" for i in range(payload_bytes * 8)],
                [("payload", payload_bytes * 8)])]
    grids = [_header_grid(bit_imp, names) for _, names, _ in headers]

    fig, axes = plt.subplots(len(headers), 1, figsize=(11, 6), gridspec_kw={
        "height_ratios": [g.shape[0] for g in grids], "hspace": 0.45})
    for ax, (name, _, fields), grid in zip(axes, headers, grids):
        im = ax.imshow(grid, cmap=CMAP, vmin=0, vmax=bit_imp.max(), aspect="auto")
        start = 0
        for field, width in fields:  # white outline + label for every field
            for b in range(start, start + width, 32 if width >= 32 else width):
                r, c = divmod(b, 32)
                w = min(width - (b - start), 32 - c)
                ax.add_patch(plt.Rectangle((c - .5, r - .5), w, 1, fill=False, ec="white", lw=1.5))
            r, c = divmod(start, 32)
            ax.text(c - .5 + min(width, 32 - c) / 2, r, SHORT.get(field, field),
                    ha="center", va="center", fontsize=8, color=TEXT,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
            start += width
        ax.set_title(name, loc="left", fontsize=10, color=TEXT)
        ax.set_xticks([])
        ax.set_yticks([])
        _style(ax)
    axes[-1].set_xticks([0, 8, 16, 24, 31])
    axes[-1].set_xlabel("bit position within 32-bit row", color=TEXT, fontsize=9)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("importance (summed over packets)", color=TEXT, fontsize=9)
    cb.outline.set_visible(False)
    fig.suptitle(title, x=0.02, ha="left", color=TEXT)
    plt.show()


def plot_field_by_packet(imp, n_fields=12, max_packets=20, title=None):
    """Heatmap of importance per (field, packet position in the handshake)."""
    table = imp.pivot_table(index="field", columns="packet", values="importance", aggfunc="sum",
                            fill_value=0.0)
    table = table.loc[table.sum(axis=1).sort_values(ascending=False).index].head(n_fields)
    table = table.loc[:, table.columns < max_packets]

    fig, ax = plt.subplots(figsize=(max(9, 0.6 * table.shape[1] + 3), 5))
    im = ax.imshow(table.values, cmap=CMAP, vmin=0, aspect="auto")
    ax.set_xticks(range(table.shape[1]), [str(j) for j in table.columns])
    ax.set_xlabel("packet position in the handshake", color=TEXT, fontsize=9)
    ax.set_yticks(range(len(table)), table.index)
    _style(ax)
    vmax = table.values.max()
    for (r, c), v in np.ndenumerate(table.values):  # label only the cells that matter
        if v >= 0.02:
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.5 * vmax else TEXT)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cb.set_label("importance", color=TEXT, fontsize=9)
    cb.outline.set_visible(False)
    ax.set_title(title or f"Top {n_fields} fields by packet position",
                 loc="left", fontsize=10, color=TEXT)
    plt.show()
