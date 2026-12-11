''' Feature-importance plots for nPrint features. '''

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle

from nprint_encoding import IPV4_FIELDS, UDP_FIELDS, field_names

# single-hue sequential ramp: light = near zero, dark = most important
CMAP = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
TEXT = "#333333"

# fields that are not in the features at all (removed in Section 2): grey with diagonal lines
REMOVED_FILL = "#d9d9d9"
REMOVED_LINES = "#b0b0b0"
REMOVED_TEXT = "#8c8c8c"

SHORT = {"rbit": "R", "dfbit": "DF", "mfbit": "MF"}
BITS_PER_ROW = 32   # header diagrams (and Figure 8 of the paper) show 32 bits per row


def _style(ax):
    ''' Hides the frame and makes the tick labels small and grey. '''
    ax.tick_params(colors=TEXT, labelsize=8, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


# header heatmap

def header_grid(bit_importance : pd.Series, bit_names : list[str]) -> np.ndarray:
    ''' Importance of every bit of one header as a grid with 32 bits per row.
        A bit without a column gets 0, the cells after the last bit are NaN (not drawn). '''
    values = []
    for bit_name in bit_names:
        values.append(bit_importance.get(bit_name, 0.0))

    n_rows = int(np.ceil(len(values) / BITS_PER_ROW))
    grid = np.full(n_rows * BITS_PER_ROW, np.nan)
    grid[:len(values)] = values

    return grid.reshape(n_rows, BITS_PER_ROW)


def field_pieces(start : int, width : int) -> list[tuple[int, int, int]]:
    ''' Cells of a field that starts at bit `start`: one (row, column, length) piece per grid row. '''
    pieces = []

    bit = start
    while bit < start + width:
        row, column = divmod(bit, BITS_PER_ROW)
        length = min(start + width - bit, BITS_PER_ROW - column)
        pieces.append((row, column, length))
        bit += length

    return pieces


def plot_header_heatmap(imp : pd.DataFrame, payload_bytes : int, title : str = "Which header bits the model uses"):
    ''' Figure-8-style heatmap: one cell per header bit, 32 bits per row,
        importance summed over all packets of a sample.
        A field with no column in imp (removed from the features) is drawn grey with diagonal lines. '''
    bit_importance = imp.groupby("bit")["importance"].sum()
    bits_in_features = set(imp["bit"])

    # options are -1 in every packet of this dataset, so they are not drawn
    ipv4_fields = []
    for field in IPV4_FIELDS:
        if field[0] != "opt":
            ipv4_fields.append(field)

    payload_bit_names = []
    for bit_index in range(payload_bytes * 8):
        payload_bit_names.append(f"payload_bit_{bit_index}")

    # (title, bit names, fields) of every header
    headers = [
        ("IPv4 (options omitted: empty in all packets)", field_names("ipv4", ipv4_fields), ipv4_fields),
        ("UDP", field_names("udp", UDP_FIELDS), UDP_FIELDS),
        (f"Payload (first {payload_bytes} bytes)", payload_bit_names, [("payload", payload_bytes * 8)]),
    ]

    grids = []
    for _, bit_names, _ in headers:
        grids.append(header_grid(bit_importance, bit_names))

    row_counts = []
    for grid in grids:
        row_counts.append(grid.shape[0])

    fig, axes = plt.subplots(len(headers), 1, figsize=(11, 6),
                             gridspec_kw={"height_ratios": row_counts, "hspace": 0.45})
    some_field_removed = False

    for ax, (header_title, bit_names, fields), grid in zip(axes, headers, grids):
        image = ax.imshow(grid, cmap=CMAP, vmin=0, vmax=bit_importance.max(), aspect="auto")

        start = 0
        for field_name, width in fields:
            # removed = none of the field's bits is a column of the feature table
            is_removed = True
            for bit_name in bit_names[start:start + width]:
                if bit_name in bits_in_features:
                    is_removed = False

            if is_removed:
                some_field_removed = True

            for row, column, length in field_pieces(start, width):
                if is_removed:
                    ax.add_patch(Rectangle((column - 0.5, row - 0.5), length, 1, facecolor=REMOVED_FILL,
                                           edgecolor=REMOVED_LINES, hatch="///", linewidth=0))
                # white outline around every field
                ax.add_patch(Rectangle((column - 0.5, row - 0.5), length, 1, fill=False,
                                       edgecolor="white", linewidth=1.5))

            # field name in the middle of its first row
            row, column = divmod(start, BITS_PER_ROW)
            label_x = column - 0.5 + min(width, BITS_PER_ROW - column) / 2
            if is_removed:
                label_color = REMOVED_TEXT
            else:
                label_color = TEXT
            ax.text(label_x, row, SHORT.get(field_name, field_name), ha="center", va="center", fontsize=8,
                    color=label_color, path_effects=[path_effects.withStroke(linewidth=2.5, foreground="white")])

            start += width

        ax.set_title(header_title, loc="left", fontsize=10, color=TEXT)
        ax.set_xticks([])
        ax.set_yticks([])
        _style(ax)

    axes[-1].set_xticks([0, 8, 16, 24, 31])
    axes[-1].set_xlabel("bit position within 32-bit row", color=TEXT, fontsize=9)

    colorbar = fig.colorbar(image, ax=axes, shrink=0.6, pad=0.02)
    colorbar.set_label("importance (summed over packets)", color=TEXT, fontsize=9)
    colorbar.outline.set_visible(False)

    if some_field_removed:
        removed_patch = Patch(facecolor=REMOVED_FILL, edgecolor=REMOVED_LINES, hatch="///",
                              label="removed field (not in the features)")
        fig.legend(handles=[removed_patch], loc="upper right", frameon=False, fontsize=8, labelcolor=TEXT)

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
