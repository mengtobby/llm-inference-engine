"""Draw the README charts from saved benchmark results (D-048); nothing is re-measured.

Each chart is written twice, `<name>.png` (light) and `<name>-dark.png` (dark), so a README can
show the one matching the reader's theme with a <picture> element. Colors are the validated
two-slot categorical palette (blue, orange); every bar and line end carries a visible value label
because the light orange sits below 3:1 contrast on white (labels are the required relief).

Run: python benchmarks/make_plots.py   (needs the `bench` dependency group: matplotlib)
"""

import argparse
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class Theme:
    """One mode's surface, inks and series colors (validated as a set)."""

    suffix: str
    surface: str
    ink: str
    ink_secondary: str
    grid: str
    axis: str
    series: tuple[str, str]


LIGHT = Theme("", "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2", ("#257de0", "#f47230"))
DARK = Theme("-dark", "#191919", "#efefef", "#9c9c9c", "#303030", "#474747", ("#338ced", "#e76624"))


def _style(ax: Axes, theme: Theme, value_axis: str) -> None:
    """Recessive chrome: hairline grid on the value axis only, no box, secondary-ink ticks."""
    ax.set_facecolor(theme.surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.axis)
    ax.tick_params(colors=theme.ink_secondary, labelsize=9, length=0)
    ax.grid(axis=value_axis, color=theme.grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(theme.ink_secondary)
    ax.yaxis.label.set_color(theme.ink_secondary)


def _figure(theme: Theme, panels: int, title: str, subtitle: str) -> tuple[Figure, list[Axes]]:
    fig, axes = plt.subplots(1, panels, figsize=(5.2 * panels, 3.4), squeeze=False)
    fig.patch.set_facecolor(theme.surface)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=theme.ink, fontweight="bold")
    fig.text(0.01, 0.9, subtitle, ha="left", fontsize=9, color=theme.ink_secondary)
    return fig, list(axes[0])


def _hbars(
    ax: Axes,
    theme: Theme,
    labels: list[str],
    groups: list[tuple[str, list[float]]],
    fmt: Callable[[float], str],
    xlabel: str,
) -> None:
    """Horizontal bars, one group per series; a 2px surface edge separates touching bars."""
    count = len(groups)
    height = 0.7 / count
    top = max(max(values) for _, values in groups)
    for g, (name, values) in enumerate(groups):
        offsets = [i + (g - (count - 1) / 2) * height for i in range(len(labels))]
        ax.barh(
            offsets,
            values,
            height=height,
            color=theme.series[g],
            edgecolor=theme.surface,
            linewidth=2,
            label=name,
        )
        for y, value in zip(offsets, values, strict=True):
            ax.text(
                value + top * 0.01,
                y,
                fmt(value),
                va="center",
                fontsize=8.5,
                color=theme.ink,
            )
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, top * 1.22)
    ax.set_xlabel(xlabel, fontsize=9)
    _style(ax, theme, "x")
    if count > 1:
        legend = ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        for text in legend.get_texts():
            text.set_color(theme.ink_secondary)


def _save(fig: Figure, out: Path, name: str, theme: Theme) -> Path:
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path = out / f"{name}{theme.suffix}.png"
    fig.savefig(path, dpi=200, facecolor=theme.surface)
    plt.close(fig)
    return path


def plot_phase7(data: dict, out: Path, theme: Theme) -> Path:
    """Headline: the same 24 requests through four systems."""
    rows = data["rows"]
    labels = [r["system"] for r in rows]
    fig, (left, right) = _figure(
        theme,
        2,
        "Same 24 chat requests, four ways to serve them",
        "Laptop CPU, fp32, greedy, up to 256 new tokens; mean of two passes; "
        "all four produced identical tokens",
    )
    _hbars(
        left,
        theme,
        labels,
        [("", [r["tokens_per_s"] for r in rows])],
        lambda v: f"{v:.1f}",
        "Generated tokens per second (higher is better)",
    )
    _hbars(
        right,
        theme,
        labels,
        [("", [r["finish_mean_s"] for r in rows])],
        lambda v: f"{v:.0f} s",
        "Mean time until a request's answer is complete (lower is better)",
    )
    right.set_yticklabels([])
    return _save(fig, out, "phase7_systems", theme)


def plot_phase4(data: dict, out: Path, theme: Theme) -> Path:
    """Reserved-but-empty memory vs memory holding real tokens, and requests served at once."""
    rows = data["allocation"]
    labels = [r["label"] for r in rows]
    fig, (left, right) = _figure(
        theme,
        2,
        "Paged KV cache: the same memory serves more requests",
        "24 chat requests; mean over engine steps; 16-token blocks",
    )
    used = [r["mean_used_tokens"] for r in rows]
    empty = [r["mean_reserved_tokens"] - r["mean_used_tokens"] for r in rows]
    left.barh(
        labels,
        used,
        color=theme.series[0],
        edgecolor=theme.surface,
        linewidth=2,
        height=0.5,
        label="holding tokens",
    )
    left.barh(
        labels,
        empty,
        left=used,
        color=theme.series[1],
        edgecolor=theme.surface,
        linewidth=2,
        height=0.5,
        label="reserved but empty",
    )
    for y, (u, e) in enumerate(zip(used, empty, strict=True)):
        left.text(
            u + e + 20, y, f"{e / (u + e):.0%} empty", va="center", fontsize=8.5, color=theme.ink
        )
    left.invert_yaxis()
    left.set_xlim(0, max(u + e for u, e in zip(used, empty, strict=True)) * 1.3)
    left.set_xlabel("Cache slots held (mean per step)", fontsize=9)
    _style(left, theme, "x")
    legend = left.legend(frameon=False, fontsize=8.5, loc="lower right")
    for text in legend.get_texts():
        text.set_color(theme.ink_secondary)
    _hbars(
        right,
        theme,
        labels,
        [("", [r["mean_running"] for r in rows])],
        lambda v: f"{v:.1f}",
        "Requests running at once (mean per step)",
    )
    right.set_yticklabels([])
    return _save(fig, out, "phase4_memory", theme)


def plot_phase5(data: dict, out: Path, theme: Theme) -> Path:
    """Decode-step time against batch size for the per-request loop and the batched path."""
    rows = data["decode_step"]
    batches = [r["batch"] for r in rows]
    fig, (ax,) = _figure(
        theme,
        1,
        "One decode step: per-request loop vs batched attention",
        f"History {rows[0]['history']} tokens per request; median of round-robin repeats",
    )
    for i, (key, name) in enumerate((("loop_ms", "loop"), ("batched_ms", "batched"))):
        values = [r[key] for r in rows]
        ax.plot(
            batches,
            values,
            color=theme.series[i],
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor=theme.surface,
            markeredgewidth=2,
        )
        ax.annotate(
            f"{name}  {values[-1]:.0f} ms",
            (batches[-1], values[-1]),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=theme.ink,
        )
    ax.set_xticks(batches)
    ax.set_xlim(0, batches[-1] * 1.35)
    ax.set_ylim(0, None)
    ax.set_xlabel("Requests decoding together", fontsize=9)
    ax.set_ylabel("Step time (ms)", fontsize=9)
    _style(ax, theme, "y")
    return _save(fig, out, "phase5_decode", theme)


def plot_phase6(data: dict, out: Path, theme: Theme) -> Path:
    """Work done and time to first token with prefix caching off and on, per scenario."""
    scenarios = data["scenarios"]
    labels = list(scenarios)

    def pick(key: str, flag: bool) -> list[float]:
        return [next(r[key] for r in rows if r["caching"] is flag) for rows in scenarios.values()]

    fig, (left, right) = _figure(
        theme,
        2,
        "Prefix caching: shared prompt blocks are computed once",
        f"24 chat requests, up to {data['settings']['max_new_tokens']} new tokens; shared system "
        f"prompt of {data['system_prompt_tokens']} tokens; identical outputs on and off",
    )
    _hbars(
        left,
        theme,
        labels,
        [
            ("caching off", pick("computed_tokens", False)),
            ("caching on", pick("computed_tokens", True)),
        ],
        lambda v: f"{v:,.0f}",
        "Tokens run through the model",
    )
    _hbars(
        right,
        theme,
        labels,
        [
            ("caching off", [v / 1000 for v in pick("ttft_mean_ms", False)]),
            ("caching on", [v / 1000 for v in pick("ttft_mean_ms", True)]),
        ],
        lambda v: f"{v:.1f} s",
        "Mean time to first token (s)",
    )
    right.set_yticklabels([])
    return _save(fig, out, "phase6_prefix", theme)


PLOTS = {
    "phase4.json": plot_phase4,
    "phase5.json": plot_phase5,
    "phase6.json": plot_phase6,
    "phase7.json": plot_phase7,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    plt.rcParams["font.family"] = ["Segoe UI", "Helvetica", "Arial", "DejaVu Sans"]
    out = args.results / "plots"
    out.mkdir(parents=True, exist_ok=True)
    for filename, plot in PLOTS.items():
        source = args.results / filename
        if not source.exists():
            logging.info("Skipping %s: no results yet", filename)
            continue
        data = json.loads(source.read_text(encoding="utf-8"))
        for theme in (LIGHT, DARK):
            logging.info("Wrote %s", plot(data, out, theme))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
