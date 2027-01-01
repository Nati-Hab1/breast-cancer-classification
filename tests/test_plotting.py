"""Unit tests for plot style constants and configuration in src.plotting."""

import re

import matplotlib as mpl

from experiments.run_experiments import SETTINGS
from src import plotting as pl

HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


def test_color_constants_are_valid_hex_and_distinct():
    assert len(pl.SEVEN) == 7
    assert len(set(pl.SEVEN)) == 7
    assert pl.SEVEN == [pl.BLUE, pl.ORANGE, pl.AQUA, pl.YELLOW, pl.VIOLET, pl.GREEN, pl.RED]

    for color in [
        *pl.SEVEN,
        pl.INK,
        pl.MUTED,
        pl.GRID,
        pl.BASELINE,
        pl.REGULARIZED,
        pl.OTHER,
        pl.BENIGN,
        pl.MALIGNANT,
        *pl.PENALTIES.values(),
    ]:
        assert HEX_COLOR.match(color), f"invalid hex color: {color}"


def test_penalties_palette_covers_all_experiment_penalties():
    experiment_penalties = {penalty for penalty, _ in SETTINGS}

    assert set(pl.PENALTIES) == experiment_penalties


def test_use_style_applies_expected_rcparams():
    with mpl.rc_context():
        pl.use_style()

        assert mpl.rcParams["figure.facecolor"] == "white"
        assert mpl.rcParams["axes.facecolor"] == "white"
        assert mpl.rcParams["savefig.dpi"] == 150
        assert mpl.rcParams["axes.spines.top"] is False
        assert mpl.rcParams["axes.spines.right"] is False
        assert mpl.rcParams["axes.grid"] is True
        assert mpl.rcParams["axes.titlelocation"] == "left"
        assert mpl.rcParams["legend.frameon"] is False
        assert mpl.rcParams["text.color"] == pl.INK
