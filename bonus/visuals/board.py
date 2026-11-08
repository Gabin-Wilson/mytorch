import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib import patheffects
from matplotlib.colors import ListedColormap

from analyzer.constants import BOARD_SIZE, EMPTY_SQUARE
from analyzer.fen import Board
from tools.bench.plot import figure
from tools.data.analyze import INK, INK_SOFT, SURFACE

LIGHT_SQUARE, DARK_SQUARE = "#f0d9b5", "#b58863"
# Filled glyphs for both sides: white pieces get a white face and a dark outline.
GLYPHS = {"k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟"}
WHITE_OUTLINE = [patheffects.withStroke(linewidth=1.6, foreground=INK)]
BOARD_INCHES = 2.4
CAPTION_INCHES = 0.9
TITLE = "Les erreurs dont le réseau est le plus sûr, pour ses confusions les plus fréquentes"
SIDES = {True: "trait aux blancs", False: "trait aux noirs"}


def draw_board(axes: object, board: Board, caption: str) -> None:
    ranks, files = np.indices((BOARD_SIZE, BOARD_SIZE))
    axes.imshow((ranks + files) % 2, cmap=ListedColormap([LIGHT_SQUARE, DARK_SQUARE]))
    for index, square in enumerate(board.squares):
        if square == EMPTY_SQUARE:
            continue
        rank, file = divmod(index, BOARD_SIZE)
        white = square.isupper()
        axes.text(
            file,
            rank + 0.05,
            GLYPHS[square.lower()],
            ha="center",
            va="center",
            fontsize=15,
            color=SURFACE if white else INK,
            path_effects=WHITE_OUTLINE if white else None,
        )
    axes.set_xticks([])
    axes.set_yticks([])
    for spine in axes.spines.values():
        spine.set_color(INK_SOFT)
    axes.set_xlabel(f"{caption}\n{SIDES[board.white_to_move]}", color=INK_SOFT, fontsize=7.5)


def plot_grid(boards: Sequence[tuple[Board, str]], columns: int, path: Path) -> None:
    if not boards:
        raise ValueError("no mistake to draw")
    rows = math.ceil(len(boards) / columns)
    fig = figure(columns * BOARD_INCHES, rows * (BOARD_INCHES + CAPTION_INCHES))
    grid = fig.subplots(rows, columns, squeeze=False)
    for axes in grid.flat[len(boards) :]:
        axes.set_visible(False)
    for axes, (board, caption) in zip(grid.flat, boards, strict=False):
        draw_board(axes, board, caption)
    fig.suptitle(TITLE, color=INK, fontsize=11, x=0.01, ha="left")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
