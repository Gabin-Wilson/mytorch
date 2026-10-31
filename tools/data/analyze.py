import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import chess
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from analyzer.chessfile import Entry, read_chessfile
from analyzer.constants import (
    BLACK,
    CHECK,
    CHECKMATE,
    EMPTY_SQUARE,
    NOTHING,
    PIECE_BUCKETS,
    STALEMATE,
    WHITE,
)
from analyzer.errors import AnalyzerError
from analyzer.labels.base import waiting_side
from tools.data.extract import DESTINATION as RAW_DIR
from tools.data.extract import EXIT_ERROR, EXPECTED_SHA256, sha256_of
from tools.data.split import piece_bucket, position_key

RUN_DIR = Path("runs/r00_dataset")
FIGURES_DIR = Path("docs/figures")
REPORT = "analysis.json"
CLASSES = (
    NOTHING,
    f"{CHECK} {WHITE}",
    f"{CHECK} {BLACK}",
    f"{CHECKMATE} {WHITE}",
    f"{CHECKMATE} {BLACK}",
)

FACTS = (
    "lines",
    "white_to_move",
    "black_to_move",
    "label_matches_rules",
    "check_or_mate",
    "color_is_waiting_side",
    "stalemate",
    "double_check:Check",
    "double_check:Checkmate",
    "castling_rights",
    "en_passant",
    "one_king_each",
    "impossible",
)
SURFACE, INK, INK_SOFT, MUTED, GRID, AXIS = (
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
)
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
DPI = 150
# Smallest stacked segment share, in percent, that still gets an inline label.
INLINE_LABEL_SHARE = 7.0


def engine_label(board: chess.Board) -> str:
    attacker = WHITE if board.turn == chess.BLACK else BLACK
    if board.is_checkmate():
        return f"{CHECKMATE} {attacker}"
    if board.is_check():
        return f"{CHECK} {attacker}"
    return STALEMATE if board.is_stalemate() else NOTHING


def line_facts(entry: Entry, engine: chess.Board) -> list[str]:
    label = str(entry.label)
    state, _, color = label.partition(" ")
    facts = ["lines", "white_to_move" if entry.board.white_to_move else "black_to_move"]
    facts += ["label_matches_rules"] if engine_label(engine) == label else []
    facts += ["one_king_each"] if all(entry.board.squares.count(k) == 1 for k in "Kk") else []
    facts += ["castling_rights"] if entry.board.castling != "-" else []
    facts += ["en_passant"] if entry.board.en_passant is not None else []
    facts += ["stalemate"] if engine.is_stalemate() else []
    facts += ["impossible"] if engine.status() != chess.STATUS_VALID else []
    if state in (CHECK, CHECKMATE):
        facts += ["check_or_mate"]
        facts += ["color_is_waiting_side"] if color == waiting_side(entry.board) else []
        facts += [f"double_check:{state}"] if len(engine.checkers()) >= 2 else []
    return facts


def analyze_file(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        texts = handle.readlines()
    facts: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    pieces: Counter[str] = Counter()
    keys = []
    for entry in read_chessfile(path, require_label=True):
        label = str(entry.label)
        fen = " ".join(texts[entry.line_no - 1].split()[: -len(label.split())])
        facts.update(line_facts(entry, chess.Board(fen)))
        labels[label] += 1
        count = len(entry.board.squares) - entry.board.squares.count(EMPTY_SQUARE)
        pieces[f"{label.split()[0]}:{count}"] += 1
        keys.append((position_key(entry.board), label, piece_bucket(entry.board)))
    return {"facts": facts, "labels": labels, "pieces": pieces, "keys": keys}


def analyze(raw_dir: Path, names: Sequence[str], workers: int) -> dict[str, Any]:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(
            zip(names, pool.map(analyze_file, [raw_dir / n for n in names]), strict=True)
        )
    facts = sum((result["facts"] for result in results.values()), Counter())
    seen: dict[tuple[str, bool, str, str | None], str] = {}
    buckets: Counter[str] = Counter()
    conflicts = 0
    for result in results.values():
        for key, label, bucket in result["keys"]:
            buckets[f"{bucket}:{label}"] += 1
            if key in seen:
                conflicts += seen[key] != label
            else:
                seen[key] = label
    return {
        "source": {name: sha256_of(raw_dir / name) for name in names},
        "files": {name: _file_summary(result) for name, result in results.items()},
        "classes": {label: sum(r["labels"][label] for r in results.values()) for label in CLASSES},
        "facts": {key: facts[key] for key in FACTS},
        "duplicates": {
            "lines": facts["lines"] - len(seen),
            "with_other_label": conflicts,
            "unique_positions": len(seen),
        },
        "buckets": _nested(buckets),
        "pieces": _nested(sum((r["pieces"] for r in results.values()), Counter())),
    }


def _file_summary(result: Mapping[str, Any]) -> dict[str, Any]:
    counts = [int(key.split(":")[1]) for key in result["pieces"]]
    return {
        "lines": result["facts"]["lines"],
        "labels": dict(sorted(result["labels"].items())),
        "pieces": {"min": min(counts), "max": max(counts)},
    }


def _nested(counts: Counter[str]) -> dict[str, dict[str, int]]:
    nested: dict[str, dict[str, int]] = {}
    for key, count in sorted(counts.items(), key=lambda item: _sort_key(item[0])):
        outer, inner = key.split(":")
        nested.setdefault(outer, {})[inner] = count
    return nested


def _sort_key(key: str) -> tuple[str, int | str]:
    outer, inner = key.split(":")
    return outer, int(inner) if inner.isdigit() else inner


def number(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def percent(part: int, total: int) -> str:
    return f"{100 * part / total:.1f}".replace(".", ",") + " %"


def bucket_ranges(summary: Mapping[str, Any]) -> dict[str, str]:
    ranges: dict[str, list[int]] = {}
    for name, file in summary["files"].items():
        bucket = name.split("/")[1].removesuffix(".txt")
        low, high = ranges.get(bucket, [file["pieces"]["min"], file["pieces"]["max"]])
        ranges[bucket] = [min(low, file["pieces"]["min"]), max(high, file["pieces"]["max"])]
    return {bucket: f"{low} à {high} pièces" for bucket, (low, high) in sorted(ranges.items())}


def markdown(summary: Mapping[str, Any]) -> str:
    facts, total = summary["facts"], summary["facts"]["lines"]
    rows = ["| Fichier | Lignes | Répartition |", "| --- | ---: | --- |"]
    for name, file in summary["files"].items():
        parts = [
            f"{label} {number(file['labels'][label])}"
            for label in CLASSES
            if label in file["labels"]
        ]
        rows.append(f"| `{name}` | {number(file['lines'])} | {', '.join(parts)} |")
    rows += [f"| **Total** | **{number(total)}** | |", "", "| Classe | Lignes | Part |"]
    rows.append("| --- | ---: | ---: |")
    for label, count in summary["classes"].items():
        rows.append(f"| {label} | {number(count)} | {percent(count, total)} |")
    duplicates = summary["duplicates"]
    measures = {
        "Labels conformes aux règles": f"{number(facts['label_matches_rules'])} / {number(total)}",
        "Couleur du label = camp qui n'a pas le trait": (
            f"{number(facts['color_is_waiting_side'])} / {number(facts['check_or_mate'])}"
        ),
        "Positions de pat": number(facts["stalemate"]),
        "Doublons (placement, trait, roque, en passant)": (
            f"{number(duplicates['lines'])}, dont {duplicates['with_other_label']} de label"
            f" différent ; {number(duplicates['unique_positions'])} positions uniques"
        ),
        "Trait": f"noirs {number(facts['black_to_move'])}, blancs {number(facts['white_to_move'])}",
        "Droits de roque présents": number(facts["castling_rights"]),
        "Case en passant présente": number(facts["en_passant"]),
        "Échecs doubles": (
            f"{number(facts['double_check:Check'])} en Check,"
            f" {number(facts['double_check:Checkmate'])} en Checkmate"
        ),
        "Un roi par camp": f"{number(facts['one_king_each'])} / {number(total)}",
        "Positions impossibles selon python-chess": number(facts["impossible"]),
        "Tranches de pièces": ", ".join(f"`{b}` {r}" for b, r in bucket_ranges(summary).items()),
    }
    rows += ["", "| Mesure | Valeur |", "| --- | --- |"]
    rows += [f"| {name} | {value} |" for name, value in measures.items()]
    return "\n".join(rows)


def _axes(width: float, height: float, title: str) -> tuple[Figure, Any]:
    figure = Figure(figsize=(width, height), dpi=DPI, facecolor=SURFACE, layout="constrained")
    axes = figure.subplots()
    axes.set_facecolor(SURFACE)
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color(AXIS)
    axes.tick_params(colors=AXIS, labelcolor=INK_SOFT)
    axes.set_axisbelow(True)
    axes.set_title(title, loc="left", color=INK, fontsize=11)
    return figure, axes


def _ink_on(color: str) -> str:
    red, green, blue = (int(color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return INK if 0.2126 * red + 0.7152 * green + 0.0722 * blue > 0.5 else SURFACE


def plot_classes(summary: Mapping[str, Any], path: Path) -> None:
    total = summary["facts"]["lines"]
    labels, counts = list(summary["classes"]), list(summary["classes"].values())
    figure, axes = _axes(7, 3, f"Répartition des libellés ({number(total)} lignes)")
    axes.barh(labels, counts, height=0.55, color=SERIES[0])
    axes.invert_yaxis()
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: number(int(value))))
    for row, count in enumerate(counts):
        text = f" {number(count)} ({percent(count, total)})"
        axes.text(count, row, text, va="center", color=INK_SOFT, fontsize=8)
    axes.set_xlim(0, max(counts) * 1.3)
    figure.savefig(path)


def plot_buckets(summary: Mapping[str, Any], path: Path) -> None:
    ranges = bucket_ranges(summary)
    figure, axes = _axes(7, 3.2, "Composition de chaque tranche de pièces (positions uniques)")
    names = [f"{bucket}\n{ranges[bucket]}" for bucket in summary["buckets"]]
    left = [0.0] * len(names)
    for label, color in zip(CLASSES, SERIES, strict=True):
        shares = [
            100 * counts.get(label, 0) / sum(counts.values())
            for counts in summary["buckets"].values()
        ]
        axes.barh(
            names,
            shares,
            left=left,
            height=0.55,
            color=color,
            label=label,
            edgecolor=SURFACE,
            linewidth=1.5,
        )
        for row, (start, share) in enumerate(zip(left, shares, strict=True)):
            if share >= INLINE_LABEL_SHARE:
                axes.text(
                    start + share / 2,
                    row,
                    f"{share:.0f} %",
                    ha="center",
                    va="center",
                    color=_ink_on(color),
                    fontsize=8,
                )
        left = [start + share for start, share in zip(left, shares, strict=True)]
    axes.invert_yaxis()
    axes.set_xlim(0, 100)
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f} %"))
    axes.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=len(CLASSES),
        frameon=False,
        fontsize=8,
        labelcolor=INK_SOFT,
    )
    figure.savefig(path)


def plot_pieces(summary: Mapping[str, Any], path: Path) -> None:
    figure, axes = _axes(7, 3.6, "Nombre de pièces par position, selon l'état")
    for state, color in zip((NOTHING, CHECK, CHECKMATE), SERIES[:3], strict=True):
        counts = {int(pieces): count for pieces, count in summary["pieces"][state].items()}
        xs = sorted(counts)
        axes.plot(
            xs,
            [counts[x] for x in xs],
            color=color,
            linewidth=1.6,
            label=state,
            solid_joinstyle="round",
            solid_capstyle="round",
        )
    low = 0
    for limit, name in PIECE_BUCKETS:
        if limit < PIECE_BUCKETS[-1][0]:
            axes.axvline(limit + 0.5, color=AXIS, linewidth=0.8)
        axes.text(
            max(low, axes.get_xlim()[0]) + 0.3,
            1.0,
            name,
            transform=axes.get_xaxis_transform(),
            va="top",
            color=MUTED,
            fontsize=8,
        )
        low = limit + 0.5
    axes.set_ylim(bottom=0)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_xlabel("pièces sur l'échiquier (rois compris)", color=INK_SOFT, fontsize=9)
    axes.set_ylabel("lignes", color=INK_SOFT, fontsize=9)
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: number(int(value))))
    axes.legend(frameon=False, fontsize=8, labelcolor=INK_SOFT)
    figure.savefig(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recompute the R00 dataset analysis.")
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--run", type=Path, default=RUN_DIR)
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR)
    parser.add_argument(
        "--workers", type=int, default=min(len(EXPECTED_SHA256), os.cpu_count() or 1)
    )
    args = parser.parse_args(argv)
    try:
        summary = analyze(args.raw, tuple(EXPECTED_SHA256), args.workers)
    except (AnalyzerError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    args.run.mkdir(parents=True, exist_ok=True)
    report = json.dumps(summary, indent=2, ensure_ascii=False)
    (args.run / REPORT).write_text(report + "\n", encoding="utf-8")
    args.figures.mkdir(parents=True, exist_ok=True)
    plot_classes(summary, args.figures / "dataset_classes.png")
    plot_buckets(summary, args.figures / "dataset_buckets.png")
    plot_pieces(summary, args.figures / "dataset_pieces.png")
    print(markdown(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
