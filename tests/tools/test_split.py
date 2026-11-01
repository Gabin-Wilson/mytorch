import json
import re
from pathlib import Path

import numpy as np
import pytest

from analyzer.chessfile import read_chessfile
from analyzer.fen import parse_fen
from tools.data.extract import EXIT_ERROR, EXPECTED_SHA256
from tools.data.split import (
    MANIFEST,
    TOLERANCE,
    SplitError,
    main,
    piece_bucket,
    position_key,
    split_dataset,
)

OTHER_PIECES = "PNBRQpnbrq"
PIECES_PER_BUCKET = {"10_pieces": 4, "20_pieces": 12, "many_pieces": 24}
LABELS_PER_FOLDER = {
    "check": ["Check White", "Check Black"],
    "checkmate": ["Checkmate White", "Checkmate Black"],
    "nothing": ["Nothing"],
}
DUPLICATES = 25


def random_fen(rng: np.random.Generator, pieces: int) -> str:
    squares = ["."] * 64
    chosen = rng.choice(64, size=pieces, replace=False)
    squares[chosen[0]], squares[chosen[1]] = "K", "k"
    for square in chosen[2:]:
        squares[square] = OTHER_PIECES[rng.integers(len(OTHER_PIECES))]
    ranks = ("".join(squares[i : i + 8]) for i in range(0, 64, 8))
    placement = "/".join(re.sub(r"\.+", lambda run: str(len(run.group())), rank) for rank in ranks)
    return f"{placement} {'wb'[rng.integers(2)]} - - 0 1"


def make_raw(directory: Path) -> Path:
    rng = np.random.default_rng(7)
    raw = directory / "raw"
    for index, name in enumerate(EXPECTED_SHA256):
        folder, bucket = name.split("/")
        labels = LABELS_PER_FOLDER[folder]
        pieces = PIECES_PER_BUCKET[bucket.removesuffix(".txt")]
        lines = [
            f"{random_fen(rng, pieces)} {labels[rng.integers(len(labels))]}"
            for _ in range(400 + 37 * index)
        ]
        if index == 0:
            lines += [line.replace(" 0 1 ", "  7 42 ") for line in lines[:DUPLICATES]]
        (raw / folder).mkdir(parents=True, exist_ok=True)
        (raw / name).write_text("\n".join(lines) + "\n")
    return raw


def keys_of(path: Path) -> set[tuple[str, bool, str, str | None]]:
    return {position_key(entry.board) for entry in read_chessfile(path, require_label=True)}


def test_split_is_disjoint_complete_and_stratified(tmp_path: Path) -> None:
    raw = make_raw(tmp_path)
    manifest = split_dataset(raw, tmp_path / "splits")
    splits = {
        name: keys_of(tmp_path / "splits" / f"{name}.txt") for name in ("train", "val", "test")
    }
    source = set().union(*(keys_of(raw / name) for name in EXPECTED_SHA256))
    assert not (splits["train"] & splits["val"] or splits["train"] & splits["test"])
    assert not splits["val"] & splits["test"]
    assert set().union(*splits.values()) == source
    assert manifest["source"]["duplicates"] == DUPLICATES
    assert manifest["source"]["unique"] == len(source)
    assert manifest["max_stratum_gap_points"] <= TOLERANCE
    shares = [manifest["splits"][name]["lines"] / len(source) for name in ("train", "val", "test")]
    assert shares == pytest.approx([0.8, 0.1, 0.1], abs=0.005)


def test_split_lines_keep_their_label(tmp_path: Path) -> None:
    raw = make_raw(tmp_path)
    split_dataset(raw, tmp_path / "splits")
    expected = {
        position_key(entry.board): entry.label
        for name in EXPECTED_SHA256
        for entry in read_chessfile(raw / name, require_label=True)
    }
    for entry in read_chessfile(tmp_path / "splits" / "val.txt", require_label=True):
        assert expected[position_key(entry.board)] == entry.label


def test_two_runs_write_the_same_files(tmp_path: Path) -> None:
    raw = make_raw(tmp_path)
    first = split_dataset(raw, tmp_path / "first")
    second = split_dataset(raw, tmp_path / "second")
    assert first == second
    for name in ("train.txt", "val.txt", "test.txt", MANIFEST):
        assert (tmp_path / "first" / name).read_bytes() == (tmp_path / "second" / name).read_bytes()
    assert split_dataset(raw, tmp_path / "other", seed=1)["fingerprint"] != first["fingerprint"]


def test_split_files_use_lf_on_every_platform(tmp_path: Path) -> None:
    split_dataset(make_raw(tmp_path), tmp_path / "split")
    for name in ("train.txt", "val.txt", "test.txt", MANIFEST):
        assert b"\r" not in (tmp_path / "split" / name).read_bytes()


def test_manifest_is_written_and_previous_split_replaced(tmp_path: Path) -> None:
    raw = make_raw(tmp_path)
    destination = tmp_path / "splits"
    destination.mkdir()
    (destination / "stale.txt").write_text("stale")
    manifest = split_dataset(raw, destination)
    assert json.loads((destination / MANIFEST).read_text()) == manifest
    assert sorted(path.name for path in destination.iterdir()) == [
        MANIFEST,
        "test.txt",
        "train.txt",
        "val.txt",
    ]


def test_conflicting_duplicate_is_rejected(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("8/8/8/8/8/8/8/k1K5 w - - 0 1 Nothing\n8/8/8/8/8/8/8/k1K5 w Check\n")
    with pytest.raises(SplitError, match="line 2: same position labeled Check and Nothing"):
        split_dataset(raw, tmp_path / "splits", names=["a.txt"])


def test_too_small_strata_break_the_tolerance(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.txt").write_text("8/8/8/8/8/8/8/k1K5 w Nothing\n8/8/8/8/8/8/8/1k1K4 w Check\n")
    with pytest.raises(SplitError, match="stratification gap"):
        split_dataset(raw, tmp_path / "splits", names=["a.txt"])
    assert not (tmp_path / "splits").exists()


@pytest.mark.parametrize(
    ("pieces", "bucket"),
    [(2, "10_pieces"), (9, "10_pieces"), (10, "20_pieces"), (19, "20_pieces"), (20, "many_pieces")],
)
def test_piece_bucket_limits(pieces: int, bucket: str) -> None:
    rng = np.random.default_rng(pieces)
    assert piece_bucket(parse_fen(random_fen(rng, pieces))) == bucket


def test_position_key_ignores_move_counters() -> None:
    first = parse_fen("8/8/8/8/8/8/8/k1K5 w - - 0 1")
    assert position_key(first) == position_key(parse_fen("8/8/8/8/8/8/8/k1K5 w - - 12 40"))
    assert position_key(first) != position_key(parse_fen("8/8/8/8/8/8/8/k1K5 b - - 0 1"))


def test_main_success_and_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw = make_raw(tmp_path)
    assert main(["--raw", str(raw), "--dest", str(tmp_path / "splits")]) == 0
    assert "fingerprint" in capsys.readouterr().out
    assert main(["--raw", str(tmp_path / "absent"), "--dest", str(tmp_path / "out")]) == EXIT_ERROR
    assert "error:" in capsys.readouterr().err
