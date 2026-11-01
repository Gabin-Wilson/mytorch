from pathlib import Path

import pytest

from analyzer import main as main_module
from analyzer.cli import HELP, SYNOPSIS, Command, check_files, parse_args
from analyzer.constants import EXIT_ERROR, EXIT_SUCCESS
from analyzer.errors import AnalyzerError, UsageError
from analyzer.main import main


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    load, chess = tmp_path / "net.nn", tmp_path / "boards.txt"
    load.write_bytes(b"")
    chess.write_text("8/8/8/8/8/8/8/k1K5 w - - 0 1\n")
    return load, chess


@pytest.mark.parametrize("flag", ["--help", "-h"])
def test_help_alone(flag: str) -> None:
    assert parse_args([flag]).mode == "help"


def test_predict() -> None:
    assert parse_args(["--predict", "a.nn", "b.txt"]) == Command(
        "predict", Path("a.nn"), Path("b.txt"), None
    )


def test_missing_mode_defaults_to_predict() -> None:
    assert parse_args(["a.nn", "b.txt"]).mode == "predict"


@pytest.mark.parametrize(
    "argv",
    [
        ["--train", "--save", "s.nn", "a.nn", "b.txt"],
        ["--train", "a.nn", "b.txt", "--save", "s.nn"],
        ["a.nn", "--save", "s.nn", "b.txt", "--train"],
    ],
)
def test_train_with_save_in_any_order(argv: list[str]) -> None:
    assert parse_args(argv) == Command("train", Path("a.nn"), Path("b.txt"), Path("s.nn"))


def test_train_without_save() -> None:
    assert parse_args(["--train", "a.nn", "b.txt"]).save is None


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([], "expected LOADFILE and CHESSFILE, got 0"),
        (["a.nn"], "got 1 file"),
        (["--predict", "a.nn", "b.txt", "c.txt"], "got 3 file"),
        (["--verbose", "a.nn", "b.txt"], "unknown option '--verbose'"),
        (["-", "a.nn", "b.txt"], "unknown option '-'"),
        (["--predict", "--train", "a.nn", "b.txt"], "cannot be used together"),
        (["--train", "--train", "a.nn", "b.txt"], "--train given more than once"),
        (["--predict", "--save", "s.nn", "a.nn", "b.txt"], "--save only works with --train"),
        (["--save", "s.nn", "a.nn", "b.txt"], "--save only works with --train"),
        (["--train", "a.nn", "b.txt", "--save"], "--save expects a SAVEFILE"),
        (["--train", "--save", "--predict", "a.nn", "b.txt"], "--save expects a SAVEFILE"),
        (["--train", "--save", "s", "--save", "t", "a.nn", "b.txt"], "given more than once"),
        (["--help", "a.nn", "b.txt"], "--help must be used alone"),
    ],
)
def test_invalid_arguments(argv: list[str], message: str) -> None:
    with pytest.raises(UsageError, match=message):
        parse_args(argv)


def test_check_files_accepts_existing_files(files: tuple[Path, Path], tmp_path: Path) -> None:
    check_files(Command("train", *files, tmp_path / "out.nn"))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"load": Path("absent.nn")}, "LOADFILE 'absent.nn' is not an existing file"),
        ({"chess": Path("absent.txt")}, "CHESSFILE 'absent.txt' is not an existing file"),
        ({"save": Path("absent_dir/out.nn")}, "directory of SAVEFILE"),
    ],
)
def test_check_files_rejects_missing_paths(
    files: tuple[Path, Path], change: dict[str, Path], message: str
) -> None:
    fields = {"mode": "train", "load": files[0], "chess": files[1], "save": None, **change}
    with pytest.raises(AnalyzerError, match=message):
        check_files(Command(**fields))


def test_check_files_rejects_directories(files: tuple[Path, Path], tmp_path: Path) -> None:
    with pytest.raises(AnalyzerError, match="is not an existing file"):
        check_files(Command("predict", tmp_path, files[1], None))
    with pytest.raises(AnalyzerError, match="is a directory"):
        check_files(Command("train", *files, tmp_path))


def test_main_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--help"]) == EXIT_SUCCESS
    assert capsys.readouterr().out == HELP


def test_main_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--predict", "--train", "a.nn", "b.txt"]) == EXIT_ERROR
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("my_torch_analyzer: --predict and --train")
    assert SYNOPSIS in captured.err


def test_main_missing_file(capsys: pytest.CaptureFixture[str], files: tuple[Path, Path]) -> None:
    assert main(["--predict", "absent.nn", str(files[1])]) == EXIT_ERROR
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "LOADFILE 'absent.nn'" in captured.err


@pytest.mark.parametrize(
    "argv",
    [["--predict"], ["--train"], [], ["--train", "--save", "SAVE"]],
    ids=["predict", "train", "no-mode", "train-save"],
)
def test_main_valid_modes_succeed(
    argv: list[str],
    files: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    called: list[str] = []
    monkeypatch.setattr(main_module, "train", lambda command: called.append(command.mode))
    monkeypatch.setattr(main_module, "predict", lambda command: called.append(command.mode))
    argv = [str(tmp_path / "out.nn") if arg == "SAVE" else arg for arg in argv]
    assert main([*argv, *map(str, files)]) == EXIT_SUCCESS
    assert called == ["train" if "--train" in argv else "predict"]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("error", "expected"),
    [(OSError("disk full"), "disk full"), (RuntimeError("boom"), "unexpected error")],
)
def test_main_turns_failures_into_84(
    error: Exception,
    expected: str,
    files: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail(command: Command) -> None:
        raise error

    monkeypatch.setattr(main_module, "predict", fail)
    assert main(["--predict", *map(str, files)]) == EXIT_ERROR
    captured = capsys.readouterr()
    assert captured.out == ""
    assert expected in captured.err
