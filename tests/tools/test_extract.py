import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from tools.data.extract import (
    ARCHIVE,
    EXIT_ERROR,
    EXPECTED_SHA256,
    ExtractError,
    extract,
    main,
    verify,
)

ROOT = Path(__file__).resolve().parents[2]
FILES = {"check/a.txt": b"first\n", "nothing/b.txt": b"second\n"}


def checksums(files: dict[str, bytes]) -> dict[str, str]:
    return {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}


def make_archive(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:xz") as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return path


def staging_left(parent: Path) -> list[Path]:
    return list(parent.glob(".extract-*"))


def test_extract_writes_verified_files(tmp_path: Path) -> None:
    archive = make_archive(tmp_path / "set.tar.xz", FILES)
    destination = tmp_path / "data" / "raw"
    extract(archive, destination, checksums(FILES))
    assert (destination / "check/a.txt").read_bytes() == FILES["check/a.txt"]
    assert verify(destination, checksums(FILES)) == []
    assert staging_left(destination.parent) == []


def test_extract_replaces_previous_content(tmp_path: Path) -> None:
    archive = make_archive(tmp_path / "set.tar.xz", FILES)
    destination = tmp_path / "raw"
    (destination / "check").mkdir(parents=True)
    (destination / "check/stale.txt").write_text("stale")
    extract(archive, destination, checksums(FILES))
    assert verify(destination, checksums(FILES)) == []


def test_checksum_mismatch_keeps_destination(tmp_path: Path) -> None:
    archive = make_archive(tmp_path / "set.tar.xz", {**FILES, "check/a.txt": b"tampered\n"})
    destination = tmp_path / "raw"
    destination.mkdir()
    (destination / "kept.txt").write_text("kept")
    with pytest.raises(ExtractError, match=r"checksum mismatch for check/a\.txt"):
        extract(archive, destination, checksums(FILES))
    assert (destination / "kept.txt").read_text() == "kept"
    assert staging_left(tmp_path) == []


def test_missing_and_unexpected_files_are_reported(tmp_path: Path) -> None:
    archive = make_archive(tmp_path / "set.tar.xz", {"check/a.txt": FILES["check/a.txt"]})
    expected = {**checksums(FILES), "check/extra.txt": "0" * 64}
    del expected["check/a.txt"]
    with pytest.raises(ExtractError) as error:
        extract(archive, tmp_path / "raw", expected)
    message = str(error.value)
    assert "missing file check/extra.txt" in message
    assert "missing file nothing/b.txt" in message
    assert "unexpected file check/a.txt" in message


def test_unsafe_member_is_rejected(tmp_path: Path) -> None:
    archive = make_archive(tmp_path / "set.tar.xz", {"../evil.txt": b"evil"})
    with pytest.raises(ExtractError, match="cannot extract"):
        extract(archive, tmp_path / "out" / "raw", {})
    assert not (tmp_path / "out" / "evil.txt").exists()
    assert staging_left(tmp_path / "out") == []


def test_corrupted_archive_is_rejected(tmp_path: Path) -> None:
    archive = tmp_path / "set.tar.xz"
    archive.write_bytes(b"not an archive")
    with pytest.raises(ExtractError, match="cannot extract"):
        extract(archive, tmp_path / "raw", {})


def test_missing_archive_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ExtractError, match="archive not found"):
        extract(tmp_path / "absent.tar.xz", tmp_path / "raw", {})


def test_main_reports_errors_on_stderr(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--archive", str(tmp_path / "absent.tar.xz"), "--dest", str(tmp_path / "raw")])
    captured = capsys.readouterr()
    assert code == EXIT_ERROR
    assert captured.out == ""
    assert "archive not found" in captured.err


def test_versioned_archive_matches_expected_checksums(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    destination = tmp_path / "raw"
    assert main(["--archive", str(ROOT / ARCHIVE), "--dest", str(destination)]) == 0
    assert verify(destination) == []
    assert sorted(path.name for path in destination.iterdir()) == ["check", "checkmate", "nothing"]
    assert str(len(EXPECTED_SHA256)) in capsys.readouterr().out
