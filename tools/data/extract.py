import argparse
import hashlib
import lzma
import shutil
import sys
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

ARCHIVE = Path("datasets/dataset.tar.xz")
DESTINATION = Path("data/raw")
EXIT_ERROR = 84

EXPECTED_SHA256 = {
    "check/10_pieces.txt": "8232f3bdf9077d88755aa2177d8f7a0dbe17e203933b001b65fc44737e85bf40",
    "check/20_pieces.txt": "d785e850921ef2e52a58e8e6623d7602a59db95c43e52d9e119e80caca5e14d0",
    "check/many_pieces.txt": "ea444d195e253688a9ea60484f7b8db5a840a546dc868f70d32f142dc736c5da",
    "checkmate/10_pieces.txt": "16fc6f97766778bf6c0ce61f00cd745732219d1e40b3b3df6f283795df2251ff",
    "checkmate/20_pieces.txt": "f65f141ce4126ff10a58353ae3ce8b746665e4e93fc7e001fd13b82ec3041ad2",
    "checkmate/many_pieces.txt": "0071fb818bff35754dadefdc64d9ff32a05426e6f855cc765cf2ad41b0226e5b",
    "nothing/10_pieces.txt": "e8194128f857e7e11a4e5fc0c83fc1f04668a7b430a795a8c8238865663b38eb",
    "nothing/20_pieces.txt": "4632ebb6041f1eb53d3d66205ec7bbfc245b94add5ba614745f60826a2746b0d",
    "nothing/many_pieces.txt": "f77d7385a71d22eb61d89e4f197fb290227ce7dfc213c4c04f6a7cbbb3b751ef",
}


class ExtractError(Exception):
    pass


def sha256_of(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root: Path, expected: Mapping[str, str] = EXPECTED_SHA256) -> list[str]:
    found = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    problems = [f"missing file {name}" for name in sorted(expected.keys() - found)]
    problems += [f"unexpected file {name}" for name in sorted(found - expected.keys())]
    problems += [
        f"checksum mismatch for {name}"
        for name in sorted(expected.keys() & found)
        if sha256_of(root / name) != expected[name]
    ]
    return problems


def extract(
    archive: Path, destination: Path, expected: Mapping[str, str] = EXPECTED_SHA256
) -> None:
    if not archive.is_file():
        raise ExtractError(f"archive not found: {archive}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".extract-", dir=destination.parent))
    try:
        try:
            with tarfile.open(archive, "r:xz") as tar:
                tar.extractall(staging, filter="data")
        except (tarfile.TarError, lzma.LZMAError, EOFError) as error:
            raise ExtractError(f"cannot extract {archive}: {error}") from error
        problems = verify(staging, expected)
        if problems:
            raise ExtractError(f"{archive}: {'; '.join(problems)}")
        shutil.rmtree(destination, ignore_errors=True)
        staging.rename(destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract the dataset and verify its checksums.")
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--dest", type=Path, default=DESTINATION)
    args = parser.parse_args(argv)
    try:
        extract(args.archive, args.dest)
    except ExtractError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR
    print(f"{len(EXPECTED_SHA256)} files extracted and verified in {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
