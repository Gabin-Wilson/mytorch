#!/usr/bin/env bash
# Copies the delivery (tracked and non-ignored files) into the Epitech test image and smoke tests it.
set -euo pipefail

IMAGE="epitechcontent/epitest-docker"
EXPECTED_PYTHON="3.14"
EXPECTED_NUMPY="2.3.5"
NETWORK="my_torch_network.nn"
ANALYZER="./my_torch_analyzer"
EXIT_ERROR=84
LABELS="Nothing|Check White|Check Black|Checkmate White|Checkmate Black"
# Boards of the subject example, in order.
BOARDS="rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3
rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 1
rnbqkbnr/pppp2pp/8/4pp1Q/3P4/4P3/PPP2PPP/RNB1KBNR b KQkq - 1 3
8/8/8/8/8/8/8/k1K5 w - - 0 1"

pass() { echo "ok    $1"; }
fail() { echo "FAIL  $1" >&2; exit 1; }

quiet() {
    "$@" >"$TMP/log" 2>&1 || { cat "$TMP/log" >&2; fail "$*"; }
}

executables() {
    for entrypoint in entrypoints/*.py; do
        basename "$entrypoint" .py
    done
}

check_versions() {
    local python numpy
    python=$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')
    numpy=$(python3 -c 'import numpy; print(numpy.__version__)')
    [[ $python == "$EXPECTED_PYTHON" && $numpy == "$EXPECTED_NUMPY" ]] \
        || fail "image has python $python and numpy $numpy, expected $EXPECTED_PYTHON and\
 $EXPECTED_NUMPY (docker pull $IMAGE)"
    pass "python $python, numpy $numpy"
}

check_build() {
    local name
    quiet make re
    quiet make clean
    quiet make fclean
    for name in $(executables); do
        [[ ! -e $name ]] || fail "make fclean left $name"
    done
    quiet make
    for name in $(executables); do
        [[ -x $name ]] || fail "make did not produce an executable $name"
    done
    pass "make, re, clean, fclean: $(executables | tr '\n' ' ')"
}

expect_error() {
    local status=0
    "$@" >"$TMP/out" 2>"$TMP/err" || status=$?
    [[ $status -eq $EXIT_ERROR ]] || fail "'$*' exited with $status, expected $EXIT_ERROR"
    [[ ! -s $TMP/out ]] || fail "'$*' wrote on stdout"
    [[ -s $TMP/err ]] || fail "'$*' wrote nothing on stderr"
}

check_cli() {
    local name
    for name in $(executables); do
        "./$name" --help >"$TMP/out" || fail "./$name --help failed"
        [[ $(head -n 1 "$TMP/out") == USAGE ]] || fail "./$name --help does not print USAGE"
        expect_error "./$name"
    done
    : >"$TMP/empty"
    expect_error "$ANALYZER" --predict --train "$TMP/empty" "$TMP/empty"
    pass "--help and errors (code $EXIT_ERROR on stderr)"
}

check_prediction() {
    if [[ ! -f $NETWORK ]]; then
        echo "skip  prediction: no $NETWORK yet"
        return
    fi
    echo "$BOARDS" >"$TMP/boards.txt"
    "$ANALYZER" --predict "$NETWORK" "$TMP/boards.txt" >"$TMP/out" || fail "prediction failed"
    [[ $(wc -l <"$TMP/out") -eq $(wc -l <"$TMP/boards.txt") ]] || fail "one line per board expected"
    ! grep -Evx "$LABELS" "$TMP/out" >/dev/null || fail "prediction printed an unknown label"
    pass "prediction with $NETWORK"
}

inside() {
    TMP=$(mktemp -d)
    trap 'rm -rf "$TMP"' EXIT
    check_versions
    check_build
    check_cli
    check_prediction
    echo "check-dump passed"
}

host() {
    command -v docker >/dev/null || fail "docker is required"
    cd "$(git rev-parse --show-toplevel)"
    git ls-files -z --cached --others --exclude-standard \
        | tar --null --files-from=- --ignore-failed-read -cf - \
        | docker run --rm -i --network none "$IMAGE" \
            bash -c 'mkdir -p /work && cd /work && tar -xf - && bash tools/check_dump.sh --inside'
}

if [[ ${1:-} == --inside ]]; then
    inside
else
    host
fi
