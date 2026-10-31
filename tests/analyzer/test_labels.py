import pytest
from test_chessfile import dataset_entries

from analyzer.fen import parse_fen
from analyzer.labels import LABEL_SCHEMES, LabelError, waiting_side

WHITE_TO_MOVE = parse_fen("8/8/8/8/8/8/8/k1K5 w")
BLACK_TO_MOVE = parse_fen("8/8/8/8/8/8/8/k1K5 b")
FULL_LABELS = ("Nothing", "Check White", "Check Black", "Checkmate White", "Checkmate Black")


def test_schemes_are_discovered_under_their_kind() -> None:
    assert LABEL_SCHEMES.names() == ("canonical3", "full5")
    for name in LABEL_SCHEMES.names():
        assert LABEL_SCHEMES.get(name).kind == name


def test_full5_classes_and_round_trip() -> None:
    scheme = LABEL_SCHEMES.get("full5")()
    assert scheme.classes == FULL_LABELS
    for board in (WHITE_TO_MOVE, BLACK_TO_MOVE):
        for index, label in enumerate(FULL_LABELS):
            assert scheme.to_index(label, board) == index
            assert scheme.to_label(index, board) == label


@pytest.mark.parametrize(
    ("label", "board", "index"),
    [
        ("Nothing", WHITE_TO_MOVE, 0),
        ("Nothing", BLACK_TO_MOVE, 0),
        ("Check Black", WHITE_TO_MOVE, 1),
        ("Check White", BLACK_TO_MOVE, 1),
        ("Checkmate Black", WHITE_TO_MOVE, 2),
        ("Checkmate White", BLACK_TO_MOVE, 2),
    ],
)
def test_canonical3_round_trip(label: str, board: object, index: int) -> None:
    scheme = LABEL_SCHEMES.get("canonical3")()
    assert scheme.classes == ("Nothing", "Check", "Checkmate")
    assert scheme.to_index(label, board) == index
    assert scheme.to_label(index, board) == label


def test_waiting_side_is_the_side_not_to_move() -> None:
    assert (waiting_side(WHITE_TO_MOVE), waiting_side(BLACK_TO_MOVE)) == ("Black", "White")


def test_canonical3_rejects_the_side_to_move_as_attacker() -> None:
    with pytest.raises(LabelError, match="names the side to move"):
        LABEL_SCHEMES.get("canonical3")().to_index("Check White", WHITE_TO_MOVE)


@pytest.mark.parametrize("name", ["full5", "canonical3"])
@pytest.mark.parametrize(
    "label", ["Stalemate", "Check", "Checkmate", "Check Purple", "nothing", "Nothing White"]
)
def test_unknown_labels_are_rejected(name: str, label: str) -> None:
    with pytest.raises(LabelError, match="unknown label"):
        LABEL_SCHEMES.get(name)().to_index(label, WHITE_TO_MOVE)


@pytest.mark.parametrize(("name", "index"), [("full5", 5), ("full5", -1), ("canonical3", 3)])
def test_out_of_range_index_is_rejected(name: str, index: int) -> None:
    with pytest.raises(LabelError, match="out of range"):
        LABEL_SCHEMES.get(name)().to_label(index, WHITE_TO_MOVE)


@pytest.mark.parametrize("name", ["full5", "canonical3"])
def test_round_trip_on_the_whole_dataset(name: str) -> None:
    scheme = LABEL_SCHEMES.get(name)()
    seen = set()
    for entry in dataset_entries():
        assert entry.label is not None
        index = scheme.to_index(entry.label, entry.board)
        assert scheme.to_label(index, entry.board) == entry.label
        seen.add(entry.label)
    assert seen == set(FULL_LABELS)
