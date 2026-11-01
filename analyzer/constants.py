PROGRAM_NAME = "my_torch_analyzer"
EXIT_SUCCESS = 0
EXIT_ERROR = 84

BOARD_SIZE = 8
BOARD_SQUARES = BOARD_SIZE * BOARD_SIZE
EMPTY_SQUARE = "."
PIECES = "PNBRQKpnbrqk"
KINGS = ("K", "k")
SIDES = {"w": True, "b": False}
FILES = "abcdefgh"
RANKS = "12345678"
CASTLING_RIGHTS = "KQkq"
NO_VALUE = "-"
DEFAULT_HALFMOVE = 0
DEFAULT_FULLMOVE = 1

NOTHING = "Nothing"
CHECK = "Check"
CHECKMATE = "Checkmate"
STALEMATE = "Stalemate"
WHITE = "White"
BLACK = "Black"
# A label starts at the first of these tokens on a line, the FEN fields come before it.
LABEL_HEADS = frozenset({NOTHING, CHECK, CHECKMATE, STALEMATE})

# Class index given to entries without an expected output.
NO_LABEL = -1
DEFAULT_AUGMENT: tuple[str, ...] = ()
DEFAULT_RESAMPLE = "none"

# Piece count buckets of the provided dataset: (highest piece count, name).
PIECE_BUCKETS = ((9, "10_pieces"), (19, "20_pieces"), (BOARD_SQUARES, "many_pieces"))
# Number of MC dropout passes averaged at prediction when the network metadata gives none.
DEFAULT_MC_SAMPLES = 0
