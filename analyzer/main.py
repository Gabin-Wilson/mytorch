import sys
import traceback
from collections.abc import Sequence

from analyzer.chessfile import read_chessfile
from analyzer.cli import HELP, SYNOPSIS, Command, check_files, parse_args
from analyzer.constants import EXIT_ERROR, EXIT_SUCCESS, PROGRAM_NAME
from analyzer.data import prepare_eval_data, prepare_training_data
from analyzer.errors import AnalyzerError, UsageError
from analyzer.predict import predict_labels
from analyzer.training import load_network, progress, split_entries, train_network
from my_torch.serialization import save


def main(argv: Sequence[str]) -> int:
    try:
        run(parse_args(argv))
    except UsageError as error:
        report(f"{error}\nUSAGE: {SYNOPSIS}")
        return EXIT_ERROR
    except (AnalyzerError, OSError) as error:
        report(str(error))
        return EXIT_ERROR
    except Exception as error:
        report(f"unexpected error: {error!r}")
        traceback.print_exc()
        return EXIT_ERROR
    return EXIT_SUCCESS


def run(command: Command) -> None:
    if command.mode == "help":
        print(HELP, end="")
        return
    check_files(command)
    if command.mode == "train":
        train(command)
    else:
        predict(command)


def train(command: Command) -> None:
    loaded = load_network(command.load)
    entries = read_chessfile(command.chess, require_label=True)
    if not entries:
        raise AnalyzerError(f"CHESSFILE '{command.chess}' has no chessboard")
    training = loaded.training
    train_entries, val_entries = split_entries(entries, training.val_ratio, training.seed)
    train_set = prepare_training_data(train_entries, loaded.metadata, training.seed)
    val_set = prepare_eval_data(val_entries, loaded.metadata) if val_entries else None
    network, history = train_network(loaded, train_set, val_set, [progress(training.epochs)])
    best = history.epochs[history.best_epoch - 1]
    trained = {
        "epochs": loaded.trained.get("epochs", 0) + len(history.epochs),
        "best_val_accuracy": best.val_accuracy,
    }
    save(command.save or command.load, network, training, seed=loaded.seed, trained=trained)


def predict(command: Command) -> None:
    loaded = load_network(command.load)
    labels = predict_labels(loaded, read_chessfile(command.chess, require_label=False))
    if labels:
        sys.stdout.write("\n".join(labels) + "\n")


def report(message: str) -> None:
    print(f"{PROGRAM_NAME}: {message}", file=sys.stderr)
