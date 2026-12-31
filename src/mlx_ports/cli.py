"""Dispatch commands to model-specific CLI modules without importing their runtime."""

import argparse
import importlib

MODEL_COMMANDS = {"sana-sprint": "mlx_ports.models.sana_sprint.cli"}


def main():
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument(
        "--model-type", choices=tuple(MODEL_COMMANDS), default="sana-sprint"
    )
    selection, _ = selector.parse_known_args()
    parser = argparse.ArgumentParser(prog="mlx-ports", parents=[selector])
    commands = parser.add_subparsers(dest="command", required=True)
    importlib.import_module(MODEL_COMMANDS[selection.model_type]).register_commands(
        commands
    )
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
