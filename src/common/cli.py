"""What the commands of both modules share: the reservoirs, the study file and --offline."""

import argparse
import sys
from collections.abc import Callable


def command_parser(usage: str) -> argparse.ArgumentParser:
    """The parser of a command; `usage` is the text of --help. A module adds its own options."""
    parser = argparse.ArgumentParser(
        description=usage, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("ids", nargs="*", type=int, metavar="id", help="reservoirs, else those of the study")
    parser.add_argument("--config", metavar="FILE", help="the study file, else that of RESERVOIR_STUDY")
    parser.add_argument("--offline", action="store_true", help="from the files on disk, without a download")
    return parser


def run_command(main: Callable[[list[str]], int]) -> int:
    """`main` on the arguments of the command line; its exit code. Every printed line appears at once, also in
    a log file. A character that the system cannot print there, as ³ on a Polish Windows, becomes a question
    mark: the error would end a run that went well."""
    sys.stdout.reconfigure(line_buffering=True, errors="replace")
    return main(sys.argv[1:])
