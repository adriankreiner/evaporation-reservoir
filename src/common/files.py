"""Files: the paths of the settings, files that are written whole, a lock for a file that several processes
add to, the error file of a module, and the MD5 of a file."""

import hashlib
import os
import platform
import sys
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yaml
from filelock import FileLock

from common import __version__


def resolve(path: str) -> Path:
    """A path of the settings: it starts from the project folder, the folder the command is run in, or with ~
    from the home folder."""
    return Path.cwd() / Path(path).expanduser()


def shown(path: Path) -> str:
    """A path as it is printed: from the project folder where it lies inside it."""
    return str(path.relative_to(Path.cwd())) if path.is_relative_to(Path.cwd()) else str(path)


def as_utc(time: datetime) -> str:
    """A time as the records of both modules give it: 2026-12-27T09:30:00Z."""
    return time.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_now() -> str:
    """The time now, as_utc."""
    return as_utc(datetime.now(UTC))


@contextmanager
def written_whole(path: Path, keep_suffix: bool = False) -> Iterator[Path]:
    """A temporary name next to `path` to write to; it takes the place of `path` when the block ends without
    an error. An interrupted run then leaves no half-written file that the next run would take for a result.
    The folder of `path` is made where it is missing.

    The temporary name ends in `.part`, so that no search for `*.tif` or `*.csv` finds it; `keep_suffix` puts
    `.part` before the suffix, for a format whose writer insists on its extension (GeoPackage).
    """
    name = f"{path.stem}.part{path.suffix}" if keep_suffix else f"{path.name}.part"
    part = path.with_name(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    part.unlink(missing_ok=True)  # what an interrupted run left behind
    try:
        yield part
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, path)


@contextmanager
def locked(path: Path) -> Iterator[None]:
    """An exclusive lock on `path` (through a file `<name>.lock` next to it) while the block runs, so that two
    commands side by side, or two downloads of one command, that read a table, add their rows and write it
    whole cannot drop each other's rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_name(f"{path.name}.lock")):
        yield


def record_error(path: Path, line: str) -> None:
    """Add the error that is being handled to the error file `path`: the time, the command, the versions of
    the tool, of Python and of the system, `line` as it was printed and the traceback, which names the file
    and the line of the code where the error arose. An error file that cannot be written stops nothing."""
    command = " ".join([Path(sys.argv[0]).name, *sys.argv[1:]])
    versions = f"version {__version__}, Python {platform.python_version()}, {platform.platform()}"
    try:
        with locked(path), path.open("a", encoding="utf-8") as file:
            file.write(f"{utc_now()}  {command}  ({versions})\n{line}\n{traceback.format_exc()}\n")
    except OSError as error:
        print(f"[errors] {shown(path)} is not written: {error}")


def read_csv(path: Path) -> pd.DataFrame:
    """A table that write_csv wrote: only an empty field is a gap, since a label can be NA or 2024."""
    return pd.read_csv(path, dtype={"label": str}, keep_default_na=False, na_values=[""])


def write_csv(table: pd.DataFrame, path: Path) -> None:
    """A table as a CSV file without its index, written whole."""
    with written_whole(path) as part:
        table.to_csv(part, index=False)


class PlainDumper(yaml.SafeDumper):
    """YAML without anchors: a block or a date that comes twice is written twice."""

    def ignore_aliases(self, data: object) -> bool:
        return True


def write_yaml(record: dict[str, object], path: Path) -> None:
    """A record as a YAML file, its keys in their order, written whole."""
    with written_whole(path) as part:
        text = yaml.dump(record, Dumper=PlainDumper, sort_keys=False, allow_unicode=True)
        part.write_text(text, encoding="utf-8")


def file_md5(path: Path) -> str:
    """The MD5 of a file."""
    return hashlib.md5(path.read_bytes()).hexdigest()
