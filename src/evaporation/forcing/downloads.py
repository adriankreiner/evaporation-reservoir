"""The record of the downloads, downloads.csv: one row per file with its dataset, the version of the source,
the days it holds, the time of the download and its MD5.

A file is read only with the content that its record names, so that the source of every value is known. It is
downloaded again where it lacks a day, where its dataset or a value of its request (`shaped_by`) has changed
and where its content is not that of the record.
"""

import hashlib
import json
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from common.files import file_md5, locked, record_error, shown, utc_now, write_csv, written_whole
from evaporation.settings import Settings, data_file

COLUMNS = ["file", "dataset", "version", "first", "last", "request", "downloaded", "md5"]


@dataclass(frozen=True)
class Request:
    """What a file must hold: the days `first` to `last` of a dataset, made with the values `shaped_by`."""

    dataset: str
    first: date
    last: date
    shaped_by: tuple[object, ...] = ()

    @property
    def name(self) -> str:
        """A short name of the values that shape the content: another value gives another name."""
        text = json.dumps(self.shaped_by, sort_keys=True, default=str)
        return hashlib.md5(text.encode()).hexdigest()[:12]


def records(settings: Settings) -> pd.DataFrame:
    """The record of every download as text, indexed by the file (its path from the folder of the inputs)."""
    path = data_file(settings, "downloads")
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS).set_index("file")
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("file")


def file_name(settings: Settings, path: Path) -> str:
    """The name of a file in the record: its path from the folder of the inputs, wherever this folder lies."""
    return path.relative_to(settings.root, walk_up=True).as_posix()


def is_current(settings: Settings, known: pd.DataFrame, path: Path, request: Request) -> bool:
    """Whether a file is on disk and holds what is asked, by its record (`known`: records)."""
    name = file_name(settings, path)
    if name not in known.index or not path.exists():
        return False
    row = known.loc[name]
    same = row["dataset"] == request.dataset and row["request"] == request.name
    covers = row["first"] <= str(request.first) and row["last"] >= str(request.last)
    return same and covers and row["md5"] == file_md5(path)


def fetch_each(
    settings: Settings, source: str, units: Iterable[object], fetch: Callable[..., str], at_once: int = 1
) -> None:
    """Fetch every unit (a year, a month, a reservoir), `at_once` of them side by side, with one printed line
    each in their order: `fetch(unit)` stores the files and returns what the line says. One that fails does
    not stop the others: the reservoirs that need it stop later, at the missing file."""

    def line(unit: object) -> str:
        try:
            return f"[download] {source} {unit}: {fetch(unit)}"
        except Exception as error:
            failure = f"[download] {source} {unit}: FAILED: {error}"
            record_error(data_file(settings, "errors"), failure)
            return failure

    with ThreadPoolExecutor(at_once) as pool:
        for text in pool.map(line, units):
            print(text)


def store(settings: Settings, contents: dict[Path, bytes], request: Request, version: str) -> None:
    """Write downloaded files, each whole, and their rows in the record, in place of the earlier ones; the
    lock keeps the rows of a command that runs at the same time."""
    now, days = utc_now(), (str(request.first), str(request.last))
    rows = []
    for path, content in contents.items():
        with written_whole(path) as part:
            part.write_bytes(content)
        md5 = hashlib.md5(content).hexdigest()
        rows.append((file_name(settings, path), request.dataset, version, *days, request.name, now, md5))
    new, path = pd.DataFrame(rows, columns=COLUMNS), data_file(settings, "downloads")
    with locked(path):
        kept = records(settings).drop(index=new["file"], errors="ignore").reset_index()
        write_csv(pd.concat([kept, new], ignore_index=True).sort_values("file"), path)


def source_of(settings: Settings, asked: dict[Path, Request]) -> dict[str, object]:
    """Where the content of downloaded files comes from: the dataset, its version, the days and the time of
    the download. Stops at a file that is missing or does not hold what is asked, by its record."""
    known = records(settings)
    for path, request in asked.items():
        if not is_current(settings, known, path, request):
            raise ValueError(
                f"no {shown(path)} for these settings: a call without --offline fetches it, or prints why not"
            )
    rows = known.loc[[file_name(settings, path) for path in asked]]
    return {
        "dataset": rows["dataset"].iloc[0],
        "version": span(rows["version"]),
        "days": f"{rows['first'].min()} to {rows['last'].max()}",
        "downloaded": span(rows["downloaded"]),
    }


def span(values: pd.Series) -> str:
    """The first and the last of some texts in one: `a to b`, or `a` where all are the same."""
    return values.iloc[0] if values.nunique() == 1 else f"{values.min()} to {values.max()}"
