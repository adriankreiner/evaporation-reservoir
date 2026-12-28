"""The code a result was made with, as it is recorded beside the result: the version of the tool, the git
commit and a SHA-256 of the code files."""

import hashlib
import subprocess
from pathlib import Path

from common import __version__

CODE_ROOT = Path(__file__).resolve().parents[1]  # the folder that holds the packages of the code
UNKNOWN = "unknown"  # what is recorded where git gives no answer


def git(*arguments: str) -> str | None:
    """The output of a git command in the folder of the code; None where git is missing or fails (no
    repository)."""
    try:
        done = subprocess.run(
            ["git", *arguments], cwd=CODE_ROOT, capture_output=True, text=True, timeout=60, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def code_version(packages: tuple[str, ...]) -> dict[str, object]:
    """The code of `packages`: the version of the tool, the git commit, whether a file of the packages differs
    from it (dirty, new files included) and the SHA-256 of the paths and contents of their .py files, which
    names the code without git. Commit and dirty are "unknown" where no repository holds the code: installed
    in the environment of a project, it is not what the commit of that project names."""
    files = [path for package in packages for path in (CODE_ROOT / package).rglob("*.py")]
    digest, commit, changes = hashlib.sha256(), None, None
    for name in sorted(path.relative_to(CODE_ROOT).as_posix() for path in files):
        digest.update(name.encode() + b"\0" + (CODE_ROOT / name).read_bytes() + b"\0")
    if git("ls-files", "--", *packages):
        commit = git("rev-parse", "HEAD")
        changes = git("status", "--porcelain", "--untracked-files=normal", "--", *packages)
    return {
        "version": __version__,
        "commit": commit.strip() if commit else UNKNOWN,
        "dirty": UNKNOWN if changes is None else bool(changes),
        "sha256": digest.hexdigest(),
    }
