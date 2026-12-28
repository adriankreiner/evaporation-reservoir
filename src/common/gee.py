"""Google Earth Engine for both modules: the session with the project of .env, requests that are tried again,
and error texts without the project."""

import os
import re
from collections.abc import Callable
from datetime import date, timedelta
from functools import cache

import ee
from dotenv import load_dotenv

from common.files import resolve
from common.network import with_retry

# milliseconds; a request that hangs fails after this and is tried again
REQUEST_DEADLINE_MS = 600_000
# an Earth Engine error can echo the request URL, which names the project, or the number of the project
URL = re.compile(r"\w+://\S+")
PROJECT_NUMBER = re.compile(r"\b\d{10,}\b")


class EarthEngineError(RuntimeError):
    """A request that failed; its text names neither the project nor the address of the request."""


def project_from_env() -> str | None:
    """GEE_PROJECT of .env in the project folder, None when it is not set."""
    load_dotenv(resolve(".env"), override=True)  # a corrected .env counts without restarting the notebook
    return os.environ.get("GEE_PROJECT")


@cache
def connect() -> None:
    """The Earth Engine session of this process, started at the first call."""
    project = project_from_env()
    if not project:
        raise EarthEngineError("GEE_PROJECT is not set: copy .env.example to .env and fill it in")
    try:
        without_project(lambda: ee.Initialize(project=project))
    except EarthEngineError as error:
        raise EarthEngineError(
            f"no Earth Engine session: run `earthengine authenticate` and check GEE_PROJECT in .env ({error})"
        ) from None
    ee.data.setDeadline(REQUEST_DEADLINE_MS)
    ee.data.setMaxRetries(0)  # the client retries in silence; `request` prints every failed attempt


def without_project[Value](action: Callable[[], Value]) -> Value:
    """The value of `action`; its error as an EarthEngineError with a sanitized text, its chain dropped."""
    try:
        return action()
    except Exception as error:  # the errors of the client, of HTTP and of the socket
        raise EarthEngineError(sanitized(str(error))) from None


def request[Value](
    action: Callable[[], Value], label: str, give_up: Callable[[BaseException], bool] | None = None
) -> Value:
    """The value of `action`, a request to Earth Engine, tried again where it fails (with_retry)."""
    return with_retry(lambda: without_project(action), label, (EarthEngineError,), give_up=give_up)


def get_info(answer: ee.ComputedObject, label: str) -> object:
    """The value of an object that Earth Engine computes (request)."""
    return request(answer.getInfo, label)


def updated(collection: str) -> str:
    """The time Earth Engine last updated a collection (UTC), "" where it gives none."""
    return str(without_project(lambda: ee.data.getAsset(collection)).get("updateTime") or "")


def sanitized(text: str) -> str:
    """`text` without the project of .env, any URL and any number of 10 digits or more (a project number),
    so that an error can be printed or written."""
    project = project_from_env()
    if project:
        text = text.replace(project, "<project>")
    return PROJECT_NUMBER.sub("<number>", URL.sub("<url>", text))


def ee_date_range(start: date, end: date) -> tuple[str, str]:
    """Earth Engine filterDate() excludes the end instant, so the inclusive last day is pushed by one."""
    return start.isoformat(), (end + timedelta(days=1)).isoformat()
