"""Requests over the network: tried again after a growing pause, and how a public server is asked for a
file."""

import time
from collections.abc import Callable

import requests

ATTEMPTS = 6
# the FAO server refuses a request without the user agent of a browser; this one names no project
HEADERS = {"User-Agent": "Mozilla/5.0 (data fetch)"}
TIMEOUT_S = 60


def with_retry[Value](
    action: Callable[[], Value],
    label: str,
    errors: tuple[type[BaseException], ...] = (Exception,),
    wait_s: float = 10,
    give_up: Callable[[BaseException], bool] | None = None,
) -> Value:
    """The value of `action`, tried up to ATTEMPTS times while it raises `errors`, `wait_s` x the attempt
    apart; `label` names it in the printed lines, and an error for which `give_up` is true ends it at once."""
    for attempt in range(1, ATTEMPTS):
        try:
            return action()
        except errors as error:
            if give_up is not None and give_up(error):
                raise
            delay = wait_s * attempt
            print(f"  [{label}] attempt {attempt} failed ({str(error)[:90]}); retrying in {delay:g} s")
            time.sleep(delay)
    return action()


def get(url: str, label: str) -> requests.Response:
    """The answer of a public server to a request for `url`. A file that it does not have is not asked for
    again."""

    def ask() -> requests.Response:
        answer = requests.get(url, headers=HEADERS, timeout=TIMEOUT_S)
        if answer.status_code == 404:
            raise FileNotFoundError(f"the server has no file for {label}")
        answer.raise_for_status()
        return answer

    return with_retry(ask, label, (requests.RequestException,))
