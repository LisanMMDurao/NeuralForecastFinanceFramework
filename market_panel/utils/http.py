"""HTTP utilities — session with retry/backoff and parallel fetch."""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Iterable, TypeVar

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)

T = TypeVar("T")


def make_session(
    total_retries: int = 5,
    backoff_factor: float = 0.5,
    status_forcelist: tuple[int, ...] = (429, 500, 502, 503, 504),
    timeout: int = 30,
) -> requests.Session:
    """Return a requests.Session with exponential backoff retry."""
    session = requests.Session()
    retry = Retry(
        total=total_retries,
        read=total_retries,
        connect=total_retries,
        backoff_factor=backoff_factor,
        status_forcelist=status_forcelist,
        allowed_methods=frozenset(["GET", "POST"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.request = lambda method, url, **kw: requests.Session.request(  # type: ignore[method-assign]
        session, method, url, timeout=kw.pop("timeout", timeout), **kw
    )
    return session


def parallel_fetch(
    fn: Callable[[Any], T],
    items: Iterable[Any],
    max_workers: int = 10,
    fallback: Callable[[Any, Exception], T] | None = None,
) -> list[T]:
    """Call fn(item) for each item in parallel using a thread pool.

    Args:
        fn: Function to call for each item.
        items: Iterable of arguments to pass to fn.
        max_workers: Maximum concurrent threads.
        fallback: Optional function(item, exc) called when fn raises.
                  If None, failed items are skipped and logged.

    Returns:
        List of results in the same order as items.
    """
    items = list(items)
    results: dict[int, T] = {}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fn, item): (i, item) for i, item in enumerate(items)}
        for future in as_completed(futures):
            i, item = futures[future]
            try:
                results[i] = future.result()
            except Exception as exc:
                log.warning("parallel_fetch: item %r failed: %s", item, exc)
                if fallback is not None:
                    results[i] = fallback(item, exc)

    return [results[i] for i in range(len(items)) if i in results]
