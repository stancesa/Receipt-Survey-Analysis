import time
import functools
import inspect
from typing import Callable, Optional


def timeit(label: Optional[str] = None, logger: Optional[Callable[[str], None]] = None, return_duration: bool = False):
    """
    Measures and reports execution time of a function.

    Args:
        label (str): Optional label prefix for the log line.
        logger (callable): Optional logger function (e.g., logger.info).
        return_duration (bool): If True, returns (result, duration).

    Returns:
        Function wrapper
    """

    def decorator(func):
        is_async = inspect.iscoroutinefunction(func)

        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            start = time.time()
            result = await func(*args, **kwargs)
            duration = time.time() - start
            message = f"[TIMER] {label or func.__name__} took {duration:.4f}s"
            if logger:
                logger(message)
            else:
                print(message)
            return (result, duration) if return_duration else result

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            start = time.time()
            result = func(*args, **kwargs)
            duration = time.time() - start
            message = f"[TIMER] {label or func.__name__} took {duration:.4f}s"
            if logger:
                logger(message)
            else:
                print(message)
            return (result, duration) if return_duration else result

        return async_wrapper if is_async else sync_wrapper

    return decorator
