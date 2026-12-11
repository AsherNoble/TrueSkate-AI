"""Run distinct recording copies under a single, caller-owned rig lease."""
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait


def copy_group(keys, copy, notify, *, width):
    """Stop admitting work on an error. Drain children before returning the lease.

    Only the caller thread emits events. The caller retries unfinished keys and
    decides when to acquire/release the lease. Each child enforces its own pause
    and lease checks and returns only after writing its verified receipt.
    """
    keys = list(keys)
    if width not in (1, 2, 3, 4) or len(set(keys)) != len(keys):
        raise ValueError("invalid concurrency or duplicate recording destination")
    pending = deque(keys)
    active, errors = {}, {}
    with ThreadPoolExecutor(max_workers=width) as pool:
        while active or (pending and not errors):
            while pending and not errors and len(active) < width:
                key = pending.popleft()
                notify("copying", key)
                active[pool.submit(copy, key)] = key
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                key = active.pop(future)
                try:
                    future.result()
                except Exception as exc:
                    errors[key] = exc
                    notify("interrupted", key)
                else:
                    notify("verified", key)
    return errors, list(pending)
