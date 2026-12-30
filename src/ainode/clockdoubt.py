"""A log whose last entry is later than now: is this machine's clock behind (a board without a battery, until the network answers), or was that entry written while the clock was ahead?

Nobody can tell at once. A clock that is behind is put right within minutes, so the file is believed at first; when the clock is still before the entry after `hours`, the entry is the wrong one."""
from __future__ import annotations


class ClockDoubt:
    def __init__(self, hours: float):
        self._wait_s, self._since = hours * 3600, None

    def waiting(self, now: float, newest: float) -> bool:
        """True while it is not known which one is wrong. False: go on, and leave out the entries later than now, if there are any."""
        if newest <= now:
            self._since = None
            return False
        if self._since is None or now < self._since:
            self._since = now
        return now - self._since < self._wait_s
