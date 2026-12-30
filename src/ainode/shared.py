"""A dict that several threads use at once: the page, the AI clients and the jobs read it while a load adds or takes away an entry."""
from __future__ import annotations


class SharedDict(dict):
    """Going through it (`for`, `keys`, `values`, `items`) goes through a copy made at that moment, so an entry added or removed meanwhile never breaks the reader."""

    def __iter__(self):
        return iter(list(super().keys()))

    def keys(self):
        return list(super().keys())

    def values(self):
        return list(super().values())

    def items(self):
        return list(super().items())
