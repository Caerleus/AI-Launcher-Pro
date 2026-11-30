"""Permission levels and node modes.

Level 0 READ    always allowed
Level 1 PRESET  load/stop presets, shutdown: only when the node mode is 'operational'
Level 2 RECIPE  recipe_apply: only in 'operational' mode AND with `recipes_enabled: true` (which needs a token)
Level 3 SHELL   shell_run, a free shell as the node's user: only in 'operational' mode AND with `shell_access: true` (a token, and the owner's typed ACCETTO
                written by `ainode shell --enable`), and not after `shell_access_until`
Never           no function exists for: a tty on the node, deleting data on its own, touching keys or the network setup
"""
from __future__ import annotations

from enum import IntEnum

from .config import Mode


class Level(IntEnum):
    READ = 0
    PRESET = 1
    RECIPE = 2
    SHELL = 3


def is_allowed(level: Level, mode: Mode, recipes_enabled: bool = False, shell_on: bool = False) -> bool:
    if level is Level.READ:
        return True
    if level is Level.PRESET:
        return mode is Mode.OPERATIONAL
    if level is Level.RECIPE:
        return mode is Mode.OPERATIONAL and recipes_enabled
    if level is Level.SHELL:
        return mode is Mode.OPERATIONAL and shell_on
    return False
