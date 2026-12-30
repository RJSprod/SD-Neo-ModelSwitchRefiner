"""Run by Forge before anything else of any extension, as it builds its arguments.

One thing is early enough only here: Forge names a LoRA's file it cannot read as it
first lists the LoRA folders, before an extension's scripts are loaded. See
``mc_host_console``. This extension adds no argument.
"""

import os
import sys


def preload(_parser):
    here = os.path.dirname(os.path.abspath(__file__))
    added = here not in sys.path
    if added:
        sys.path.insert(0, here)
    try:
        import mc_host_console

        mc_host_console.install()
    finally:
        if added:
            sys.path.remove(here)
