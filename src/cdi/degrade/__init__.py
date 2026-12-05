"""Compatibility surface for the standalone ``clinical-degradations`` package.

FE-11 moved the engine out of this project so it can be installed and tested on
its own. The package is now the single implementation; this module re-exports
it so existing ``from cdi.degrade import ...`` imports keep working.
"""

from clinical_degradations import *  # noqa: F403
from clinical_degradations import __all__ as _package_all

__all__ = list(_package_all)
