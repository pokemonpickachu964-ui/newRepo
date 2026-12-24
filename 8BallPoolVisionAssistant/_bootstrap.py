"""Path bootstrap for the 8 Ball Pool Vision Assistant Python packages.

Importing this module guarantees that the application root is on ``sys.path``
so that the top-level packages ``PhysicsEngine``, ``TrajectoryEngine`` and
``VisionEngine`` can be imported by absolute name from anywhere (tests, the
Python vision service, and CLI scripts).
"""

from __future__ import annotations
import os
import sys

APP_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)
