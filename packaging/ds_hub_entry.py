"""Entry script for the standalone ds_hub builds, macOS and Linux.

PyInstaller needs a script with a ``__main__`` guard; ``dualstate_hub.cli``
declares only the ``main`` callable used by the console entry point.
"""

from dualstate_hub.cli import main

if __name__ == "__main__":
    main()
