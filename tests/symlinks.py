"""One helper for tests that need a symbolic link: Windows without the privilege cannot create one (WinError 1314)."""
import os

import pytest


def make_symlink(link, target):
    """Create link -> target, or skip the test when this machine does not allow symbolic links."""
    try:
        os.symlink(target, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks need a privilege on this machine")
