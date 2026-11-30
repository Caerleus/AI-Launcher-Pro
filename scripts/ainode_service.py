"""Entry point of the Windows service (see src/ainode/winservice.py). Started by the Service Control Manager with the base Python:

    <base python>\\python.exe <install folder>\\scripts\\ainode_service.py <install folder>\\config.yaml

It adds the venv's site-packages as a site directory and hands over. `--console` runs the same thing in a console, for a test.
"""
import os
import site
import sys

TARGET = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))                  # the install folder (this file is in its scripts\ subfolder)
site.addsitedir(os.path.join(TARGET, "venv", "Lib", "site-packages"))      # addsitedir reads the .pth files (pywin32 needs them); sys.path.insert does not

from ainode import winservice  # noqa: E402

if __name__ == "__main__":
    sys.exit(winservice.main(sys.argv[1:]))
