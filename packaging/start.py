"""Where the packaged app starts."""

import multiprocessing
import sys

from scantidy.main import main

if __name__ == "__main__":
    multiprocessing.freeze_support()  # the app starts itself again to use all processor cores
    sys.exit(main())
