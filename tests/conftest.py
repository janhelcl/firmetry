"""Small CPU fixtures run on one thread."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
