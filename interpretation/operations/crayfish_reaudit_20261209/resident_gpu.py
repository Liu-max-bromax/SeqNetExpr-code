import fcntl
import json
import os
import subprocess
import sys
import time

from review import JOB, ROOT, status


def pause_point():
    parent = os.environ.get("HG_GPU_PARENT_PID")
    if parent and os.getppid() != int(parent):
        raise SystemExit(0)
