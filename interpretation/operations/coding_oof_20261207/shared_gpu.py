import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from run_folds import JOB,ROOT,save


def pause_point():
    parent=os.environ.get('HG_GPU_PARENT_PID')
    if parent and os.getppid()!=int(parent):raise SystemExit(0)
    token=JOB/f'gpu_pause_{os.getpid()}'
    if not token.is_file():return
    import torch
    torch.cuda.synchronize()
    ack=token.with_suffix('.ack')
    ack.touch()
    while token.exists():
        if parent and os.getppid()!=int(parent):raise SystemExit(0)
        time.sleep(.15)
    ack.unlink(missing_ok=True)
