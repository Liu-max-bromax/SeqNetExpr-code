"""Run the original research train command via the task registry."""
import sys
from .reproduce import main

if __name__ == "__main__":
    main(["train", *sys.argv[1:]])
