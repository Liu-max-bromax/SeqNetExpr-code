"""Run the original research extract command via the task registry."""
import sys
from .reproduce import main

if __name__ == "__main__":
    main(["extract", *sys.argv[1:]])
