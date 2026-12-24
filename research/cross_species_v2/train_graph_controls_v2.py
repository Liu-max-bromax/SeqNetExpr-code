#!/usr/bin/env python3
import train_strict_baselines as training
from strict_fusion_patch import apply_patch

apply_patch(training)

import train_graph_controls as controls

if __name__ == "__main__":
    controls.main()
