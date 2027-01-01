# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import upgrade

def test_upgrade_module():
    assert callable(upgrade.run_seed)
