from pathlib import Path
import subprocess
import sys

from policy_switching.contracts import ROOT


def test_actual_motor_controller_in_isolated_workspace_source_process():
    subprocess.run([sys.executable, "-m", "pytest", str(Path(__file__).with_name("actual_motor_response_checks.py")),
                    "-q"], cwd=ROOT, check=True)
