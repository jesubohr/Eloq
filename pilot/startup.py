"""Include interpreter startup, imports, session creation, one edit and process exit."""

import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time


if __name__ == "__main__":
    cmd = "from pilot.runtime import polish; polish('um can you send the report by Friday', 0.5)"
    samples = []
    for _ in range(10):
        start = time.perf_counter()
        subprocess.run([sys.executable, "-c", cmd], check=True)
        samples.append(round(1000 * (time.perf_counter() - start), 2))
    report = dict(python=platform.python_version(), process_ms=samples, median_ms=statistics.median(samples))
    Path("pilot/startup.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
