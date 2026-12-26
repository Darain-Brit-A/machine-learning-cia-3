"""Start the API and the dashboard together. Ctrl+C stops both.

    python STARTUP.py              # trains first if there is no saved model
    python STARTUP.py --retrain
"""

import argparse
import os
import subprocess
import sys
import time

from heart import config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--dashboard-port", type=int, default=8501)
    args = parser.parse_args()

    if args.retrain or not config.MODEL_FILE.exists():
        if not config.DATASET.exists():
            subprocess.run([sys.executable, "-m", "heart.data"], cwd=config.ROOT, check=True)
        subprocess.run([sys.executable, "-m", "heart.train"], cwd=config.ROOT, check=True)

    environment = {**os.environ, "API_URL": f"http://localhost:{args.api_port}"}
    commands = [
        ["uvicorn", "server.main:app", "--port", str(args.api_port)],
        ["streamlit", "run", "dashboard/app.py", "--server.port", str(args.dashboard_port)],
    ]
    processes = [
        subprocess.Popen([sys.executable, "-m", *command], cwd=config.ROOT, env=environment)
        for command in commands
    ]
    try:
        while all(process.poll() is None for process in processes):
            time.sleep(1)
        return 1  # one of them exited on its own
    except KeyboardInterrupt:
        return 0
    finally:
        for process in processes:
            process.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
