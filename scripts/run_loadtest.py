"""Guard the standalone Make target before connecting to an explicit load-test host."""

import os
from importlib.util import find_spec
from pathlib import Path


def main() -> None:
    if find_spec("locust") is None:
        print("Skipping loadtest: locust is not installed in the active Python environment.")
        return
    if not os.environ.get("LOADTEST_HOST", "").strip():
        print("Skipping loadtest: set LOADTEST_HOST to the target base URL.")
        return

    from aiinfra_e2e.config import LoadTestConfig, load_yaml
    from aiinfra_e2e.loadtest import run_loadtest

    config = load_yaml(os.environ["LOADTEST_CONFIG"], LoadTestConfig)
    artifacts = run_loadtest(
        config, locustfile=Path(__file__).with_name("loadtest_locust.py"), overrides=os.environ
    )
    print(f"Loadtest reports: {artifacts.html_report_path}, {artifacts.json_report_path}")


if __name__ == "__main__":
    main()
