"""Command line entry point."""

import argparse
import socket
import sys
from pathlib import Path

from .config import ConfigError, load_config


def _run(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="piper-teleop run", description="Start the simulation and the headset server.")
    p.add_argument("--config", help="YAML file with overrides")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one config value")
    p.add_argument("--headless", action="store_true", help="no MuJoCo window; the browser view still works")
    p.add_argument("--no-cameras", action="store_true", help="skip camera rendering and previews")
    p.add_argument("--dataset", metavar="DIR", help="record episodes to this LeRobot dataset")
    p.add_argument("--task", help="task text stored with each episode")
    p.add_argument("--run-dir", metavar="DIR", help="where to write telemetry and the session log")
    p.add_argument("--port", type=int, help="HTTP port")
    p.add_argument("--once", action="store_true", help="exit when the pose source disconnects")
    a = p.parse_args(argv)
    if a.port is not None:
        a.set.append(f"server.http_port={a.port}")
    try:
        cfg = load_config(a.config, a.set)
    except ConfigError as e:
        p.error(str(e))
    dataset = Path(a.dataset) if a.dataset else None
    if dataset and dataset.exists() and not (dataset / "meta" / "info.json").exists():
        p.error(f"{dataset} exists but is not a dataset; choose a new folder")
    for port in filter(None, (cfg.server.http_port, cfg.server.https_port)):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((cfg.server.host, port))
            except OSError as e:
                p.error(f"port {port}: {e.strerror}; use --port or --set server.https_port=N (0 turns HTTPS off)")
    from .app import App

    app = App(cfg, run_dir=a.run_dir, dataset=a.dataset, viewer=not a.headless, cameras=not a.no_cameras,
              once=a.once, task=a.task)  # fmt: skip
    run_dir = app.run()
    from .report import write_report

    write_report(run_dir)
    print(f"Report: {run_dir}/report.md")
    return 0


def main() -> int:
    commands = {
        "run": "start the simulation and the headset server",
        "replay": "send a synthetic or recorded trajectory to a running server",
        "eval": "run every test trajectory and check the results against the limits",
        "report": "rebuild the report of a run folder",
        "check": "load a recorded dataset back and verify it",
        "quality": "score each episode of a dataset, and optionally write a cleaned copy",
        "augment": "make many demos from a few, in simulation",
    }
    if len(sys.argv) < 2 or sys.argv[1] not in commands:
        print("usage: piper-teleop COMMAND [options]\n")
        print("\n".join(f"  {k:8} {v}" for k, v in commands.items()))
        return 0 if sys.argv[1:] in (["-h"], ["--help"]) else 2
    name, argv = sys.argv[1], sys.argv[2:]
    if name == "run":
        return _run(argv)
    if name == "replay":
        from .replay import main as entry
    elif name == "eval":
        from .evaluate import main as entry
    elif name == "report":
        from .report import main as entry
    elif name == "quality":
        from .quality import main as entry
    elif name == "augment":
        from .augment import main as entry
    else:
        from .dataset_check import main as entry
    return entry(argv) or 0


def entry() -> int:
    try:
        return main()
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(entry())
