"""Small migration runner for vihi-feed-ml.

This keeps the developer/operator UX aligned with vihi-ai-service while
continuing to use Alembic under the hood for ML-owned schema migrations.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from alembic import command
from alembic.config import Config


ROOT = Path(__file__).resolve().parents[1]


def _build_config() -> Config:
    database_url = os.getenv("DATABASE_URL", "").strip()
    if database_url:
        # app.config reads DB_URL_OVERRIDE, so bridge the common Makefile
        # operator variable into the ML service's native config shape.
        os.environ["DB_URL_OVERRIDE"] = database_url

    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "migrations"))
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["up", "down", "status", "history"])
    args = parser.parse_args()

    config = _build_config()
    if args.command == "up":
        command.upgrade(config, "head")
        return
    if args.command == "down":
        command.downgrade(config, "-1")
        return
    if args.command == "status":
        command.current(config)
        return
    command.history(config)


if __name__ == "__main__":
    main()
