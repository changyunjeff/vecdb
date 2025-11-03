from __future__ import annotations

import os

import uvicorn


def main() -> None:
    host = os.getenv("HOST", "127.0.0.1")
    port_str = os.getenv("PORT", "8000")
    reload_flag = os.getenv("RELOAD", "0").lower() in {"1", "true", "yes", "y"}
    workers_str = os.getenv("WORKERS", "1")

    try:
        port = int(port_str)
    except ValueError:
        port = 8000

    try:
        workers = int(workers_str)
    except ValueError:
        workers = 1

    # Note: using module:attr import path avoids importing app before uvicorn config is applied
    uvicorn.run(
        "service.http_app:app",
        host=host,
        port=port,
        reload=reload_flag,
        workers=workers,
        factory=False,
    )


if __name__ == "__main__":
    main()


