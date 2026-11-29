"""Entrypoint for the NEURAWATT AI Energy Intelligence Dashboard."""

from __future__ import annotations

import os

from frontend.dashboard.app import create_app

app = create_app()
server = app.server

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    app.run(host="127.0.0.1", port=port, debug=False)
