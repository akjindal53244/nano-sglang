"""Entry point of ``python -m nanosgl``: the HTTP server, or a terminal chat with --shell."""

from nanosgl.server import launch_server

if __name__ == "__main__":
    launch_server()
