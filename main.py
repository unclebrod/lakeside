"""Run the Lakeside command-line interface with configured console logging."""

from lakeside.cli import app
from lakeside.log import configure_logging

if __name__ == "__main__":
    configure_logging()
    app()
