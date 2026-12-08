"""Minimal consistent logging configuration."""
import logging

def configure_logging() -> None:
    """Configure concise console logging without record contents."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
