import logging
import sys
import json
from datetime import datetime
from typing import Optional

# ANSI color codes
COLOR_MAP = {
    'DEBUG': '\033[96m',      # Cyan
    'INFO': '\033[94m',       # Blue
    'WARNING': '\033[93m',    # Yellow
    'ERROR': '\033[91m',      # Red
    'CRITICAL': '\033[95m',   # Purple
}
RESET_COLOR = '\033[0m'


class CustomFormatter(logging.Formatter):
    def __init__(self, use_colors=True):
        super().__init__()
        self.use_colors = use_colors

    def format(self, record):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        levelname = record.levelname.upper()
        log_name = record.name
        message = record.getMessage()

        color = COLOR_MAP.get(record.levelname, '') if self.use_colors else ''
        reset = RESET_COLOR if self.use_colors else ''

        formatted = (
            f"{color}[{timestamp}] | {log_name:<8} | {levelname:<8} | {message}{reset}"
        )
        return formatted


class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_record = {
            "timestamp": datetime.now().isoformat(),
            "logger": record.name,
            "level": record.levelname,
            "message": record.getMessage()
        }
        return json.dumps(log_record)


def create_logger(
    name: str,
    level: int = logging.DEBUG,
    use_colors: bool = True,
    log_to_file: bool = False,
    file_path: Optional[str] = None,
    use_json: bool = False
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        # Console Handler
        stream_handler = logging.StreamHandler(sys.stdout)
        formatter = JSONFormatter() if use_json else CustomFormatter(use_colors=use_colors)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

        # Optional File Handler
        if log_to_file:
            if not file_path:
                file_path = f"{name.lower()}.log"
            file_handler = logging.FileHandler(file_path)
            file_formatter = JSONFormatter() if use_json else logging.Formatter(
                "[%(asctime)s] - %(name)s - %(levelname)s\n%(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )
            file_handler.setFormatter(file_formatter)
            logger.addHandler(file_handler)

        logger.propagate = False

    return logger