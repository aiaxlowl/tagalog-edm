import logging
import os
from .config import LOGS_DIR

def setup_logging(log_file="training.log", level=logging.INFO):
    """
    Setup logging configuration.

    Args:
        log_file (str): Name of the log file.
        level: Logging level.
    """
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_path = os.path.join(LOGS_DIR, log_file)

    logging.basicConfig(
        filename=log_path,
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Also log to console
    console = logging.StreamHandler()
    console.setLevel(level)
    formatter = logging.Formatter('%(levelname)s - %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)

    return logging.getLogger(__name__)

if __name__ == "__main__":
    logger = setup_logging()
    logger.info("Logging setup complete.")