from loguru import logger
import sys
from pathlib import Path

# ================================
# Setup Logger
# ================================

LOG_DIR = Path("logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "bot.log"

# Remove default logger
logger.remove()

# Console logger (Rich-like colors)
logger.add(sys.stdout, colorize=True, format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | {message}")

# File logger
logger.add(LOG_FILE, rotation="10 MB", retention="10 days", compression="zip", format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")

# Example usage
if __name__ == "__main__":
    logger.info("Logger initialized successfully")
    logger.debug("This is a debug message")
    logger.warning("This is a warning")
