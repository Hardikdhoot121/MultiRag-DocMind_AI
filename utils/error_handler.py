import functools
import logging
from logging.handlers import RotatingFileHandler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        RotatingFileHandler(
            "docmind.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        ),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("DocMind")


class DocMindError(Exception):
    pass


class FileProcessingError(DocMindError):
    pass


class EmbeddingError(DocMindError):
    pass


class VectorStoreError(DocMindError):
    pass


def handle_errors(fallback=None, reraise=False):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except DocMindError as e:
                logger.error(f"{func.__name__}() raised {type(e).__name__}: {e}")
                raise
            except Exception as e:
                logger.exception(f"{func.__name__}() failed: {type(e).__name__}: {e}")
                if reraise:
                    raise DocMindError(f"{func.__name__} failed: {e}") from e
                return fallback
        return wrapper
    return decorator
