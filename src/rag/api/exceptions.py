import logging
logger = logging.getLogger(__name__)

def log_exception(request,exc):
    logger.exception(
         "Unhandled exception: %s %s",
         request.method,
         request.url.path
    )
