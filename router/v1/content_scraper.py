"""Endpoints to trigger the knowledge base content scraper (checks for new wiki dumps)."""
import logging

from fastapi import APIRouter, BackgroundTasks

from router.run_state import RunState
from services.content_scraper.base_cronjob import main as kb_scraper_main

logger = logging.getLogger(__name__)
router = APIRouter()

_state = RunState()


def _run_scraper() -> None:
    try:
        kb_scraper_main()
    except Exception:  # pylint: disable=broad-exception-caught
        logger.exception("Content scraper run failed")
    finally:
        _state.stop()


@router.post("/run")
def run_content_scraper(background_tasks: BackgroundTasks):
    """Start the content scraper in the background, unless a run is already in progress."""
    if not _state.try_start():
        return {"message": "Content scraper run already in progress."}
    background_tasks.add_task(_run_scraper)
    return {"message": "Content scraper run started."}


@router.get("/state")
def content_scraper_state():
    """Return whether the content scraper is currently running."""
    return {"is_running": _state.is_running()}
