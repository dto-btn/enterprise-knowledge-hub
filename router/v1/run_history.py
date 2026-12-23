"""Run history API endpoints."""
# TODO AR:combine this with run_metrics.py
import logging

from fastapi import APIRouter

from router.models import RunHistoryResponse
from services.database.run_history_service import RunHistoryService

router = APIRouter()
logger = logging.getLogger(__name__)
run_history_service = RunHistoryService(logger)


@router.get("/run-history", response_model=list[RunHistoryResponse])
def list_run_history():
    """Return all run history rows."""
    return run_history_service.run_history_table_rows()
