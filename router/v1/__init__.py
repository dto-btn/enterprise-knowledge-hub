"""Version 1 API router aggregation (mounted at /api/v1)."""
from fastapi import APIRouter

from router.v1.content_scraper import router as content_scraper_router
from router.v1.run_history import router as run_history_router
from router.v1.run_management_endpoints import router as knowledge_router
from router.v1.run_metrics import router as run_metrics_router
from router.v1.search_retrieve_endpoints import router as database_router

router = APIRouter()
router.include_router(run_history_router, prefix="/metrics", tags=["Metrics"])
router.include_router(run_metrics_router, prefix="/metrics", tags=["Metrics"])
router.include_router(knowledge_router, prefix="/knowledge", tags=["Knowledge (Indexing Operations)"])
router.include_router(database_router, prefix="/database", tags=["Database Interaction"])
router.include_router(content_scraper_router, prefix="/content-scraper", tags=["Content Scraper"])
