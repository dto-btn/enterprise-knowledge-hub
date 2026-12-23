"""
Contains the main FastAPI application for the Enterprise Knowledge Hub.
"""
import logging
import logging.config
import os
from contextlib import asynccontextmanager

import yaml
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi_crons import Crons, get_cron_router
from fastapi_crons.state.sqlalchemy import SQLAlchemyStateBackend
from sqlalchemy.ext.asyncio import create_async_engine

from repository.database import close_database, initialize_database
from repository.migration.initial_baseline import run_init_migration
from repository.database import db
from router.frontend.frontend import router as frontend_router
from router.v1 import router as v1_router

from services.content_scraper.base_cronjob import main as kb_scraper_main

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

if(log_config := os.getenv("LOGGING_CONFIG_FILE")):
    with open(log_config, encoding="UTF-8") as f:
        logging.config.dictConfig(yaml.safe_load(f))

logger = logging.getLogger(__name__)

cron_engine = create_async_engine(
    f"postgresql+psycopg://{os.getenv('POSTGRES_USER')}:{os.getenv('POSTGRES_PASSWORD')}@{os.getenv('POSTGRES_HOST',
     'localhost')}:{os.getenv('POSTGRES_PORT', '5432')}/{os.getenv('POSTGRES_DB')}"
    ) # can this be done with existing connection.  fix up this f-string

@asynccontextmanager
async def lifespan(_app: FastAPI):
    """fastapi lifecycle hook"""
    initialize_database()
    run_init_migration(db)
    yield
    close_database()


app = FastAPI(lifespan=lifespan)
crons = Crons(app, state_backend=SQLAlchemyStateBackend(cron_engine)) #cvan this be done with existing pg connection

app.include_router(get_cron_router(), prefix="/crons", tags=["internal"])
app.include_router(v1_router, prefix="/api/v1")
app.include_router(frontend_router, prefix="/frontend", tags=["Frontend"])

#factor our cron.  remove scheduling from application.  move to pipelines.

# Cronjob to check for new wiki dumps every set amount of time (in ENV file), currently defaulted to once a month:
## wrap with condition
# env var to disable/enable.  default to enable.
def run_knowledge_base_scraper(): #change this to service that can be called.  decouple cron and the call to job itself
    """Cronjob that runs the knowledge base scraper to update new knowledge base dumps/files"""
    kb_scraper_main()

if os.getenv("CRON_WIKIPEDIA_RUN", "true").lower() in ("1", "true", "yes"):
    crons.cron(
        os.getenv("CRON_WIKIPEDIA_SCRAPE", "* * 1 * *"), #this is wrong i think?  0 0 1 * * should be the right oen
        name="run_knowledge_base_scraper",
    )(run_knowledge_base_scraper)

@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "Healthy"}

@app.get("/logging-info")
def logging_info():
    """Logging info endpoint."""
    def info(name: str) -> dict:
        log = logging.getLogger(name)
        return {
            "level": logging.getLevelName(log.level),
            "effective_level": logging.getLevelName(log.getEffectiveLevel()),
        }
    return {
        "root": logging.getLevelName(logging.root.manager.root.level),
        "router.v1": info("router.v1"),
        "router.v1.run_management_endpoints": info("router.v1.run_management_endpoints"),
        "router.v1.search_retrieve_endpoints": info("router.v1.search_retrieve_endpoints"),
        "provider": info("provider"),
        "services": info("services"),
    }
