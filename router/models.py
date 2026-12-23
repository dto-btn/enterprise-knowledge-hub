"""Pydantic response models for the public API and knowledge query API."""
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class RunHistoryResponse(BaseModel):
    """A single row from run_history."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    run_id: int | None
    service_name: str
    status: str
    metadata: Any | None
    timestamp: datetime


class RunMetricResponse(BaseModel):
    """A single row from run_metrics."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    run_history_id: int
    metadata: Any | None
    timestamp: datetime


class SearchResult(BaseModel):
    """A single chunk returned by a semantic search."""
    name: str
    content: str
    chunk_index: int
    similarity: float
    id: int | None = None
    source: str | None = None
    language: str | None = None
    url: str | None = None


class SearchResponse(BaseModel):
    """Full response envelope for a semantic search request."""
    query: str
    source: str
    model: str
    total: int
    results: list[SearchResult]
