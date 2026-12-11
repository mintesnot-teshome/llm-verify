"""Reference file API handlers — export a trusted run, compare a suspect against it."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from llm_verify.database import get_session
from llm_verify.schemas.reference import (
    Reference,
    ReferenceComparison,
    ReferenceComparisonRequest,
    ReferenceExportRequest,
)
from llm_verify.services.reference import ReferenceFileError, ReferenceService

router = APIRouter(prefix="/references", tags=["references"])


@router.post("/export", response_model=Reference)
async def export_reference(
    request: ReferenceExportRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> Reference:
    """Turn one trusted model's stored results into a reference file.

    Save the response body as a JSON file. It holds the prompts, answers and
    measurements, and no API key, base URL or run ID.
    """
    service = ReferenceService(session)
    try:
        return await service.export(request.run_ids, request.model_name, request.source)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ReferenceFileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/compare", response_model=ReferenceComparison)
async def compare_with_reference(
    request: ReferenceComparisonRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
) -> ReferenceComparison:
    """Compare a suspect model's stored results against a reference file.

    Works like ``/results/compare``, with the trusted side supplied in the
    request instead of read from a stored run.
    """
    service = ReferenceService(session)
    try:
        return await service.compare(
            request.reference,
            request.suspect_run_ids,
            request.suspect_model_name,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ReferenceFileError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
