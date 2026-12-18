"""SolarShield FastAPI Backend — Thermal & EL PV Inspection REST API."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import csv
import json
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from .database import IS_SQLITE, InspectionRecord, get_db, init_db
from .genai_service import GenAIError, PROVIDER_PRESETS, generate_note_with_byok
from .schemas import (
    GenerateNoteRequest,
    InspectionDetailResponse,
    InspectionSummaryResponse,
    InspectorReviewRequest,
    SampleItemResponse,
)
from .services import (
    REPO_ROOT,
    encode_preview_png_base64,
    get_el_predictor,
    get_thermal_predictor,
    get_thermal_sample_bytes,
    is_el_ready,
    is_thermal_ready,
    list_thermal_samples,
    load_predictors,
    load_thermal_benchmarks,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    load_predictors()
    yield


app = FastAPI(
    title="SolarShield AI Inspection API",
    version="1.0.0",
    description="Calibrated Thermal & Electroluminescence (EL) PV inspection platform API.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _record_to_detail(rec: InspectionRecord) -> InspectionDetailResponse:
    return InspectionDetailResponse(
        id=rec.id,
        created_at=rec.created_at,
        inspection_mode=rec.inspection_mode,
        filename=rec.filename,
        deployment_mode=rec.deployment_mode,
        models_used=json.loads(rec.models_used_json or "[]"),
        predicted_class_id=rec.predicted_class_id,
        predicted_class=rec.predicted_class,
        calibrated_confidence=rec.calibrated_confidence,
        severity=rec.severity,
        calibrated_probabilities=json.loads(rec.probabilities_json or "{}"),
        entropy_ratio=rec.entropy_ratio,
        ensemble_disagreement=rec.ensemble_disagreement,
        review_flag=rec.review_flag,
        review_reasons=json.loads(rec.review_reasons_json or "[]"),
        input_warnings=json.loads(rec.input_warnings_json or "[]"),
        image_metadata=json.loads(rec.image_metadata_json or "{}"),
        xai_method=rec.xai_method,
        xai_model=rec.xai_model,
        focus_regions=json.loads(rec.focus_regions_json or "[]"),
        original_image_base64=rec.original_image_base64,
        attention_map_base64=rec.attention_map_base64,
        comparison_panel_base64=rec.comparison_panel_base64,
        ai_inspection_note=json.loads(rec.ai_note_json or "{}"),
        inference_ms=rec.inference_ms,
        inspector_status=rec.inspector_status,
        inspector_name=rec.inspector_name,
        inspector_notes=rec.inspector_notes,
        reviewed_at=rec.reviewed_at,
    )


def _persist_prediction(
    db: Session,
    mode: str,
    filename: str,
    raw_bytes: bytes,
    pred: dict[str, Any],
) -> InspectionRecord:
    ai_note = pred.get("ai_inspection_note", {})
    severity = ai_note.get("severity")
    if not severity:
        severity = "normal" if int(pred.get("predicted_class_id", 0)) == 0 else "medium"

    rec = InspectionRecord(
        inspection_mode=mode,
        filename=filename or "uploaded_image",
        deployment_mode=pred.get("deployment_mode", "single_model"),
        models_used_json=json.dumps(pred.get("models_used", [])),
        predicted_class_id=int(pred.get("predicted_class_id", 0)),
        predicted_class=str(pred.get("predicted_class", "Unknown")),
        calibrated_confidence=float(pred.get("calibrated_confidence", 0.0)),
        severity=str(severity),
        entropy_ratio=float(pred.get("entropy_ratio", 0.0)),
        ensemble_disagreement=float(pred.get("ensemble_disagreement", 0.0)),
        review_flag=bool(pred.get("review_flag", False)),
        review_reasons_json=json.dumps(pred.get("review_reasons", [])),
        input_warnings_json=json.dumps(pred.get("input_warnings", [])),
        probabilities_json=json.dumps(pred.get("calibrated_probabilities", {})),
        image_metadata_json=json.dumps(pred.get("image_metadata", {})),
        xai_method=pred.get("xai_method"),
        xai_model=pred.get("xai_model"),
        focus_regions_json=json.dumps(pred.get("focus_regions", [])),
        original_image_base64=encode_preview_png_base64(raw_bytes),
        attention_map_base64=pred.get("attention_map_base64"),
        comparison_panel_base64=pred.get("comparison_panel_base64"),
        ai_note_json=json.dumps(ai_note),
        inference_ms=float(pred.get("inference_ms", 0.0)),
        inspector_status="pending",
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "thermal_model_ready": is_thermal_ready(),
        "el_model_ready": is_el_ready(),
        "database_engine": "sqlite" if IS_SQLITE else "postgresql",
    }


@app.post("/api/v1/inspect/thermal", response_model=InspectionDetailResponse)
async def inspect_thermal(
    file: UploadFile = File(...),
    include_xai: bool = Query(default=True),
    db: Session = Depends(get_db),
):
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{file.content_type}'. Upload a JPEG, PNG, BMP, or TIFF thermal image.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        predictor = get_thermal_predictor()
    except RuntimeError as err:
        raise HTTPException(status_code=503, detail=str(err)) from err

    try:
        prediction = predictor.predict(raw_bytes, include_xai=include_xai)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err

    rec = _persist_prediction(
        db=db,
        mode="thermal",
        filename=file.filename or "thermal_upload.jpg",
        raw_bytes=raw_bytes,
        pred=prediction,
    )
    return _record_to_detail(rec)


@app.post("/api/v1/inspect/el", response_model=InspectionDetailResponse)
async def inspect_el(
    file: UploadFile = File(...),
    include_xai: bool = Query(default=True),
    db: Session = Depends(get_db),
):
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{file.content_type}'. Upload a grayscale EL cell image.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        predictor = get_el_predictor()
    except RuntimeError as err:
        raise HTTPException(status_code=503, detail=str(err)) from err

    try:
        prediction = predictor.predict(raw_bytes, include_xai=include_xai)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err

    rec = _persist_prediction(
        db=db,
        mode="el",
        filename=file.filename or "el_upload.png",
        raw_bytes=raw_bytes,
        pred=prediction,
    )
    return _record_to_detail(rec)


@app.get("/api/v1/samples/el/{sample_id}/image")
def get_el_sample_image(sample_id: str):
    if sample_id not in {"0421", "1566"}:
        raise HTTPException(status_code=404, detail="Unknown EL sample.")
    image = REPO_ROOT / "elpv-dataset/src/elpv_dataset/data/images" / f"cell{sample_id}.png"
    if not image.is_file():
        raise HTTPException(status_code=404, detail="EL sample unavailable locally.")
    return Response(content=image.read_bytes(), media_type="image/png")


@app.get("/api/v1/samples/thermal", response_model=list[SampleItemResponse])
def get_samples() -> list[dict[str, str]]:
    return list_thermal_samples()


@app.post("/api/v1/samples/thermal/{sample_id}/inspect", response_model=InspectionDetailResponse)
def inspect_thermal_sample(
    sample_id: str,
    include_xai: bool = Query(default=True),
    db: Session = Depends(get_db),
):
    try:
        raw_bytes, fname, _media = get_thermal_sample_bytes(sample_id)
    except KeyError as err:
        raise HTTPException(status_code=404, detail=str(err)) from err
    except FileNotFoundError as err:
        raise HTTPException(status_code=404, detail=str(err)) from err

    try:
        predictor = get_thermal_predictor()
    except RuntimeError as err:
        raise HTTPException(status_code=503, detail=str(err)) from err

    try:
        prediction = predictor.predict(raw_bytes, include_xai=include_xai)
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err)) from err

    rec = _persist_prediction(
        db=db,
        mode="thermal",
        filename=fname,
        raw_bytes=raw_bytes,
        pred=prediction,
    )
    return _record_to_detail(rec)


@app.get("/api/v1/samples/thermal/{sample_id}/image")
def get_sample_image(sample_id: str):
    try:
        raw_bytes, _fname, media = get_thermal_sample_bytes(sample_id)
    except (KeyError, FileNotFoundError) as err:
        raise HTTPException(status_code=404, detail=str(err)) from err
    return Response(content=raw_bytes, media_type=media)


@app.get("/api/v1/inspections/summary")
def inspection_summary(db: Session = Depends(get_db)):
    counts = db.query(InspectionRecord.inspection_mode, func.count(InspectionRecord.id)).group_by(
        InspectionRecord.inspection_mode
    ).all()
    return dict(counts)


@app.get("/api/v1/inspections", response_model=list[InspectionSummaryResponse])
def list_inspections(
    mode: str | None = Query(default=None),
    status: str | None = Query(default=None),
    flagged_only: bool = Query(default=False),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    q = db.query(InspectionRecord)
    if mode in ("thermal", "el"):
        q = q.filter(InspectionRecord.inspection_mode == mode)
    if status in ("pending", "approved", "needs_onsite", "rejected"):
        q = q.filter(InspectionRecord.inspector_status == status)
    if flagged_only:
        q = q.filter(InspectionRecord.review_flag.is_(True))
    rows = q.order_by(desc(InspectionRecord.created_at)).limit(limit).all()
    return [
        InspectionSummaryResponse(
            id=r.id,
            created_at=r.created_at,
            inspection_mode=r.inspection_mode,
            filename=r.filename,
            predicted_class=r.predicted_class,
            calibrated_confidence=r.calibrated_confidence,
            severity=r.severity,
            review_flag=r.review_flag,
            inspector_status=r.inspector_status,
            inspector_name=r.inspector_name,
            inference_ms=r.inference_ms,
        )
        for r in rows
    ]


@app.get("/api/v1/inspections/{inspection_id}", response_model=InspectionDetailResponse)
def get_inspection(inspection_id: int, db: Session = Depends(get_db)):
    rec = db.query(InspectionRecord).filter(InspectionRecord.id == inspection_id).first()
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Inspection #{inspection_id} not found.")
    return _record_to_detail(rec)


@app.patch("/api/v1/inspections/{inspection_id}/review", response_model=InspectionDetailResponse)
def review_inspection(
    inspection_id: int,
    payload: InspectorReviewRequest,
    db: Session = Depends(get_db),
):
    rec = db.query(InspectionRecord).filter(InspectionRecord.id == inspection_id).first()
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Inspection #{inspection_id} not found.")
    rec.inspector_status = payload.inspector_status
    rec.inspector_name = payload.inspector_name.strip()
    rec.inspector_notes = payload.inspector_notes.strip()
    rec.reviewed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(rec)
    return _record_to_detail(rec)


@app.get("/api/v1/genai/providers")
def list_genai_providers() -> dict[str, dict[str, str]]:
    return PROVIDER_PRESETS


@app.post("/api/v1/inspections/{inspection_id}/generate-note", response_model=InspectionDetailResponse)
def generate_inspection_note_endpoint(
    inspection_id: int,
    payload: GenerateNoteRequest,
    db: Session = Depends(get_db),
):
    rec = db.query(InspectionRecord).filter(InspectionRecord.id == inspection_id).first()
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Inspection #{inspection_id} not found.")

    detail_dict = _record_to_detail(rec).model_dump()
    try:
        note = generate_note_with_byok(
            validated_model_output=detail_dict,
            provider=payload.provider,
            api_key=payload.api_key,
            model=payload.model,
            custom_base_url=payload.custom_base_url,
        )
    except GenAIError as err:
        raise HTTPException(status_code=502, detail=str(err)) from err

    rec.ai_note_json = json.dumps(note)
    db.commit()
    db.refresh(rec)
    return _record_to_detail(rec)


@app.get("/api/v1/benchmarks/el")
def get_el_benchmarks():
    report = REPO_ROOT / "el/testing/EL_Final/final_evaluation.json"
    if not report.is_file():
        raise HTTPException(status_code=404, detail="EL evaluation report unavailable.")
    payload = json.loads(report.read_text(encoding="utf-8"))
    comparison = REPO_ROOT / "el/models/model5/artifacts/cv_comparison.csv"
    if comparison.is_file():
        with comparison.open(encoding="utf-8", newline="") as rows:
            payload["development_comparison"] = list(csv.DictReader(rows))
    return payload


@app.get("/api/v1/benchmarks/thermal")
def get_thermal_benchmarks() -> dict[str, Any]:
    return load_thermal_benchmarks()
