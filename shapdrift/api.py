"""FastAPI service around an ExplanationMonitor."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .monitor import ExplanationMonitor
from .store import ReportStore

DASHBOARD = (Path(__file__).parent / "static" / "dashboard.html").read_text(encoding="utf-8")


class CheckRequest(BaseModel):
    rows: Optional[List[List[float]]] = Field(None, description="Batch as a list of rows, columns in feature order")
    records: Optional[List[Dict[str, float]]] = Field(None, description="Batch as a list of {feature: value} objects")
    source: Optional[str] = Field(None, description="Free-text label, e.g. a device or region")


def create_app(monitor: ExplanationMonitor, store: Optional[ReportStore] = None, title: str = "SHAP drift monitor") -> FastAPI:
    store = store or ReportStore()
    app = FastAPI(title=title, description="Label-free monitoring of model explanations.")
    app.state.monitor, app.state.store = monitor, store

    def to_matrix(req: CheckRequest) -> np.ndarray:
        names = monitor.feature_names
        if req.rows is not None:
            return np.asarray(req.rows, dtype=float)
        if req.records is not None:
            missing = sorted({n for r in req.records for n in names if n not in r})
            if missing:
                raise HTTPException(422, f"records are missing features: {missing[:5]}")
            return np.array([[r[n] for n in names] for r in req.records], dtype=float)
        raise HTTPException(422, "send either rows or records")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard():
        return DASHBOARD

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/info")
    def info():
        return {
            "features": monitor.feature_names,
            "baseline_rows": int(len(monitor.baseline_X)),
            "calibration_rows": int(len(monitor.pool_X)),
            "alpha": monitor.alpha,
            "top_k": monitor.top_k,
        }

    @app.post("/api/check")
    def check(req: CheckRequest):
        try:
            report = monitor.check(to_matrix(req)).to_dict()
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        report["id"] = store.add(report, req.source)
        report["source"] = req.source
        return report

    @app.get("/api/history")
    def history(limit: int = Query(50, ge=1, le=500)):
        return store.recent(limit)

    return app
