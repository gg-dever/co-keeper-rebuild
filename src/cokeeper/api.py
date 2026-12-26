"""Prediction service: GET /health and POST /predict. It stores nothing and logs no payloads."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from . import __version__
from .predict import predict_rows
from .train import ARTIFACT

MAX_BATCH = 500


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    vendor_name: str = Field(default="", max_length=200)
    memo: str = Field(default="", max_length=500)
    amount: float = Field(
        allow_inf_nan=False, ge=-1e9, le=1e9, description="Money in is positive, out is negative"
    )

    @field_validator("amount")
    @classmethod
    def not_zero(cls, value: float) -> float:
        if value == 0:
            raise ValueError("amount must not be zero")
        return value

    @model_validator(mode="after")
    def has_text(self) -> Transaction:
        if not (self.vendor_name or self.memo):
            raise ValueError("vendor_name or memo is required")
        return self


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transactions: Annotated[list[Transaction], Field(min_length=1, max_length=MAX_BATCH)]


class Prediction(BaseModel):
    account: str
    confidence: float = Field(description="Calibrated estimate that `account` is correct")
    tier: Literal["green", "yellow", "red"]
    alternatives: list[str]


class PredictResponse(BaseModel):
    predictions: list[Prediction]


def create_app(artifact: Path | None = None) -> FastAPI:
    path = artifact or Path(os.environ.get("COKEEPER_MODEL_PATH", ARTIFACT))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # joblib can execute code on load, so only a locally built artifact is ever opened
        app.state.bundle = joblib.load(path) if path.is_file() else None
        yield

    app = FastAPI(title="Co-Keeper (rebuild)", version=__version__, lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, error: RequestValidationError) -> JSONResponse:
        # The default handler echoes the input, which leaks data and crashes on infinite amounts.
        detail = [{k: e[k] for k in ("loc", "msg", "type")} for e in error.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    def bundle(request: Request) -> dict:
        if request.app.state.bundle is None:
            raise HTTPException(503, "Model not loaded. Run `make train` first.")
        return request.app.state.bundle

    @app.get("/health")
    def health(request: Request) -> dict:
        return {"status": "ok", **bundle(request)["info"]}

    @app.post("/predict")
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        rows = pd.DataFrame([t.model_dump() for t in body.transactions])
        return PredictResponse(predictions=predict_rows(bundle(request)["model"], rows))

    return app


app = create_app()
