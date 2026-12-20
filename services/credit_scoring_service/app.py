"""资产 A FastAPI 服务入口（单例加载模型与 SHAP，提供打分与监控端点）。"""


from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from contracts.credit_features import VALID_FEATURES
from contracts.scoring import ScoreRequest, ScoreResponse, ScoringHealthResponse
from services.credit_scoring_service.model_registry import CreditScoringEngine

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"


def create_app(engine: CreditScoringEngine | None = None) -> FastAPI:
    """
    工厂函数模式：
    - 生产启动: lifesan 自动从 SCORING_ARTIFACTS_DIR 加载经 SHA-256 校验的 LightGBM 模型
    - 单元/集成测试: 允许直接注入测试训练出的真实 LightGBM Engine，避免污染生产目录
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if engine is not None:
            app.state.engine = engine
        else:
            artifacts_dir = Path(
                os.getenv("SCORING_ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR))
            )
            try:
                app.state.engine = CreditScoringEngine.from_artifacts_dir(artifacts_dir)
            except FileNotFoundError:
                # 未运行 train_lgbm.py 时允许启动探针，打分接口返回 503
                app.state.engine = None
        yield

    app = FastAPI(
        title="FinRisk Credit Scoring Service (Asset A)",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=ScoringHealthResponse)
    async def health(request: Request) -> ScoringHealthResponse:
        loaded_engine: CreditScoringEngine | None = getattr(
            request.app.state, "engine", None
        )
        return ScoringHealthResponse(
            status="ok" if loaded_engine is not None else "degraded",
            model_loaded=loaded_engine is not None,
            model_version=loaded_engine.metadata.model_version
            if loaded_engine
            else None,
            feature_count=len(VALID_FEATURES),
        )

    @app.post("/v1/score", response_model=ScoreResponse)
    async def score_credit(payload: ScoreRequest, request: Request) -> ScoreResponse:
        loaded_engine: CreditScoringEngine | None = getattr(
            request.app.state, "engine", None
        )
        if loaded_engine is None:
            raise HTTPException(
                status_code=503,
                detail="信用违约打分模型尚未加载，请先只想 train_lgbm.py 生成模型产物",
            )
        return loaded_engine.score(payload)

    return app


app = create_app()
