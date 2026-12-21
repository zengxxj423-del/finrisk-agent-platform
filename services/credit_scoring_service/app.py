"""资产 A FastAPI 服务入口（单例加载模型与 SHAP，提供打分与监控端点）。"""

from __future__ import annotations

import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, Response

from contracts.credit_features import VALID_FEATURES
from contracts.scoring import ScoreRequest, ScoreResponse, ScoringHealthResponse
from services.credit_scoring_service.artifact_io import resolve_artifacts_dir
from services.credit_scoring_service.model_registry import CreditScoringEngine

logger = logging.getLogger(__name__)

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_MODEL_VERSION = "v0.1.0"  # 默认加载经盲测胜出的 Champion 模型版本
TRACE_HEADER_NAME = "X-Trace-Id"  # 全链路追踪响应头字段名


def create_app(engine: CreditScoringEngine | None = None) -> FastAPI:
    """
    功能说明：以工厂函数模式创建资产 A FastAPI 应用。
    - 生产启动：lifespan 根据 SCORING_ARTIFACTS_DIR 与 SCORING_MODEL_VERSION
      自动寻址并加载经 SHA-256 验签的 LightGBM 模型；
    - 单元/集成测试：允许直接注入测试训练出的真实 Engine，避免污染生产产物目录。

    参数：
        engine (CreditScoringEngine | None): 可选的预构建推理引擎（测试注入用）。

    返回：
        FastAPI: 已挂载健康探针与实时打分路由的 ASGI 应用实例。
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if engine is not None:
            app.state.engine = engine
        else:
            base_dir = Path(
                os.getenv("SCORING_ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR))
            )
            model_version = os.getenv("SCORING_MODEL_VERSION", DEFAULT_MODEL_VERSION)
            try:
                resolved_dir = resolve_artifacts_dir(base_dir, model_version)
                app.state.engine = CreditScoringEngine.from_artifacts_dir(resolved_dir)
                logger.info(
                    "已加载信用违约模型 version=%s, dir=%s",
                    app.state.engine.metadata.model_version,
                    resolved_dir,
                )
            except FileNotFoundError as exc:
                # 未生成模型产物时允许服务启动以暴露 degraded 健康状态，打分接口返回 503
                logger.warning("模型产物未就绪，服务以降级模式启动: %s", exc)
                app.state.engine = None
            except (RuntimeError, ValueError) as exc:
                # 产物被篡改（SHA-256 失败）或特征契约漂移时必须 fail-fast 阻断上线
                logger.error("模型安全校验失败，拒绝启动服务: %s", exc)
                raise
        yield

    app = FastAPI(
        title="FinRisk Credit Scoring Service (Asset A)",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=ScoringHealthResponse)
    def health(request: Request) -> ScoringHealthResponse:
        """
        功能说明：健康检查探针，返回模型加载状态、版本号与契约锁定特征维度。

        参数：
            request (Request): FastAPI 请求对象。

        返回：
            ScoringHealthResponse: 健康状态响应契约。
        """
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
    def score_credit(
        payload: ScoreRequest,
        request: Request,
        response: Response,
    ) -> ScoreResponse:
        """
        功能说明：确定性违约概率打分与 SHAP 归因端点。
        采用同步路由函数，使 CPU 密集型 LightGBM/SHAP 推理在线程池并发执行，
        不阻塞 asyncio 事件循环。

        参数：
            payload (ScoreRequest): 强类型授信特征与追踪标识请求体。
            request (Request): FastAPI 请求对象。
            response (Response): FastAPI 响应对象（用于透传 X-Trace-Id 响应头）。

        返回：
            ScoreResponse: 违约概率、高风险标记、衍生特征与 Top-K SHAP 归因。

        异常：
            HTTPException: 模型未就绪（503）或内部推理异常（500）时抛出。
        """
        response.headers[TRACE_HEADER_NAME] = payload.trace_id
        loaded_engine: CreditScoringEngine | None = getattr(
            request.app.state, "engine", None
        )
        if loaded_engine is None:
            raise HTTPException(
                status_code=503,
                detail="信用违约打分模型尚未加载，请先执行 train_lgbm.py 生成模型产物",
            )
        try:
            return loaded_engine.score(payload)
        except Exception as exc:  # pragma: no cover - 兜底防未捕获异常泄露堆栈
            logger.exception(
                "打分推理发生未预期异常 trace_id=%s case_id=%s",
                payload.trace_id,
                payload.case_id,
            )
            raise HTTPException(
                status_code=500,
                detail="信用违约打分推理失败，请结合 X-Trace-Id 排查服务日志",
            ) from exc

    return app


app = create_app()
