"""Local FastAPI application. No calls to the customer or exchange."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from psycopg import Error as PsycopgError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import RequestResponseEndpoint

from continuous_data import LABEL_VERSION
from mock_receiver import FEATURE_SCHEMA_VERSION, OUTPUT_CONTRACT, utc_ms
from prepare import ROOT
from stack import analytics as ui
from stack import metrics as met
from stack.db import Record, connect, migrate
from stack.runtime import Runtime


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        met.configure()
        db = connect()
        try:
            migrate(db)
            mode = os.getenv('MS_MODE', 'minimal')
            if mode not in ('minimal', 'demo', 'full', 'testing'):
                raise ValueError('invalid_mode')
            path = os.getenv('MS_TAPE')
            app.state.runtime = Runtime(db, mode, Path(path) if path else None)
            met.log.info('ready', mode=mode, model=app.state.runtime.engine.version)
            yield
        finally:
            db.dispose()

    app = FastAPI(title='MarketScreener', version='3.2.0', lifespan=lifespan, docs_url=None, redoc_url=None)

    def runtime() -> Runtime:
        return app.state.runtime

    @app.middleware('http')
    async def monitor(req: Request, call_next: RequestResponseEndpoint) -> Response:
        start = perf_counter()
        response = await call_next(req)
        path = getattr(req.scope.get('route'), 'path', 'static')
        method = req.method if req.method in ('POST', 'GET', 'HEAD') else 'other'
        met.requests.labels(path, method, str(response.status_code)).inc()
        met.duration.labels(path).observe(perf_counter() - start)
        if method == 'POST':
            met.log.info(
                'request',
                route=path,
                status=response.status_code,
                ms=round(1000 * (perf_counter() - start), 1),
            )
        response.headers['Cache-Control'] = 'no-store'
        return response

    @app.exception_handler(PsycopgError)
    @app.exception_handler(SQLAlchemyError)
    async def db_failure(req: Request, ex: SQLAlchemyError | PsycopgError) -> Response:
        met.log.error('db_unavailable', kind=type(ex).__name__)
        return Response(
            '{"status":"ERROR","reason":"database_unavailable"}', 503, media_type='application/json'
        )

    @app.get('/health')
    def health() -> Record:
        return {'status': 'OK'}

    @app.get('/ready')
    def ready() -> Record:
        rt = runtime()
        with rt.db.connect() as c:
            c.execute(text('SELECT 1 FROM model_versions LIMIT 1')).one()
        return {
            'status': 'READY',
            'service_version': app.version,
            'profile': rt.profile,
            'model_version': rt.engine.version,
            'turn_policy': rt.engine.spec,
            'turn_cut': rt.engine.turn.policy['cut'],
            'decision_model_version': rt.engine.decision.version,
            'decision_threshold': rt.engine.decision.threshold,
            'max_delay_ms': rt.delay,
            'label_version': LABEL_VERSION,
            'feature_schema_version': FEATURE_SCHEMA_VERSION,
            'output_contract': OUTPUT_CONTRACT,
        }

    @app.get('/metrics')
    def metrics() -> Response:
        return Response(generate_latest(), headers={'Content-Type': CONTENT_TYPE_LATEST})

    @app.post('/predict')
    async def predict(request: Request) -> list[Record]:
        if request.headers.get('content-type', '').split(';')[0].strip().lower() != 'application/json':
            raise HTTPException(415, 'expected_json')
        body = bytearray()
        async for part in request.stream():
            if len(body) + len(part) > 8 * 1024**2:
                raise HTTPException(413, 'too_large')
            body.extend(part)
        now = utc_ms()
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            raise HTTPException(400, 'invalid_json') from None
        if not isinstance(data, dict) or not isinstance(data.get('items'), list):
            raise HTTPException(422, 'invalid_envelope')
        if len(data['items']) > 1024:
            raise HTTPException(413, 'too_many_windows')
        try:
            return await run_in_threadpool(runtime().receive, data, now)
        except ValueError as ex:
            if str(ex) in ('invalid_time', 'invalid_envelope'):
                raise HTTPException(422, str(ex)) from None
            raise HTTPException(503, 'invalid_design') from None

    @app.get('/api/meta')
    def meta(mode: ui.Mode | None = None) -> Record:
        return ui.meta(runtime(), mode)

    @app.get('/api/series')
    def series(
        symbol: str = Query(min_length=1, max_length=100),
        version: str = Query(min_length=1, max_length=100),
        limit: int = Query(600, ge=1, le=3000),
        end: int | None = Query(None, ge=0, le=253402300799999),
        mode: ui.Mode | None = None,
        run: str | None = Query(None, min_length=1, max_length=40),
    ) -> Record:
        return ui.series(runtime(), mode, symbol, version, limit, end, run)

    @app.get('/api/detail')
    def detail(
        symbol: str = Query(min_length=1, max_length=100),
        ts: int = Query(ge=0, le=253402300799999),
        version: str = Query(min_length=1, max_length=100),
        mode: ui.Mode | None = None,
        run: str | None = Query(None, min_length=1, max_length=40),
    ) -> Record:
        return ui.detail(runtime(), mode, ui.Selection(symbol=symbol, ts=ts, version=version), run)

    @app.post('/api/review')
    def review(data: ui.Review, mode: ui.Mode | None = None) -> Record:
        return ui.review(runtime(), mode, data)

    @app.post('/api/replay')
    def control(data: ui.Control) -> Record:
        try:
            runtime().control(data.action, data.speed)
        except ValueError:
            raise HTTPException(422, 'invalid_replay_action') from None
        return ui.meta(runtime())

    @app.post('/internal/tick')
    def tick() -> Record:
        if not runtime().demo:
            raise HTTPException(404)
        runtime().control('tick')
        return {'ok': True}

    assets = ROOT / 'frontend/dist'
    if assets.is_dir():
        app.mount('/', StaticFiles(directory=assets, html=True), name='frontend')
    return app


app = create_app()
