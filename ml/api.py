"""Authenticated research inference service. Default bind is loopback only."""
import hashlib
import hmac
import json
import os
import io
import base64
import sys
import threading
from pathlib import Path
from fastapi import FastAPI, Request, Header, HTTPException, Depends
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'research-backend'))
from imaging import load_image,preprocess
from pipeline import run_pipeline,model_status

MODEL_DIR=Path(os.environ.get('CXR_MODEL_DIR',ROOT/'research-backend/models'))
TOKEN=os.environ.get('CXR_API_TOKEN','')
LOCK=threading.Lock()
app=FastAPI(title='CXR research inference',docs_url=None,redoc_url=None)
origins=[s.strip() for s in os.environ.get('CXR_ALLOWED_ORIGINS','').split(',') if s.strip()]
if '*' in origins:raise RuntimeError('Explicit origins required; wildcard CORS is disabled.')
if origins:app.add_middleware(CORSMiddleware,allow_origins=origins,allow_methods=['GET','POST'],allow_headers=['Authorization','Content-Type'])

def authenticated(authorization:str=Header(default='')):
    if len(TOKEN)<32 or TOKEN.startswith('replace-'):raise HTTPException(503,'Server requires a research access token of at least 32 characters.')
    if not hmac.compare_digest(authorization.encode(),f'Bearer {TOKEN}'.encode()):raise HTTPException(401,'Research access token required.')

def evaluated_configuration():
    try:
        config=json.loads((MODEL_DIR/'config.json').read_text());report=json.loads((MODEL_DIR/'evaluation.json').read_text())
        if config.get('task')!='normal_abnormal' or not config.get('research_evaluated') or config.get('clinical_use'):
            raise ValueError('Research evaluation is required.')
        if config['classification_threshold']!=report['threshold']:raise ValueError('Threshold does not match evaluation.')
        for stage,digest in report['weight_sha256'].items():
            if hashlib.sha256((MODEL_DIR/f'{stage}.torchscript').read_bytes()).hexdigest()!=digest:
                raise ValueError('Weights changed after evaluation.')
        if set(report['weight_sha256'])!={'yolov5','faster_rcnn','classifier'}:raise ValueError('Incomplete evaluation.')
        return config
    except (OSError,ValueError,KeyError,TypeError) as exc:raise HTTPException(503,'An evaluated research model package is not available.') from exc

@app.get('/api/model-status',dependencies=[Depends(authenticated)])
def status():
    ready=False;config=None
    try:config=evaluated_configuration();ready=True
    except HTTPException:pass
    return {'models':model_status(MODEL_DIR),'ready':ready,'task':'normal_abnormal','clinical_use':False,
            'input_size':config['input_size'] if config else None,'equalize':config['equalize'] if config else None}

@app.post('/api/analyze',dependencies=[Depends(authenticated)])
async def analyze(request:Request):
    config=evaluated_configuration()
    # Stream the raw image in memory; multipart upload spooling is intentionally avoided.
    raw=bytearray()
    async for chunk in request.stream():
        if len(raw)+len(chunk)>20*1024*1024:raise HTTPException(413,'Image exceeds the 20 MB limit.')
        raw.extend(chunk)
    try:prepared=preprocess(load_image(bytes(raw)),config['input_size'],config['equalize'])
    except ValueError as exc:raise HTTPException(400,str(exc)) from exc
    if not LOCK.acquire(blocking=False):raise HTTPException(429,'Another analysis is running. Try again shortly.')
    try:
        # Move CPU inference off the ASGI event loop; images are never persisted.
        from starlette.concurrency import run_in_threadpool
        result=await run_in_threadpool(run_pipeline,prepared,MODEL_DIR)
        buffer=io.BytesIO();prepared.save(buffer,format='PNG')
        result['prepared_image']=base64.b64encode(buffer.getvalue()).decode()
        return result
    except Exception as exc:raise HTTPException(500,'Research inference failed; no result was produced.') from exc
    finally:LOCK.release()

DIST=ROOT/'dist'
if DIST.is_dir():
    @app.get('/',response_class=HTMLResponse)
    def index():
        html=(DIST/'index.html').read_text()
        return html.replace('</head>','<script>window.CXR_RESEARCH_API=true;</script></head>')
    app.mount('/',StaticFiles(directory=DIST),name='web')
