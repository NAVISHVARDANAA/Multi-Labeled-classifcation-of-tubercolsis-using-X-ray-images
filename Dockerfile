FROM python:3.11-slim
WORKDIR /app
COPY ml/requirements.txt ml/requirements.txt
RUN pip install --no-cache-dir torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r ml/requirements.txt
COPY ml ml
COPY research-backend research-backend
COPY dist dist
RUN useradd --create-home research
USER research
EXPOSE 8000
CMD ["python","-m","uvicorn","ml.api:app","--host","0.0.0.0","--port","8000","--workers","1"]
