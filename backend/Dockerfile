FROM python:3.13-slim

WORKDIR /app

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir -r /app/backend/requirements.txt

COPY el/model /app/el/model
COPY el/models/model5/artifacts/cv_comparison.csv /app/el/models/model5/artifacts/
COPY thermal/model /app/thermal/model
COPY thermal/data/processed /app/thermal/data/processed
COPY el/testing/EL_Final/final_evaluation.json /app/el/testing/EL_Final/
COPY backend /app/backend

EXPOSE 8000
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
