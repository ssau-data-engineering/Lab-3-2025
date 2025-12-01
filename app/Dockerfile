FROM python:3.9-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем код и модель
COPY main.py .
COPY best_model.cbm . 

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]