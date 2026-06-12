FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

RUN python train.py

CMD ["uvicorn", "app.app:app", "--host", "0.0.0.0", "--port", "8000"]