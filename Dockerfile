FROM python:3.9-slim
WORKDIR /app
RUN apt-get update && apt-get install -y libsm6 libxext6 libxrender-dev libgomp1 ffmpeg && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p models uploads static templates
RUN python train.py
EXPOSE 5000
ENV FLASK_APP=app.py
ENV FLASK_ENV=production
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "--timeout", "120", "app:app"]
