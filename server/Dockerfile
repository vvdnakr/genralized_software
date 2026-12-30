FROM python:3.12-slim
WORKDIR /app
COPY vision_relay.py .
ENV HOST=0.0.0.0 PORT=8080 PYTHONUNBUFFERED=1
USER nobody
EXPOSE 8080
CMD ["python3", "vision_relay.py"]
