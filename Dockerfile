FROM tensorflow/tensorflow:2.10.1-gpu

WORKDIR /app
COPY . /app
RUN mkdir -p /app/resources

CMD ["python","settlement-detector.py"]
