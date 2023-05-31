FROM nvidia/cuda:12.1.1-base-ubuntu22.04

RUN apt-get update && apt-get install -y software-properties-common
RUN apt-get install -y software-properties-common
RUN apt-get update && apt-get install -y python3.9 python3-pip

WORKDIR /app
COPY . /app
RUN pip3 install -r requirements.txt
