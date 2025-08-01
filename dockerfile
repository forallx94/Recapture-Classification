# 베이스 이미지를 지정합니다.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel

# 루트 사용자로 전환하여 패키지를 설치합니다.
USER root

# RUN 명령어를 사용하여 패키지를 업데이트하고 설치합니다.
RUN apt-get update && \
    # linux-libc-dev 패키지를 특정 버전으로 설치합니다.
    apt-get install -y --no-install-recommends \
    linux-libc-dev=5.15.0-151.161 && \
    \
    # pip를 사용하여 setuptools를 특정 버전으로 업그레이드합니다.
    pip install --no-cache-dir --upgrade \
    setuptools && \
    \
    # apt 캐시를 정리하여 이미지 크기를 줄입니다.
    rm -rf /var/lib/apt/lists/*

# 다시 기본 사용자로 전환합니다.
USER pytorch