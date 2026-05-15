FROM python:3.9-slim

WORKDIR /app

# Install system dependencies required for rendering and pygame
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    xvfb \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip==23.0.1 setuptools==65.5.0 wheel==0.38.4
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Set dummy videodriver by default for headless rendering
ENV SDL_VIDEODRIVER=dummy
