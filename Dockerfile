FROM python:3.11-slim

# Install ffmpeg and audio libraries
RUN apt-get update && apt-get install -y     ffmpeg     libsndfile1     libsndfile1-dev     pkg-config     gcc     g++     && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY main.py .
COPY README.md .

# Create data directories
RUN mkdir -p data/raw data/processed data/features

# Hugging Face Spaces uses port 7860 by default
EXPOSE 7860

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
