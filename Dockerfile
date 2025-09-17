# Use a slim Python image
FROM python:3.9-slim

WORKDIR /app

# Install system deps needed for onnxruntime and OpenCV
RUN apt-get update && apt-get install -y \
    build-essential \
    g++ \
    libgomp1 \
    libgl1 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your Python server code
COPY . .

# Expose the port your server listens on
EXPOSE 5001

# Run the server
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "5001"]