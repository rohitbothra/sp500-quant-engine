# Use lightweight python image
FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ ./src/
COPY main.py .

# Create non-root user for security
RUN useradd -m quantuser
USER quantuser

# Entrypoint
CMD ["python", "main.py"]
