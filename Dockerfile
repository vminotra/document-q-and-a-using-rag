
FROM python:3.14.6-slim

# Set the working directory inside the container
WORKDIR /app

# Prevent Python from writing .pyc files
ENV PYTHONDONTWRITEBYTECODE=1

# Ensure Python logs are sent directly to the terminal
ENV PYTHONUNBUFFERED=1

# Copy dependency definitions
COPY requirements.txt .

# Install application dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY . .

# Expose FastAPI port
EXPOSE 8000

# Start FastAPI application
CMD ["python", "-m", "uvicorn", "services.qa_service.main:app", "--host", "0.0.0.0", "--port", "8000"]
