# Use a lightweight Python image
FROM python:3.10-slim

# Set the working directory
WORKDIR /app

# Copy the requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the NLTK stemmer data (so it doesn't crash on startup)
RUN python -m nltk.downloader punkt

# Copy all your project files into the cloud container
COPY . .

# Expose port 7860 (Hugging Face's default port)
EXPOSE 7860

# Start the FastAPI server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]