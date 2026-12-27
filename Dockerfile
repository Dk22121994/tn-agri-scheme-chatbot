# 1. Start from a small Linux with Python 3.13
FROM python:3.13-slim

# 2. Work inside /app
WORKDIR /app

# 3. Install the packages first. Docker reuses this layer when only your code changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 4. Copy the code and the prepared data (schemes.md and faiss_index)
COPY backend/ backend/
COPY frontend/ frontend/
COPY .streamlit/ .streamlit/
COPY data/ data/

# 5. The port Streamlit uses
EXPOSE 8501

# 6. Docker asks this address if the app is still healthy
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

# 7. Start the app. 0.0.0.0 = accept connections from outside the container.
CMD ["python", "-m", "streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
