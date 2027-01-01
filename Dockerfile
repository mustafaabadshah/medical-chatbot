# Medical chatbot (Streamlit) container image
# Base image matches the project's devcontainer reference: Python 3.11 on Debian
FROM python:3.11-slim

# Never bake secrets into the image: GROQ_API_KEY is supplied at runtime only
# (via 'Settings and keys'). Do not add ARG/ENV lines for it here.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install dependencies first so this layer is cached between code changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY medibot.py create_memory_for_llm.py ./
COPY vectorstore/ ./vectorstore/

# Streamlit default port
EXPOSE 8501

# Start the app. GROQ_API_KEY must be provided at runtime, e.g.:
#   docker run -e GROQ_API_KEY=... -p 8501:8501 <image>
CMD ["streamlit", "run", "medibot.py", "--server.port=8501", "--server.address=0.0.0.0"]
