FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir ccxt python-telegram-bot pandas numpy scipy scikit-learn python-dotenv flask joblib matplotlib requests
COPY . .
EXPOSE 7860
CMD ["python3", "-u", "main.py"]
