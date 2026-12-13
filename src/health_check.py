from flask import Flask
import threading
from .config import Config

app = Flask(__name__)

@app.route('/health')
def health():
    return {"status": "alive"}, 200

def run_health_check():
    app.run(host='0.0.0.0', port=Config.PORT)

def start_health_check_thread():
    t = threading.Thread(target=run_health_check, daemon=True)
    t.start()
