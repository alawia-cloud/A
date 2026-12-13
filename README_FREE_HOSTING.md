# Free 24/7 Hosting Guide

## Option 1: Hugging Face Spaces (Easiest & Free)
1. Create a new Space on [Hugging Face](https://huggingface.co/new-space).
2. Select **Docker** as the SDK.
3. Choose the **Blank** template or upload these files directly.
4. Add your `.env` variables (TELEGRAM_BOT_TOKEN, etc.) in the Space's **Settings > Variables and secrets**.
5. The bot will run 24/7. The `/health` endpoint on port 7860 keeps it alive.

## Option 2: AWS EC2 Free Tier
1. Launch a `t2.micro` instance (Ubuntu).
2. Install Docker: `sudo apt update && sudo apt install docker.io -y`.
3. Clone this repo and build: `docker build -t crypto-bot .`.
4. Run in background: `docker run -d --restart always --env-file .env crypto-bot`.

## Option 3: Always-On Supervisor (No Docker)
If running directly on a Linux VPS:
1. `pip install -r requirements.txt`
2. Create a systemd service to ensure it restarts on crash:
   ```bash
   sudo nano /etc/systemd/system/cryptobot.service
   ```
   Add:
   ```
   [Unit]
   Description=Crypto Scalping Bot
   After=network.target

   [Service]
   User=ubuntu
   WorkingDirectory=/home/ubuntu/my-project
   ExecStart=/usr/bin/python3 main.py
   Restart=always

   [Install]
   WantedBy=multi-user.target
   ```
3. `sudo systemctl enable cryptobot && sudo systemctl start cryptobot`
