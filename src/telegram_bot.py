from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes
from .config import Config
from .database import get_rolling_win_rate
import asyncio

class TelegramBot:
    def __init__(self, engine=None):
        self.engine = engine
        self.app = ApplicationBuilder().token(Config.TELEGRAM_BOT_TOKEN).build()
        self.setup_handlers()

    def setup_handlers(self):
        self.app.add_handler(CommandHandler("start_bot", self.start_bot))
        self.app.add_handler(CommandHandler("stop_bot", self.stop_bot))
        self.app.add_handler(CommandHandler("status", self.status))
        self.app.add_handler(CommandHandler("report", self.report))

    async def restrict_user(self, update: Update):
        if update.effective_chat.id != Config.ALLOWED_CHAT_ID:
            await update.message.reply_text("Unauthorized.")
            return False
        return True

    async def start_bot(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await self.restrict_user(update): return
        if self.engine and not self.engine.is_running:
            asyncio.create_task(self.engine.start())
            await update.message.reply_text("Trading bot starting...")
        else:
            await update.message.reply_text("Bot is already running.")

    async def stop_bot(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await self.restrict_user(update): return
        if self.engine:
            self.engine.stop()
            await update.message.reply_text("Trading bot stopped.")

    async def status(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await self.restrict_user(update): return
        status = "Running" if self.engine and self.engine.is_running else "Stopped"
        win_rate = get_rolling_win_rate()
        mode = "Paper Trading" if win_rate < Config.GRADUATION_THRESHOLD else "Live Trading"
        await update.message.reply_text(f"Status: {status}\nMode: {mode}\nWin Rate: {win_rate*100:.2f}%")

    async def report(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        if not await self.restrict_user(update): return
        # Add more detailed report logic here
        win_rate = get_rolling_win_rate()
        await update.message.reply_text(f"📊 Report\nRolling Win Rate: {win_rate*100:.2f}%\nGraduation Threshold: {Config.GRADUATION_THRESHOLD*100}%")

    async def send_message(self, text):
        await self.app.bot.send_message(chat_id=Config.ALLOWED_CHAT_ID, text=text)

    def run(self):
        import asyncio
        async def _start():
            await self.app.initialize()
            await self.app.start()
            await self.app.updater.start_polling(drop_pending_updates=True)
            while True:
                await asyncio.sleep(3600)
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_start())
        except RuntimeError:
            asyncio.run(_start())
