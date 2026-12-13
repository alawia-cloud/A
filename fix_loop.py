with open("src/telegram_bot.py", "r") as f:
    code = f.read()

old_run = "self.app.run_polling()"
new_run = """import asyncio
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
            asyncio.run(_start())"""

if old_run in code:
    code = code.replace(old_run, new_run)
    with open("src/telegram_bot.py", "w") as f:
        f.write(code)
    print("Fixed telegram_bot.py!")
else:
    print("Check main.py")
