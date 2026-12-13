with open("main.py", "r") as f:
    m = f.read()
if "asyncio.run" not in m:
    m = "import asyncio\n" + m.replace("bot.run()", "asyncio.get_event_loop().run_forever()")
    with open("main.py", "w") as f:
        f.write(m)
print("main.py updated!")
