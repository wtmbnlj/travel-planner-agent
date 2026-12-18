"""app 包初始化。

Windows 上有一件事必须先做：Python 3.8+ 在 Windows 默认使用
ProactorEventLoop，而 psycopg 的异步连接不支持它，会直接抛

    InterfaceError: Psycopg cannot use the 'ProactorEventLoop' to run in async mode

AsyncPostgresSaver 用的正是 psycopg 异步，所以不修这个，服务启动时
建 checkpointer 就会失败。

这段必须放在包的 __init__ 里（而不是 main.py）：只要 import 任何 app.*，
它就先执行，保证在 asyncio.run() 创建事件循环之前把策略切好。

注意：`uvicorn app.main:app` 这种启动方式，uvicorn 是在已经运行的事件循环
**内部**才 import 应用的，那时切策略已经来不及。Windows 上请用
`python -m app.main` 启动。
"""

import asyncio
import sys

if sys.platform == "win32" and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
