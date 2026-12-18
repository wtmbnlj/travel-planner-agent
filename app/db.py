from tortoise import Tortoise,connections
from app.config import settings

TORTOISE_ORM = {
    "connections": {
        "default": settings.DATABASE_URL,
    },
    "apps": {
        "models": {
            # 项目里目前没有 app/models.py，写在这里会让 Tortoise.init 直接抛
            # ConfigurationError: Module "app.models" not found。
            # 以后加了模型文件，把 "app.models" 加回这个列表即可。
            "models": ["aerich.models"],
            "default_connection": "default"},
    },
}

async def init_db() -> None:
    await Tortoise.init(config=TORTOISE_ORM,_enable_global_fallback=True)

async def close_db() -> None:
    await connections.close_all()
    
