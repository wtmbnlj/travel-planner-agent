import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

#项目根目录
DASE_DIR = Path(__file__).resolve().parent.parent
#数据目录

class Settings(BaseSettings):
    MOTA_KEY : str = ''

    #数据库
    POSTGRES_USER : str = ''
    POSTGRES_PASSWORD : str = ''
    POSTGRES_DB : str = ''

    #deepseek
    DEEPSEEK_API_KEY : str = ''
    DEEPSEEK_API_BASE : str = ''

    
    model_config= SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @property
    def DATABASE_URL(self) :
        return f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@localhost:15432/{self.POSTGRES_DB}"

settings = Settings()