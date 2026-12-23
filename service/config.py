from pathlib import Path
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    database_url: str = "sqlite:///./service.db"
    jwt_secret: SecretStr = Field(min_length=32)
    token_minutes: int = Field(default=30, ge=1, le=1440)
    admin_username: str = Field(default="admin", min_length=1, max_length=100)
    admin_password: SecretStr = Field(min_length=12, max_length=256)
    artifact_dir: Path = Path("artifacts/hdfs1-v1")
    experiment_file: Path = Path("reports/ml/metrics.jsonl")
