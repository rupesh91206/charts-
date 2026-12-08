import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT_ENV = Path(__file__).resolve().parent.parent.parent / ".env"
if not os.getenv("ML_SERVICE_API_KEY") and _ROOT_ENV.exists():
    load_dotenv(_ROOT_ENV, override=True)


class Settings(BaseSettings):
    ml_service_api_key: str = Field(..., min_length=8)
    model_artifacts_dir: str = "./artifacts"
    rendered_charts_dir: str = "./rendered_charts"
    device: str = "cpu"

    model_config = SettingsConfigDict(
        env_file=str(_ROOT_ENV),
        extra="ignore",
        protected_namespaces=("settings_",),
    )


settings = Settings()
