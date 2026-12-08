from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    ml_service_api_key: str = Field(..., min_length=8)
    model_artifacts_dir: str = "./artifacts"
    rendered_charts_dir: str = "./rendered_charts"
    device: str = "cpu"

    model_config = SettingsConfigDict(
        env_file=(
            str(Path(__file__).resolve().parent.parent.parent / ".env"),
            ".env",
        ),
        extra="ignore",
        protected_namespaces=("settings_",),
    )


settings = Settings()
