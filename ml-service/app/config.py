from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ml_service_api_key: str = "change_me_ml_internal_secret"
    model_artifacts_dir: str = "./artifacts"
    rendered_charts_dir: str = "./rendered_charts"
    device: str = "cpu"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()
