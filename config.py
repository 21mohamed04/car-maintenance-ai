from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # API
    API_KEY:  str = ""
    API_PORT: int = 5000
    API_HOST: str = "0.0.0.0"

    # Environment
    ENVIRONMENT: str = "development"
    DEBUG:       bool = True
    LOG_LEVEL:   str = "DEBUG"

    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
        "extra": "ignore",
    }


settings = Settings()
