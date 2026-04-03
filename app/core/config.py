from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # App
    app_name: str = "DhanPulse"
    environment: str = "development"
    debug: bool = False
    log_level: str = "INFO"

    # Database
    database_url: str | None = None

    # Dhan API
    dhan_access_token: str = ""
    dhan_client_id: str = ""

    # Auth
    supabase_jwt_secret: str = ""

    # Market
    market_open: str = "09:15"
    market_close: str = "15:30"
    interval_minutes: int = 5

    # Cost model
    brokerage_per_order: float = 20.0
    min_profitable_move_pct: float = 0.10

    # ML
    model_path: str = "./ml_artifacts"
    mlflow_tracking_uri: str = "./mlruns"

    # Pipeline
    enable_pipeline: bool = False
    enable_execution: bool = False
    execution_mode: str = "paper"  # "paper" or "live"

    # Security
    allowed_origins: list[str] = ["http://localhost:3000"]
    rate_limit: str = "100/minute"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
