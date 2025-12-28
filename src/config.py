import os
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

class Settings:
    def __init__(
        self,
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        batch_size: Optional[int] = None,
        use_mock: Optional[bool] = None,
        timeout_seconds: Optional[int] = None,
        max_concurrency: Optional[int] = None,
        max_retries: Optional[int] = None,
        retry_base_delay: Optional[float] = None,
        fallback_on_rate_limit: Optional[bool] = None,
    ) -> None:
        self.api_url = api_url or os.getenv("API_URL", "https://api.openai.com/v1")
        self.api_key = api_key or os.getenv("API_KEY")
        self.model = model or os.getenv("MODEL", "glm-4.6")
        self.batch_size = int(batch_size or os.getenv("BATCH_SIZE", "8"))
        self.use_mock = (
            use_mock if use_mock is not None else os.getenv("MOCK", "false").lower() == "true"
        )
        self.timeout_seconds = int(timeout_seconds or os.getenv("TIMEOUT_SECONDS", "60"))
        self.max_concurrency = int(max_concurrency or os.getenv("MAX_CONCURRENCY", "3"))
        self.max_retries = int(max_retries or os.getenv("MAX_RETRIES", "4"))
        self.retry_base_delay = float(retry_base_delay or os.getenv("RETRY_BASE_DELAY", "1.0"))
        self.fallback_on_rate_limit = (
            fallback_on_rate_limit if fallback_on_rate_limit is not None
            else os.getenv("FALLBACK_ON_RATE_LIMIT", "true").lower() == "true"
        )

    def validate(self) -> None:
        if not self.use_mock:
            if not self.api_key:
                raise ValueError("API_KEY missing. Set in environment or .env, or use --mock.")
            if not self.api_url:
                raise ValueError("API_URL missing. Set in environment or .env, or use --mock.")
            if not self.model:
                raise ValueError("MODEL missing. Set in environment or .env, or use --mock.")
        if self.max_concurrency < 1:
            raise ValueError("MAX_CONCURRENCY must be >= 1")
        if self.max_retries < 0:
            raise ValueError("MAX_RETRIES must be >= 0")
