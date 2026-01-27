"""Configuration for vihi-feed-ml service."""

from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Service
    service_name: str = "vihi-feed-ml"
    service_host: str = "0.0.0.0"
    service_port: int = 50051
    environment: str = "development"
    log_level: str = "INFO"
    enable_reflection: bool = True
    
    # Database
    db_host: str = "localhost"
    db_port: int = 5432
    db_user: str = "vihi"
    db_password: str = "vihi123"
    db_name: str = "vihi_feed_db"
    db_url_override: str = "" # Full DATABASE_URL if provided
    
    # Redis
    redis_mode: str = "standalone" # standalone, sentinel
    redis_addr: str = "localhost:6379" # host:port
    redis_sentinel_addrs: str = "" # host1:port1,host2:port2
    redis_master_name: str = "mymaster"
    redis_password: str = ""
    redis_sentinel_password: str = ""
    redis_db: int = 1
    redis_key_prefix: str = "feed-ml-service"
    
    # Kafka
    kafka_brokers: str = "localhost:9092" # comma-separated
    kafka_consumer_group: str = "feed-ml-service"
    
    # Recommendation settings
    candidate_pool_size: int = 500  # Initial pool of candidates
    final_recommendations: int = 50  # Final recommendations to return
    
    # Scoring weights
    location_weight: float = 0.25
    similarity_weight: float = 0.25
    collaborative_weight: float = 0.20
    engagement_weight: float = 0.15
    freshness_weight: float = 0.10
    creator_affinity_weight: float = 0.05
    
    # Location scoring thresholds (km)
    location_near_km: float = 50.0
    location_regional_km: float = 200.0
    location_country_km: float = 1000.0
    
    @property
    def database_url(self) -> str:
        if self.db_url_override:
            return self.db_url_override
        return f"postgresql://{self.db_user}:{self.db_password}@{self.db_host}:{self.db_port}/{self.db_name}"
    
    @property
    def kafka_broker_list(self) -> List[str]:
        return [b.strip() for b in self.kafka_brokers.split(",") if b.strip()]
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


settings = Settings()

