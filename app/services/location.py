"""Location-based scoring for recommendations."""

import math
from typing import Optional

from app.config import Settings


class LocationScorer:
    """Scores videos based on geographic proximity to user."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
    
    def score(
        self,
        user_lat: float,
        user_lng: float,
        video_lat: Optional[float],
        video_lng: Optional[float]
    ) -> float:
        """
        Calculate location score based on distance.
        
        Scoring tiers:
        - < 50km (near): 1.0
        - < 200km (regional): 0.7
        - < 1000km (country): 0.4
        - > 1000km (international): 0.1
        
        Args:
            user_lat: User's latitude
            user_lng: User's longitude
            video_lat: Video's latitude
            video_lng: Video's longitude
        
        Returns:
            Score between 0 and 1
        """
        if video_lat is None or video_lng is None:
            return 0.1  # Default score for videos without location
        
        distance_km = self.haversine_distance(
            user_lat, user_lng,
            video_lat, video_lng
        )
        
        # Tiered scoring
        if distance_km < self.settings.location_near_km:
            return 1.0
        elif distance_km < self.settings.location_regional_km:
            # Linear interpolation between 1.0 and 0.7
            ratio = (distance_km - self.settings.location_near_km) / (
                self.settings.location_regional_km - self.settings.location_near_km
            )
            return 1.0 - (ratio * 0.3)
        elif distance_km < self.settings.location_country_km:
            # Linear interpolation between 0.7 and 0.4
            ratio = (distance_km - self.settings.location_regional_km) / (
                self.settings.location_country_km - self.settings.location_regional_km
            )
            return 0.7 - (ratio * 0.3)
        else:
            # Far away - minimum score
            return 0.1
    
    @staticmethod
    def haversine_distance(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
        """
        Calculate the great-circle distance between two points.
        
        Args:
            lat1, lng1: First point coordinates
            lat2, lng2: Second point coordinates
        
        Returns:
            Distance in kilometers
        """
        R = 6371.0  # Earth radius in km
        
        lat1_rad = math.radians(lat1)
        lat2_rad = math.radians(lat2)
        delta_lat = math.radians(lat2 - lat1)
        delta_lng = math.radians(lng2 - lng1)
        
        a = (
            math.sin(delta_lat / 2) ** 2 +
            math.cos(lat1_rad) * math.cos(lat2_rad) *
            math.sin(delta_lng / 2) ** 2
        )
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        
        return R * c

