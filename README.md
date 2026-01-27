# vihi-feed-ml

ML-powered recommendation service for personalized video feeds. Combines multiple signals to score and rank videos for each user.

## Features

- **Location-based scoring**: Prioritize videos near the user
- **Content similarity**: Find videos similar to user's liked content
- **Collaborative filtering**: "Users like you also liked"
- **Engagement scoring**: Factor in video quality metrics
- **Freshness decay**: Balance new and proven content
- **Creator affinity**: Boost creators user frequently engages with

## Architecture

```
vihi-feed-ml
├── app/
│   ├── main.py                # FastAPI application
│   ├── config.py              # Configuration
│   ├── services/
│   │   ├── recommender.py     # Main recommendation orchestrator
│   │   ├── location.py        # Geo-based scoring
│   │   ├── similarity.py      # Content similarity (embeddings)
│   │   └── collaborative.py   # User-user collaborative filtering
│   └── features/
│       ├── user_profile.py    # User preference profiles
│       └── video_index.py     # Video metadata index
├── requirements.txt
└── Dockerfile
```

## Scoring Weights

| Signal | Weight | Description |
|--------|--------|-------------|
| Location | 25% | Distance from user |
| Similarity | 25% | Embedding similarity to liked videos |
| Collaborative | 20% | Similar users liked this |
| Engagement | 15% | Like/view ratio, quality |
| Freshness | 10% | Recency decay |
| Creator | 5% | User's affinity with creator |

## Location Scoring

| Distance | Score |
|----------|-------|
| < 50km | 1.0 |
| 50-200km | 0.7-1.0 (linear) |
| 200-1000km | 0.4-0.7 (linear) |
| > 1000km | 0.1 |

## API Endpoints

- `GET /health` - Health check
- `GET /ready` - Readiness check
- `POST /recommendations` - Get personalized recommendations
- `POST /index/video` - Index a new video
- `POST /profile/update` - Update user profile

## Request Example

```bash
curl -X POST http://localhost:50051/recommendations \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user-123",
    "location": {"latitude": 37.7749, "longitude": -122.4194},
    "count": 50,
    "exclude_video_ids": ["vid-1", "vid-2"],
    "feed_type": "fyp"
  }'
```

## Response Example

```json
{
  "videos": [
    {
      "video_id": "vid-abc",
      "score": 0.85,
      "score_breakdown": {
        "location": 1.0,
        "similarity": 0.8,
        "collaborative": 0.7,
        "engagement": 0.9,
        "freshness": 0.6,
        "creator_affinity": 0.5
      }
    }
  ]
}
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the service:
   ```bash
   python -m uvicorn app.main:app --port 50051 --reload
   ```

## Integration

The feed service (`vihi-feed-service`) calls this ML service when generating personalized feeds. The integration is controlled by the `FEED_ML_ENABLED` environment variable.

## Future Improvements

- [ ] Real pgvector integration for embedding search
- [ ] Redis caching for user profiles
- [ ] A/B testing infrastructure
- [ ] Model training pipeline
- [ ] Real-time model updates

## License

Proprietary - Neosenth

