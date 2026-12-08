"""Local interactive review web UI and FastAPI endpoints (read-only on source data)."""

from diqp.review.server import create_review_app, serve_review_app

__all__ = ["create_review_app", "serve_review_app"]
