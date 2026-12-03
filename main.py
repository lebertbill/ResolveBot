"""Entry point. Start the service with:  uvicorn main:app --port 8000"""
from resolvebot.api import create_app

app = create_app()
