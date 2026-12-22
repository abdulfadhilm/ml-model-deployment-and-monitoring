from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(
    title="ML Model Deployment and Monitoring Platform",
    description=(
        "A local machine learning serving and monitoring platform for predictive maintenance."
    ),
    version="0.1.0",
)

app.include_router(router)
