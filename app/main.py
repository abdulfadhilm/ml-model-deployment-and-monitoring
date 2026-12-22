from fastapi import FastAPI

from app.api.routes import router

app = FastAPI(
    title="ML Model Deployment and Monitoring",
    description=(
        "A local machine learning application for predictive maintenance "
        "model serving and monitoring."
    ),
    version="0.1.0",
)

app.include_router(router)
