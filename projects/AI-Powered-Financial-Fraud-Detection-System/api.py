"""Optional authenticated-ready scoring API around validated artifacts.

Authentication and network policy belong to the deployment platform; this layer
keeps request validation, bounded batch size, and safe error messages in code.
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fraud_detection import load_artifacts, predict_with_artifacts


def create_app(artifact_dir: str | Path = "artifacts"):
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field

    class Transaction(BaseModel):
        step: int = Field(ge=0)
        type: str
        amount: float = Field(ge=0)
        nameOrig: str = Field(min_length=1)
        nameDest: str = Field(min_length=1)

    class BatchRequest(BaseModel):
        transactions: list[Transaction] = Field(min_length=1, max_length=1000)

    directory = Path(artifact_dir).expanduser()
    state: dict[str, object] = {"models": None, "metadata": None}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if (directory / "metadata.json").exists():
            state["models"], state["metadata"] = load_artifacts(directory)
        yield

    app = FastAPI(title="Financial Fraud Scoring API", version="2.0", lifespan=lifespan)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        ready = state["models"] is not None
        return {"status": "ready" if ready else "not_ready", "artifact_loaded": ready}

    @app.get("/v1/metadata")
    def metadata():
        if state["metadata"] is None:
            return {"artifact_loaded": False}
        metadata = state["metadata"]
        return {
            "artifact_loaded": True,
            "artifact_version": metadata.get("artifact_version"),
            "feature_engineering_version": metadata.get("feature_engineering_version"),
            "threshold_policy": metadata.get("threshold_policy"),
            "test_metrics": metadata.get("test_metrics"),
        }

    @app.post("/v1/score")
    def score(request: Transaction):
        if state["models"] is None:
            raise HTTPException(status_code=503, detail="model artifact is not ready")
        try:
            frame = request.model_dump() if hasattr(request, "model_dump") else request.dict()
            import pandas as pd

            frame = pd.DataFrame([frame])
            frame["isFraud"] = 0
            output = predict_with_artifacts(frame, directory)
            return output.iloc[0].to_dict()
        except (TypeError, ValueError, KeyError) as exc:
            raise HTTPException(status_code=422, detail="transaction failed model input validation") from exc

    @app.post("/v1/score:batch")
    def score_batch(request: BatchRequest):
        if state["models"] is None:
            raise HTTPException(status_code=503, detail="model artifact is not ready")
        try:
            import pandas as pd

            rows = [item.model_dump() if hasattr(item, "model_dump") else item.dict() for item in request.transactions]
            frame = pd.DataFrame(rows)
            frame["isFraud"] = 0
            output = predict_with_artifacts(frame, directory)
            return {"count": len(output), "predictions": output.to_dict(orient="records")}
        except (TypeError, ValueError, KeyError) as exc:
            raise HTTPException(status_code=422, detail="batch failed model input validation") from exc

    return app


app = create_app(os.getenv("FRAUD_ARTIFACT_DIR", "artifacts"))

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host=os.getenv("FRAUD_HOST", "127.0.0.1"), port=int(os.getenv("FRAUD_PORT", "8000")))
