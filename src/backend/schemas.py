from pydantic import BaseModel, Field

class TrainRequest(BaseModel):
    model_name: str                       # isolation_forest | gmm | mahalanobis
    seed: int = 42
    params: dict = {}                     # пусто - подбор RandomizedSearchCV; иначе фиксированные параметры
    n_iter: int = Field(30, ge=1, le=100) # п. 4.3: 20-50
    percentiles: list[float] = [95, 99]   # п. 4.4: граница, аномалия

class RunRequest(BaseModel):
    model_id: int
    file_id: int
    pause_ms: int = 500
