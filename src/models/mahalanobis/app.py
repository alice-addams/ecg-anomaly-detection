from src.models.common import create_app
from src.models.mahalanobis import model

app = create_app(model)
