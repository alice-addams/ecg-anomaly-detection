from src.models.common import create_app
from src.models.isolation_forest import model

app = create_app(model)
