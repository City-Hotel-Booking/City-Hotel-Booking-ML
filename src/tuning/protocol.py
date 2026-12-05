"""Common supervised development settings; no model-selection decisions on test."""

from dataclasses import asdict, dataclass

from sklearn.metrics import get_scorer


PROTOCOL_VERSION = "m2-group-cv-v1"
SUPERVISED_TASKS = ("regression", "classification")


@dataclass(frozen=True)
class DevelopmentProtocol:
    protocol_version: str = PROTOCOL_VERSION
    n_splits: int = 5
    seed: int = 42
    regression_scoring: str = "neg_mean_absolute_error"
    classification_scoring: str = "f1"
    search_n_jobs: int = 1
    final_fit: str = "train_only"

    def __post_init__(self):
        if self.protocol_version != PROTOCOL_VERSION:
            raise ValueError("Unsupported development protocol version.")
        for name, minimum in (("n_splits", 2), ("seed", 0), ("search_n_jobs", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if self.search_n_jobs != 1:
            raise ValueError("This protocol uses one search worker; control model jobs separately.")
        if self.final_fit != "train_only":
            raise ValueError("This protocol final-fits on train only; version any change.")
        for scoring in (self.regression_scoring, self.classification_scoring):
            if not isinstance(scoring, str):
                raise ValueError("Scoring must be a named scikit-learn scorer.")
            get_scorer(scoring)

    def scoring(self, task: str) -> str:
        require_supervised(task)
        return getattr(self, f"{task}_scoring")

    def as_dict(self) -> dict:
        return asdict(self)


def require_supervised(task: str) -> None:
    if task not in SUPERVISED_TASKS:
        raise ValueError("Shared supervised CV supports regression and classification only.")


def load_protocol(config: dict) -> DevelopmentProtocol:
    settings = config.get("evaluation", {})
    if not isinstance(settings, dict):
        raise ValueError("evaluation must be a mapping.")
    unknown = settings.keys() - DevelopmentProtocol.__dataclass_fields__.keys()
    if unknown:
        raise ValueError(f"Unknown evaluation settings: {sorted(unknown)}")
    return DevelopmentProtocol(**settings)
