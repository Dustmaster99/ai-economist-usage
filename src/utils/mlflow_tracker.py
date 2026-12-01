"""API pequena para tracking local de experimentos com MLflow."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import mlflow


class MLflowTracker:
    """Configura tracking local e padroniza métricas, parâmetros e artefatos."""

    def __init__(
        self,
        database_path: Path,
        artifact_dir: Path,
        experiment_name: str,
        run_name: Optional[str],
    ):
        self.database_path = database_path.resolve()
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.artifact_dir = artifact_dir.resolve()
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{self.database_path.as_posix()}")
        if mlflow.get_experiment_by_name(experiment_name) is None:
            mlflow.create_experiment(
                experiment_name,
                artifact_location=self.artifact_dir.as_uri(),
            )
        mlflow.set_experiment(experiment_name)
        self._run = mlflow.start_run(run_name=run_name)

    @property
    def run_id(self) -> str:
        return self._run.info.run_id

    def log_config(self, config: Mapping[str, Any]) -> None:
        mlflow.log_params(self._flatten(config))

    def log_metrics(self, metrics: Mapping[str, float], step: int) -> None:
        clean = {
            key: float(value)
            for key, value in metrics.items()
            if value is not None and float(value) == float(value)
        }
        if clean:
            mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path: Path, artifact_path: Optional[str] = None) -> None:
        mlflow.log_artifact(str(path), artifact_path=artifact_path)

    def set_tags(self, tags: Mapping[str, Any]) -> None:
        mlflow.set_tags({key: str(value) for key, value in tags.items()})

    def close(self, status: str = "FINISHED") -> None:
        mlflow.end_run(status=status)

    @classmethod
    def _flatten(cls, values: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
        flattened = {}
        for key, value in values.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, Mapping):
                flattened.update(cls._flatten(value, name))
            elif isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    item_name = f"{name}.{index}"
                    if isinstance(item, Mapping):
                        flattened.update(cls._flatten(item, item_name))
                    elif isinstance(item, (list, tuple)):
                        flattened.update(
                            cls._flatten(
                                {str(nested_index): nested_item
                                 for nested_index, nested_item in enumerate(item)},
                                item_name,
                            )
                        )
                    else:
                        flattened[item_name] = item
            else:
                flattened[name] = value
        return flattened
