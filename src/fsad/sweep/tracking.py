"""Optional MLflow mirror of sweep results. Off by default.

The results JSON files are the record (CLAUDE.md §1); MLflow only mirrors
them for browsing. Nothing is read back from MLflow, and a run that is skipped
on resume is not logged again, so after a restart the mirror may hold fewer
runs than the sweep directory.

The store is local and needs no server: a SQLite file,
``{tracking_dir}/mlflow.db``, with artifacts under ``{tracking_dir}/artifacts``.
MLflow 3.19 refuses its older plain-directory store by default ("maintenance
mode"; it needs ``MLFLOW_ALLOW_FILE_STORE=true``), and SQLite is the local
backend it recommends instead.

``MLFLOW_DISABLE_AGENT_HINT=1`` is set before MLflow is imported. MLflow 3.19
otherwise logs, on import, an "agent hint" telling coding assistants to load a
skill file.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

__all__ = ["MlflowTracker"]


class MlflowTracker:
    def __init__(self, tracking_dir: Path, experiment: str) -> None:
        os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        try:
            import mlflow
        except ImportError as exc:  # pragma: no cover - mlflow is in requirements.txt
            raise RuntimeError(
                "mlflow.enabled is true but mlflow is not installed; install it "
                "(requirements.txt) or set mlflow.enabled: false"
            ) from exc
        self._mlflow = mlflow
        tracking_dir = Path(tracking_dir).resolve()
        tracking_dir.mkdir(parents=True, exist_ok=True)
        self.uri = f"sqlite:///{tracking_dir / 'mlflow.db'}"
        mlflow.set_tracking_uri(self.uri)
        if mlflow.get_experiment_by_name(experiment) is None:
            mlflow.create_experiment(experiment, artifact_location=(tracking_dir / "artifacts").as_uri())
        mlflow.set_experiment(experiment)

    def log_run(self, run_name: str, results_path: Path, payload: Mapping[str, Any]) -> None:
        mlflow = self._mlflow
        settings = payload["settings"]
        params = {
            "purpose": payload["purpose"], "dataset": payload["dataset"],
            "category": payload["category"], "k": payload["k"], "seed": payload["seed"],
            "strategy": payload["strategy"], "variant": (payload.get("sweep") or {}).get("variant"),
            "backbone": payload["backbone"]["name"],
            "resolution": payload["config"]["features"]["preprocess"]["size"],
            "cache_dtype": settings["cache_dtype"], "convention": settings["detector_convention"],
            "masking_applied": settings["masking"]["applied"],
            "rotation_applied": settings["rotation"]["applied"],
        }
        metrics = {k: v for k, v in payload["metrics"].items() if v is not None}
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(params)
            if metrics:
                mlflow.log_metrics(metrics)
            mlflow.set_tags({
                "git_commit": payload["git_commit"], "exploratory": str(payload["exploratory"]),
                "results_path": str(results_path), "config_sha256": payload["config_sha256"],
                "undefined_metrics": ",".join(payload["undefined_metrics"]),
            })
            mlflow.log_artifact(str(results_path))
