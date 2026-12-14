import json

from .controller import Experiment


def preview(experiment: Experiment) -> str:
    scene = experiment.scene
    return json.dumps({
        "config": experiment.settings(),
        "timing": {"duration_s": scene.duration_s, "dead_time_ms": scene.dead_time_ms},
        "suggested_out": str(experiment.suggest_out()),
    }, indent=2, allow_nan=False)
