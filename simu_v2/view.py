import json

from .controller import Experiment


def gate_preview(experiment: Experiment) -> str:
    return json.dumps(experiment.tracking_gate_budget, indent=2, allow_nan=False)


def preview(experiment: Experiment) -> str:
    scene = experiment.scene
    sample = experiment.sample
    return json.dumps({
        "timing": {"duration_s": scene.duration_s, "dead_time_ms": scene.dead_time_ms},
        "geometry": {
            "center_xyz_um": [0, 0, 0],
            "pixel_um": scene.pixel_size_um,
            "analysis_side_um": experiment.tracking.analysis_side_um(scene),
        },
        "sample": {
            "temperature_k": sample.medium.temperature_k,
            "viscosity_range_c": sample.medium.model.range_c,
            "viscosity_source": sample.medium.model.source,
            "viscosity_pa_s": sample.medium.viscosity_pa_s,
            "theoretical_D_um2_s": sample.diffusion_um2_s,
            "expected_particles": sample.expected_particles,
        },
        "tracking_gate_budget": experiment.tracking_gate_budget,
        "suggested_out": str(experiment.suggest_out()),
        "config": experiment.settings(),
    }, indent=2, allow_nan=False)
