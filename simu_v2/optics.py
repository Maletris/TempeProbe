"""Optical propagation in centred camera coordinates, before pixel binning."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .exposure import EndpointRegion, ExposureFrame, ExposureSampler, ParticleExposure
from .model import CameraField, Scene
from .motion import MotionFrame
from .psf import FloatArray, RadialPSF
from .streams import RandomStreams, Stream


@dataclass(frozen=True)
class Landings:
    xy_um: FloatArray
    outside_z: int
    rejected_radius: int


@dataclass
class PhotonBudget:
    frame: int
    particles: int
    eligible_particles: int
    nodes: int = 0
    ineligible_nodes: int = 0
    outside_z: int = 0
    rejected_radius: int = 0
    retained: int = 0


@dataclass(frozen=True)
class Optics:
    camera: CameraField
    psf: RadialPSF

    @classmethod
    def from_scene(cls, scene: Scene, psf: RadialPSF) -> "Optics":
        return cls(CameraField(scene.fov_um, scene.pixels), psf)

    @property
    def region(self) -> EndpointRegion:
        return EndpointRegion(self.camera.fov_um + 2 * self.psf.support_um,
                              float(self.psf.z_um[0]), float(self.psf.z_um[-1]))

    def expose(self, motion: MotionFrame, sampler: ExposureSampler,
               consume: Callable[[int, FloatArray], None] | None = None) -> tuple[ExposureFrame, PhotonBudget]:
        eligible = set(motion.ids[self.region.eligible(motion)])
        budget = PhotonBudget(motion.index, len(motion.ids), len(eligible))

        def receive(item: ParticleExposure) -> None:
            if item.particle_id not in eligible:
                budget.ineligible_nodes += len(item.xyz_um)
                return
            hits = self.propagate(item.xyz_um, sampler.streams, frame=item.frame_index,
                                  particle_id=item.particle_id)
            budget.outside_z += hits.outside_z
            budget.rejected_radius += hits.rejected_radius
            budget.retained += len(hits.xy_um)
            if consume is not None:
                consume(item.particle_id, hits.xy_um)

        means = sampler.means(motion, consume=receive)
        budget.nodes = int(means.counts.sum())
        if budget.nodes != budget.ineligible_nodes + budget.outside_z + budget.rejected_radius + budget.retained:
            raise ArithmeticError(f"Photon budget mismatch at frame {motion.index}")
        return means, budget

    def propagate(self, xyz_um: FloatArray, streams: RandomStreams, *, frame: int,
                  particle_id: int, first_event: int = 0) -> Landings:
        """Sample one eligible particle's events, without applying a sensor crop."""
        if xyz_um.ndim != 2 or xyz_um.shape[1] != 3 or not np.isfinite(xyz_um).all():
            raise ValueError("Expected finite N x 3 emission coordinates in um")

        def draws(process: Stream) -> FloatArray:
            return streams.psf_uniforms(process, frame, particle_id, first_event, len(xyz_um))

        z = xyz_um[:, 2]
        layers = self.psf.z_um
        valid = np.flatnonzero((z >= layers[0]) & (z <= layers[-1]))
        outside = len(z) - len(valid)
        if not len(valid):
            return Landings(np.empty((0, 2)), outside, 0)
        retention = np.interp(z[valid], layers, self.psf.retention)
        keep = valid[draws(Stream.PSF_RETENTION)[valid] < retention]
        xy = xyz_um[keep, :2].astype(np.float64, copy=False)
        if len(keep):
            radius = self.psf.radii(draws(Stream.PSF_RADIUS)[keep], z[keep])
            angle = 2 * np.pi * draws(Stream.PSF_ANGLE)[keep]
            xy[:, 0] += radius * np.cos(angle)
            xy[:, 1] += radius * np.sin(angle)
        return Landings(xy, outside, len(valid) - len(keep))
