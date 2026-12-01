"""Spectre simulator class for technology sweeps, backed by PySpice."""

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
from auto_all import public
from PySpice.Unit import u_Degree, u_um

from .sim import Simulator

LOGGER = logging.getLogger(__name__)


@public
@dataclass
class SpectreSimulator(Simulator):
    """Run transistor sweeps through PySpice's Spectre simulator interface."""

    simulator_command: str = "spectre"
    netlist_ext: str = ".scs"

    def get_simulator_options(self) -> dict[str, Any]:
        return {
            "temperature": (self.config.temp - 273.15) @ u_Degree,
            "simulator": "spectre",
        }

    def generate_netlist(self, *args, **kwargs) -> str:
        if not self.config.debug:
            return ""
        self.config.outvar_mapping = self.config.OUTVARS + self.config.OUTVARS_NOISE
        return self.circuit.str(simulator="spectre")

    def run_sim(self, length, vsb, *args, id=None, **kwargs) -> dict[str, np.ndarray]:
        """Run DC and noise sweeps, returning arrays indexed as ``[VGS, VDS]``."""
        self.config.outvar_mapping = self.config.OUTVARS
        dc_mapping = tuple(self.config.outvar_mapping)
        self.config.outvar_mapping = self.config.OUTVARS_NOISE
        noise_mapping = tuple(self.config.outvar_mapping)
        shape = (len(self.config.vgs), len(self.config.vds))
        output = {
            key: np.zeros(shape, order="F") for key in (*dc_mapping, *noise_mapping)
        }

        self.circuit["XM1"].length = length @ u_um
        self.circuit.parameter("gv", "0")
        self.circuit.parameter("dv", "0")
        self.circuit.parameter("bv", f"{-vsb:.12g}")

        if not dc_mapping and not noise_mapping:
            return output

        simulator = self.simulator
        if dc_mapping:
            self.config.outvar_mapping = self.config.OUTVARS
            analysis = simulator.dc(
                Vd=slice(self.config.vds_min, self.config.vds_max, self.config.vds_step),
                Vg=slice(self.config.vgs_min, self.config.vgs_max, self.config.vgs_step),
            )
            for key in dc_mapping:
                output[key][:, :] = self._grid_values(analysis, key, shape)

        if noise_mapping:
            self.config.outvar_mapping = self.config.OUTVARS_NOISE
            analysis = simulator.noise(
                "n", "0", "Vg", "lin", 1, 1, 1,
                sweep_parameters={
                    "Vd": slice(self.config.vds_min, self.config.vds_max, self.config.vds_step),
                    "Vg": slice(self.config.vgs_min, self.config.vgs_max, self.config.vgs_step),
                },
            )
            for key in noise_mapping:
                output[key][:, :] = self._grid_values(analysis, key, shape)

        return output

    @staticmethod
    def _analysis_values(analysis, key: str) -> np.ndarray:
        try:
            signal = analysis[key]
        except (IndexError, KeyError) as exc:
            available = sorted(
                (*analysis.nodes, *analysis.branches, *analysis.internal_parameters)
            )
            raise KeyError(
                f"Spectre result does not contain {key!r}; available signals: {available}"
            ) from exc
        return np.asarray(signal, dtype=float).reshape(-1)

    @classmethod
    def _grid_values(cls, analysis, key: str, shape: tuple[int, int]) -> np.ndarray:
        """Convert outer-VDS/inner-VGS PSF samples into ``[VGS, VDS]`` order."""
        values = cls._analysis_values(analysis, key)
        expected = shape[0] * shape[1]
        if values.size != expected:
            raise RuntimeError(
                f"Spectre signal {key!r} returned {values.size} samples; expected "
                f"{expected} for a {shape[0]} x {shape[1]} VGS/VDS sweep"
            )
        return values.reshape(shape[1], shape[0]).T
