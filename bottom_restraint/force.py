import numpy as np

import hoomd
from hoomd.md.force import Force
from hoomd.data.parameterdicts import ParameterDict

from . import _bottom_restraint


class BottomYRotationRestraint(Force):
    """
    C++/CUDA restraint on selected bottom-center particles.

    Python finds particles of type `bottom_type` and passes their tags to C++.

    Restraint:
        F_y   = -k_y     * (y - y0)
        tau_z = -k_theta * dtheta

    x translation remains free.
    """

    def __init__(self, bottom_type="bottom_center", k_y=100.0, k_theta=100.0):
        super().__init__()

        params = ParameterDict(
            bottom_type=str,
            k_y=float,
            k_theta=float,
        )
        params["bottom_type"] = bottom_type
        params["k_y"] = k_y
        params["k_theta"] = k_theta

        self._param_dict.update(params)

    def _attach_hook(self):
        snap = self._simulation.state.get_snapshot()

        if snap.communicator.rank == 0:
            ptypes = list(snap.particles.types)

            print("[BottomYRotationRestraint] Particle types:", ptypes)

            if self.bottom_type not in ptypes:
                raise RuntimeError(
                    f"bottom_type={self.bottom_type!r} not found. "
                    f"Available particle types are: {ptypes}"
                )

            bottom_typeid = ptypes.index(self.bottom_type)

            typeid = np.asarray(snap.particles.typeid)
            mask = typeid == bottom_typeid

            # In a full HOOMD snapshot, tags are normally implicit:
            # 0, 1, ..., N-1.
            bottom_tags = np.arange(snap.particles.N, dtype=np.uint32)[mask]

            print(
                f"[BottomYRotationRestraint] Found {len(bottom_tags)} "
                f"particles of type {self.bottom_type}"
            )
        else:
            bottom_tags = np.zeros(0, dtype=np.uint32)

        self._cpp_obj = _bottom_restraint.BottomYRotationRestraint(
            self._simulation.state._cpp_sys_def,
            bottom_tags,
            self.k_y,
            self.k_theta,
        )

        super()._attach_hook()

    def _param_dict_setitem_hook(self, key, value):
        super()._param_dict_setitem_hook(key, value)

        if self._attached and key in ("k_y", "k_theta"):
            self._cpp_obj.setParams(self.k_y, self.k_theta)