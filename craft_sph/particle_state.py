from collections.abc import Mapping
import torch
from .utils.variable import _Variable, initialize_variable

class ParticleState():
    def __init__(
        self,
        xyz: torch.Tensor | Mapping[str, torch.Tensor],
        *,
        h: int | float | torch.Tensor,
        fields: Mapping[str, torch.Tensor | Mapping[str, torch.Tensor]] | None = None,
        kernel: str | None = None,
        operator: str | None = None,
        object_sets: Mapping[str, list[str]] | None = None,
        particle_spacing: float | None = None,
        bucket_spacing: float | None = None,
        linear_solver: str | None = None,
        preconditioning: str | None = None,
    ):
        # read xyz
        if torch.is_tensor(xyz):
            xyz = {"source": xyz}
        elif isinstance(xyz, Mapping):
            xyz = dict(xyz)
        else:
            raise TypeError("'xyz' must be a tensor or a mapping of tensors.")

        # check xyz
        if not xyz:
            raise ValueError("'xyz' must contain at least one particle object.")
        if any(not isinstance(key, str) or key.startswith("_") or "." in key or key == "object_sets" for key in xyz):
            raise ValueError("Particle object names must be public, non-nested strings.")
        first_xyz = next(iter(xyz.values()))
        if not torch.is_tensor(first_xyz) or first_xyz.ndim != 2 or not first_xyz.is_floating_point():
            raise ValueError("Particle coordinates must be two-dimensional floating-point tensors.")
        if first_xyz.shape[1] not in (2, 3):
            raise ValueError("Particle coordinates must be two- or three-dimensional.")

        # check common tensor information
        for key, value in xyz.items():
            if not torch.is_tensor(value) or value.ndim != 2 or not value.is_floating_point():
                raise ValueError(f"Coordinates for '{key}' must be a two-dimensional floating-point tensor.")
            if value.shape[1] != first_xyz.shape[1] or value.dtype != first_xyz.dtype or value.device != first_xyz.device:
                raise ValueError("All particle coordinates must have the same dimension, dtype, and device.")

        # check object sets
        if object_sets is None:
            object_sets = {}
        elif not isinstance(object_sets, Mapping):
            raise TypeError("'object_sets' must be a mapping of object names.")
        else:
            object_sets = {key: list(value) for key, value in object_sets.items()}

        # check reserved object set
        if "_all" in object_sets:
            raise ValueError("'_all' is created automatically and must not be specified.")

        # check object set members
        for key, members in object_sets.items():
            if not isinstance(key, str) or key.startswith("_") or "." in key or key == "object_sets":
                raise ValueError(f"Invalid particle object set '{key}'.")
            if key in xyz or not members:
                raise ValueError(f"Invalid particle object set '{key}'.")
            if len(members) != len(set(members)):
                raise ValueError(f"Invalid particle object set '{key}'.")
            if any(member not in xyz for member in members):
                raise ValueError(f"Invalid particle object set '{key}'.")

        # object sets
        self.object_sets = object_sets
        self.object_sets["_all"] = []
        self.object_keys = []
        for key in xyz:
            self.object_keys.append(key)
            self.object_sets["_all"].append(key)

        # info list
        self.sim_dim = first_xyz.shape[1]
        self.dtype = first_xyz.dtype
        self.device = first_xyz.device
        self.info_variables = {}

        # basic variables
        self.add_variable(self, "num")
        self.add_variable(self, "xyz")
        self.add_variable(self, "neighbor")
        self.add_variable(self, "bucket_indices")

        # initialization
        for key, value in xyz.items():
            setattr(self.num, key, value.shape[0])
            setattr(self.xyz, key, value)

        # check numerical information
        if kernel is None:
            raise ValueError("'kernel' must be specified.")
        if operator is None:
            raise ValueError("'operator' must be specified.")
        if torch.is_tensor(h):
            if h.ndim != 0 or not h.is_floating_point() or h.dtype != self.dtype or h.device != self.device:
                raise ValueError("'h' must be a floating-point scalar with the particle dtype and device.")
        elif not isinstance(h, (int, float)):
            raise TypeError("'h' must be a positive number or scalar tensor.")
        if h <= 0:
            raise ValueError("'h' must be positive.")

        # numerical information
        self.operator = operator
        self.linear_solver = linear_solver
        self.preconditioning = preconditioning
        self.particle_spacing = particle_spacing

        # kernel info
        self.h = h
        self.kernel = kernel
        if kernel in ["quintic", "gaussian"]:
            self.kernel_radius = 3*self.h
        elif kernel in ["cubic", "wendland", "wendland_c2", "wendland_c4"]:
            self.kernel_radius = 2*self.h
        elif kernel in ["spiky", "poly6"]:
            self.kernel_radius = self.h
        else:
            raise ValueError("Incorrect kernel name.")
        self.bucket_spacing = self.kernel_radius if bucket_spacing is None else bucket_spacing
        self.eta = 0.0001*(self.h/2)**2

        # check fields
        if fields is None:
            fields = {}
        elif not isinstance(fields, Mapping):
            raise TypeError("'fields' must be a mapping of field names to tensors.")

        # fields
        for name, values in fields.items():
            self.add_field(name, values)

    def add_field(self, name: str, values: torch.Tensor | Mapping[str, torch.Tensor]):
        # read field
        if torch.is_tensor(values):
            if len(self.object_keys) != 1:
                raise ValueError("A field tensor can be used only with one particle object.")
            values = {self.object_keys[0]: values}
        elif isinstance(values, Mapping):
            values = dict(values)
        else:
            raise TypeError("Field values must be a tensor or a mapping of tensors.")

        # check field
        if not isinstance(name, str) or name.startswith("_") or "." in name or hasattr(self, name):
            raise ValueError(f"Invalid or reserved field name '{name}'.")
        if set(values) != set(self.object_keys):
            raise ValueError(f"Field '{name}' must define every particle object.")

        # create field
        variable = _Variable(self.object_sets)
        for key, value in values.items():
            if not torch.is_tensor(value) or value.ndim != 2:
                raise ValueError(f"Field '{name}.{key}' must be a two-dimensional tensor.")
            if value.shape[0] != getattr(self.num, key) or value.device != self.device:
                raise ValueError(f"Field '{name}.{key}' has an incompatible shape or device.")
            if value.is_floating_point() and value.dtype != self.dtype:
                raise ValueError(f"Field '{name}.{key}' must use the particle dtype.")
            setattr(variable, key, value)
        setattr(self, name, variable)

    def add_variable(self, obj: object, name: str, order: int | None = None, dtype: str | None = None):
        # assert
        assert (order is None and dtype is None) or (order is not None and dtype is not None), "'order' and 'dtype' must be specified together."
        assert (order is None and dtype is None) or (obj is self), "'order' and 'dtype' can be specified only for particle variables."

        # create variable
        variable = _Variable(self.object_sets)
        setattr(obj, name, variable)

        # add variable without tensor
        if order is None and dtype is None:
            return

        # add variable with tensor
        self.info_variables[name] = {"order": order, "dtype": dtype}
        initialize_variable(self, variable, order, dtype)

    def set_xyz_mask(self, mask_name: str, obj_key: str, center: torch.Tensor, radius: float | torch.Tensor):
        # create or check mask variable
        if not hasattr(self, mask_name):
            self.add_variable(self, mask_name, order=0, dtype="bool")
        else:
            info = self.info_variables.get(mask_name)
            assert info == {"order": 0, "dtype": "bool"}, f"{mask_name} must be a bool mask variable."

        # make xyz mask
        xyz = getattr(self.xyz, obj_key)
        distance = torch.linalg.vector_norm(xyz - center, dim=1, keepdim=True)
        mask = distance <= radius
        setattr(getattr(self, mask_name), obj_key, mask)
