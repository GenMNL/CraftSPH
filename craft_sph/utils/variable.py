import torch


def initialize_variable(particle, variable, order, dtype):
    for key in particle.object_keys:
        num = getattr(particle.num, key)

        # order
        if order == 0:
            _shape = (num, 1)
        elif order == 1:
            _shape = (num, particle.sim_dim)
        else:
            raise ValueError(f"Unsupported tensor order: {order}")

        # dtype
        if dtype == "bool":
            _dtype = torch.bool
        elif dtype == "float":
            _dtype = particle.dtype
        elif dtype == "int":
            _dtype = torch.int
        else:
            raise ValueError(f"Unsupported variable dtype: {dtype}")

        setattr(variable, key, torch.zeros(_shape, dtype=_dtype, device=particle.device))


class _Variable():
    def __init__(self, object_sets):
        self.object_sets = object_sets

    def __getattr__(self, set_key):
        object_sets = self.__dict__.get("object_sets")
        if object_sets is None or set_key not in object_sets:
            raise AttributeError(f"{set_key} is not defined.")

        obj_keys = object_sets[set_key]
        values = [getattr(self, obj_key) for obj_key in obj_keys]

        if isinstance(values[0], int):
            return sum(values)

        return torch.concat(values, dim=0)

    def __setattr__(self, name, value):
        # for the initialization
        if "object_sets" not in self.__dict__:
            super().__setattr__(name, value)
            return

        # setattr for set object
        if name in self.object_sets:
            obj_keys = self.object_sets[name]

            # get sizes of each object
            num_particles_each_object = []
            for key in obj_keys:
                N_obj, _ = getattr(self, key).shape
                num_particles_each_object.append(N_obj)
            num_particles_set = sum(num_particles_each_object)

            # assertion
            N_value, _ = value.shape
            assert N_value == num_particles_set, f"Size mismatch in set assignment '{name}': got {N_value} particles, expected {num_particles_set} particles"

            # split
            splits = torch.split(value, num_particles_each_object, dim=0)
            for key, data in zip(obj_keys, splits):
                super().__setattr__(key, data)

        # setattr for single object
        else:
            super().__setattr__(name, value)
