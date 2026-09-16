import torch
import h5py
from omegaconf import OmegaConf

def _initialize_variables_and_read_objects(particle):
    # variables from yaml
    variable_defs = OmegaConf.to_container(OmegaConf.load(particle.variables), resolve=True)
    for name, info in variable_defs.items():
        particle.add_variable(particle, name)
        particle.info_variables[name] = {"order": info["order"], "dtype": info["dtype"],}

    # create _initial and _SPH variables for physical properties
    for _obj in particle.objects:
        with h5py.File(_obj["path"], "r") as f:
            for p_key in f["properties"].attrs.keys():
                for name in [f"{p_key}_initial", f"{p_key}_SPH"]:
                    particle.add_variable(particle, name)
                    particle.info_variables[name] = {"order": 0, "dtype": "float"}

    # read object
    for _obj in particle.objects:
        id   = _obj["id"]
        key  = _obj["key"]
        path = _obj["path"]

        with h5py.File(path, "r") as f:
            # assert for hdf5 structure
            assert "properties" in f, f"[{key}] HDF5 must contain group 'properties'"
            assert "metadata" in f, f"[{key}] HDF5 must contain group 'metadata'"
            assert "tensor"   in f, f"[{key}] HDF5 must contain group 'tensor'"

            # read data
            properties = f["properties"]
            metadata   = f["metadata"]
            data       = f["tensor"]

            # assert
            _required = ["sim_dim", "particle_spacing"]
            for m in _required:
                assert m in metadata.attrs, f"[{key}] metadata must contain attr '{m}'"
            assert metadata.attrs["sim_dim"] == particle.sim_dim, (f"sim_dim mismatch for {key}")
            assert metadata.attrs["particle_spacing"] == particle.particle_spacing, (f"particle_spacing mismatch for {key}")
            assert "xyz" in data.keys(), f"[{key}] data must contain key 'xyz'"

            # set num and object_id
            num, _ = data["xyz"].shape
            setattr(particle.num,       key, num)
            setattr(particle.object_id, key, torch.full((num, 1), fill_value=id, dtype=torch.int, device=particle.device))

            # initialize yaml variables
            for name, info in particle.info_variables.items():
                # shape
                if info["order"] == 0:
                    _shape = (num, 1)
                elif info["order"] == 1:
                    _shape = (num, particle.sim_dim)
                else:
                    raise ValueError(f"Unsupported tensor order: {info['order']}")

                # dtype
                if info["dtype"] == "bool":
                    _dtype = torch.bool
                elif info["dtype"] == "float":
                    _dtype = particle.dtype
                else:
                    raise ValueError(f"Unsupported variable dtype: {info['dtype']}")

                # save by zero
                obj = getattr(particle, name)
                setattr(obj, key, torch.zeros(_shape, dtype=_dtype, device=particle.device))

            # overwrite with tensor data from initial condition
            for d_key in data.keys():
                obj = getattr(particle, d_key)
                current = getattr(obj, key)
                value = torch.as_tensor(data[d_key][()], dtype=current.dtype, device=particle.device)
                assert value.shape == current.shape, (f"[{key}] tensor '{d_key}' shape mismatch: "f"got {tuple(value.shape)}, expected {tuple(current.shape)}")
                setattr(obj, key, value)

            # physical properties
            for p_key in properties.attrs.keys():
                for name in [p_key, f"{p_key}_initial", f"{p_key}_SPH"]:
                    obj = getattr(particle, name)
                    value = torch.full((num, 1), fill_value=properties.attrs[p_key], dtype=particle.dtype, device=particle.device)
                    setattr(obj, key, value)
