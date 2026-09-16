import torch
import numpy as np
import os
import pickle
import json
from pyevtk.hl import pointsToVTK
from .utils.module_save import _save_csv

def save_backup(particle, path):
    with open(path, mode='wb') as f:
        pickle.dump(particle, f)

def save_log_json(particle, save_path):
    info = {
        "total_time": float(particle.total_time),
        "total_step": int(particle.current_step),
        "dt": None if particle.dt is None else float(particle.dt)
    }

    with open(save_path, 'w') as f:
        json.dump(info, f, indent=2)

def save_csv_from_obj(particle, header:list, obj:str, phi:str):
    # variables
    value = getattr(getattr(particle, phi), obj).detach()
    value = value.to('cpu').numpy()
    assert len(header) == value.shape[0], "The number of sensor headers must match the number of sensor values."

    # header
    component_names = ["x", "y", "z"][:value.shape[1]]
    if value.shape[1] == 1:
        value_header = [str(h) for h in header]
    else:
        value_header = [f"{h}_{component}" for h in header for component in component_names]
    # save
    _save_csv(particle, f"00_{obj}_{phi}.csv", value_header, value)

def save_csv_from_value(particle, header:list, value:list, name:str):
    # save
    values = [v.detach().to("cpu").numpy() if torch.is_tensor(v) else v for v in value]
    _save_csv(particle, f"00_{name}.csv", header, values)

def convert_npy(tensor, flatten=True):
    arr = tensor.to('cpu').detach().numpy()
    arr = np.array(arr, order="F")
    if flatten:
        arr = arr.flatten()
    return arr.astype(np.float32)

def save_vtk(particle):
    if particle.total_time + particle.eta < particle.next_save_time:
        return

    save_values = list(particle.save_values or [])
    save_names = list(particle.save_names or [])
    assert len(save_values) == len(save_names), "Please set save_values and save_names correctly"

    # cordinate
    xyz = []
    for _obj_key in particle.save_objects:
        xyz.append(getattr(particle.xyz, _obj_key))
    xyz = torch.concat(xyz)
    xyz = convert_npy(xyz, flatten=False)
    if particle.sim_dim == 2:
        zero_array = np.zeros(xyz.shape[0], dtype=np.float32, order="F")
        xyz = np.concatenate([xyz, zero_array[:, None]], axis=1)

    # other
    save_values.append("object_id")
    save_names.append("object_id")
    data_dict = {}
    for i, key in enumerate(save_values):
        key_name_list = key.split(".")
        save_name = save_names[i]

        try:
            var = getattr(particle, key_name_list[0])
            for key_name in key_name_list[1:]:
                var = getattr(var, key_name)

            value = []
            for _obj_key in particle.save_objects:
                value.append(getattr(var, _obj_key))
            value = torch.concat(value)
            value = convert_npy(value, flatten=False)

            if value.shape[1] == 1:
                data_dict[save_name] = value[:, 0]
            elif value.shape[1] == 2:
                data_dict[save_name] = (value[:, 0], value[:, 1], zero_array)
            elif value.shape[1] == 3:
                data_dict[save_name] = (value[:, 0], value[:, 1], value[:, 2])

        except:
            raise AssertionError(f"particle.{key} is not defined.")

    # save
    vtk_path = os.path.join(particle.save_dir, str(particle.save_step))
    pointsToVTK(vtk_path,
                xyz[:, 0], xyz[:, 1], xyz[:, 2],
                data=data_dict)

    # log
    log_path = os.path.join(particle.save_dir, "log", str(particle.save_step))
    save_log_json(particle, log_path)

    # backup
    backup = getattr(particle, "backup", False)
    if backup:
        backup_path = os.path.join("./backup", f"{particle.save_step}.pickle")
        save_backup(particle, backup_path)

    particle.save_step += 1
    while particle.next_save_time <= particle.total_time + particle.eta:
        particle.next_save_time += particle.save_interval
