import h5py
import numpy as np


def create_uniform_3x3_sensor():
    points = np.linspace(0.25, 0.75, 3)
    x, y = np.meshgrid(points, points, indexing="xy")
    return np.stack([x.ravel(), y.ravel()], axis=1)


if __name__ == "__main__":
    xyz = create_uniform_3x3_sensor()

    with h5py.File("sensor.h5", "w") as f:
        metadata = f.create_group("metadata")
        metadata.attrs["sim_dim"] = 2
        metadata.attrs["particle_spacing"] = 2e-2
        metadata.attrs["num_particles"] = xyz.shape[0]
        metadata.attrs["num_points"] = xyz.shape[0]

        properties = f.create_group("properties")
        properties.attrs["m"] = 0.0
        properties.attrs["nu"] = 1e-2
        properties.attrs["rho"] = 1.0

        tensor = f.create_group("tensor")
        tensor.create_dataset("xyz", data=xyz, compression="gzip", compression_opts=4)
