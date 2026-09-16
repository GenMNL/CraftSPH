import torch
import os
from tqdm import tqdm
from omegaconf import OmegaConf
from .neighbor_search import NeighborSearch
from .particle_state import ParticleState
from .save import save_vtk
from .initialization.utils import _create_save_dir, _restart_particle
from .initialization.read_object import _initialize_variables_and_read_objects
from .initialization.assert_for_yaml import _check_config_information

class SPHSimulationState(ParticleState):
    def __init__(self, cfg):
        # check
        _check_config_information(cfg)

        # read config
        for key, value in cfg.items():
            setattr(self, key, value)

        # restart
        if _restart_particle(self):
            return

        # create save dir (and backup if need)
        _create_save_dir(self)

        # object sets
        if self.object_sets is None:
            self.object_sets = {}
        self.object_sets["_all"] = []
        self.object_keys = []
        for obj_dict in self.objects:
            key = obj_dict["key"]
            self.object_keys.append(key)
            self.object_sets["_all"].append(key)

        # info list
        self.dtype          = getattr(torch, self.dtype)
        self.save_step      = 0
        self.total_time     = 0.0
        self.current_step   = 0
        self.next_save_time = 0.0

        # basic variables
        self.info_variables = {}
        self.add_variable(self, "num")
        self.add_variable(self, "xyz")
        self.add_variable(self, "inter")
        self.add_variable(self, "splash")
        self.add_variable(self, "neighbor")
        self.add_variable(self, "object_id")
        self.add_variable(self, "sub_splash")
        self.add_variable(self, "bias_vector")
        self.add_variable(self, "free_surface")
        self.add_variable(self, "normal_vector")
        self.add_variable(self, "bucket_indices")
        self.add_variable(self, "sub_free_surface")
        self.add_variable(self, "surface_signed_distance")
        self.info_variables["xyz"]                     = {"order":1, "dtype":"float"}
        self.info_variables["inter"]                   = {"order":0, "dtype":"bool"}
        self.info_variables["splash"]                  = {"order":0, "dtype":"bool"}
        self.info_variables["sub_splash"]              = {"order":0, "dtype":"bool"}
        self.info_variables["bias_vector"]             = {"order":1, "dtype":"float"}
        self.info_variables["free_surface"]            = {"order":0, "dtype":"bool"}
        self.info_variables["normal_vector"]           = {"order":1, "dtype":"float"}
        self.info_variables["sub_free_surface"]        = {"order":0, "dtype":"bool"}
        self.info_variables["surface_signed_distance"] = {"order":0, "dtype":"float"}

        # initialization
        _initialize_variables_and_read_objects(self)

        # broken detection metrix
        self._initial_domain_length = torch.linalg.norm(torch.max(self.xyz._all, dim=0).values - torch.min(self.xyz._all, dim=0).values)

        # kernel info
        self.h = cfg.smoothing_length_factor*self.particle_spacing
        if cfg.kernel in ["quintic", "gaussian"]:
            self.kernel_radius = 3*self.h
        elif cfg.kernel in ["cubic", "wendland", "wendland_c2", "wendland_c4"]:
            self.kernel_radius = 2*self.h
        elif cfg.kernel in ["spiky", "poly6"]:
            self.kernel_radius = self.h
        else:
            raise ValueError("Incorrect kernel name.")
        self.bucket_spacing   = cfg.bucket_spacing_factor*self.kernel_radius # space of background cell
        self.eta              = 0.0001*(self.h/2)**2

        # save
        save_vtk(self)
        cfg_path = os.path.join(cfg.save_dir, "log", "config")
        with open(cfg_path, 'w') as f:
            OmegaConf.save(config=cfg, f=f)

    def dt_from_constraints(self, velocity:str=None, acceleration:str=None, viscosity:str=None):
        dt_list = []

        # dt_max
        if "upper" in self.dt_constraints:
            dt_list.append(torch.as_tensor(self.dt_constraints["upper"], dtype=self.dtype, device=self.device))

        # C*h/u_max
        if "advection" in self.dt_constraints:
            assert velocity is not None, "'velocity' must be specified for the 'advection' time-step constraint."
            u = getattr(self, velocity)
            max_u = torch.linalg.vector_norm(u._all, dim=-1).max()
            dt_list.append(self.dt_constraints["advection"]*self.h/(max_u + self.eta))

        # C*h/(sound_speed + u_max)
        if "acoustic" in self.dt_constraints:
            assert velocity is not None, "'velocity' must be specified for the 'acoustic' time-step constraint."
            u = getattr(self, velocity)
            max_u = torch.linalg.vector_norm(u._all, dim=-1).max()
            dt_list.append(self.dt_constraints["acoustic"]*self.h/(self.sound_speed + max_u + self.eta))

        # C*sqrt(h/a_max)
        if "acceleration" in self.dt_constraints:
            assert acceleration is not None, "'acceleration' must be specified for the 'acceleration' time-step constraint."
            a = getattr(self, acceleration)
            max_a = torch.linalg.vector_norm(a._all, dim=-1).max()
            dt_list.append(self.dt_constraints["acceleration"]*torch.sqrt(self.h/(max_a + self.eta)))

        # C*h^2/(nu_max)
        if "viscous_diffusion" in self.dt_constraints:
            assert viscosity is not None, "'viscosity' must be specified for the 'viscous_diffusion' time-step constraint."
            nu = getattr(self, viscosity)
            max_nu = torch.abs(nu._all).max()
            dt_list.append(self.dt_constraints["viscous_diffusion"]*self.h**2/(max_nu + self.eta))

        self.dt = float(torch.as_tensor(min(dt_list)).detach().cpu())

        # Clamp dt to finish exactly at end_time
        remaining_time = self.end_time - self.total_time
        if remaining_time > self.eta:
            self.dt = min(self.dt, remaining_time)

    def start_step(self, velocity:str=None, acceleration:str=None, viscosity:str=None):
        if not self.fixed_time_step:
            self.dt_from_constraints(velocity=velocity, acceleration=acceleration, viscosity=viscosity)

        NeighborSearch.update_bucket(self)
        self.current_step += 1
        self.total_time += self.dt

    def end_step(self):
        # output information
        if self.out_log:
            msg = self.out_log.format(**vars(self))
            tqdm.write(msg)

        # save
        save_vtk(self)

        # detect broken
        self.detect_broken()

    def detect_broken(self):
        # detect explosion
        domain_length = torch.linalg.norm(torch.max(self.xyz._all, dim=0).values - torch.min(self.xyz._all, dim=0).values)
        domain_ratio = domain_length/(self._initial_domain_length + self.eta)
        if domain_ratio > 10.0:
            raise RuntimeError(f"Simulation diverged: Particle explosion detected.")

        # detect Nan or Inf
        for key in self.object_keys:
            xyz = getattr(self.xyz, key)

            # Nan
            nan_mask = torch.isnan(xyz)
            if nan_mask.any():
                idx = torch.nonzero(nan_mask, as_tuple=False)[0]
                raise RuntimeError(f"NaN detected in {key} at index {tuple(idx.tolist())}")

            # Inf
            inf_mask = torch.isinf(xyz)
            if inf_mask.any():
                idx = torch.nonzero(inf_mask, as_tuple=False)[0]
                raise RuntimeError(f"Inf detected in {key} at index {tuple(idx.tolist())}")
