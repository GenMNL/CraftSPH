import torch
import argparse
from tqdm import tqdm
from omegaconf import OmegaConf
import importlib
import importlib.util

def main(cfg_path):
    # load config
    cfg = OmegaConf.load(cfg_path)

    # import modules of solver and simulation state
    solver_spec = importlib.util.spec_from_file_location("solver_module", cfg.solver)
    solver_module = importlib.util.module_from_spec(solver_spec)
    solver_spec.loader.exec_module(solver_module)

    state_module = importlib.import_module("craft_sph.sph_simulation_state")

    # prepare particle and solver instance
    particle = state_module.SPHSimulationState(cfg)
    SPH = solver_module.Solver(particle)

    # main loop
    pbar = tqdm(
        total=cfg.end_time,
        initial=particle.total_time,
        desc="Time",
        leave=False,
        bar_format="{l_bar}{bar}| {percentage:3.0f}% [{elapsed}<{remaining}{postfix}]",
    )
    while particle.total_time + particle.eta < cfg.end_time:
        SPH.step()
        pbar.update(min(float(particle.total_time), float(cfg.end_time)) - pbar.n)
        pbar.set_postfix_str(f"step={particle.current_step:8d} time={particle.total_time:12.6e} dt={particle.dt:10.3e}")
    pbar.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help="Path to config file (e.g. examples/Poiseuille/ISPH.yaml)")
    args = parser.parse_args()

    main(args.config)
