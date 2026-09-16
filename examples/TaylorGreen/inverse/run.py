import argparse
import importlib
import importlib.util
from pathlib import Path
import sys
from omegaconf import OmegaConf
from tqdm import tqdm

def main(cfg_path):
    # load config
    cfg = OmegaConf.load(cfg_path)

    # import modules of solver and simulation state
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    solver_spec = importlib.util.spec_from_file_location("solver_module", cfg.solver)
    solver_module = importlib.util.module_from_spec(solver_spec)
    solver_spec.loader.exec_module(solver_module)

    state_module = importlib.import_module("craft_sph.sph_simulation_state")

    # prepare particle and solver instance
    particle = state_module.SPHSimulationState(cfg)
    SPH = solver_module.Solver(particle)

    # main loop
    pbar = tqdm(
        total=int(cfg.epoch),
        desc="Epoch",
        leave=False,
        bar_format="{l_bar}{bar}| {percentage:3.0f}% [{elapsed}<{remaining}, {postfix}]",
    )
    for epoch in range(1, int(cfg.epoch) + 1):
        SPH.step(epoch=epoch)
        pbar.update(1)
        pbar.set_postfix_str(f"epoch={particle.current_step:8d}")
    pbar.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=str, help="Path to config file")
    args = parser.parse_args()

    main(args.config)
