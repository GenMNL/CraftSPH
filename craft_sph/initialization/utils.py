import os
import pickle
import shutil

def _restart_particle(particle):
    restart = particle.restart
    if not restart.enabled:
        particle._restart_step = None
        return False

    with open(restart.path, mode="rb") as f:
        loaded_particle = pickle.load(f)

    restart_step = loaded_particle.current_step
    particle.__dict__.update(loaded_particle.__dict__)
    particle.restart = restart
    particle._restart_step = restart_step
    particle._csv_cleaned_paths = set()
    return True

def _create_save_dir(particle):
    # save dir
    os.makedirs(f"{particle.save_dir}/log", exist_ok=True)

    # backup
    if particle.backup == True:
        if os.path.exists("backup"):
            shutil.rmtree("backup")
            os.makedirs("backup", exist_ok=True)
