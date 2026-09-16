import csv
import os
import numpy as np
import torch


def _save_csv(particle, filename:str, header:list, value):
    # variables
    if torch.is_tensor(value):
        value = value.detach().to("cpu").numpy()
    value = np.asarray(value).reshape(-1)
    assert len(header) == value.shape[0], "The number of headers must match the number of values."

    # header
    csv_header = ["step", "time", "dt"] + [str(h) for h in header]

    # row
    row = [particle.current_step, float(particle.total_time), float(particle.dt)]
    row += value.astype(float).tolist()

    # path
    output_dir = getattr(particle, "result_dir", particle.save_dir)
    save_path = os.path.join(output_dir, filename)

    # clean restart data
    restart_step = getattr(particle, "_restart_step", None)
    if particle.current_step == 1 or not os.path.exists(save_path):
        mode = "w"
    else:
        mode = "a"
        cleaned_paths = getattr(particle, "_csv_cleaned_paths", set())
        if restart_step is not None and save_path not in cleaned_paths and os.path.exists(save_path):
            rows = []
            with open(save_path, mode="r", newline="") as f:
                reader = csv.reader(f)
                for old_row in reader:
                    if old_row == csv_header:
                        rows.append(old_row)
                    elif len(old_row) == len(row) and old_row[0].isdigit() and int(old_row[0]) <= restart_step:
                        rows.append(old_row)

            with open(save_path, mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(rows)

            cleaned_paths.add(save_path)
            particle._csv_cleaned_paths = cleaned_paths

    # save
    header_rows = [csv_header]*int(mode == "w")
    with open(save_path, mode, newline="") as f:
        writer = csv.writer(f)
        writer.writerows(header_rows + [row])

    if restart_step is not None and mode == "w":
        cleaned_paths = getattr(particle, "_csv_cleaned_paths", set())
        cleaned_paths.add(save_path)
        particle._csv_cleaned_paths = cleaned_paths
