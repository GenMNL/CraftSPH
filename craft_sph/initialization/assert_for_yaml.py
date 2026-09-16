from omegaconf import DictConfig, ListConfig, OmegaConf

def _check_config_information(cfg):
    # required information in config file
    _required = {
        "dt"                     : [float, None],
        "dtype"                  : str,
        "solver"                 : str,
        "backup"                 : bool,
        "device"                 : str,
        "kernel"                 : str,
        "objects"                : list,
        "sim_dim"                : int,
        "out_log"                : [str, None],
        "restart"                : {"enabled": bool, "path": [str, None]},
        "operator"               : str,
        "save_dir"               : str,
        "end_time"               : float,
        "variables"              : str,
        "save_names"             : [list, None],
        "object_sets"            : [dict, None],
        "save_values"            : [list, None],
        "sound_speed"            : [float, None],
        "save_objects"           : list,
        "save_interval"          : float,
        "linear_solver"          : [str, None],
        "fixed_time_step"        : bool,
        "preconditioning"        : [str, None],
        "particle_spacing"       : float,
        "bucket_spacing_factor"  : float,
        "smoothing_length_factor": float,
        "dt_constraints"         : dict,
    }

    # assert for config keys
    for key in cfg.keys():
        assert not key.startswith("_"), f"Config key '{key}' must not start with '_'."

    # assert for config
    for key, expected_type in _required.items():
        assert key in cfg, f"'{key}' must be specified in config file."
        _check_value(key, cfg[key], expected_type)

    assert cfg.sim_dim in (2, 3), "'sim_dim' must be 2 or 3."
    assert cfg.end_time > 0.0, "'end_time' must be positive."
    assert cfg.save_interval > 0.0, "'save_interval' must be positive."
    assert cfg.particle_spacing > 0.0, "'particle_spacing' must be positive."
    assert cfg.bucket_spacing_factor >= 1.0, "'bucket_spacing_factor' must be greater than or equal to 1.0."
    assert cfg.smoothing_length_factor >= 1.0, "'smoothing_length_factor' must be greater than or equal to 1.0."
    if cfg.sound_speed is not None:
        assert cfg.sound_speed > 0.0, "'sound_speed' must be positive."

    # assert for restart
    if cfg.restart.enabled:
        assert cfg.restart.path is not None, "'restart.path' must be specified when 'restart.enabled' is true."
    else:
        assert cfg.restart.path is None, "'restart.path' must be null when 'restart.enabled' is false."

    # assert for fixed time step
    if cfg.fixed_time_step:
        assert cfg.dt is not None, "'dt' must be specified when 'fixed_time_step' is true."
        assert cfg.dt > 0.0, "'dt' must be positive when 'fixed_time_step' is true."
        assert not cfg.dt_constraints, "'dt_constraints' must be empty when 'fixed_time_step' is true."
        _check_divisible_by_dt("end_time", cfg.end_time, cfg.dt)
        _check_divisible_by_dt("save_interval", cfg.save_interval, cfg.dt)

    # assert for unfixed time step
    else:
        assert cfg.dt is None, "'dt' must be null when 'fixed_time_step' is false."
        assert cfg.dt_constraints, "'dt_constraints' must contain at least one condition when 'fixed_time_step' is false."

        supported_constraints = {"upper", "advection", "acoustic", "acceleration", "viscous_diffusion"}
        for name, value in cfg.dt_constraints.items():
            assert name in supported_constraints, f"Unknown time-step constraint: '{name}'."
            _check_value(f"dt_constraints.{name}", value, float)
            assert value > 0.0, f"'dt_constraints.{name}' must be positive."

        if "acoustic" in cfg.dt_constraints:
            assert cfg.sound_speed is not None, "'sound_speed' must be specified for the 'acoustic' time-step constraint."

    # assert for object defined in config
    for i, obj in enumerate(cfg.objects):
        _check_value(f"objects[{i}]", obj, {"id": int, "key": str, "path": str})

    # assert for variables name
    _reserved_variables = {
        "num",
        "xyz",
        "_tmp",
        "inter",
        "splash",
        "neighbor",
        "_tmp_x2y",
        "object_id",
        "sub_splash",
        "bias_vector",
        "free_surface",
        "normal_vector",
        "bucket_indices",
        "sub_free_surface",
        "surface_signed_distance",
    }
    variable_defs = OmegaConf.to_container(OmegaConf.load(cfg.variables), resolve=True)

    # assert for reserved variable name
    for name in variable_defs.keys():
        assert name not in cfg, f"'{name}' conflicts with a configuration key."
        assert name not in _reserved_variables, f"'{name}' is reserved variable name."
        assert "." not in name, f"Nested variable name is not supported: '{name}'."
        assert not name.endswith("_initial"), f"'{name}' uses reserved suffix '_initial'."
        assert not name.endswith("_SPH"), f"'{name}' uses reserved suffix '_SPH'."

def _match_type(value, expected_type):
    if expected_type is None:
        return value is None
    if expected_type is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type is str:
        return isinstance(value, str)
    if expected_type is float:
        return isinstance(value, float) and not isinstance(value, bool)
    if expected_type is bool:
        return isinstance(value, bool)
    if expected_type is list:
        return isinstance(value, (list, ListConfig))
    if expected_type is dict:
        return isinstance(value, (dict, DictConfig))
    return False

def _check_value(name, value, expected_type):
    # assert for list
    if isinstance(expected_type, list):
        assert any(_match_type(value, t) for t in expected_type), f"'{name}' has invalid type."
        return

    # assert for dict
    if isinstance(expected_type, dict):
        assert isinstance(value, (dict, DictConfig)), f"'{name}' must be dict."

        # assert for child keys
        for key, child_type in expected_type.items():
            child_name = f"{name}.{key}"
            assert key in value, f"'{child_name}' must be specified in config file."
            _check_value(child_name, value[key], child_type)
        return

    # assert for other types
    assert _match_type(value, expected_type), f"'{name}' must be {expected_type.__name__}."

def _check_divisible_by_dt(name, value, dt):
    ratio = value/dt
    rounded_ratio = round(ratio)
    assert abs(ratio - rounded_ratio) <= 1.0e-9*max(1.0, abs(ratio)), \
        f"'{name}' must be divisible by 'dt' when 'fixed_time_step' is true."
