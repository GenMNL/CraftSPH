def _check_required_argument(name, value, method, context=None):
    if value is None:
        message = f"{name} is required for {method}"
        if context is not None:
            message = f"{message} {context}"
        raise ValueError(message)
    return value


class TimeIntegration():

    @staticmethod
    def Euler(y, k1, dt):
        return y + dt*k1

    @staticmethod
    def RK2_Heun(y0, dt, stage, k1=None, k2=None):
        if stage == 1:
            k1 = _check_required_argument("k1", k1, "RK2_Heun", f"stage {stage}")
            return y0 + dt*k1

        if stage == 2:
            k1 = _check_required_argument("k1", k1, "RK2_Heun", f"stage {stage}")
            k2 = _check_required_argument("k2", k2, "RK2_Heun", f"stage {stage}")
            return y0 + 0.5*dt*(k1 + k2)

        raise ValueError("stage must be 1 or 2 for RK2_Heun")

    @staticmethod
    def RK2_midpoint(y0, dt, stage, k1=None, k2=None):
        if stage == 1:
            k1 = _check_required_argument("k1", k1, "RK2_midpoint", f"stage {stage}")
            return y0 + 0.5*dt*k1

        if stage == 2:
            k2 = _check_required_argument("k2", k2, "RK2_midpoint", f"stage {stage}")
            return y0 + dt*k2

        raise ValueError("stage must be 1 or 2 for RK2_midpoint")

    @staticmethod
    def RK4(y0, dt, stage, k1=None, k2=None, k3=None, k4=None):
        if stage == 1:
            k1 = _check_required_argument("k1", k1, "RK4", f"stage {stage}")
            return y0 + 0.5*dt*k1

        if stage == 2:
            k2 = _check_required_argument("k2", k2, "RK4", f"stage {stage}")
            return y0 + 0.5*dt*k2

        if stage == 3:
            k3 = _check_required_argument("k3", k3, "RK4", f"stage {stage}")
            return y0 + dt*k3

        if stage == 4:
            k1 = _check_required_argument("k1", k1, "RK4", f"stage {stage}")
            k2 = _check_required_argument("k2", k2, "RK4", f"stage {stage}")
            k3 = _check_required_argument("k3", k3, "RK4", f"stage {stage}")
            k4 = _check_required_argument("k4", k4, "RK4", f"stage {stage}")
            return y0 + dt*(k1 + 2*k2 + 2*k3 + k4)/6.0

        raise ValueError("stage must be 1, 2, 3 or 4 for RK4")

    @staticmethod
    def Adams_Bashforth2(y, dt, k1=None, k0=None):
        k1 = _check_required_argument("k1", k1, "Adams_Bashforth2")
        k0 = _check_required_argument("k0", k0, "Adams_Bashforth2")
        return y + dt*(1.5*k1 - 0.5*k0)
