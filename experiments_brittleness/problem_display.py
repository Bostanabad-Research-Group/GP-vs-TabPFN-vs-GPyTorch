"""Benchmark problem labels — keep in sync with IDETC_create_tables.PROBLEM_DISPLAY."""

PROBLEM_DISPLAY = {
    "buckling": "Buckling",
    "borehole": "Borehole",
    "wing": "Wing",
    "ackley": "Ackley",
    "griewank": "Griewank",
    "zakharov": "Zakharov",
    "dixon_price": "Dixon--Price",
    "rosenbrock": "Rosenbrock",
    "chirp": "Chirp",
    "damped_sine": "Damped Sine",
    "discontinuity": "Discontinuity",
    "localized_bump": "Localized Bump",
    "triangle_wave": "Triangle Wave",
}


def problem_tex_name(key: str) -> str:
    return PROBLEM_DISPLAY.get(str(key), str(key).replace("_", " ").title())