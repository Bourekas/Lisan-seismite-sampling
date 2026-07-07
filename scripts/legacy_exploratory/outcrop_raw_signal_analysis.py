import matplotlib.pyplot as plt
import numpy as np

outcrop_1 = {
    "Coordinates": (31.3210519, 35.3708787),
    "Sections": {
        "Section_1": [
            {"Type": "Lamina", "Thickness": 51, "ρ_L": 10, "B/D": 1.2, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.001", "Thickness": 2.8, "ρ_L": None, "B/D": 1.2, "Vorticity": 1, "Length": 115, "Avg_Vergence": 110},
            {"Type": "Lamina", "Thickness": 10.7, "ρ_L": 4, "B/D": 1.2, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Lamina", "Thickness": 36.5, "ρ_L": 3, "B/D": 0.5, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.002", "Thickness": 49, "ρ_L": None, "B/D": 1.1, "Vorticity": 3, "Length": None, "Avg_Vergence": "Unmeasurable"},
            {"Type": "Lamina", "Thickness": 1, "ρ_L": 1, "B/D": 0.05, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.003", "Thickness": 3, "ρ_L": None, "B/D": None, "Vorticity": 2, "Length": 50, "Avg_Vergence": "GET IN CLINO"},
            {"Type": "Lamina", "Thickness": 39, "ρ_L": 2, "B/D": 0.5, "Vorticity": None, "Length": None, "Avg_Vergence": None},
        ],
        "Section_2": [
            {"Type": "Lamina", "Thickness": 33, "ρ_L": 3, "B/D": 0.7, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Lamina", "Thickness": 0.6, "ρ_L": 1, "B/D": 0.05, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Lamina", "Thickness": 14, "ρ_L": 3, "B/D": 0.8, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.004", "Thickness": 2.5, "ρ_L": None, "B/D": 0.8, "Vorticity": 2, "Length": 23, "Avg_Vergence": "CLINO"},
            {"Type": "Lamina", "Thickness": 35, "ρ_L": 5, "B/D": 0.5, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.005", "Thickness": 18, "ρ_L": None, "B/D": 0.05, "Vorticity": 4, "Length": None, "Avg_Vergence": "Unmeasurable"},
            {"Type": "Lamina", "Thickness": 1, "ρ_L": 1, "B/D": 0.05, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.006", "Thickness": 12, "ρ_L": None, "B/D": None, "Vorticity": 3, "Length": None, "Avg_Vergence": "CLINO"},
            {"Type": "Lamina", "Thickness": 10, "ρ_L": 0.5, "B/D": 8, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.007", "Thickness": 11.5, "ρ_L": None, "B/D": 0.4, "Vorticity": 3, "Length": None, "Avg_Vergence": "CLINO"},
            {"Type": "Lamina", "Thickness": 17.5, "ρ_L": 7, "B/D": 0.5, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.008", "Thickness": 6, "ρ_L": None, "B/D": None, "Vorticity": 2, "Length": None, "Avg_Vergence": "CLINO"},
            {"Type": "Lamina", "Thickness": 13, "ρ_L": 5, "B/D": 0.5, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.009", "Thickness": 9, "ρ_L": None, "B/D": 1.2, "Vorticity": 1, "Length": None, "Avg_Vergence": "CLINO"},
            {"Type": "Lamina", "Thickness": 0.2, "ρ_L": 1, "B/D": 0.05, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.010", "Thickness": 12.5, "ρ_L": None, "B/D": 1.2, "Vorticity": 4, "Length": None, "Avg_Vergence": "CLINO"},
            {"Type": "Lamina", "Thickness": 1, "ρ_L": 1, "B/D": 0.05, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.011", "Thickness": 12, "ρ_L": None, "B/D": 1.2, "Vorticity": 3, "Length": None, "Avg_Vergence": "CLINO"},
            {"Type": "Lamina", "Thickness": 19, "ρ_L": 6, "B/D": 1.3, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.012", "Thickness": 2.1, "ρ_L": None, "B/D": 1, "Vorticity": 1, "Length": 17, "Avg_Vergence": "CLINO"},
        ],
        "Section_3": [
            {"Type": "Lamina", "Thickness": 13, "ρ_L": 5, "B/D": 0.7, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.013", "Thickness": 3, "ρ_L": None, "B/D": 1.5, "Vorticity": 1, "Length": 27, "Avg_Vergence": "CLINO"},
            {"Type": "Lamina", "Thickness": 10, "ρ_L": 8, "B/D": 1, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.014", "Thickness": 12, "ρ_L": None, "B/D": 0.6, "Vorticity": 4, "Length": None, "Avg_Vergence": "CLINO"},
            {"Type": "Gypsum", "Thickness": 93, "ρ_L": None, "B/D": None, "Vorticity": None, "Length": None, "Avg_Vergence": None},
        ]
    },
}

outcrop_2 = {
    "Coordinates": (31.3208219, 35.3724173),
    "Sections": {
        "Section_1": [
            {"Type": "Lamina", "Thickness": 75, "ρ_L": 6, "B/D": 1.5, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.15", "Thickness": 8.5, "ρ_L": None, "B/D": 1.5, "Vorticity": 3, "Length": "~60", "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 13.5, "ρ_L": 6, "B/D": 1.3, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.16", "Thickness": 32, "ρ_L": None, "B/D": 1.1, "Vorticity": 3, "Length": "Big", "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 39, "ρ_L": 3, "B/D": 0.9, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.17", "Thickness": 3.5, "ρ_L": None, "B/D": 0.9, "Vorticity": 1, "Length": 65, "Avg_Vergence": "Clino"},
        ],
        "Section_2": [
            {"Type": "Lamina", "Thickness": 22.5, "ρ_L": 7, "B/D": 1.2, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.18", "Thickness": "22-33-10", "ρ_L": None, "B/D": 1.0, "Vorticity": 2, "Length": 500, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 26.5, "ρ_L": 7, "B/D": 1.3, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.19", "Thickness": 10, "ρ_L": None, "B/D": 1.0, "Vorticity": 4, "Length": 75, "Avg_Vergence": "Not Measurable"},
            {"Type": "Lamina", "Thickness": 14, "ρ_L": 15, "B/D": 0.5, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.20", "Thickness": 21, "ρ_L": None, "B/D": 0.3, "Vorticity": 4, "Length": "Big", "Avg_Vergence": "Not Measurable"},
            {"Type": "Lamina", "Thickness": 17, "ρ_L": 7, "B/D": 1.2, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.21", "Thickness": "~7.5", "ρ_L": None, "B/D": 1.6, "Vorticity": 2, "Length": None, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 1, "ρ_L": 1, "B/D": 0, "Vorticity": None, "Length": None, "Avg_Vergence": None},
        ],
        "Section_3": [
            {"Type": "Lamina", "Thickness": 40, "ρ_L": 10, "B/D": 1.2, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.22", "Thickness": 12, "ρ_L": None, "B/D": 1.2, "Vorticity": 2, "Length": 155, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 34, "ρ_L": 11, "B/D": 1.2, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.23", "Thickness": 4, "ρ_L": None, "B/D": 1.1, "Vorticity": 2, "Length": 40, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 29, "ρ_L": 6, "B/D": 1.0, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Gypsum", "Thickness": 66, "ρ_L": None, "B/D": None, "Vorticity": None, "Length": None, "Avg_Vergence": None},
        ],
    },
}

outcrop_3 = {
    "Coordinates": (31.3213549, 35.3689227),
    "Sections": {
        "Section_1": [
            {"Type": "Gypsum", "Thickness": 10, "ρ_L": None, "B/D": None, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Lamina", "Thickness": 34, "ρ_L": 6, "B/D": 0.8, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.24", "Thickness": 3, "ρ_L": None, "B/D": 1.2, "Vorticity": 2, "Length": None, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 30, "ρ_L": 4, "B/D": 1.2, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.25", "Thickness": 3, "ρ_L": None, "B/D": 1.3, "Vorticity": 2, "Length": 25, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 8.5, "ρ_L": 7, "B/D": 1.5, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.26", "Thickness": 4, "ρ_L": None, "B/D": 1.1, "Vorticity": 2, "Length": 110, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 15.5, "ρ_L": 5, "B/D": 1.4, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.27", "Thickness": 13.5, "ρ_L": None, "B/D": 0.9, "Vorticity": 2, "Length": None, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 1, "ρ_L": 1, "B/D": 0, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.28", "Thickness": 20, "ρ_L": None, "B/D": 0.9, "Vorticity": 4, "Length": None, "Avg_Vergence": "Not measurable"},
            {"Type": "Gypsum", "Thickness": 4, "ρ_L": None, "B/D": None, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.29", "Thickness": 9.5, "ρ_L": None, "B/D": 0.9, "Vorticity": 4, "Length": None, "Avg_Vergence": "Not measurable"},
            {"Type": "Lamina", "Thickness": 10, "ρ_L": 6, "B/D": 1.2, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.30", "Thickness": 20, "ρ_L": None, "B/D": 1.4, "Vorticity": 3, "Length": None, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 2.5, "ρ_L": 4, "B/D": 0.8, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.31", "Thickness": 3, "ρ_L": None, "B/D": 1.4, "Vorticity": 3, "Length": 280, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 9, "ρ_L": 10, "B/D": 1.5, "Vorticity": None, "Length": None, "Avg_Vergence": None},
        ],
        "Section_2": [
            {"Type": "Lamina", "Thickness": 39, "ρ_L": 6, "B/D": 1, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.32", "Thickness": 16.5, "ρ_L": None, "B/D": 1.1, "Vorticity": 4, "Length": None, "Avg_Vergence": "Not measurable"},
            {"Type": "Lamina", "Thickness": 9, "ρ_L": 7, "B/D": 1, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.33", "Thickness": 4, "ρ_L": None, "B/D": 1.1, "Vorticity": 2, "Length": 40, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 22, "ρ_L": 7, "B/D": 1.1, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.34", "Thickness": 11, "ρ_L": None, "B/D": 1.2, "Vorticity": 2, "Length": None, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 0.5, "ρ_L": 3, "B/D": 1.6, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.35", "Thickness": 15, "ρ_L": None, "B/D": 1, "Vorticity": 4, "Length": None, "Avg_Vergence": "Not measurable"},
        ],
        "Section_3": [
            {"Type": "Lamina", "Thickness": 6, "ρ_L": 6, "B/D": 1.1, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.36", "Thickness": 12.5, "ρ_L": None, "B/D": 1.2, "Vorticity": 2, "Length": 25, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 3, "ρ_L": 2, "B/D": 0.7, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.37", "Thickness": 5, "ρ_L": None, "B/D": 0.3, "Vorticity": 4, "Length": None, "Avg_Vergence": "Not measurable"},
            {"Type": "Lamina", "Thickness": 9, "ρ_L": 5, "B/D": 1.1, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.38", "Thickness": 2, "ρ_L": None, "B/D": 1.2, "Vorticity": 4, "Length": None, "Avg_Vergence": "Not measurable"},
            {"Type": "Lamina", "Thickness": 10.5, "ρ_L": 2, "B/D": 0.5, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.39", "Thickness": 11, "ρ_L": None, "B/D": 0.5, "Vorticity": 1, "Length": None, "Avg_Vergence": "Not measurable"},
            {"Type": "Gypsum", "Thickness": 105, "ρ_L": None, "B/D": None, "Vorticity": None, "Length": None, "Avg_Vergence": None},
        ],
    },
}

outcrop_4 = {
    "Coordinates": (31.3226455, 35.3629940),
    "Sections": {
        "Section_1": [
            {"Type": "Lamina", "Thickness": 32, "ρ_L": 8, "B/D": 1, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.40", "Thickness": 2, "ρ_L": None, "B/D": 1, "Vorticity": 2, "Length": 30, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 13, "ρ_L": 6, "B/D": 1, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.41", "Thickness": 14, "ρ_L": None, "B/D": 1, "Vorticity": 4, "Length": None, "Avg_Vergence": "Not measurable"},
            {"Type": "Gypsum", "Thickness": 37, "ρ_L": None, "B/D": None, "Vorticity": None, "Length": None, "Avg_Vergence": None},
        ],
        "Section_2": [
            {"Type": "Gypsum", "Thickness": 26, "ρ_L": None, "B/D": None, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.42", "Thickness": 35, "ρ_L": None, "B/D": 1.1, "Vorticity": 3, "Length": "Big", "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 26.5, "ρ_L": 7, "B/D": 1.4, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.43", "Thickness": 3, "ρ_L": None, "B/D": 1.5, "Vorticity": 2, "Length": 30, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 41.5, "ρ_L": 4, "B/D": 1, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.44", "Thickness": 22.5, "ρ_L": None, "B/D": 1, "Vorticity": 3, "Length": "Big", "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 8.5, "ρ_L": 7, "B/D": 1.2, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.45", "Thickness": 1, "ρ_L": None, "B/D": 0.2, "Vorticity": 4, "Length": None, "Avg_Vergence": "Not measurable"},
            {"Type": "Lamina", "Thickness": 3, "ρ_L": 4, "B/D": 1.2, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.46", "Thickness": 4.5, "ρ_L": None, "B/D": 1, "Vorticity": 3, "Length": None, "Avg_Vergence": "Not measurable"},
            {"Type": "Lamina", "Thickness": 16, "ρ_L": 5, "B/D": 1.2, "Vorticity": None, "Length": None, "Avg_Vergence": None},
        ],
        "Section_3": [
            {"Type": "Lamina", "Thickness": 33, "ρ_L": 5, "B/D": 0.7, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.47", "Thickness": 11.5, "ρ_L": None, "B/D": 1, "Vorticity": 3, "Length": None, "Avg_Vergence": "Possible error in measurement"},
            {"Type": "Lamina", "Thickness": 53, "ρ_L": 5, "B/D": 1.1, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.48", "Thickness": 13.5, "ρ_L": None, "B/D": 1.3, "Vorticity": 3, "Length": 120, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 1, "ρ_L": 1, "B/D": 0, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.49", "Thickness": 3.5, "ρ_L": None, "B/D": 1.1, "Vorticity": 2, "Length": 110, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 13.5, "ρ_L": 4, "B/D": 1.2, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.50", "Thickness": 24.5, "ρ_L": None, "B/D": 0.6, "Vorticity": 4, "Length": "Big", "Avg_Vergence": "Not measurable"},
        ],
        "Section_4": [
            {"Type": "Lamina", "Thickness": 11, "ρ_L": 7, "B/D": 1.6, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.51", "Thickness": 1.5, "ρ_L": None, "B/D": 1.3, "Vorticity": 3, "Length": None, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 27.5, "ρ_L": 10, "B/D": 1, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.52", "Thickness": 13.5, "ρ_L": None, "B/D": 1.5, "Vorticity": 3, "Length": 42, "Avg_Vergence": "Clino"},
            {"Type": "Lamina", "Thickness": 22, "ρ_L": 7, "B/D": 1.1, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.53", "Thickness": 20, "ρ_L": None, "B/D": 0.9, "Vorticity": 4, "Length": None, "Avg_Vergence": "Not measurable"},
            {"Type": "Lamina", "Thickness": 26, "ρ_L": 12, "B/D": 1.2, "Vorticity": None, "Length": None, "Avg_Vergence": None},
        ],
        "Section_5": [
            {"Type": "Seismite", "S_n": "S.54", "Thickness": 35, "ρ_L": None, "B/D": 1.1, "Vorticity": 3, "Length": None, "Avg_Vergence": "Not measurable"},
            {"Type": "Lamina", "Thickness": 5.5, "ρ_L": 9, "B/D": 1, "Vorticity": None, "Length": None, "Avg_Vergence": None},
            {"Type": "Seismite", "S_n": "S.55", "Thickness": 15, "ρ_L": None, "B/D": 1.5, "Vorticity": 3, "Length": None, "Avg_Vergence": "Clino"},
            {"Type": "Gypsum", "Thickness": 110, "ρ_L": None, "B/D": None, "Vorticity": None, "Length": None, "Avg_Vergence": None},
        ],
    },
}

# All thicknesses in the raw data are in cm units
outcrops = [outcrop_1, outcrop_2, outcrop_3, outcrop_4]

thickness = []
vorticity = []

def parse_value(value):
    """
    Parses a value that may be a range (e.g., '22-33-10') or contain special characters (e.g., '~7.5').
    Cleans the value, calculates the average for ranges, and returns a valid float.
    """
    if isinstance(value, str):
        # Remove tilde (~) and any surrounding whitespace
        value = value.replace('~', '').strip()
        if '-' in value:  # Check if the value represents a range
            try:
                # Extract all numeric values from the string
                numbers = [float(num) for num in value.split('-') if num.replace('.', '', 1).isdigit()]
                if numbers:
                    return sum(numbers) / len(numbers)  # Return the average of the numbers
            except ValueError:
                return None  # Handle invalid format gracefully
        try:
            # Convert single cleaned value to float
            return float(value)
        except ValueError:
            return None  # Handle non-convertible cases gracefully
    return value  # Return as-is if not a string

for outcrop in outcrops:
    for section in outcrop['Sections'].values():  # Access all section data
        for layer in section:  
            if layer.get("Type") == 'Seismite':  # Only include Seismite layers
                thick = parse_value(layer.get('Thickness'))  # Parse thickness
                vort = parse_value(layer.get('Vorticity'))  # Parse vorticity
                if thick is not None and vort is not None:  # Ensure valid values
                    thickness.append(thick)
                    vorticity.append(vort)

# Create scatter plot - Relationship between Thickness and Vorticity of Seismites
plt.figure()
plt.scatter(vorticity, thickness, color='blue', alpha=0.7, label = f'n = {len(thickness)}')
plt.ylabel('Thickness (cm)')
#plt.xlabel('Vorticity (0-4)')
plt.title('Relationship between Thickness and Vorticity of Seismites')

vorticity_labels = ['Linear waves', 'Asymmetric billows', 'Coherent vortices', 'Breccia']
plt.xticks(ticks=range(1, 5), labels=vorticity_labels)  # Adjust tick positions and labels

plt.legend()
plt.show()

def fulldelta(outcrops, sed_rate=0.0013, resolution=100):
    """
    Generate a single delta function array for the outcrop sampled by total_time * resolution.

    Parameters:
    outcrops (list): List of outcrop dictionaries containing sections and layers.
    sed_rate (float): Sedimentation rate in m/year (default = 0.0013 m/year).
    resolution (int): Number of time steps per unit time.

    Returns:
    delta_array (np.array): Delta function array with non-zero values only at deformation layer end times.
    time_array (np.array): Time array corresponding to the delta array.
    """
    # Calculate total time for the outcrop
    total_thickness = 0
    for outcrop in outcrops:
        for section in outcrop['Sections'].values():
            for layer in section:
                thickness = parse_value(layer.get('Thickness'))
                if thickness is not None:
                    total_thickness += thickness / 100  # Convert cm to m

    # Convert total thickness to time
    total_time = total_thickness / sed_rate

    # Initialize the delta array with zeros
    delta_array = np.zeros(int(total_time * resolution))

    # Create a time array
    time_array = np.linspace(0, total_time, int(total_time * resolution))

    # Populate the delta array with deformation layer data
    cumulative_time = 0  # Time tracker
    for outcrop in outcrops:
        for section in outcrop['Sections'].values():
            for layer in section:
                thickness = parse_value(layer.get('Thickness'))
                vorticity = parse_value(layer.get('Vorticity'))
                if thickness is None:
                    continue

                thickness_m = thickness / 100  # Convert cm to m
                layer_time = thickness_m / sed_rate  # Time duration for this layer
                t_end = cumulative_time + layer_time  # End time of this layer

                # If it's a deformation layer (Seismite), set the delta value at the end time
                if layer.get("Type") == "Seismite" and vorticity is not None:
                    index = int(t_end * resolution)
                    if index < len(delta_array):  # Ensure index is within bounds
                        delta_array[index] = vorticity

                # Update cumulative time
                cumulative_time = t_end

    return np.flip(delta_array), np.flip(time_array)  # Return delta array and time array

# Get delta array and corresponding time array
delta_4, time_4 = fulldelta([outcrop_4], sed_rate=0.0013, resolution=100)
delta_3, time_3 = fulldelta([outcrop_3], sed_rate=0.0013, resolution=100)
delta_2, time_2 = fulldelta([outcrop_2], sed_rate=0.0013, resolution=100)
delta_1, time_1 = fulldelta([outcrop_1], sed_rate=0.0013, resolution=100)

'''
#try and create an array for all outcrops
length = []
for outcrop in outcrops:
    delta, time = fulldelta([outcrop], sed_rate=0.0013, resolution=100)
    length[i] = time for i in length
'''


# Plot the delta function over time
plt.figure(figsize=(10, 6))
plt.plot(time_4, delta_4, label="Outcrop 4")
plt.xlabel("Time (years)")
plt.ylabel("Vorticity")
plt.title("Delta Function of Vorticity Over Time")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(time_3, delta_3, label="Outcrop 3")
plt.xlabel("Time (years)")
plt.ylabel("Vorticity")
plt.title("Delta Function of Vorticity Over Time")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(time_2, delta_2, label="Outcrop 2")
plt.xlabel("Time (years)")
plt.ylabel("Vorticity")
plt.title("Delta Function of Vorticity Over Time")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(time_1, delta_1, label="Outcrop 1")
plt.xlabel("Time (years)")
plt.ylabel("Vorticity")
plt.title("Delta Function of Vorticity Over Time")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(10, 6))
plt.plot(time_4, delta_4, label="Outcrop 4")
plt.plot(time_3, delta_3, label="Outcrop 3")
plt.plot(time_2, delta_2, label="Outcrop 2")
plt.plot(time_1, delta_1, label="Outcrop 1")
plt.xlabel("Time (years)")
plt.ylabel("Vorticity")
plt.title("Delta Function of Vorticity Over Time")
plt.legend()
plt.grid()
plt.show()

# Function to calculate recurrence times for each amplitude
def calculate_recurrence_times(delta_array, time_array, amplitudes):
    recurrence_data = []  # Store (time difference, amplitude) tuples

    for amp in amplitudes:
        indices = np.where(delta_array == amp)[0]  # Get indices where amplitude occurs
        for i in range(len(indices) - 1):
            t_k = abs(time_array[indices[i + 1]] - time_array[indices[i]])  # Recurrence time
            recurrence_data.append((t_k, amp))  # Store recurrence time and amplitude
    
    return recurrence_data

# Amplitudes to consider
amplitudes = [1, 2, 3, 4]

# Calculate recurrence times for each outcrop
recurrence_data_4 = calculate_recurrence_times(delta_4, time_4, amplitudes)
recurrence_data_3 = calculate_recurrence_times(delta_3, time_3, amplitudes)
recurrence_data_2 = calculate_recurrence_times(delta_2, time_2, amplitudes)
recurrence_data_1 = calculate_recurrence_times(delta_1, time_1, amplitudes)

# Combine recurrence data for all outcrops
combined_recurrence_data = recurrence_data_4 + recurrence_data_3 + recurrence_data_2 + recurrence_data_1

# Separate recurrence times (x-axis) and amplitudes (y-axis)
recurrence_times, recurrence_amplitudes = zip(*combined_recurrence_data)

# Plot the results
plt.figure(figsize=(10, 6))
plt.scatter(recurrence_amplitudes, recurrence_times, alpha=0.7, label="Recurrence Data")
plt.ylabel("Recurrence Time (years)")
plt.xlabel("Amplitude")
plt.title("Recurrence Times vs Amplitude")
plt.grid(True)
plt.legend()
plt.show()

