"""The 16 stages from the Tournaisian to the Changhsingian used for dating, oldest first.

Base ages (Ma) follow Wang et al. (2019) for the Carboniferous and Shen et al. (2019) or the
International Chronostratigraphic Chart (2020) for the Permian. They are given for reference only;
the dating step works on the order of the stages, not on their ages.
"""

STAGES = [
    ("Tou", "Tournaisian", 358.9),      # Tournaisian
    ("Vis", "Visean", 346.7),           # Visean
    ("Ser", "Serpukhovian", 330.9),     # Serpukhovian
    ("Bas", "Bashkirian", 323.2),       # Bashkirian
    ("Mos", "Moscovian", 314.6),        # Moscovian
    ("Kas", "Kasimovian", 306.7),       # Kasimovian
    ("Gzh", "Gzhelian", 303.4),         # Gzhelian
    ("Ass", "Asselian", 298.9),         # Asselian
    ("Sak", "Sakmarian", 293.52),       # Sakmarian
    ("Art", "Artinskian", 290.1),       # Artinskian
    ("Kun", "Kungurian", 283.5),        # Kungurian
    ("Roa", "Roadian", 272.95),         # Roadian
    ("Wor", "Wordian", 268.8),          # Wordian
    ("Cap", "Capitanian", 265.1),       # Capitanian
    ("Wuc", "Wuchiapingian", 259.1),    # Wuchiapingian
    ("Cha", "Changhsingian", 254.14),   # Changhsingian
]

CODES = [s[0] for s in STAGES]            # stage codes
NAMES = [s[1] for s in STAGES]            # stage names
INDEX = {c: i for i, c in enumerate(CODES)}  # code -> index (0 = Tournaisian)
N_STAGES = len(STAGES)                    # number of stages (16)
