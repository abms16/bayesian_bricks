import pandas as pd
import numpy as np

from util import uniqueSets

# return state from initial uniform distribution
def I(num_sets):
    df = pd.read_csv("./data/parts_inv_sets.csv")
    sets = list(uniqueSets(df))

    return np.random.choice(sets, num_sets, replace = False)

