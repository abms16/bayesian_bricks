import math

import numpy as np
import pandas as pd

from util import to_parts_list

TOTAL_INVENTORY_SETS = len(pd.read_csv("./data/inventories.csv"))
SET_COV = 0.35


def _build_index():
    """Build once: (part, color) -> which sets use it, and how many."""
    df = pd.read_csv("./data/parts_inv_sets.csv",
                     usecols=["set_num", "part_num", "color_id", "quantity", "is_spare"],
                     dtype={"set_num": str, "part_num": str})
    # Keep only real sets: minifigures (fig-...) have inventories but aren't in sets.csv
    real_sets = pd.read_csv("./data/sets.csv", usecols=["set_num"], dtype=str)["set_num"]
    df = df[df["set_num"].isin(real_sets)].copy()
    codes, names = pd.factorize(df["set_num"])
    df["sid"] = codes
    keys = ["part_num", "color_id"]

    # includes spares (used for rarity, as before)
    any_use = {k: np.unique(v.to_numpy()) for k, v in df.groupby(keys)["sid"]}
    any_color = {p: np.unique(v.to_numpy()) for p, v in df.groupby("part_num")["sid"]}

    spare = df["is_spare"].astype(str).str.lower().isin(["true", "t", "1"])
    real = df[~spare].drop_duplicates(["sid"] + keys, keep="last")
    qty = {k: (g["sid"].to_numpy(), g["quantity"].to_numpy()) for k, g in real.groupby(keys)}
    totals = np.bincount(real["sid"], weights=real["quantity"], minlength=len(names))
    return np.asarray(names, dtype=object), qty, np.maximum(totals, 1), any_use, any_color


SET_NAMES, QTY, TOTALS, SETS_USING, SETS_USING_PART = _build_index()


def _matched(part, color):
    if color is None:
        return SETS_USING_PART.get(part)
    return SETS_USING.get((part, int(color)))


def _percent(parts_list):
    """Fraction of each set covered. Only touches sets containing a seen part."""
    covered = np.zeros(len(SET_NAMES))
    for key, count in parts_list.items():
        if key[1] is None or key not in QTY:
            continue
        sids, q = QTY[key]
        covered[sids] += np.minimum(q, count)
    return covered / TOTALS


def _crop_support(detected_list):
    """Rarity-weighted support, averaged over ALL detected pieces."""
    support = np.zeros(len(SET_NAMES))
    crops = 0
    for piece in detected_list:
        if isinstance(piece, tuple):
            alts = [(piece, 1.0)]
        else:
            alts = [(a["key"], a["weight"]) for a in piece]
        found = []
        for (part, color), w in alts:
            sids = _matched(part, color)
            if sids is None:
                continue
            rarity = math.log((TOTAL_INVENTORY_SETS + 1) / (len(sids) + 1))
            found.append((w * max(rarity, 0.05), sids))
        total = sum(w for w, _ in found)
        if total:
            crops += 1
            for w, sids in found:
                support[sids] += w / total
    return support / max(crops, 1)


def belief(detected_list, num_sets):
    """Return the num_sets BEST sets and their scores, highest first."""
    scores = (SET_COV * _percent(to_parts_list(detected_list))
              + (1 - SET_COV) * _crop_support(detected_list))
    k = min(num_sets, len(scores))
    top = np.argpartition(scores, -k)[-k:]
    top = top[np.argsort(scores[top])[::-1]]
    return list(SET_NAMES[top]), list(scores[top])
