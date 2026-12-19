"""Reported MMD means and spreads in arXiv:2505.23215v2."""

TABLE_1 = {
    "jump": ((.011, .0035), (.012, .0059), (.015, .0057)),
    "diffusion": ((.0076, .0015), (.022, .0016), (.027, .0061)),
    "superposition": ((.0065, .0030), (.010, .0051), (.012, .0069)),
    "tfm": ((.064, .012), (.080, .050), (.026, .0084)),
    "sde-matching": ((.084, .016), (.091, .009), (.029, .008)),
}
TABLE_2 = {
    "jump": ((.198, .072), (.101, .017), (.282, .076)),
    "factorized": ((.032, .0086), (.026, .0084), (.094, .0036)),
    "diffusion": ((.023, .0035), (.029, .0087), (.051, .034)),
    "superposition": ((.021, .0011), (.022, .0064), (.046, .035)),
    "tfm": ((.143, .033), (.202, .049), (.093, .023)),
}
TABLE_S1 = {
    "jump": ((.016, .0048), (.0076, .0021), (.010, .0056)),
    "diffusion": ((.0078, .0010), (.0084, .0011), (.0092, .0018)),
    "superposition": ((.0056, .0007), (.0084, .0023), (.0076, .0032)),
}
TABLE_S2 = {
    "jump": ((.015, .0057), (.019, .0055)),
    "diffusion": ((.027, .0061), (.019, .0070)),
    "superposition": ((.012, .0069), (.016, .0045)),
}
TABLE_S3 = {
    "jump": ((.0896, .0347), (.0638, .0186)),
    "diffusion": ((.0625, .0213), (.0564, .0120)),
    "superposition": ((.0515, .0119), (.0662, .0211)),
    "tfm": ((.1058, .0180), (.0916, .0167)),
}


def reference(config, ablation=None):
    if config.dataset == "moving-box":
        if config.eta_squared != .1:
            return None
        table, values, index = "S3", TABLE_S3, (20, 30).index(config.observations)
    elif ablation == "less-smoothing":
        table, values, index = "S2", TABLE_S2, 1
    elif ablation == "no-memory":
        table, values, index = "S1", TABLE_S1, (11, 26, 101).index(config.observations)
    else:
        table, values, index = ("1", TABLE_1, (11, 26, 101).index(config.observations)) if config.dim == 1 else (
            "2", TABLE_2, (11, 26, 101).index(config.observations))
    row = "jump" if table == "S3" and config.method == "factorized" else config.method
    if row not in values:
        return None
    mean, spread = values[row][index]
    return {"table": table, "mmd_mean": mean, "reported_spread": spread}
