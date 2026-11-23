"""mutools-dti CLI entry point (machines toolbox); programs are added as the refactor ports them."""

# prevent matplotlib threading issues
import matplotlib

matplotlib.use("Agg")

import machines as ma

toolbox = ma.Toolbox("Mutools-DTI")
toolbox.description = "Mutools for DWI/DTI data"
toolbox.name = "MuTools-DIT"
toolbox.meta["DEFAULT_CONFIG"] = "mutools.yml"
