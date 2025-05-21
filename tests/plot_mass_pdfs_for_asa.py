import pathlib

import matplotlib.pyplot as plt
import plotting


plotting.configure_plots()

from astropy.io import fits


_here = pathlib.Path(__file__).resolve().parent
_data = _here / "../DATA"

data = fits.open(_data / "halo_EAGLE_zall_obslike_PDF.fits")[1].data

x = data["STELLAR_MASS_VALUES"][-10:]
y = data["STELLAR_MASS_PROBABILITY"][-10:]
labels = data["GAL_ID"][-10:]

fig, ax = plt.subplots()

for i in range(x.shape[0]):
    ax.fill_between(x[i], y[i], alpha=0.2)
    ax.plot(x[i], y[i], label=labels[i])

ax.legend(title="GAL_ID", fontsize="x-small")
ax.set_xlabel(r"$\log_{10}(M_\ast\ [M_\odot])$")
ax.set_ylabel("PDF")
ax.set_xlim(9.4, 12)
ax.set_ylim(-0.01, 1.1 * y.max())

fig.savefig(_here / "mass_pdfs_for_asa.png", bbox_inches="tight")
