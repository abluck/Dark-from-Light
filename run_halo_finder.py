
######################
#                    #
# Example Script for #
#   Running DfL_ML:  #
#                    #
######################


# Load Modules:

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.io import ascii
import pylab as lab
import seaborn as sns
from astropy.cosmology import FlatLambdaCDM
import scipy.ndimage as nd
import joblib
from sklearn import metrics

# Load in Dark_from_Light_ML:
from DfL_ML import run_DfL_ML

# Load in Performance Tester (OPTIONAL):
from performance_tester import run_performance_tests



# STEP 1)
# DEFINE INPUT DATA PATH:

# Available testing data:

#path_in = 'DATA/halo_TNG_zall_obslike_TEST.fits'     # TNG z = 0 - 3; restricted TESTING region
#path_in = 'DATA/halo_TNG_zall_obslike_POINT.fits'    # TNG z = 0 - 3; restricted TESTING region
#path_in = 'DATA/halo_TNG_zall_obslike_PDF.fits'      # TNG z = 0 - 3; restricted TESTING region

#path_in = 'DATA/halo_EAGLE_zall_obslike_TEST.fits'     # TNG z = 0 - 3; restricted TESTING region
#path_in = 'DATA/halo_EAGLE_zall_obslike_POINT.fits'    # TNG z = 0 - 3; restricted TESTING region
path_in = 'DATA/halo_EAGLE_zall_obslike_PDF.fits'      # TNG z = 0 - 3; restricted TESTING region




# STEP 2)
# DEFINE OUTPUT FILE PATH:

#path_out = 'OUTPUTS/EAGLE_halo_output_zall_noerr.fits'
#path_out = 'OUTPUTS/EAGLE_halo_output_zall_point_err.fits'
path_out = 'OUTPUTS/EAGLE_halo_output_zall_pdf_err.fits'




# STEP 3)
# RUN DfL_ML HALO FINDER:

# ***See README for details on feature options and functionality.***

run_DfL_ML(input_data_path=path_in, output_data_path=path_out, data_type='fits', cosmology=(70, 0.3), model='EAGLE', mu=0.6, verbose='True', testing='True', tol=0.05, run_lim=10, zrange=(0,2.5), N_MC=100, err_type='PDF')

# err_type = None | Point | PDF





# Step 4)

# ***OPTIONAL*** TESTING FEATURES (REQUIRES: testing = 'True' in STEP 3)

# This is only for test data, with known halo masses and cen - sat classes.
# Comment out ln-140 when running on observational data, or if performance tests are not needed!


# Define output filename for plots:

my_plot_path = 'OUTPUTS/EAGLE_halo_test_zall_pdf_err.pdf'


# Run Performance Tests:

run_performance_tests(halo_cat_path=path_out, data_type='fits', plotting='True', plot_path=my_plot_path)

# NOTE: If plotting='True', you must specify an output path. Otherwise this is optional.




