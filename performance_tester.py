
################
#              #
# Performance  #
#   Tester:    #
#              #
################



# Define performance tester function:

def run_performance_tests(halo_cat_path, data_type='ascii', plotting='True', plot_path=None):

    # Import Libraries:
    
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


    # Define some useful stats --

    #Weighted Mean:
    def my_mean(x, w):
        return np.sum(x * w) / np.sum(w)

    # Weighted Covariance:
    def my_cov(x, y, w):
        return np.sum(w * (x - my_mean(x, w)) * (y - my_mean(y, w))) / np.sum(w)

    # Weighted Correlation:
    def my_corr(x, y, w):
        return my_cov(x, y, w) / np.sqrt(my_cov(x, x, w) * my_cov(y, y, w))


    # Read in Halo data:

    if(data_type == 'ascii'):

        path = halo_cat_path

        cat = ascii.read(path)

        GAL_ID = np.asarray(cat['GAL_ID'])
        HALO_MASS = np.asarray(cat['HALO_MASS'])
        Mh_pred = np.asarray(cat['Mh_pred'])
        csflag_pred = np.asarray(cat['csflag_pred'])
        csflag = np.asarray(cat['csflag'])
        Ng = np.asarray(cat['N_gal_pred'])
        
        
    elif(data_type == 'fits'):
    
        path = halo_cat_path
    
        cat = fits.open(path)[1].data

        GAL_ID = cat.field('GAL_ID')
        HALO_MASS = cat.field('HALO_MASS')
        Mh_pred = cat.field('Mh_pred')
        csflag_pred = cat.field('csflag_pred')
        csflag = cat.field('csflag')
        Ng = cat.field('N_gal_pred')
    
        



    # Define offset statistics:

    delta_Mh = np.zeros(len(HALO_MASS)) -999
    delta_Mh[Mh_pred > 0] = HALO_MASS[Mh_pred > 0] - Mh_pred[Mh_pred > 0]


    # CEN:
    cf_good = len(HALO_MASS[(Mh_pred>0) & (csflag_pred == 1) & (np.abs(delta_Mh) < 1) & (csflag >= -1)]) / len(HALO_MASS[(Mh_pred>0) & (csflag_pred == 1) & (csflag >= -1)])
    cbias = np.mean(delta_Mh[(Mh_pred>0) & (csflag_pred == 1) & (csflag >= -1)])
    cstd = np.std(delta_Mh[(Mh_pred>0) & (csflag_pred == 1) & (csflag >= -1)])
    cgbias = np.mean(delta_Mh[(Mh_pred>0) & (csflag_pred == 1) & (np.abs(delta_Mh) < 1) & (csflag >= -1)])
    cgstd = np.std(delta_Mh[(Mh_pred>0) & (csflag_pred == 1) & (np.abs(delta_Mh) < 1) & (csflag >= -1)])


    # CEN-SAT CLASS:
    csflag_use = csflag.copy()
    csflag_use[csflag_use==-1] = 0
    actual = csflag_use[(Mh_pred > 0) & (csflag_pred >= 0) & (csflag_use >= -1)]
    predicted = csflag_pred[(Mh_pred > 0) & (csflag_pred >= 0) & (csflag_use >= -1)]
    confusion_matrix = metrics.confusion_matrix(actual, predicted)
    confusion_matrix = confusion_matrix / len(csflag)
    accuracy = metrics.accuracy_score(actual, predicted)
    precision = metrics.precision_score(actual, predicted, pos_label=0)
    recall = metrics.recall_score(actual, predicted, pos_label=0)


    print("\n RESULTS HALO:")
    print("Full Bias: ", cbias)
    print("Full Scatter: ", cstd)
    print("Good Fraction: ", cf_good)
    print("Good Bias: ", cgbias)
    print("Good Scatter: ", cgstd)

    print("\n RESULTS CEN vs. SAT:")
    print("CS Accuracy: ", accuracy)
    print("CS Precision: ", precision)
    print("CS Recall: ", recall)
    
    
    if(plotting=='True'):
    
        f, ax = plt.subplots(nrows = 1, ncols = 3, figsize = (16, 4.5))
        
        ax1 = ax[0]
        ax2 = ax[1]
        ax3 = ax[2]
        
        
        # Select Halo Data:
        mask = (Mh_pred > 0) & (csflag_pred == 1)
        
        Mh = HALO_MASS[mask]
        Mh_pred = Mh_pred[mask]
        delta_Mh = delta_Mh[mask]
        Ng = Ng[mask]
        csflag_pred = csflag_pred[mask]
        csflag = csflag[mask]
        
        # Define Stats:
        f_amb = len(Mh[(Mh_pred>0) & (csflag_pred == -1)]) / len(Mh[Mh_pred > 0])
        f_good = len(Mh[(Mh_pred>0) & (csflag_pred >=0) & (np.abs(delta_Mh) < 1)]) / len(Mh[(Mh_pred>0) & (csflag_pred >= 0)])
        bias = np.mean(delta_Mh[(Mh_pred>0) & (csflag_pred >= 0)])
        std = np.std(delta_Mh[(Mh_pred>0) & (csflag_pred >= 0)])
        gbias = np.mean(delta_Mh[(Mh_pred>0) & (csflag_pred >=0) & (np.abs(delta_Mh) < 1)])
        gstd = np.std(delta_Mh[(Mh_pred>0) & (csflag_pred >=0) & (np.abs(delta_Mh) < 1)])
        
        # Correlation:
        w = 0 * Mh_pred[(Mh_pred>0) & (csflag_pred >= 0)] + 1.
        corr = my_corr(Mh[(Mh_pred>0) & (csflag_pred >= 0)], Mh_pred[(Mh_pred>0) & (csflag_pred >= 0)], w)
         
         
         
        # Make Contour Plot:
        
        # Plot Contours:
        my_color='blue'
        my_cmap = 'Blues'
        V = [1,3,5,10,20,30,40,50,60,70,80]
        www = Mh_pred*0 + 1.
        counts, xbins, ybins = np.histogram2d(Mh, Mh_pred, bins = 50, range = [[11, 14.5], [11, 14.5]], weights=www)
        counts = nd.filters.gaussian_filter(counts, 1.5, truncate = 1.0)
        ax1.contour(counts.transpose(), V, extent = [11, 14.5, 11, 14.5], colors = my_color, linewidth = 3.0)
        ax1.contourf(counts.transpose(), V, extent = [11, 14.5, 11, 14.5], cmap = my_cmap, linewidth = 3.0)
        
        # Plot points:
        my_mask = (Ng > 5)
        ax1.scatter(Mh[my_mask], Mh_pred[my_mask], color=my_color, s=50, marker='*')
        
        # Plot lines:
        xx = np.arange(10, 15, 0.1)
        yy = xx
        ax1.plot(xx, yy, color='r', linestyle='--', linewidth=3.)
        ax1.plot(xx, yy+1, color='r', linestyle=':', linewidth=3.)
        ax1.plot(xx, yy-1, color='r', linestyle=':', linewidth=3.)
        
        #Plot Stats:
        ax1.text(11.2, 14, "$\\rho$ = %3.2f " % corr, fontsize=12)
        ax1.text(11.2, 13.7, "$f_{out}$ = %3.2f " % (1-f_good), fontsize=12)
        
        # Plot Features:
        ax1.set_xlim(11, 14.5)
        ax1.set_ylim(11, 14.5)
        ax1.tick_params(axis='both', which='major', labelsize=12)
        ax1.set_xlabel(r'$\mathrm{TRUE: \,\,} \log(M_{\mathrm{Halo}} \,\, [M_{\odot}])$', fontsize = 16)
        ax1.set_ylabel(r'$\mathrm{PRED: \,\,} \log(M_{\mathrm{Halo}} \,\, [M_{\odot}])$', fontsize = 16)
        
        
        
        # Make Distribution Plot:
        
        # Plot Distributions:
        delta_Mh = delta_Mh[np.abs(delta_Mh) < 1]
        wi = np.zeros(len(delta_Mh))
        wi = wi + (1/len(delta_Mh))
        bins = 100
        im = ax2.hist(delta_Mh, bins, weights=wi, histtype='bar', rwidth=0.85, color = my_color, alpha=0.5, label='ALL')
            
        # Plot Line:
        xx = (0,0)
        yy = (0,0.2)
        ax2.plot(xx, yy, color='red', linestyle='--', linewidth=3.)
        
        #Plot Stats:
        y1 = 0.9*im[0].max()
        y2 = 0.8*im[0].max()
        y3 = 0.7*im[0].max()
        ax2.text(-1.4, y1, "b = %3.2f (%3.2f) dex " % (bias,gbias), fontsize=12)
        ax2.text(-1.4, y2, "$\sigma$ = %3.2f (%3.2f) dex " % (std,gstd), fontsize=12)
        ax2.text(-1.4, y3, "$f_{out}$ = %3.2f " % (1-f_good), fontsize=12)
        
        # Plot Features:
        my_y_lim = im[0].max()
        ax2.set_xlim(-1.5, 1.5)
        ax2.set_ylim(0, my_y_lim)
        ax2.set_xlabel(r'$\delta M_{\mathrm{Halo}}$  [dex]', fontsize = 16)
        ax2.set_ylabel(r'$f_{\mathrm{norm.}}$', fontsize = 16)
        ax1.tick_params(axis='both', which='major', labelsize=12)
        
        
        
        # Make Confusion Matrix Plot:
        
        # Read in data:

        if(data_type == 'ascii'):

            path = halo_cat_path

            cat = ascii.read(path)

            GAL_ID = np.asarray(cat['GAL_ID'])
            HALO_MASS = np.asarray(cat['HALO_MASS'])
            Mh_pred = np.asarray(cat['Mh_pred'])
            csflag_pred = np.asarray(cat['csflag_pred'])
            csflag = np.asarray(cat['csflag'])
            Ng = np.asarray(cat['N_gal_pred'])
            
        
        elif(data_type == 'fits'):
        
            path = halo_cat_path
        
            cat = fits.open(path)[1].data

            GAL_ID = cat.field('GAL_ID')
            HALO_MASS = cat.field('HALO_MASS')
            Mh_pred = cat.field('Mh_pred')
            csflag_pred = cat.field('csflag_pred')
            csflag = cat.field('csflag')
            Ng = cat.field('N_gal_pred')
        
        # Look at core sats vs. cens:
        mask = (Mh_pred > 0) & (csflag_pred >= 0) & (csflag >= -1)
        actual = csflag[mask]
        predicted = csflag_pred[mask]
        
        # Look at full sats vs. cens:
        full_mask = (Mh_pred > 0) & (csflag >= -1)
        full_actual = csflag[full_mask]
        full_predicted = csflag_pred[full_mask]
        #full_actual[full_actual==-1] = 0           # no longer needed
        full_predicted[full_predicted==-1] = 0      # treat ext_sat as sat
        
        # Make confusion matrix:
        confusion_matrix = metrics.confusion_matrix(actual, predicted)
        confusion_matrix = confusion_matrix / len(actual)
        full_confusion_matrix = metrics.confusion_matrix(full_actual, full_predicted)
        full_confusion_matrix = full_confusion_matrix / len(full_actual)
        
        sns.heatmap(confusion_matrix, annot=False, yticklabels=['True Sat', 'True Cen'], xticklabels=['Pred Sat', 'Pred Cen'], cmap=my_cmap, ax = ax3, cbar_kws={'label': 'Fraction', 'values': [0,0.1,0.2,0.3,0.4,0.5,0.6]})

        # Extract Stats:
        accuracy = metrics.accuracy_score(actual, predicted)
        full_accuracy = metrics.accuracy_score(full_actual, full_predicted)
        print("accuracy = ", accuracy, full_accuracy)
        ax3.text(1.1,0.45, "Acc (C/S) = %3.2f" % accuracy, fontsize=12)
        ax3.text(1.1,0.65, "Acc (eSat) = %3.2f" % full_accuracy, fontsize=12)
        
        
        
        
        plt.tight_layout()
        
        plt.savefig(plot_path, bbox_inches='tight', pad_inches=0.1)
        
        plt.show()
        
    
    




