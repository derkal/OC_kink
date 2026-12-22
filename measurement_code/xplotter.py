import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import binned_statistic_2d


def plot_hist2d_color_alpha(ax,
                            x,
                            y,
                            z,
                            xmin,
                            xmax,
                            ymin,
                            ymax,
                            cmap='plasma',
                            bins=50,
                            cbar=False):
    """
    Creates a 2D histogram where color represents the mean of z and transparency 
    (alpha) represents the density of points.

    Args:
        ax (matplotlib.axes.Axes): The axes object to plot on.
        x (array-like): The x-coordinates of the data points.
        y (array-like): The y-coordinates of the data points.
        z (array-like): The z-values associated with each point.
        xmin (float): The minimum x-value for the histogram range.
        xmax (float): The maximum x-value for the histogram range.
        ymin (float): The minimum y-value for the histogram range.
        ymax (float): The maximum y-value for the histogram range.
        cmap (str, optional): The name of the colormap to use for z-values. 
                              Defaults to 'plasma'.
        bins (int, optional): The number of bins to use for the histogram in each dimension. 
                              Defaults to 50.

    Returns:
        tuple: A tuple containing the image object from imshow and the colorbar object.
    """
    # Define the binning range
    hist_range = [[xmin, xmax], [ymin, ymax]]

    # --- Step 1: Bin the data ---
    # Get the mean of Z and the count of points for each bin.
    mean_z_stat, x_edge, y_edge, _ = binned_statistic_2d(x,
                                                         y,
                                                         values=z,
                                                         statistic='mean',
                                                         bins=bins,
                                                         range=hist_range)
    counts, _, _, _ = binned_statistic_2d(x,
                                          y,
                                          values=None,
                                          statistic='count',
                                          bins=bins,
                                          range=hist_range)

    # Transpose for correct orientation in plotting (imshow expects (row, col))
    mean_z_stat = mean_z_stat.T
    counts = counts.T

    # --- Step 2: Map Z-value to Color (Hue) ---
    # Normalize the z-values to the range [0, 1] for the colormap.
    cmap_obj = plt.get_cmap(cmap)
    # Set the color for bad data (empty bins) to be fully transparent
    cmap_obj.set_bad(alpha=0.0)
    norm_z = mcolors.Normalize(vmin=np.nanmin(mean_z_stat),
                               vmax=np.nanmax(mean_z_stat))
    # Get the base RGB colors for each bin from the z-value. This is an (N, M, 4) RGBA array.
    colors_rgb = cmap_obj(norm_z(mean_z_stat))

    # --- Step 3: Map Point Count to Transparency (Alpha) ---
    # We use a log scale for counts to better visualize a wide range of densities.
    # The result will be our alpha value, from 0 (transparent) to 1 (opaque).
    log_counts = counts**.5  #np.log1p(counts)
    norm_counts = mcolors.Normalize(vmin=np.nanmin(log_counts),
                                    vmax=np.nanmax(log_counts))
    alpha_values = norm_counts(log_counts)
    # Ensure empty bins are fully transparent
    alpha_values[counts == 0] = 0

    # --- Step 4: Combine Color and Transparency ---
    # We create the final RGBA array by setting the alpha channel of our
    # z-value based colors to the density-based alpha values.
    final_colors = colors_rgb.copy()  # Make a mutable copy
    final_colors[:, :, 3] = alpha_values  # Set the alpha channel

    # --- Step 5: Plot the result ---
    im = ax.imshow(final_colors,
                   origin='lower',
                   extent=[x_edge[0], x_edge[-1], y_edge[0], y_edge[-1]],
                   aspect='auto')

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    # --- Step 6: Create the Colorbar ---
    # Add a colorbar that only represents the Z-to-Color mapping
    sm = plt.cm.ScalarMappable(cmap=cmap_obj, norm=norm_z)
    sm.set_array([])  # You must set the array for the scalar mappable
    if cbar:
        cbar = plt.colorbar(sm, ax=ax, label='Mean of z-variable (Color Hue)')

    return sm, cbar
