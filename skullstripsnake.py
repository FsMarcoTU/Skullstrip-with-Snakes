import os
from sklearn.cluster import KMeans
import cv2
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import CycleGANDataset
from preprocess import skull_strip
import matplotlib.pyplot as plt
from skimage import morphology,measure, filters, segmentation, io, draw
from skimage.color import rgb2gray
import h5py
import socket 
from skimage.segmentation import morphological_geodesic_active_contour, inverse_gaussian_gradient
from skimage.draw import ellipse
from skimage.measure import label, regionprops
from skimage.morphology import closing, square, remove_small_objects
from scipy.signal import find_peaks
from itertools import groupby
from operator import itemgetter
from skimage.morphology import binary_dilation, disk
from skimage.segmentation import find_boundaries
from skimage.measure import find_contours
from skimage.draw import polygon

def apply_mgac(gimage, init_ls, balloon, num_iter=200, smoothing=1):
    """
    Apply the Morphological Geodesic Active Contour (MGAC) algorithm.
    
    Parameters:
    - gimage: Gradient image.
    - init_ls: Initial binary mask.
    - balloon: Balloon parameter.
    - num_iter: Number of iterations.
    - smoothing: Smoothing parameter.
    
    Returns:
    - mgac: Resulting level set after MGAC.
    """
    mgac = morphological_geodesic_active_contour(
        gimage,
        num_iter=num_iter,
        init_level_set=init_ls,
        smoothing=smoothing,
        balloon=balloon,
        threshold='auto'
    )
    return mgac

def preprocess_image(image):
    """
    Preprocess the MRI image:
    - Ensure it's 2D.
    - Normalize to [0, 1].
    """
    image = torch.abs(image)
    if image.ndim > 2:
        image = np.squeeze(image)
    image = (image - image.min()) / (image.max() - image.min())
    return image

def compute_gradient(image, alpha=1000, sigma=2):
    """
    Compute the inverse Gaussian gradient of the image.
    """
    gimage = inverse_gaussian_gradient(image, alpha=alpha, sigma=sigma)
    return gimage

def create_initial_mask(shape, center, radii):
    """
    Create an initial binary mask with an ellipse.
    
    Parameters:
    - shape: Tuple of image dimensions (height, width).
    - center: Tuple (x_center, y_center).
    - radii: Tuple (x_radius, y_radius).
    
    Returns:
    - init_ls: Binary mask with the ellipse.
    """
    init_ls = np.zeros(shape, dtype=np.int8)
    rr, cc = ellipse(center[1], center[0], radii[1], radii[0], shape=shape)
    init_ls[rr, cc] = 1
    return init_ls

def find_plateau_contour_with_plot(gimage, init_ls, balloon_values, area_threshold=50, consecutive_steps=3, minimum_plateau_area=5000):
    """
    Find the plateau contour by applying MGAC with negative balloon parameters and plot the area vs balloon parameter.
    
    Parameters:
    - gimage: Gradient image.
    - init_ls: Initial binary mask.
    - balloon_values: Iterable of balloon parameters (negative values).
    - area_threshold: Maximum allowed change in area to consider as plateau.
    - consecutive_steps: Number of consecutive steps with minimal area change to confirm plateau.
    - minimum_plateau_area: Minimum required area for a plateau to be considered valid.
    
    Returns:
    - plateau_contour: Binary mask representing the plateau contour (whole brain).
    - areas: List of areas corresponding to balloon parameters.
    """
    previous_areas = []
    plateau_contour = None
    areas = []
    plateau_start = None

    for i, balloon in enumerate(balloon_values):
        mgac = apply_mgac(gimage, init_ls, balloon)
        current_area = np.sum(mgac > 0.5)
        areas.append(current_area)
        previous_areas.append(current_area)

        if len(previous_areas) > consecutive_steps:
            previous_areas.pop(0)
            # Calculate the absolute changes between consecutive areas
            changes = [abs(j - k) for j, k in zip(previous_areas[:-1], previous_areas[1:])]
            # Check if all changes are below the threshold and the current area meets the minimum requirement
            if all(change < area_threshold for change in changes) and plateau_start is None and current_area > minimum_plateau_area:
                plateau_start = i - consecutive_steps + 1  # Record the start index of the plateau
                plateau_contour = mgac.copy()
                print(f"Plateau detected at balloon={balloon_values[plateau_start]}, area={current_area}")

    if plateau_contour is None:
        plateau_contour = mgac.copy()
        plateau_area = np.sum(plateau_contour > 0.5)
        if plateau_area > minimum_plateau_area:
            print("No plateau detected. Using the last contour.")
        else:
            print("No valid plateau detected. The last contour does not meet the area requirement.")
    else:
        plateau_area = np.sum(plateau_contour > 0.5)

    if plateau_start is not None:
        # Determine the end index of the plateau for plotting
        plateau_end = plateau_start + consecutive_steps
        # Ensure plateau_end does not exceed the number of balloon values
        plateau_end = min(plateau_end, len(balloon_values))
    return plateau_contour, areas, plateau_area

def create_starting_ellipse(plateau_contour, scale=0.3):
    """
    Create a small ellipse inside the plateau_contour.

    Parameters:
    - plateau_contour: Binary mask of the brain contour.
    - scale: Scaling factor for the ellipse axes relative to the contour.

    Returns:
    - ellipse_mask: Binary mask with the ellipse.
    """
    # Label the plateau_contour
    labeled = measure.label(plateau_contour)
    props = measure.regionprops(labeled)

    if len(props) == 0:
        raise ValueError("No regions found in plateau_contour.")

    # Assuming only one region (whole brain)
    region = props[0]
    centroid = region.centroid
    orientation = region.orientation
    major_axis_length = region.major_axis_length
    minor_axis_length = region.minor_axis_length

    # Define ellipse axes (semi-major and semi-minor)
    ellipse_major = (major_axis_length * scale) / 2
    ellipse_minor = (minor_axis_length * scale) / 2

    # Create an empty mask
    ellipse_mask = np.zeros_like(plateau_contour, dtype=np.uint8)

    # Get coordinates for the ellipse using skimage.draw.ellipse
    rr, cc = draw.ellipse(
        centroid[0],
        centroid[1],
        ellipse_minor,
        ellipse_major,
        rotation=orientation
    )

    # Clip the coordinates to image size to avoid indexing errors
    rr = np.clip(rr, 0, plateau_contour.shape[0] - 1)
    cc = np.clip(cc, 0, plateau_contour.shape[1] - 1)

    # Set the ellipse in the mask
    ellipse_mask[rr, cc] = 1

    return ellipse_mask

def find_tissue_contours_with_plot(
    gimage,
    starting_ellipse,
    plateau_area,
    positive_balloons,
    plateau_contour,
    stop_threshold=300
):
    """
    Find tissue contours by applying MGAC with positive balloon parameters, calculate area differences,
    ensure no overlap with plateau_contour edges within a 2-pixel margin, and plot the results.
    Stops when area difference is less than the specified threshold.

    Parameters:
    - gimage: Gradient image.
    - starting_ellipse: Binary mask of the starting ellipse.
    - plateau_area: Area of the plateau_contour.
    - positive_balloons: Iterable of positive balloon parameters.
    - plateau_contour: Binary mask of the full brain contour.
    - stop_threshold: Threshold for area difference to stop the algorithm (default=300).

    Returns:
    - tissue_contours: List of binary masks representing tissue contours that meet all conditions.
    - area_differences: List of area differences corresponding to the returned tissue contours.
    - processed_balloons: List of balloon parameters that were processed and meet all conditions.
    - optimal_balloon: Selected optimal balloon parameter based on plateau detection and overlap condition.
    """
    area_differences = []
    tissue_contours = []
    processed_balloons = []
    
    # Extract plateau contour edges
    plateau_edges = find_boundaries(plateau_contour, mode='inner')
    # Dilate plateau edges by 2 pixels to create a margin
    dilated_plateau_edges = plateau_edges 
    
    for balloon in positive_balloons:
        mgac = apply_mgac(gimage, starting_ellipse, balloon, smoothing=2)
        if mgac is None:
            print(f"MGAC failed for balloon={balloon:.2f}. Skipping.")
            continue  # Skip if MGAC fails
        
        # Ensure mgac is a binary mask
        mgac_binary = mgac > 0.5
        area_tissue = np.sum(mgac_binary)
        area_difference = plateau_area - area_tissue
        area_differences.append(area_difference)
        tissue_contours.append(mgac_binary)
        processed_balloons.append(balloon)
        print(f"Positive balloon={balloon:.2f}, tissue area={area_tissue}, area difference={area_difference}")
        
        if area_difference < stop_threshold:
            print(f"Stopping early: area difference {area_difference} < threshold {stop_threshold}")
            break

    if not processed_balloons:
        print("No balloons were processed. Returning empty results.")
        return [], [], [], None
    

    # Detect plateau regions
    optimal_balloon = select_optimal_balloon(processed_balloons, area_differences, plateau_area)
    
    if optimal_balloon is not None:
        try:
            optimal_index = processed_balloons.index(optimal_balloon)
        except ValueError:
            print("Optimal balloon parameter not found in processed_balloons.")
            optimal_balloon = None
            optimal_index = None
    else:
        optimal_index = None

    # Additional condition: ensure no overlap within a 2-pixel margin with plateau_contour edges
    if optimal_balloon is not None and optimal_index is not None:
        # Extract current contour edges
        current_contour_edges = find_boundaries(tissue_contours[optimal_index], mode='inner')
        
        # Check for overlap between current contour edges and dilated plateau edges
        overlap = np.logical_and(current_contour_edges, dilated_plateau_edges).any()
        while overlap:
            print(f"Contour of balloon={optimal_balloon:.2f} overlaps with plateau_contour edges within 2 pixels.")
            # Decrease the balloon index to select a smaller balloon parameter
            optimal_index -= 1
            if optimal_index < 0:
                print("No balloon parameter satisfies the additional overlap condition.")
                optimal_balloon = None
                break
            else:
                optimal_balloon = processed_balloons[optimal_index]
                print(f"Checking balloon={optimal_balloon:.2f}...")
                # Re-extract current contour edges for the new balloon
                current_contour_edges = find_boundaries(tissue_contours[optimal_index], mode='inner')
                # Recheck overlap
                overlap = np.logical_and(current_contour_edges, dilated_plateau_edges).any()
        
        if optimal_balloon is not None:
            print(f"Optimal balloon parameter selected: {optimal_balloon:.2f}")
        else:
            print("No optimal balloon parameter found based on the specified conditions.")
    else:
        print("No optimal balloon parameter found from plateau detection.")
    

    # If an optimal balloon was found, truncate the lists up to that index
    if optimal_index is not None and optimal_balloon is not None:
        tissue_contours = tissue_contours[:optimal_index+1]
        area_differences = area_differences[:optimal_index+1]
        processed_balloons = processed_balloons[:optimal_index+1]
    
    return tissue_contours, area_differences, processed_balloons, optimal_balloon

def select_optimal_balloon(
    balloons,
    area_diffs,
    plateau_area,
    window_size=5,
    flatness_threshold=0.05
):
    """
    Select the optimal balloon parameter based on plateau detection and specified conditions.

    Parameters:
    - balloons: List or array of balloon parameters.
    - area_diffs: Corresponding list of area differences.
    - plateau_area: The full plateau area for 70% condition.
    - window_size: Number of points to consider for plateau detection.
    - flatness_threshold: Maximum allowed variation within a window to consider it a plateau.

    Returns:
    - optimal_balloon: The selected optimal balloon parameter.
    """
    balloons = np.array(balloons)
    area_diffs = np.array(area_diffs)
    
    # Calculate the derivative to identify flat regions
    derivatives = np.abs(np.diff(area_diffs))
    
    # Identify windows where the derivative is below the flatness threshold
    plateau_indices = []
    for i in range(len(area_diffs) - window_size + 1):
        window = area_diffs[i:i+window_size]
        if np.max(window) - np.min(window) <= flatness_threshold * plateau_area:
            plateau_indices.append(i + window_size//2)  # Middle index of the plateau window

    # Group contiguous plateau indices into plateau regions
    plateau_regions = []
    for k, g in groupby(enumerate(plateau_indices), lambda ix: ix[0] - ix[1]):
        group = list(map(itemgetter(1), g))
        plateau_regions.append(group)

    # Sort plateau regions by their length (number of points) in descending order
    plateau_regions = sorted(plateau_regions, key=lambda x: len(x), reverse=True)
    print(f"Detected {len(plateau_regions)} plateau regions.")
    
    for plateau in plateau_regions:
        if not plateau:
            continue
        # Select the median balloon parameter within the plateau
        optimal_index = plateau[len(plateau)//2]
        optimal_balloon = balloons[optimal_index]
        optimal_area_diff = area_diffs[optimal_index]
        
        # Check if the area difference is larger than 70% of the full area
        if optimal_area_diff > 0.7 * plateau_area:
            print(f"Selected balloon parameter {optimal_balloon:.2f} has area difference {optimal_area_diff} > 70% of plateau_area.")
            # Continue to the next plateau
            continue
        else:
            print(f"Optimal balloon parameter selected: {optimal_balloon:.2f} with area difference {optimal_area_diff}")
            return optimal_balloon

    # If all plateau regions have area differences > 70%, return None or handle accordingly
    print("All plateau regions have area differences exceeding 70% of the plateau area.")
    return None

def get_filled_largest_contour(processed_balloons, tissue_contours, optimal_balloon):
    if optimal_balloon is None:
        print("No optimal balloon parameter was selected. Contour cannot be plotted.")
        return None

    try:
        # Find the index of the optimal balloon parameter
        print(f"Optimal balloon parameter selected: {optimal_balloon:.2f}")
        optimal_index = processed_balloons.index(optimal_balloon)
    except ValueError:
        print("Optimal balloon parameter not found in processed_balloons.")
        return None

    if optimal_index >= len(tissue_contours):
        print("Invalid optimal index. Cannot plot the contour.")
        return None

    # Retrieve the corresponding tissue mask
    optimal_mask = tissue_contours[optimal_index]

    # Find contours at a constant value of 0.5
    contours = find_contours(optimal_mask, level=0.5)

    if not contours:
        print("No contours found in the optimal mask.")
        return None

    # Select the largest contour based on the number of points
    largest_contour = max(contours, key=lambda contour: len(contour))

    # Create an empty mask with the same shape as the optimal mask
    filled_mask = np.zeros_like(optimal_mask, dtype=np.uint8)

    # Extract the row and column coordinates of the largest contour
    rr, cc = polygon(largest_contour[:, 0], largest_contour[:, 1])

    # Ensure the coordinates are within the mask boundaries
    rr = np.clip(rr, 0, filled_mask.shape[0] - 1)
    cc = np.clip(cc, 0, filled_mask.shape[1] - 1)

    # Fill the largest contour on the mask
    filled_mask[rr, cc] = 1

    return filled_mask

def skull_strip(image,negative_balloons_iter = 30, positive_balloons_iter = 50):    

    image = preprocess_image(image)
    gimage = compute_gradient(image)
    # Define initial ellipse parameters
    x_center, y_center = 160, 160  # Adjust based on image dimensions
    x_radius, y_radius = 140, 150    # Radii of the initial ellipse (adjust as needed)
    init_ls = create_initial_mask(image.shape, (x_center, y_center), (x_radius, y_radius))
    negative_balloons = np.linspace(-5, -0.1, num=negative_balloons_iter)  # Adjust range and step as needed
    # Find the plateau contour and plot the graph
    plateau_contour, areas, plateau_area = find_plateau_contour_with_plot(gimage, init_ls, negative_balloons)
    print(plateau_area)
    starting_ellipse = create_starting_ellipse(plateau_contour, scale=0.3)
    positive_balloons = np.linspace(0, 5, num=positive_balloons_iter)  # Adjust range and step as needed
    tissue_contours, area_differences, processed_balloons, optimal_balloon = find_tissue_contours_with_plot(
        gimage,
        starting_ellipse,
        plateau_area,
        positive_balloons,
        plateau_contour,  # Pass the plateau_contour here
        stop_threshold=1000
    )

    filled_contour_mask = get_filled_largest_contour(processed_balloons, tissue_contours, optimal_balloon)

    return ~filled_contour_mask.astype(bool)