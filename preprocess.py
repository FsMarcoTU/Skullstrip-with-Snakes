import numpy as np
from matplotlib import pyplot as plt
from skimage.segmentation import watershed as skwater
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import CycleGANDataset
from skimage.filters import threshold_otsu
import torch
from sklearn.cluster import KMeans
from skimage.morphology import (disk, binary_dilation, remove_small_holes, 
                                remove_small_objects, closing, opening)
from skimage.segmentation import flood_fill
from skimage.measure import label, regionprops
from scipy.ndimage import binary_fill_holes, gaussian_filter
import cv2
from sklearn.cluster import KMeans
from skimage import filters, measure, morphology, segmentation

def update_mask(resulting_mask):
    """
    Update the mask based on the presence of masked pixels in all four directions.

    Parameters:
    - resulting_mask (np.ndarray): A 2D boolean array where True represents masked pixels.

    Returns:
    - np.ndarray: The updated mask after applying the algorithm.
    """
    # Invert the mask to get unmasked pixels as True
    inverted_mask = np.logical_not(resulting_mask)
    
    # Initialize the updated mask with the inverted mask
    updated_mask = inverted_mask.copy()
    
    # Compute cumulative masks in all four directions
    # +y (Up)
    mask_up = np.logical_or.accumulate(inverted_mask, axis=0)
    mask_up_shift = np.roll(mask_up, 1, axis=0)
    mask_up_shift[0, :] = False  # No pixels above the first row

    # -y (Down)
    mask_down = np.logical_or.accumulate(inverted_mask[::-1, :], axis=0)[::-1, :]
    mask_down_shift = np.roll(mask_down, -1, axis=0)
    mask_down_shift[-1, :] = False  # No pixels below the last row

    # +x (Left)
    mask_left = np.logical_or.accumulate(inverted_mask, axis=1)
    mask_left_shift = np.roll(mask_left, 1, axis=1)
    mask_left_shift[:, 0] = False  # No pixels to the left of the first column

    # -x (Right)
    mask_right = np.logical_or.accumulate(inverted_mask[:, ::-1], axis=1)[:, ::-1]
    mask_right_shift = np.roll(mask_right, -1, axis=1)
    mask_right_shift[:, -1] = False  # No pixels to the right of the last column

    # Condition: All four directions must have at least one masked pixel
    condition = mask_up_shift & mask_down_shift & mask_left_shift & mask_right_shift

    # Update the mask: Mask the pixels that meet the condition and are currently unmasked
    updated_mask[condition] = True

    return updated_mask

def keep_largest_component(mask):
    labeled_mask = measure.label(mask)  # Label connected components
    regions = measure.regionprops(labeled_mask)  # Get properties of labeled regions
    if len(regions) > 0:
        largest_region = max(regions, key=lambda region: region.area)  # Find the largest region
        largest_component = (labeled_mask == largest_region.label).astype(np.uint8)  # Keep only the largest
        return largest_component
    return mask  # Return original mask if no regions found

def region_growing(image, seeds, threshold=4000):
    """
    Perform region growing from seed points in an image.
    
    Parameters:
    - image: 2D numpy array representing the grayscale image.
    - seeds: List of tuples, each representing (x, y) coordinates of a seed point.
    - threshold: Intensity tolerance for region growing.
    
    Returns:
    - output: 2D numpy array mask where grown regions are marked with 1.
    """
    output = np.zeros_like(image, dtype=np.uint8)  # Output mask
    for seed in seeds:
        x, y = seed
        # Use morphology.flood from scikit-image with tolerance
        # morphology.flood returns the coordinates; convert to mask
        try:
            region = morphology.flood(image, (x, y), tolerance=threshold)
            output[region] = 1  # Mark region as part of the output mask
        except Exception as e:
            warnings.warn(f"Flooding failed at seed {seed} with threshold {threshold}: {e}")
    return output

def find_optimal_threshold(image, seeds, initial_threshold=4000, step=100, max_threshold=10000, 
                          threshold_factor=2, selection_mode='largest_increase'):
    """
    Dynamically find the optimal threshold for region growing by identifying regions
    of significant increases and selecting the first threshold of the region based on
    the selected mode.

    Parameters:
    - image: 2D numpy array representing the grayscale image.
    - seeds: List of tuples, each representing (x, y) coordinates of a seed point.
    - initial_threshold: Starting threshold value.
    - step: Increment step for the threshold.
    - max_threshold: Maximum threshold to search up to.
    - threshold_factor: Multiplier for median difference to determine significance.
    - selection_mode: Strategy for selecting the optimal threshold.
                      Options:
                      - 'largest_increase': Selects the first point of the region with the largest single increase.
                      - 'first_unusual_increase': Selects the first point of the first region with an unusual increase.

    Returns:
    - optimal_threshold: The selected optimal threshold value.
    - areas: List of mask areas corresponding to each threshold tested.
    - thresholds: List of thresholds tested.
    """
    thresholds = list(range(initial_threshold, max_threshold + step, step))
    areas = []
    
    counter = 0
    for thresh in thresholds:
        mask = region_growing(image, seeds, threshold=thresh)
        area = np.sum(mask)
        areas.append(area)
        print(f"Threshold: {thresh}, Mask Area: {area}")
        counter += 1
        if area > 30000:  # Skull should not be more than 40000 pixels
            break
    
    # Calculate the differences between consecutive areas
    area_diffs = np.diff(areas)
    
    # Identify where the difference exceeds a certain multiple of the median difference
    median_diff = np.median(area_diffs)
    significant_increase_indices = np.where(area_diffs > threshold_factor * median_diff)[0]
    
    if len(significant_increase_indices) == 0:
        print(f"No significant increase detected. Reducing step size to {step-100}")
        if step - 100 <= 0:
            print("Step size too small. Returning initial threshold.")
            return initial_threshold, areas, thresholds[:counter]
        return find_optimal_threshold(image, seeds, initial_threshold, step-100, max_threshold, threshold_factor, selection_mode)
    
    # Group consecutive significant increases into regions
    regions = []
    current_region = [significant_increase_indices[0]]
    
    for idx in significant_increase_indices[1:]:
        if idx == current_region[-1] + 1:
            current_region.append(idx)
        else:
            regions.append(current_region)
            current_region = [idx]
    regions.append(current_region)  # Add the last region
    
    # For 'largest_increase' mode, find the region with the largest single increase
    if selection_mode == 'largest_increase':
        region_max_increases = []
        for region in regions:
            max_increase = area_diffs[region].max()
            max_increase_idx = region[np.argmax(area_diffs[region])]
            region_max_increases.append((max_increase, max_increase_idx))
        
        # Find the region with the overall maximum increase
        overall_max_increase, overall_max_idx = max(region_max_increases, key=lambda x: x[0])
        
        # Find which region contains this maximum increase
        for region in regions:
            if overall_max_idx in region:
                optimal_region = region
                break
        
        # The optimal threshold is the first threshold of this region
        optimal_threshold = thresholds[optimal_region[0]]
        
        print(f"Significant increases detected in regions: {regions}")
        print(f"Largest single increase of {overall_max_increase} at threshold index {overall_max_idx + 1} (Threshold={thresholds[overall_max_idx + 1]})")
        print(f"Optimal threshold selected: {optimal_threshold}")
    
    # For 'first_unusual_increase' mode, select the first region with an unusual increase
    elif selection_mode == 'first_increase':
        # Select the first region
        first_region = regions[0]
        optimal_threshold = thresholds[first_region[0]]
        
        print(f"Significant increases detected in regions: {regions}")
        print(f"First unusual increase region starts at threshold index {first_region[0] + 1} (Threshold={thresholds[first_region[0] + 1]})")
        print(f"Optimal threshold selected: {optimal_threshold}")
    
    else:
        raise ValueError("Invalid selection_mode. Choose 'largest_increase' or 'first_unusual_increase'.")
    
    return optimal_threshold, areas, thresholds[:counter]

def skull_strip(image: torch.Tensor, image_type="16bit", start_threshold = 0, step=300, mode="first_increase") -> np.ndarray:
    """
    Function to perform skull stripping on a 2D MRI image using Kmeans, region growing, and an algorithm to find the optimal threshold for region growing.

    Input: 
    - image: The image as a complex torch.tensor
    - image_type: The type of image to normalize to. Options are "8bit" or "16bit"
    - start_threshold: The initial threshold to start region growing from

    Output:
    - resulting_mask: The resulting brain mask
    """
    gray = torch.abs(image).numpy()

    # Convert image to bit image

    if image_type == "8bit":
        image_min, image_max = gray.min(), gray.max()
        image_bit = ((gray - image_min) / (image_max - image_min) * 255).astype('uint8')
    elif image_type == "16bit":
        image_min, image_max = gray.min(), gray.max()
        image_bit = ((gray - image_min) / (image_max - image_min) * 65535).astype('uint16')
    

    #### Clahe img. Idk if this is necessary but it seemed to make the results better. I have to check again. ####
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(7,7))
    clahe_img = clahe.apply(image_bit)

    ################# Apply kmeans clustering. We use 3 clusters to separate the background, the skull and the brain tissue.#################

    smoothed_img = filters.gaussian(image_bit, sigma=1.8)  # Adjust sigma for more/less smoothing. We smooth because it helps k-means
    n_clusters = 3
    pixels = smoothed_img.reshape(-1, 1)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=100)
    kmeans.fit(pixels)
    clustered = kmeans.labels_.reshape(smoothed_img.shape)
    cluster_centers = kmeans.cluster_centers_

    # Identify cluster sizes
    unique, counts = np.unique(clustered, return_counts=True)
    cluster_sizes = dict(zip(unique, counts))
    sorted_clusters = sorted(cluster_sizes.items(), key=lambda item: item[1], reverse=True)
    ####################################################### Choose the correct cluster.
    # Take the smallest cluster if the points of a central circle DONT belong to that cluster. Otherwise take the second smallest cluster.

    smallest_cluster_label = sorted_clusters[-1][0]
    second_smallest_cluster_label = sorted_clusters[-2][0]

    
    cluster_1_pixels = pixels[clustered.flatten() == smallest_cluster_label]
    cluster_2_pixels = pixels[clustered.flatten() == second_smallest_cluster_label]

  
    def compute_average_distance_to_image_center(cluster_pixels, image_shape):
        """
        Computes the average Euclidean distance of points in the cluster from the image center.
        """
        # Calculate the image center
        image_center = np.array([image_shape[0] / 2, image_shape[1] / 2])

        # Compute Euclidean distances from the image center
        distances = np.linalg.norm(cluster_pixels - image_center, axis=1)
        
        return np.mean(distances)

    # Assume `image_shape` is the shape of the image as (height, width)
    image_shape = smoothed_img.shape  # Replace with the actual dimensions of your image

    # Calculate average distances from the image center
    avg_distance_1 = compute_average_distance_to_image_center(cluster_1_pixels, image_shape)
    avg_distance_2 = compute_average_distance_to_image_center(cluster_2_pixels, image_shape)


    diff =  cluster_sizes[second_smallest_cluster_label] - cluster_sizes[smallest_cluster_label]
    if diff > 7000:
        chosen_cluster_label = smallest_cluster_label
        print(f"\nCluster {smallest_cluster_label} is chosen because the size difference ({diff}) is greater than 7000.")
    else:
        # Calculate average distances from the image center
        avg_distance_1 = compute_average_distance_to_image_center(cluster_1_pixels, image_shape)
        avg_distance_2 = compute_average_distance_to_image_center(cluster_2_pixels, image_shape)

        if avg_distance_1 > avg_distance_2:
            chosen_cluster_label = smallest_cluster_label
            print(f"\nCluster {smallest_cluster_label} is less centralized and selected as the correct cluster.")
        else:
            chosen_cluster_label = second_smallest_cluster_label
            print(f"\nCluster {second_smallest_cluster_label} is less centralized and selected as the correct cluster.")


    chosen_cluster_points = clahe_img[clustered == chosen_cluster_label]
    low_threshold = np.percentile(chosen_cluster_points, 0.5)
    high_threshold = np.percentile(chosen_cluster_points, 99.5)


    seed_mask = (clustered == chosen_cluster_label) & (
        (clahe_img > low_threshold) & (clahe_img <= high_threshold)
    )
    seeds = np.argwhere(seed_mask)



    # Find the optimal threshold for region growing. The optimal threshold is the threshold just before the largest increase in area.
    optimal_thresh, areas, thresh_values = find_optimal_threshold(
    image=image_bit,
    seeds=seeds,
    initial_threshold=start_threshold,
    step=step,
    max_threshold=10000,  
    threshold_factor=1.5,
    selection_mode=mode
)
    # ######################################################################

    # Perform region growing with the optimal threshold. The mask should at least have 3% of the image size. So whenever the mask size is below 3% we increase the threshold to include 
    #pixels.
    # Initialize variables for the loop
    max_iterations = 50          # Maximum number of threshold increments
    threshold_increment = 100    # Amount to increase the threshold each iteration
    iteration = 0
    image_size = image_bit.size
    target_size = 0.03 * image_size  # 1% of the image size

    while iteration < max_iterations:
        print(f"Iteration {iteration + 1}: Using threshold = {optimal_thresh}")
        
        # Perform region growing with the current threshold
        mask = region_growing(clahe_img, seeds, threshold=optimal_thresh)
        
        #####################################################################
        
        # Smooth the mask
        largest_component_mask = keep_largest_component(mask)
        updated_mask = morphology.remove_small_objects(largest_component_mask.astype(bool), min_size=64)
        updated_mask = morphology.remove_small_holes(updated_mask, area_threshold=64)
        
        contour_mask = (updated_mask * 255).astype(np.uint8)
        
        # Add background to the mask and smooth again
        contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        
        largest_contour = max(contours, key=cv2.contourArea)
        filled_mask = np.zeros_like(contour_mask)
        cv2.drawContours(filled_mask, [largest_contour], -1, color=255, thickness=cv2.FILLED)
        filled_mask = (filled_mask > 0).astype(np.uint8)
        
        inverted_mask = np.logical_not(filled_mask)
        resulting_mask = np.clip(inverted_mask.astype(int) + largest_component_mask.astype(int), 0, 1).astype(bool)
        resulting_mask = morphology.remove_small_holes(resulting_mask, area_threshold=16)
        inverted_mask2 = np.logical_not(resulting_mask)
        resulting_mask = keep_largest_component(inverted_mask2.astype(int)).astype(bool)
        resulting_mask = np.logical_not(resulting_mask)
        
        # Algorithm with cross into all directions from the currently processed pixel
        resulting_mask = update_mask(resulting_mask)
        
        # Calculate the size of the mask
        mask_size = np.sum(resulting_mask)
        mask_percentage = (mask_size / image_size) * 100
        print(f"Mask size: {mask_size} pixels ({mask_percentage:.2f}%)")
        
        if mask_size >= target_size:
            print("Desired mask size achieved.")
            break
        else:
            print("Mask size below 3%. Increasing threshold and retrying.")
            optimal_thresh += threshold_increment
            iteration += 1

    return ~resulting_mask

################################################################ Here starts the code for the normalization ####################################################################

def calculate_wm_shift(histogram: np.histogram, desired_wm_peak: float = 0.5, num_bins: int = 100) -> np.float32:
    """
    Calculate the shift needed to align the white matter peak with the desired value.
    
    Parameters:
        histogram (np.ndarray): The histogram of pixel intensities.
        desired_wm_peak (float): The desired white matter peak intensity. Default is 0.5.
        num_bins (int): The number of bins to use for histogram calculation. Default is 100.
    
    Returns:
        np.float: The shift needed to align the white matter peak with the desired value.
    """


    # Compute histogram and identify the WM peak
    hist, bin_edges = histogram[0], histogram[1]
    max_bin_idx = np.argmax(hist)
    wm_peak = (bin_edges[max_bin_idx] + bin_edges[max_bin_idx + 1]) / 2

    # Calculate shift needed to align WM peak with the desired value
    shift = desired_wm_peak - wm_peak
    return shift


def histogram_stretch(hist, w=98):
    """
    Perform histogram stretching based on the specified percentile.

    Parameters:
    - hist: tuple (counts, bin_edges), output from np.histogram
    - w: float, percentile to use for stretching (default 98)

    Returns:
    - stretch_fn: function to map pixel intensities to [0,1]
    """
    counts, bin_edges = hist
    total = counts.sum()
    cumulative = np.cumsum(counts)

    # Calculate lower and upper percentile thresholds
    lower_percentile = (100 - w) / 2
    upper_percentile = 100 - lower_percentile

    lower_count = total * (lower_percentile / 100.0)
    upper_count = total * (upper_percentile / 100.0)

    # Find the bin indices where cumulative counts exceed the thresholds
    lower_idx = np.searchsorted(cumulative, lower_count)
    upper_idx = np.searchsorted(cumulative, upper_count)

    lower_bound = bin_edges[lower_idx]
    upper_bound = bin_edges[upper_idx]

    def stretch(x):
        """
        Map the input pixel intensities to [0,1] based on the computed bounds.
        Values below lower_bound are set to 0.
        Values above upper_bound are set to 1.
        Others are scaled linearly.
        """
        x_stretched = (x - lower_bound) / (upper_bound - lower_bound)
        x_stretched = np.clip(x_stretched, 0, 1)
        return x_stretched

    return stretch


def normalize_brain_tissue(brain_mask, original_image):
    """
    This function takes as input the brain mask and the original image and works on the histogram of the brain tissue to normalize it. It will stretch the histogram 
    linearly to the range of 0-1. Then it will shifht he highest bin of the histogram (the WM peak) to 0.5, so that for all scans the WM peak is at the same intensity. 
    This results in images not perfectly in the range of 0-1, but the WM peak is always at 0.5. 
    Input:
    original_image: The original image as a complex torch tensor
    brain_mask: The brain mask as a numpy array
    """

    magnitude = torch.abs(original_image)

    unmasked_pixels = magnitude[~brain_mask]
    unmasked_pixels_np = unmasked_pixels.cpu().numpy()
    histogram = np.histogram(unmasked_pixels_np, bins=100)

    # Apply stretch
    stretch_fn = histogram_stretch(histogram, w=98)
    stretched_pixels = stretch_fn(unmasked_pixels_np)
    stretched_histogram = np.histogram(stretched_pixels, bins=100)

    shift = calculate_wm_shift(stretched_histogram, desired_wm_peak=0.5)
    shifted_pixels = stretched_pixels + shift

    shifted_image = magnitude.clone().cpu().numpy()
    shifted_image[~brain_mask] = shifted_pixels

    shifted_histogram = np.histogram(shifted_pixels, bins=100)
    roi_min = unmasked_pixels_np.min()
    roi_max = unmasked_pixels_np.max()

    # Create a mask for pixels outside the ROI but within the ROI intensity range
    #additional_mask = ((magnitude >= roi_min) & (magnitude <= roi_max) & (brain_mask)).numpy() # this mask for pixels in the intensity range of the roi but outside the roi
    additional_mask = (brain_mask) # this mask for all pixels outside the roi
    additional_mask = additional_mask.astype(bool)
    additional_pixels = magnitude[additional_mask]
    stretched_additional_pixels = stretch_fn(additional_pixels)
    shifted_additional_pixels = stretched_additional_pixels + shift
    shifted_image[additional_mask] = shifted_additional_pixels
    return shifted_image