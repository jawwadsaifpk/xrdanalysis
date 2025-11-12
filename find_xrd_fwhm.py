import pandas as pd
import numpy as np
from scipy.signal import find_peaks, peak_widths
from scipy.interpolate import interp1d

# --- User Configuration ---

# Update this to the path of your data file
# We'll use the one you uploaded
FILE_PATH = "xrd_data.csv"

# We know our peak of interest is around 44.5 degrees
PEAK_ANGLE_GUESS = 44.5

# How prominent (high) must a peak be to be considered?
# This filters out noise. Your main peak is ~500 counts above
# the local background, so 100 is a safe value.
PROMINENCE_GUESS = 100

# --- End of Configuration ---


def analyze_xrd_peak(file_path, peak_guess, prominence):
    """
    Loads XRD data, finds the closest peak to the guess,
    and calculates its FWHM.
    """
    print(f"Loading data from: {file_path}")
    try:
        # Load the data. Based on your file, we skip the first row ("a,")
        # and specify there is no header.
        data = pd.read_csv(file_path, skiprows=1, header=None)
        data.columns = ['angle', 'intensity']
    except FileNotFoundError:
        print(f"Error: File not found at '{file_path}'")
        print("Please make sure the script is in the same directory as the data file,")
        print("or update FILE_PATH to the correct location.")
        return
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    # Convert data to NumPy arrays for Scipy
    x_angles = data['angle'].values
    y_intensity = data['intensity'].values

    if len(x_angles) == 0:
        print("Error: No data loaded. The file might be empty or in the wrong format.")
        return

    print("Data loaded successfully.")

    # 1. Find all prominent peaks in the entire spectrum
    # 'peaks_indices' holds the array index (not the angle) of each peak
    peaks_indices, properties = find_peaks(y_intensity, prominence=prominence)
    
    if len(peaks_indices) == 0:
        print(f"No peaks found with prominence > {prominence}.")
        print("Try lowering the PROMINENCE_GUESS value.")
        return

    # Get the angle (x-value) for each peak found
    peak_angles = x_angles[peaks_indices]
    print(f"Found {len(peak_angles)} peaks at angles: {[f'{a:.2f}' for a in peak_angles]}")

    # 2. Find the index of the peak closest to our guess
    target_peak_array_index = np.argmin(np.abs(peak_angles - peak_guess))
    target_peak_data_index = peaks_indices[target_peak_array_index]
    
    peak_angle = x_angles[target_peak_data_index]
    peak_intensity = y_intensity[target_peak_data_index]

    print(f"\n--- Analyzing Target Peak ---")
    print(f"Found closest peak to {peak_guess}° at: {peak_angle:.3f}°")
    print(f"Peak Intensity: {peak_intensity:.1f} counts")

    # 3. Calculate the width at 50% prominence (this is the FWHM)
    # We ask for the width of *only* our target peak (by passing [target_peak_data_index])
    # at a relative height of 0.5 (i.e., 50%)
    width_results = peak_widths(y_intensity, [target_peak_data_index], rel_height=0.5)
    
    # The results are in "array index" units, not degrees.
    # width_results[0] = width in indices
    # width_results[2] = left-side position (interpolated index)
    # width_results[3] = right-side position (interpolated index)
    
    width_in_indices = width_results[0][0]
    left_index_pos = width_results[2][0]
    right_index_pos = width_results[3][0]

    # 4. Convert the "index" positions to "angle" values
    # We create a simple linear interpolation function for our x-axis
    # This maps array indices (0, 1, 2, ...) to angles (10.0, 10.02, 10.04, ...)
    f_interp = interp1d(np.arange(len(x_angles)), x_angles)
    
    # Use the function to find the *exact* angle for the left and right
    # interpolated index positions
    left_angle = f_interp(left_index_pos)
    right_angle = f_interp(right_index_pos)

    # The FWHM is the difference between these two angles
    fwhm_degrees = right_angle - left_angle

    print(f"\n--- FWHM Result ---")
    print(f"Left half-max angle:   {left_angle:.4f}°")
    print(f"Right half-max angle:  {right_angle:.4f}°")
    print(f"FWHM:                  {fwhm_degrees:.4f}°")


if __name__ == "__main__":
    analyze_xrd_peak(FILE_PATH, PEAK_ANGLE_GUESS, PROMINENCE_GUESS)