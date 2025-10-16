import cv2
import numpy as np
import spectral

# Function to apply foveated rendering based on mouse position with boundary checks
def apply_foveated_rendering(image, focus_point, foveal_radius, blur_strength=10):
    """
    Applies a foveated rendering effect to an image based on the mouse position.
    
    Parameters:
    - image: The RGB image (3D array: height x width x bands)
    - focus_point: The (x, y) coordinates of the central focus area (mouse position)
    - foveal_radius: The radius within which the image remains sharp
    - blur_strength: The intensity of the blur applied in peripheral regions
    
    Returns:
    - A 3D array representing the image with foveated rendering applied
    """
    height, width, bands = image.shape
    
    # Apply Gaussian blur to the entire image
    blurred_image = cv2.GaussianBlur(image, (blur_strength * 2 + 1, blur_strength * 2 + 1), 0)
    
    # Create the foveated image by combining blurred image and sharp focus area
    foveated_image = blurred_image.copy()
    
    # Define the sharp region (within foveal_radius)
    for y in range(height):
        for x in range(width):
            dist = np.sqrt((x - focus_point[0])**2 + (y - focus_point[1])**2)
            
            # If the pixel is within the foveal radius, keep it sharp
            if dist <= foveal_radius:
                foveated_image[y, x] = image[y, x]

    return foveated_image


# Callback function for mouse position
def mouse_callback(event, x, y, flags, param):
    global focus_point
    if event == cv2.EVENT_MOUSEMOVE:
        # Update the focus point to the current mouse position
        focus_point = (x, y)


# Load hyperspectral image (ENVI format with HDR file)
image_path = 'C:/Users/Morteza/OneDrive/Desktop/YouTube/coding/HSI_Images/ENVI/8cal_Seurat_AFTER.hdr'  # Change this path to your hyperspectral file
img = spectral.open_image(image_path)

# Load hyperspectral data
hyperspectral_data = img.load()

# Extract RGB bands (red, green, and blue) from hyperspectral data
# This will create an RGB image from the hyperspectral data
rgb_image = np.dstack((
    hyperspectral_data[:, :, 20],  # Red channel (650 nm)
    hyperspectral_data[:, :, 60],  # Green channel (550 nm)
    hyperspectral_data[:, :, 100]  # Blue channel (450 nm)
))

# Further downscale the image for faster rendering (for demonstration purposes)
# Make the image slightly larger for better effect
rgb_image_small = cv2.resize(rgb_image, (rgb_image.shape[1] // 2, rgb_image.shape[0] // 2))

# Increase sharp region (foveal_radius) for a larger sharp focus area
foveal_radius = 80  # Increase the foveal radius to make sharp region bigger

# Initialize focus point (center of the image)
focus_point = (rgb_image_small.shape[1] // 2, rgb_image_small.shape[0] // 2)

# Set up the OpenCV window and mouse callback
cv2.namedWindow("Foveated Hyperspectral Image")
cv2.setMouseCallback("Foveated Hyperspectral Image", mouse_callback)

# Main loop to display the image and apply foveated rendering
while True:
    # Apply foveated rendering to the downscaled image
    foveated_image = apply_foveated_rendering(rgb_image_small, focus_point, foveal_radius, blur_strength=10)

    # Display the foveated image
    cv2.imshow("Foveated Hyperspectral Image", foveated_image)

    # Wait for the user to press the 'Esc' key to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Close the OpenCV window
cv2.destroyAllWindows()
