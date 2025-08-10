import cv2

def preprocess_custom_image(image_path):
    # Load image in grayscale
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Resize to 28x28
    img = cv2.resize(img, (28, 28))

    # Invert colors if digit is black on white
    if np.mean(img) > 127:
        img = 255 - img

    # Normalize pixel values
    img = img / 255.0

    # Reshape to fit model input
    img = img.reshape(1, 28, 28, 1)

    return img
