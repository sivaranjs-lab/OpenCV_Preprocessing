import os
import cv2 as cv
import numpy as np

# ---------------- Setup ----------------
# The image sits in the project folder, next to this file.
IMAGE_PATH = "dog.jpg"

# All output images go into one folder so the project stays tidy.
OUTPUT_DIR = "output_images"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def save(name, picture):
    # Small helper so every output goes to the same folder.
    path = os.path.join(OUTPUT_DIR, name)
    cv.imwrite(path, picture)
    print("Saved:", path)


# Load the colour image and check it really loaded.
# If the name is wrong, imread gives back None and the rest of the code would crash.
img = cv.imread(IMAGE_PATH)
if img is None:
    print("Error: could not load", IMAGE_PATH)
    print("Check the file name and make sure the image is in this folder.")
    raise SystemExit(1)

# Grayscale copy. The 0 flag tells imread to load it as greyscale directly.
img2 = cv.imread(IMAGE_PATH, 0)
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)


# ---------------- Q1: Shapes of the colour and greyscale images ----------------
print("Colour image shape:", img.shape)
print("Greyscale image shape:", img2.shape)
# The colour image has 3 channels (Blue, Green, Red), so its shape has a third number.
# The greyscale image has 1 channel (brightness), so it only has height and width.
save("q1_greyscale.jpg", img2)


# ---------------- Q2: Pixel values at img[100, 150] ----------------
print("Colour pixel [100, 150]:", img[100, 150])
print("Greyscale pixel [100, 150]:", img2[100, 150])
# The colour pixel is 3 values in BGR order (Blue, Green, Red), because OpenCV uses BGR.
# The greyscale pixel is a single brightness value from 0 (black) to 255 (white).


# ---------------- Q3: What imread returns with a wrong file name ----------------
# imread returns None when the file is missing or can't be read.
# So we check for None before using the image.
wrong_img = cv.imread("image.jpg")
if wrong_img is None:
    print("Error: Image not found")
else:
    print("Image loaded successfully")


# ---------------- Q4: Resize to 100x100, 300x300, 600x600 ----------------
# Shrinking uses INTER_AREA, because it keeps the picture cleaner when getting smaller.
# 600x600 makes the height bigger (350 -> 600), so INTER_CUBIC is smoother there.
small = cv.resize(img, (100, 100), interpolation=cv.INTER_AREA)
medium = cv.resize(img, (300, 300), interpolation=cv.INTER_AREA)
large = cv.resize(img, (600, 600), interpolation=cv.INTER_CUBIC)

save("q4_resize_100x100.jpg", small)
save("q4_resize_300x300.jpg", medium)
save("q4_resize_600x600.jpg", large)


# ---------------- Q5: Resize with a different aspect ratio ----------------
# 500x100 is much wider than it is tall, so the dog gets squashed.
# This is kept on purpose to show the distortion.
wide = cv.resize(img, (500, 100), interpolation=cv.INTER_AREA)
save("q5_resize_500x100_distorted.jpg", wide)


# ---------------- Q6: Gaussian blur with kernel sizes 3, 9, 21 ----------------
# A bigger kernel means more smoothing. Odd numbers are used because the kernel needs a centre pixel.
# Sigma is 0, so OpenCV works out the blur strength from the kernel size.
for k in [3, 9, 21]:
    blurred = cv.GaussianBlur(img, (k, k), 0)
    save(f"q6_blur_{k}x{k}.jpg", blurred)


# ---------------- Q7: Canny with three threshold pairs ----------------
# Edges above the high threshold are strong. Edges between the two are kept only
# if they touch a strong edge. Lower values find more edges (and more noise).
thresholds = [(50, 100), (100, 200), (200, 300)]
for low, high in thresholds:
    edges = cv.Canny(gray, low, high)
    save(f"q7_canny_{low}_{high}.jpg", edges)


# ---------------- Q8: Canny on the original vs the blurred image ----------------
# A 5x5 blur is mild enough to keep the outline but still smooths the fur.
# Both versions use (100, 200), so the blur is the only difference.
blurred_gray = cv.GaussianBlur(gray, (5, 5), 0)

edges_original = cv.Canny(gray, 100, 200)
edges_blurred = cv.Canny(blurred_gray, 100, 200)

save("q8_canny_original.jpg", edges_original)
save("q8_canny_after_blur.jpg", edges_blurred)


# ---------------- Q9: 200x200 black and white images with NumPy ----------------
# np.zeros gives all 0s, which is black. np.full with 255 gives white.
# uint8 is the normal image data type (0 to 255).
black_img = np.zeros((200, 200), dtype=np.uint8)
white_img = np.full((200, 200), 255, dtype=np.uint8)

save("q9_black_200x200.jpg", black_img)
save("q9_white_200x200.jpg", white_img)


# ---------------- Q10: Diagonal line with np.eye, then Canny ----------------
# np.eye puts 1s on the diagonal. Multiplying by 255 makes them white.
diagonal = np.eye(200, dtype=np.uint8) * 255
save("q10_diagonal.jpg", diagonal)

diagonal_edges = cv.Canny(diagonal, 50, 150)
save("q10_diagonal_canny.jpg", diagonal_edges)

print("All done. Check the", OUTPUT_DIR, "folder.")
