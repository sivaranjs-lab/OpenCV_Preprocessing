import cv2 as cv
import numpy as np

#Q1
##Load the colour image
img = cv.imread("dog.jpg")
##Load the greyscale image
img2 = cv.imread("dog.jpg",0) #0 for black and white (greyscale image)
##Displaying the images
cv.imshow("Dog Image", img)
cv.imshow("Black and White Dog Image", img2)
##Saving the greyscale image 
cv.imwrite("Greyscale.jpg",img2)
##Shape of the images
print(img.shape) #Colour image shape
print(img2.shape) #Greyscale image shape
##Q1 Breakdown : 
## - Colour image (350, 642, 3): Has 3 channels (Red, Green, Blue – RGB) to represent colours.
## - Greyscale image (350, 642): Has only 1 channel to represent brightness (black, white, and shades of grey).

#Q2
print(img[100, 150])   # Colour pixel
print(img2[100, 150])  # Greyscale pixel
##Q2 Breakdown :
## The colour pixel value at position `img[100, 150]` is `[16, 62, 50]`, which represents Blue = 16, Green = 62, and Red = 50 in **BGR order** (OpenCV format).
## The grayscale pixel value is `53`, representing the brightness intensity of that pixel.
## Thus, the colour image uses three values (BGR), while the grayscale image uses a single intensity value. 

#Q3:
img03 = cv.imread('image.jpg')
##Check if the image is loaded successfully
if img03 is None:
    print("Error: Image not found")
else:
    print("Image loaded successfully")
##Q3 Breakdown :
## The code attempts to load an image named 'image.jpg'. If the image is not found, it prints an error message; otherwise, it confirms successful loading.  

#Wait
cv.waitKey(0)
#Destroy all windows
cv.destroyAllWindows()
