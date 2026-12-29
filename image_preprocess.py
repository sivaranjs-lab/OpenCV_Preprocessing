import cv2 as cv

#Resize
resized = cv.resize(img, (300, 300))
cv.imshow("Resized Image", resized)