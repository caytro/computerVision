#! /home/sylvain/anaconda3/envs/opencv-env/bin/python

# Conversion GrayLevel

import cv2 as cv
import sys
import numpy as np


if (len(sys.argv) != 2):
    print("Error, missing argument. Usage : ", sys.argv[0], " image_name")
    sys.exit(1)

image_name = sys.argv[1]

print("Reading ", image_name)
img = cv.imread(image_name, 1)


if (img is None) : 
    print("Error while importing ", image_name)
    sys.exit(1)

height, width, channels = img.shape
b,g,r = cv.split(img)

gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
cv.imwrite("gray_" + image_name, gray)

print("Image RVB : ", img.shape, " - ", img.dtype)
print("Image gray : ", gray.shape, " - ", gray.dtype)

for x in range(0, width, 300):
    for y in range(0, height, 300):
        print(img[y,x], " -> ", gray[y,x], " Avg : ", np.mean(img[y,x])  ," -  Max : ", max(img[y,x]))
