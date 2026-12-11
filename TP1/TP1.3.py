#! /home/sylvain/anaconda3/envs/opencv-env/bin/python

# Conversion GrayLevel

import cv2 as cv
import sys


if (len(sys.argv) != 2):
    print("Error, missing argument. Usage : ", sys.argv[0], " image_name")
    sys.exit(1)

image_name = sys.argv[1]

print("Reading ", image_name)
img = cv.imread(image_name, 1)


if (img is None) : 
    print("Error while importing ", image_name)
    sys.exit(1)


gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

for seuil in range(10, 240, 10):
    retValue,binary = cv.threshold(gray,seuil, 255, cv.THRESH_BINARY)
    print("Return Value : ", seuil, " - " , retValue)
    cv.imwrite("binary_" + f"{seuil:04d}" + "_" + image_name, binary)