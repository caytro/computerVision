#! /home/sylvain/anaconda3/envs/opencv-env/bin/python

# findContours, drawContours, boundingRect,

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
seuil = 130
retValue,binary = cv.threshold(gray,seuil, 255, cv.THRESH_BINARY_INV)
cv.imwrite("binary_" + f"{seuil:04d}" + "_" + image_name, binary)

contours, hierarchy = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
binary_bgr = cv.cvtColor(binary, cv.COLOR_GRAY2BGR)
cv.drawContours(binary_bgr, contours, -1, (0, 255, 0), 2)
cv.imwrite("contour_" + image_name, binary_bgr)

print("Nbre de contours : ", len(contours))

areas = [cv.contourArea(c) for c in contours]
areas.sort(reverse=True)
print("Aires des 20 plus gros objets ")
for area in areas[:20]:
    print(area)

min_area = 1000
print("Choix : min_area = ", min_area)
objects = [contour for contour in contours if cv.contourArea(contour) > min_area ]
print("Objects candidates for min_area = ", min_area, " : ", len(objects))

binary_bgr = cv.cvtColor(binary, cv.COLOR_GRAY2BGR)
cv.drawContours(binary_bgr, objects, -1, (0,0,255), 3)
cv.imwrite("objects_" + image_name, binary_bgr)

print("Bounding boxes")
rectangles = []
height, width, channels = img.shape

for obj in objects :
    rectangle = cv.boundingRect(obj)
    x,y,w,h = rectangle
    if ((w/width > 0.9) and (h/height > 0.9 )):
        print(rectangle, " -> Bord de l'image")
    else:
        rectangles.append(rectangle)
        print(rectangle)
        

boxes = img.copy()
for rectangle in rectangles:
    cv.rectangle(boxes, rectangle, (255, 0, 0), 3)
cv.imwrite("boxes_" + image_name, boxes)