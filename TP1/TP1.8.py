#! /home/sylvain/anaconda3/envs/opencv-env/bin/python

# arcLength

import cv2 as cv
import sys
import math


if (len(sys.argv) != 2):
    print("Error, missing argument. Usage : ", sys.argv[0], " image_name")
    sys.exit(1)

image_name = sys.argv[1]
image_base_name = image_name[:-4]

print("Reading ", image_name)
img = cv.imread(image_name, 1)


if (img is None) : 
    print("Error while importing ", image_name)
    sys.exit(1)

blur = cv.GaussianBlur(img, (5,5),0)

hsv = cv.cvtColor(blur, cv.COLOR_BGR2HSV)
h,s,v= cv.split(hsv)

cv.imwrite("hue_" + image_base_name + ".jpg", h)
cv.imwrite("sat_" + image_base_name + ".jpg", s)
cv.imwrite("val_" + image_base_name + ".jpg", v)

ret_val,masque_couleur = cv.threshold(s,100,255,cv.THRESH_BINARY)
cv.imwrite("col_mask_" + image_base_name + ".jpg",masque_couleur)

ret_val,masque_sombre = cv.threshold(v, 130, 255, cv.THRESH_BINARY_INV)
cv.imwrite("dark_mask_" + image_base_name + ".jpg",masque_sombre)

binary = cv.bitwise_or(masque_sombre, masque_couleur)
cv.imwrite("binary_" + image_base_name + ".jpg", binary)

# Morphologie
kernel = cv.getStructuringElement(cv.MORPH_RECT, (3,3))
# Dilatation
dilated = cv.dilate(binary, kernel, iterations=1)
# Erosion
eroded = cv.erode(binary, kernel, iterations=1)
# Fermeture
closed = cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel)

cv.imwrite("dilated_" + image_base_name + ".jpg", dilated)
cv.imwrite("eroded_" + image_base_name + ".jpg", eroded)
cv.imwrite("closed_" + image_base_name + ".jpg", closed)

#contours, hierarchy = cv.findContours(dilated, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
#binary_bgr = cv.cvtColor(dilated, cv.COLOR_GRAY2BGR)

contours, hierarchy = cv.findContours(closed, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
binary_bgr = cv.cvtColor(closed, cv.COLOR_GRAY2BGR)
cv.drawContours(binary_bgr, contours, -1, (0, 255, 0), 2)
cv.imwrite("contour_" + image_base_name + ".jpg", binary_bgr)

print("Nbre de contours : ", len(contours))


min_area = 1000
min_circularity = 0.05
height, width, channels = img.shape
print("Choix : min_area = ", min_area)
objects = []
for contour in contours:
    rectangle = cv.boundingRect(contour)
    area = cv.contourArea(contour)
    if (area > min_area):
        x,y,w,h = rectangle
        perimeter=cv.arcLength(contour, True)
        if (perimeter * w * h != 0):
            circularity = 4 * math.pi * area / (perimeter ** 2)
            if (circularity > min_circularity):
                extent = area / (w * h)
                x_center = int(x + w/2)
                y_center = int(y + h/2)
                obj={}
                obj["rectangle"] = rectangle
                obj["contour"] = contour
                obj["perimeter"] = cv.arcLength(contour,True)
                obj["area"] = area
                obj["box"] = rectangle
                obj["center"] = {"x":x_center, "y":y_center}
                obj["circularity"] = circularity
                obj["extent"] = extent
                objects.append(obj)

                
print("Nbre d'objets : ", len(objects))

objects.sort(key=lambda o: o["center"]["x"])
index = 0
font = cv.FONT_HERSHEY_SIMPLEX
font_scale = 2.0
thickness = 2
boxes = img.copy()
for obj in objects:
    index += 1
    obj["index"] = index
    cv.rectangle(boxes, obj["box"], (255, 0, 0), 3)
    center_x,center_y = (obj["center"]["x"], obj["center"]["y"])
    center_point = (center_x, center_y)
    cv.circle(boxes, center_point, 50, (0,255,0), 2)
    text = str(obj["index"])
    (text_width, text_height), baseline = cv.getTextSize(
        text, font, font_scale, thickness)
    text_x = center_x - text_width // 2
    text_y = center_y + text_height // 2
    cv.putText(
        boxes,
        text,
        (text_x, text_y),
        font,
        font_scale,
        (255, 255, 255),
        thickness
)

cv.imwrite("boxes_" + image_name, boxes)    
print("Objet \t area \t\t  perim.  \t circ. \t ext. \t w \t h")
for obj in objects:
    _, _, w, h = obj["rectangle"]
    print(obj["index"],"\t", obj["area"], "\t", round(obj["perimeter"],2),"\t", round(obj["circularity"],2),"\t", round(obj["extent"],2),"\t", w, "\t",  h)