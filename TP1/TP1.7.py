#! /home/sylvain/anaconda3/envs/opencv-env/bin/python

# bitwise hue, value

import cv2 as cv
import sys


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

cv.imwrite(image_base_name + "_hue.jpg", h)
cv.imwrite(image_base_name + "_saturation.jpg", s)
cv.imwrite(image_base_name + "_value.jpg", v)

ret_val,masque_couleur = cv.threshold(s,100,255,cv.THRESH_BINARY)
cv.imwrite(image_base_name + "_masque_couleur.jpg",masque_couleur)
ret_val,masque_sombre = cv.threshold(v, 130, 255, cv.THRESH_BINARY_INV)
cv.imwrite(image_base_name + "_masque_sombre.jpg",masque_sombre)
binary = cv.bitwise_or(masque_sombre, masque_couleur)
cv.imwrite(image_base_name + "_binary.jpg", binary)
cv.imwrite(image_base_name + "_binary.jpg", binary)

contours, hierarchy = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
binary_bgr = cv.cvtColor(binary, cv.COLOR_GRAY2BGR)
cv.drawContours(binary_bgr, contours, -1, (0, 255, 0), 2)
cv.imwrite("contour_" + image_name, binary_bgr)

print("Nbre de contours : ", len(contours))


min_area = 1000
height, width, channels = img.shape
print("Choix : min_area = ", min_area)
objects = []
for contour in contours:
    contourArea = cv.contourArea(contour)
    if (contourArea > min_area):
        rectangle = cv.boundingRect(contour)
        x,y,w,h = rectangle
        if (((w/width < 0.9) or (h/height < 0.9 )) and ((w > width / 100) and (h > height / 100))): # Ne pas prendre l'objet 'image'
            x_center = int(x + w/2)
            y_center = int(y + h/2)
            obj={}
            obj["contour"] = contour
            obj["area"] = contourArea
            obj["box"] = rectangle
            obj["center"] = {"x":x_center, "y":y_center}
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
