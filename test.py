import cv2
import cv2.data
import os

# print(os.listdir(cv2.data.haarcascades))
training_file = "haarcascade_frontalface_default.xml"
file_path = cv2.data.haarcascades + training_file

modal = cv2.CascadeClassifier(file_path)
print(modal)

img = cv2.imread('walter.jpg')
# gray_img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
resize_img = cv2.resize(img,(400,400))

faces = modal.detectMultiScale(resize_img,1.3,5)
print(faces)

for face in faces:
    x1 = face[0]
    y1 = face[1]
    x2 = x1 + face[2]
    y2 = y1 + face[3]
    cv2.rectangle(resize_img,(x1,y1),(x2,y2),[255,0,0],2)


cv2.imshow("walter",resize_img)
cv2.waitKey(0)
cv2.destroyAllWindows()

# [[218 345 777 777]]