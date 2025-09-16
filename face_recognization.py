import cv2

training_file = "haarcascade_frontalface_default.xml"
file_path = cv2.data.haarcascades + training_file

modal = cv2.CascadeClassifier(file_path)

cam = cv2.VideoCapture(0)
while True:
    status,image = cam.read()

    if status == False:
        print("Camera is not working")
        break

    gray_img = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    faces = modal.detectMultiScale(gray_img,1.3,5)
    for face in faces:
        x1 = face[0]
        y1 = face[1]
        x2 = x1 + face[2]
        y2 = y1 + face[3]

        cv2.rectangle(gray_img,(x1,y1),(x2,y2),(255,0,0),2)

    cv2.imshow('image',gray_img)

    key = cv2.waitKey(1)
    if key == ord("q"):
        cv2.destroyAllWindows()
        break
