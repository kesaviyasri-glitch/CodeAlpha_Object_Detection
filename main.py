# Install the Ultralytics package first
!pip install ultralytics

from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# 1. Load the pre-trained YOLOv8 model
model = YOLO('yolov8n.pt')

# 2. Fetch the image directly from the internet (No manual upload needed!)
demo_image_url = "https://ultralytics.com/images/bus.jpg"

print("AI scanning started... Loading should be seamless!")
results = model.predict(source=demo_image_url, save=True, conf=0.25)

# 3. Display the output on the screen
res_plotted = results[0].plot()
plt.figure(figsize=(10, 10))
plt.imshow(cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()

print("Success! Task 4 Successfully Completed!")
