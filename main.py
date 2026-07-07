from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt

# Model-ah load pannuroom
model = YOLO('yolov8n.pt')

# Internet image source
demo_image_url = "https://ultralytics.com/images/bus.jpg"

print("AI scan panna arambikithu...")
results = model.predict(source=demo_image_url, save=True, conf=0.25)

# Output image processing
res_plotted = results[0].plot()
plt.figure(figsize=(10, 10))
plt.imshow(cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()

print("Success! Task 4 Successfully Completed!")
