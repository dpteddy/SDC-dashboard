import cv2

print(cv2.__version__)

url = "https://streamingwebcams.mtu.edu:1935/rtplive/camera004.stream/playlist.m3u8"

cap = cv2.VideoCapture(url)

print("Stream opened:", cap.isOpened())