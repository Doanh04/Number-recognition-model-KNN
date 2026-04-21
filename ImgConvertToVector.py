import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import datetime

folder_path = "Image"
# Tạo thư mục nếu chưa có để tránh lỗi
if not os.path.exists(folder_path):
    os.makedirs(folder_path)

image = pd.read_csv("DataSet/mnist_test.csv", header=None)

image_data = image.iloc[:, 1:]

for i in range(100):
    img_2d = image_data.iloc[i].values.reshape(28, 28)

    file_name = f"sample_{i:03d}.png"
    save_path = os.path.join(folder_path, file_name)

    plt.imsave(save_path, img_2d, cmap='gray')

print("--- THÀNH CÔNG ---")
print(f"Đã lưu xong 100 file ảnh vào thư mục '{folder_path}'.")