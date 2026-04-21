import pandas as pd
from ydata_profiling import ProfileReport
from sklearn.model_selection import train_test_split
import numpy as np
from skimage.feature import hog
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score
import joblib

data_train = pd.read_csv("DataSet/mnist_train.csv", header=None)
data_test = pd.read_csv( "DataSet/mnist_test.csv", header=None)

# Thêm header data set
columns = ["label"] + [f"pixel{i}" for i in range(784)]

data_train.columns = columns
data_test.columns = columns


#  VISUALINE
summary_train = data_train.describe()
summary_test = data_test.describe()

# profile_train = ProfileReport(data_train, title="Mnist Data Train Profiling", explorative=True, minimal=True)
# profile_test = ProfileReport(data_test, title="Mnist Data Test Profiling", explorative=True, minimal=True)
# profile_train.to_file("repport_train.json")
# profile_test.to_file("report_test.json")

target = "label"
data_trainX = data_train.drop(columns = target, axis= 1)
data_trainY = data_train[target]
data_testX = data_test.drop(columns = target, axis= 1)
data_testY = data_test[target]


x_train, x_val, y_train, y_val = train_test_split(data_trainX, data_trainY, test_size = 0.2, random_state = 42)
print("-------------------KÍCH THƯỚC HÀM TRAIN VÀ VALIDATION-------------------")
print("x_train shape: ", x_train.shape)
print("y_train shape: ", y_train.shape)
print("x_val shape: ", x_val.shape)
print("y_val shape: ", y_val.shape)

# NOMALIZE DATASET
x_train = x_train/255.0
x_val = x_val/255.0
data_testX = data_testX/255.0
print("------------------DỮ LIỆU SAU KHI NOMALIZE--------------------------")
print("Min max train", np.min(x_train), np.max(x_train))
print("Min max validation", np.min(x_val), np.max(x_val))
print("Min max data test", np.min(data_testX), np.max(data_testX))

# TRÍCH XUẤT ĐẶC TRƯNG HOG
feature_train = []
feature_val = []
feature_test = []

x_train = x_train.values.reshape(48000, 28, 28)
x_val = x_val.values.reshape(12000, 28, 28)
data_testX = data_testX.values.reshape(10000, 28, 28)

# HOG X_train
for img_train in x_train:
    fd_train = hog(
        img_train,
        orientations=9,
        pixels_per_cell=(7, 7),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=False,
        transform_sqrt=False
    )
    feature_train.append(fd_train)

# HOG x_val
for img_val in x_val:
    fd_val = hog(
        img_val,
        orientations=9,
        pixels_per_cell=(7, 7),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=False,
        transform_sqrt=False
    )
    feature_val.append(fd_val)

# HOG data_testX
for img_test in data_testX:
    fd_test = hog(
        img_test,
        orientations=9,
        pixels_per_cell=(7, 7),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=False,
        transform_sqrt=False
    )
    feature_test.append(fd_test)

feature_train = np.array(feature_train)
feature_val = np.array(feature_val)
feature_test = np.array(feature_test)

print("Giá trị đặc trưng HOG feature_train", feature_train.shape)
print("Giá trị đặc trưng HOG feature_val", feature_val.shape)
print("Giá trị đặc trưng HOG feature_test", feature_test.shape)

# TRAINING MODEL
best_k = 0
best_acc = 0

for k in range(1, 11):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(feature_train, y_train)

    y_val_pred = knn.predict(feature_val)
    acc = accuracy_score(y_val, y_val_pred)

    if acc > best_acc:
        best_acc = acc
        best_k = k

print("K tốt nhất:", best_k)

# RETRAIN
x_train_max = np.concatenate([feature_train, feature_val])
y_train_max = np.concatenate([y_train, y_val])

knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(x_train_max, y_train_max)

# TEST
y_test_pred = knn.predict(feature_test)

print(y_test_pred)
print(classification_report(data_testY, y_test_pred))

# joblib.dump(knn, "model_knn.pkl")