# Import needed libraries
from google.colab import drive
drive.mount('/content/drive')

filesPath = "drive/MyDrive/Colab/머신러닝2/과제3"
import torchvision.transforms.v2 as transforms
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from collections import Counter
from torchsummary import summary
import random

#EDA

trainLabelCSV = pd.read_csv(filesPath + "/data/train.csv")
labelCount = trainLabelCSV.value_counts("artist")

## Create Label Map
label_map_StrInt = {}
for i, artist in enumerate(trainLabelCSV['artist'].unique()):
    label_map_StrInt[artist] = i

label_map_IntStr = {}
for i, artist in enumerate(trainLabelCSV['artist'].unique()):
    label_map_IntStr[i] = artist

## Visualization

trainDataset = torch.load(filesPath + "/data/trainDataset.pt")

figure = plt.figure(figsize=(20, 20))
cols, rows = 5, 10

for i in range(50):
  idx = 0
  while i != trainDataset[idx][1]:
    idx += 1
  img, label = trainDataset[idx]

  figure.add_subplot(rows, cols, i + 1)
  plt.title(f"{label_map_IntStr[label]}: {i}")
  plt.axis("off")
  img = img.permute(1,2,0)
  plt.imshow(img)
plt.show()


# Data preprocessing

## From jpg -> 224*224 tensor
transform_img = transforms.Resize((224,224))
transform_tensor = transforms.ToTensor()

train_imgDataset = []
for i, artist in enumerate(trainLabelCSV['artist']):
    if i % 500 == 0:
        print(i, end=" ")

    label = label_map_StrInt[artist]
    img_path = filesPath + "/data/train/train_original/"+ trainLabelCSV.iloc[i]['id'] + '.jpg'
    output_path = filesPath + "/data/train/train_transformed1/"+ trainLabelCSV.iloc[i]['id'] + '.jpg'
    img = Image.open(img_path)
    imgTransformed = transform_img(img)
    imgTransformed.save(output_path)

    imgTransformed = transform_tensor(imgTransformed)

    data = (imgTransformed, label)
    train_imgDataset.append(data)

torch.save(train_imgDataset, "download/trainDataset.pt")


## Convert image grayscale -> RGB + 224*224 tensor
train_imgDataset = []

for i, artist in enumerate(trainLabelCSV['artist']):
    if i % 500 == 0:
        print(i, end=" ")

    label = label_map_StrInt[artist]
    img_path = filesPath + "/data/image/train/train_transformed1/"+ trainLabelCSV.iloc[i]['id'] + '.jpg'

    img = Image.open(img_path)
    img = img.convert("RGB")

    imgTensor = transform_tensor(img)

    data = (imgTensor, label)
    train_imgDataset.append(data)

torch.save(train_imgDataset, filesPath + "/data/trainDataset2.pt")


# Transform Test images

testLabelCSV = pd.read_csv(filesPath + "/data/test.csv")

test_imgDataset = []

for i in range(len(testLabelCSV)):
    if i % 500 == 0:
        print(i, end=" ")
    img_path = "./data/test/test_original/"+ testLabelCSV.iloc[i]['id'] + '.jpg'
    output_path = "./data/test/test_transformed1/"+ testLabelCSV.iloc[i]['id'] + '.jpg'
    img = Image.open(img_path)
    imgTransformed = transform_img(img)
    imgTransformed.save(output_path)

    test_imgDataset = []

for i in range(len(testLabelCSV)):
    if i % 500 == 0:
        print(i, end=" ")
    img_path = filesPath + "/data/image/test/test_transformed1/"+ testLabelCSV.iloc[i]['id'] + '.jpg'
    img = Image.open(img_path)
    img = img.convert("RGB")
    imgTransformed = transform_tensor(img)
    test_imgDataset.append(imgTransformed)



# Normalize Data
trainData = torch.load(filesPath + "/data/dataset/train/trainDataset2.pt")

class CustomDataset(Dataset):
  def __init__(self, dataset):
    super().__init__()
    self.dataset = dataset

  def __len__(self):
    return len(self.dataset)

  def __getitem__(self, idx):
    return self.dataset[idx] #(img, label)
  
trainDataset = CustomDataset(trainData)

trainDataloader = DataLoader(trainDataset, batch_size=128, shuffle=False)

mean = torch.zeros(3)
std = torch.zeros(3)

## Calculate Mean and std
for batch, (image, _) in enumerate(trainDataloader):
  batchMean = torch.mean(image, dim = (0,2,3))
  batchStd = torch.std(image, dim = (0,2,3))
  mean += batchMean
  std += batchStd

mean /= len(trainDataloader)
std /= len(trainDataloader)

print(mean, std)

trainMean = [0.5035, 0.4453, 0.3721]
trainStd = [0.2724, 0.2635, 0.2597]

## Normalize
transform_norm = transforms.Normalize(trainMean, trainStd)
trainData = transform_norm(trainData)
torch.save(trainData, filesPath + "/data/dataset/train/trainDatasetNormalized.pt")

testData = torch.load(filesPath + "/data/dataset/test/testDataset2.pt")
testData = transform_norm(testData)
torch.save(testData, filesPath + "/data/dataset/test/testDatasetNormalized.pt")

# Loading data + splitting train/val data
trainDataPath = "/data/dataset/train/trainDataset3_Normalized.pt"
trainData = torch.load(filesPath + trainDataPath)
trainData, valData = torch.utils.data.random_split(trainData, [0.9, 0.1])

testDataPath = "/data/dataset/test/testDatasetNormalized.pt"
testData = torch.load(filesPath + testDataPath)
testDataset = CustomDataset(testData)

testDataloader = DataLoader(testData, batch_size = 128, shuffle = False)


# Loops for training/validation + test submission
def trainLoop(dataloader, model, loss_fn, optimizer):
  '''
  - Training Function for one epoch
  - Takes dataloader, model, and loss function for parameters
  - Calculates the epoch loss and accuracy and returns them as float
  '''
  model = model.to(device)
  model.train()
  epochCorrectSamples = 0
  epochLoss = 0

  for batch, (img, label) in enumerate(dataloader):
    img = img.to(device)
    label = label.to(device)


    softmax = model(img)
    pred = softmax.argmax(dim = 1)

    loss = loss_fn(softmax, label)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    loss = loss.item()

    correct = (pred == label).sum().item()
    epochCorrectSamples += correct
    epochLoss += loss

  epochLoss = epochLoss / len(dataloader)
  epochAccuracy = epochCorrectSamples / len(dataloader.dataset) * 100

  return epochAccuracy, epochLoss

def valLoop(dataloader, model, loss_fn):
  '''
  - Validation Function for one Epoch
  - Takes validation dataloader, model and loss function for parameters
  - Calculates and returns the loss and accuracy for this epoch
  '''
  with torch.no_grad():
    model = model.to(device)
    model.eval()
    epochCorrectSamples = 0
    epochLoss = 0

    for batch, (img, label) in enumerate(dataloader):
      img = img.to(device)
      label = label.to(device)

      softmax = model(img)
      loss = loss_fn(softmax, label)
      pred = softmax.argmax(dim=1)
      correct = (pred == label).sum().item()
      loss = loss.item()

      epochCorrectSamples += correct

      epochLoss += loss

    epochAccuracy = epochCorrectSamples / len(dataloader.dataset) * 100
    epochLoss = epochLoss / len(dataloader)

    return epochAccuracy, epochLoss
  

def epochLoop(trainLoader, valLoader, model, loss_fn, optimizer, scheduler=None, epochs=10, trainAccuracyList = None, trainLossList = None, valAccuracyList = None, valLossList=None):
  '''
  - Function for iterating train and validation loop
  - Takes train/val dataloader, model, loss function, optimizer, scheduler, epochs, and train/val accuracy and loss list as parameters.
  - If the function is interrupted(Keyboard Interrupt) to change the learning rate or for early stopping, it matches the train/val list's lengths and visualize the accuracy/loss graph and returns the list.
  - The train/val accuracy/loss list isn't needed for initial epoch loop
  - If resuming training after interrupting the epochLoop, the train/val accuracy/loss list should be passed.
  - If scheduler is passed, pass validation accuracy loss as a criteria for determining plateau
  '''

  # For initial loop
  if trainAccuracyList == None:
    trainAccuracyList = []
  if trainLossList == None:
    trainLossList = []
  if valAccuracyList == None:
    valAccuracyList = []
  if valLossList == None:
    valLossList = []
  prevEpochs = len(trainLossList)

  try:
    for epoch in range(epochs):
      trainAccuracy, trainLoss = trainLoop(trainLoader, model, loss_fn, optimizer)
      valAccuracy, valLoss = valLoop(valLoader, model, loss_fn)

      trainAccuracyList.append(trainAccuracy)
      trainLossList.append(trainLoss)
      valAccuracyList.append(valAccuracy)
      valLossList.append(valLoss)

      lr = optimizer.param_groups[0]['lr']
      print(f"Epoch {epoch+ prevEpochs + 1} / {epochs + prevEpochs}")
      print(f"Current Learning rate: {lr:.6f}")
      print(f"Train loss: {trainLoss:.3f} | Train Accuracy: {trainAccuracy:.3f}%")
      print(f"Val   loss: {valLoss:.3f} | Val   Accuracy: {valAccuracy:.3f}%")
      
      if scheduler != None:
        scheduler.step(valAccuracy)

  except KeyboardInterrupt:
    print("Train Pause, returning loss/accuracy list")

  # For visualizing
  if len(trainAccuracyList) != len(valAccuracyList):
    trainAccuracyList.pop()

  if len(trainLossList) != len(valLossList):
    trainLossList.pop()

  figure = plt.figure(figsize = (12,4))
  figure.add_subplot(1,2,1)

  plt.plot(range(1, len(trainLossList)+1), trainLossList, label='Train Loss')
  plt.plot(range(1, len(valLossList)+1), valLossList, label='Validation Loss')
  plt.xlabel('Epoch')
  plt.ylabel('Loss')
  plt.legend()

  figure.add_subplot(1,2,2)

  plt.plot(range(1, len(trainAccuracyList)+1), trainAccuracyList, label='Train Accuracy')
  plt.plot(range(1, len(valAccuracyList)+1), valAccuracyList, label='Validation Accuracy')
  plt.xlabel('Epoch')
  plt.ylabel('Accuracy')
  plt.legend()
  plt.show()
  return trainAccuracyList, trainLossList, valAccuracyList, valLossList


def testSubmission(dataloader, model, submissionName):
  '''
  - Function for inferencing test dataset and submitting the result.
  - Takes test dataloader, model and the name for the output csv file.
  '''
  testCSV = pd.read_csv(filesPath + "/data/test.csv")

  with torch.no_grad():
    model = model.to(device)
    model.eval()
    pred = []

    for batch, (img) in enumerate(dataloader):
      img = img.to(device)

      softmax = model(img)
      batchPred = softmax.argmax(dim=1)
      batchPred = [i.item() for i in list(batchPred)]
      pred.append(batchPred)

    finalPred = []
    for batch in pred:
      for i in batch:
        finalPred.append(i)

    finalPred = [label_map_IntStr[i] for i in finalPred]
    print(len(finalPred))

    testCSV.insert(loc = 1, column ='artist', value=finalPred)
    testCSV.to_csv(filesPath + f"/data/submission/{submissionName}.csv", index = False)

    return testCSV


# Custom Dataset

## Original Dataset
class CustomDataset(Dataset):
  '''
  - Custom dataset for original dataset
  '''
  def __init__(self, dataset):
    super().__init__()
    self.dataset = dataset

  def __len__(self):
    return len(self.dataset)

  def __getitem__(self, idx):
    return self.dataset[idx]

## Augmenting Dataset
class OversampleDataset(Dataset):
  '''
  - Dataset for augmenting/oversampling the dataset.
  '''
  def __init__(self, dataset, labelCount_dict, targetCount: int, transform=None):
    '''
    - Takes the original dataset, the dictionary storing the number of samples for each class(labelCount_dict), the number of samples desired for each class(targetCount), and the transformation for image.
    - Oversampled/Augmented image is stored in a separate list for efficient memory use
    '''
    super().__init__()
    
    self.dataset = dataset #original data
    self.augmentedData = [] #storing augmented data
    self.labelCount_dict = labelCount_dict.copy()
    self.targetCount = targetCount
    self.transform = transform
    self.augment()

  def augment(self):
    for label in self.labelCount_dict:
      '''
      - Function for augmenting/oversampling image in each class until the number of images mathces the targetCount
      - If the transformation isn't passed, image is simply oversampled
      '''
      #print(f"Augmenting for label {label}")
      while self.labelCount_dict[label] < self.targetCount:
       imgList = [self.dataset[idx][0] for idx in range(len(self.dataset)) if self.dataset[idx][1] == label]
       img = random.choice(imgList)

       if self.transform != None:
         img = self.transform(img)
         self.augmentedData.append((img, label))
         self.labelCount_dict[label] += 1

  def __len__(self):
    '''
    - Adds the length of original data and augmented data
    '''
    return len(self.dataset) + len(self.augmentedData)

  def __getitem__(self, idx):
    '''
    - If the index given is smaller than the length of the original dataset -> return the original dataset image
    - Else, the index is an augmented image
    '''
    if idx < len(self.dataset):
      return self.dataset[idx]
    else:
      return self.augmentedData[idx - len(self.dataset)]
    
trainData, valData = torch.utils.data.random_split(trainData, [0.9, 0.1])
trainDataset_original = CustomDataset(trainData)
valDataset = CustomDataset(valData)    



# Label counting function and weights for weighted loss
def labelCount(dataset):
  '''
  - Takes the dataset and returns the dictionary of number of samples for each class
  '''
  labelCount_dict = {}
  for _, label in dataset:
    if label in labelCount_dict:
      labelCount_dict[label] += 1
    else:
      labelCount_dict[label] = 1
  return labelCount_dict


labelCount_dict = labelCount(trainData)
device = "cuda" if torch.cuda.is_available() else "cpu"
weights_perClass = [len(trainData) / labelCount_dict[label] for label in sorted(labelCount_dict.keys())] #reciprocal of num of samples
weights_perClass = torch.tensor(weights_perClass, dtype=torch.float).to(device)
weights_perSample = [len(trainData) / labelCount_dict[label] for _, label in trainData]
weights_perSample = torch.tensor(weights_perSample, dtype=torch.float).to(device)


#Multinomial Logistic Regression
class LogisticRegressionMultinomial(nn.Module):
  '''
  Logistic regression multinomial model.
  '''
  def __init__(self, input_features, num_labels):
    super().__init__()
    self.flatten = nn.Flatten(start_dim=1)
    self.linear = nn.Linear(input_features, num_labels)
    self.softmax = nn.Softmax(dim = 1)

  def forward(self, x):
    x = self.flatten(x)
    x = self.linear(x)
    x = self.softmax(x)
    return x
  
## For training the model
trainDataloader = DataLoader(trainDataset_original, batch_size=128, shuffle = True)
valDataloader = DataLoader(valDataset, batch_size = 128, shuffle = False)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = LogisticRegressionMultinomial(3*224*224, 50).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

trainAccuracyList, trainLossList, valAccuracyList, valLossList = epochLoop(trainDataloader, valDataloader, model, loss_fn, optimizer, epochs = 30)

## For submission
testSubmission(testDataloader, model, "test0")


# Multilayer Perceptron
class FC_MLP(nn.Module):
  '''
  3 Layer MLP : input_features -> 1024 -> 256 -> output(50)
  '''
  def __init__(self, input_features, num_labels):
    super().__init__()
    self.flatten = nn.Flatten(start_dim=1)

    self.linear1 = nn.Sequential(
        nn.Linear(input_features, 1024),
        nn.ReLU(),
        nn.Dropout(p=0.5)
    )

    self.linear2 = nn.Sequential(
        nn.Linear(1024, 256),
        nn.ReLU(),
        nn.Dropout(p=0.5)
    )

    self.linear3 = nn.Linear(256, num_labels)

  def forward(self, x):
    x = self.flatten(x)
    x = self.linear1(x)
    x = self.linear2(x)
    x = self.linear3(x)
    return x
  
# For training model
trainDataloader = DataLoader(trainDataset_original, batch_size=128, shuffle = True)
valDataloader = DataLoader(valDataset, batch_size = 128, shuffle = False)
device  = "cuda" if torch.cuda.is_available() else "cpu"
model = FC_MLP(3*224*224, 50)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)

trainAccuracyList, trainLossList, valAccuracyList, valLossList = epochLoop(trainDataloader, valDataloader, model, loss_fn, optimizer, epochs = 30)


  
# Covolutional Neural Network I implemented
class CNN_8layer(nn.Module):
  '''
  - 5 convolutional layers + fully connected layers
  '''
  def __init__(self):
    super().__init__()
    self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    self.relu = nn.ReLU()

    self.conv1 = nn.Sequential(
      nn.Conv2d(3, 32, kernel_size=3, stride = 1, padding=1),
      nn.BatchNorm2d(32),
      self.pool,
      self.relu,
    )#in: 3 * 224 * 224, out 32* 112 * 112

    self.conv2 = nn.Sequential(
      nn.Conv2d(32, 64, kernel_size = 3, stride = 1, padding = 1),
      nn.BatchNorm2d(64),
      self.pool,
      self.relu,
    ) #in: 32* 112 *112, out : 64 * 56 * 56

    self.conv3 = nn.Sequential(
      nn.Conv2d(64, 128, kernel_size = 3, stride = 1, padding = 1),
      nn.BatchNorm2d(128),
      self.pool,
      self.relu,
    ) #in: 64 * 56* 56, out: 128 * 28*28

    self.conv4 = nn.Sequential(
      nn.Conv2d(128, 256, kernel_size = 3, stride = 1, padding = 1),
      nn.BatchNorm2d(256),
      self.pool,
      self.relu,
    ) #in: 128 * 28*28, out: 256 * 14*14

    self.conv5 = nn.Sequential(
      nn.Conv2d(256, 512, kernel_size = 3, stride = 1, padding = 1),
      nn.BatchNorm2d(512),
      self.pool,
      self.relu,
    ) #in: 256 * 14*14, out: 512 * 7*7

    self.fc1 = nn.Sequential(
        nn.Flatten(start_dim = 1),
        nn.Linear(512*7*7, 4096),
        self.relu,
        nn.Dropout(p = 0.5)
    )

    self.fc2 = nn.Sequential(
        nn.Linear(4096, 1024),
        self.relu,
        nn.Dropout(p = 0.5)
    )

    self.fc3 = nn.Sequential(
        nn.Linear(1024, 50)
    )

  def forward(self, x):
    x = self.conv1(x)
    x = self.conv2(x)
    x = self.conv3(x)
    x = self.conv4(x)
    x = self.conv5(x)
    x = self.fc1(x)
    x = self.fc2(x)
    x = self.fc3(x)
    return x
  
## For training model
trainDataloader = DataLoader(trainDataset_original, batch_size=128, shuffle = True)
valDataloader = DataLoader(valDataset, batch_size = 128, shuffle = False)
device  = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN_8layer()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)

trainAccuracyList, trainLossList, valAccuracyList, valLossList = epochLoop(trainDataloader, valDataloader, model, loss_fn, optimizer, epochs = 30)

## For learning rate change and resuming training
optimizer.param_groups[0]['lr'] = 1e-5
trainAccuracyList, trainLossList, valAccuracyList, valLossList = epochLoop(trainDataloader, valDataloader, model, loss_fn, optimizer, epochs = 20,
                                                                          trainAccuracyList=trainAccuracyList,
                                                                          trainLossList=trainLossList,
                                                                          valAccuracyList=valAccuracyList,
                                                                          valLossList=valLossList)
  

## For saving model
torch.save(model.state_dict(), filesPath + "/models/CNN_5convolution_original_Adam.pt")

  

# AlexNet
class AlexNet(nn.Module):
  '''
  - First transform input image into 227*227 (AlexNet's original input image)
  - Changed the the number of fully connected layers' nodes regarding the number of labels of dataset(original AlexNet's output : 1000): 256*6*6 -> 4096, 4096 -> 1024, 1024->50
  '''
  def __init__(self):
    super().__init__()
    self.pool = nn.MaxPool2d(kernel_size=3, stride=2)
    self.relu = nn.ReLU()

    self.conv1 = nn.Sequential(
        nn.Conv2d(3, 96, kernel_size=11, stride = 4, padding=0),
        self.relu,
        self.pool,
        nn.BatchNorm2d(96)
    )

    self.conv2 = nn.Sequential(
        nn.Conv2d(96, 256, kernel_size=5, stride = 1, padding=2),
        self.relu,
        self.pool,
        nn.BatchNorm2d(256)
    )

    self.conv3 = nn.Sequential(
        nn.Conv2d(256, 384, kernel_size=3, stride = 1, padding=1),
        self.relu,
        nn.BatchNorm2d(384)
    )
    self.conv4 = nn.Sequential(
        nn.Conv2d(384, 384, kernel_size=3, stride = 1, padding=1),
        self.relu,
        nn.BatchNorm2d(384)
    )
    self.conv5 = nn.Sequential(
      nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1),
      self.relu,
      nn.BatchNorm2d(256),
      self.pool
    )

    self.fc1 = nn.Sequential(
      nn.Flatten(start_dim=1),
      nn.Linear(256*6*6, 4096),
      self.relu,
      nn.Dropout(p=0.5)
    )

    self.fc2 = nn.Sequential(
        nn.Linear(4096, 1024),
        self.relu,
        nn.Dropout(p=0.5)
    )

    self.fc3 = nn.Linear(1024, 50)

    self.transform = transforms.Resize((227,227))

  def forward(self, x):
    x = self.transform(x)
    x = self.conv1(x)
    x = self.conv2(x)
    x = self.conv3(x)
    x = self.conv4(x)
    x = self.conv5(x)
    x = self.fc1(x)
    x = self.fc2(x)
    x = self.fc3(x)
    return x
  
## For training model
trainDataloader = DataLoader(trainDataset_original, batch_size=128, shuffle = True)
valDataloader = DataLoader(valDataset, batch_size = 128, shuffle = False)
device  = "cuda" if torch.cuda.is_available() else "cpu"
model = AlexNet()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)

trainAccuracyList, trainLossList, valAccuracyList, valLossList = epochLoop(trainDataloader, valDataloader, model, loss_fn, optimizer, epochs = 30)


# VGG16
class VGG16(nn.Module):
  '''
  Same as the original VGG16 model except FC layers(changed the number of nodes regarding the final output:50)
  '''
  def __init__(self):
    super().__init__()
    self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    self.relu = nn.ReLU()

#block1
    self.conv1 = nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=3, stride = 1, padding=1),
        nn.BatchNorm2d(64),
        self.relu
    ) #in 3*224*224 out 64 * 224*224

    self.conv2 = nn.Sequential(
        nn.Conv2d(64, 64, kernel_size = 3, stride = 1, padding = 1),
        nn.BatchNorm2d(64),
        self.relu,
        self.pool
    ) #in 64 * 224*224 out 64* 112*112

#block2
    self.conv3 = nn.Sequential(
        nn.Conv2d(64, 128, kernel_size = 3, stride = 1, padding = 1),
        nn.BatchNorm2d(128),
        self.relu
    ) #in 64*112*112 out 128 * 112*112

    self.conv4 = nn.Sequential(
        nn.Conv2d(128, 128, kernel_size = 3, stride = 1, padding = 1),
        nn.BatchNorm2d(128),
        self.relu,
        self.pool
    )  # in 128 *112 *112 out 128*56*56

#block3
    self.conv5 = nn.Sequential(
        nn.Conv2d(128, 256, kernel_size = 3, stride = 1, padding = 1),
        nn.BatchNorm2d(256),
        self.relu
    ) #in, 128*56*56 out 256*56*56

    self.conv6 = nn.Sequential(
        nn.Conv2d(256, 256, kernel_size = 3, stride = 1, padding = 1),
        nn.BatchNorm2d(256),
        self.relu
    ) #in, out 256*56*56

    self.conv7 = nn.Sequential(
        nn.Conv2d(256, 512, kernel_size = 3, stride = 1, padding = 1),
        nn.BatchNorm2d(512),
        self.relu,
        self.pool
    ) #in 256*56*56 out 512 * 28*28
#block4
    self.conv8 = nn.Sequential(
        nn.Conv2d(512, 512, kernel_size = 3, stride = 1, padding = 1),
        nn.BatchNorm2d(512),
        self.relu
    ) # in/out 512 * 28 *28

    self.conv9 = nn.Sequential(
        nn.Conv2d(512, 512, kernel_size = 3, stride = 1, padding = 1),
        nn.BatchNorm2d(512),
        self.relu
    ) # in/out 512 * 28 *28

    self.conv10 = nn.Sequential(
        nn.Conv2d(512, 512, kernel_size = 3, stride = 1, padding = 1),
        nn.BatchNorm2d(512),
        self.relu,
        self.pool
    ) #in 512*28*28 out 512*14*14

#block5
    self.conv11 = nn.Sequential(
        nn.Conv2d(512, 512, kernel_size = 3, stride = 1, padding = 1),
        nn.BatchNorm2d(512),
        self.relu
        ) #in 512*14*14 out 512*14*14

    self.conv12 = nn.Sequential(
        nn.Conv2d(512, 512, kernel_size = 3, stride = 1, padding = 1),
        nn.BatchNorm2d(512),
        self.relu
    ) #in 512*14*14 out 512*14*14
    self.conv13 = nn.Sequential(
        nn.Conv2d(512, 512, kernel_size = 3, stride = 1, padding = 1),
        nn.BatchNorm2d(512),
        self.relu,
        self.pool
    ) #in 512*14*14 out 512*7*7
#FC
    self.fc14 = nn.Sequential(
        nn.Flatten(start_dim = 1),
        nn.Linear(512*7*7, 2048),
        self.relu,
        nn.Dropout(p=0.5)
    )

    self.fc15 = nn.Sequential(
        nn.Linear(2048, 512),
        self.relu,
        nn.Dropout(p=0.5)
    )

    self.fc16 = nn.Linear(512, 50)

  def forward(self, x):
    x = self.conv1(x)
    x = self.conv2(x)
    x = self.conv3(x)
    x = self.conv4(x)
    x = self.conv5(x)
    x = self.conv6(x)
    x = self.conv7(x)
    x = self.conv8(x)
    x = self.conv9(x)
    x = self.conv10(x)
    x = self.conv11(x)
    x = self.conv12(x)
    x = self.conv13(x)
    x = self.fc14(x)
    x = self.fc15(x)
    x = self.fc16(x)
    return x
  
## For training model
trainDataloader = DataLoader(trainDataset_original, batch_size=128, shuffle = True)
valDataloader = DataLoader(valDataset, batch_size = 128, shuffle = False)
device  = "cuda" if torch.cuda.is_available() else "cpu"
model = VGG16()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)

trainAccuracyList, trainLossList, valAccuracyList, valLossList = epochLoop(trainDataloader, valDataloader, model, loss_fn, optimizer, epochs = 30)


# ResNet18
class ResNet18(nn.Module):
  '''
  Same as the original ResNet18 model except FC layers(changed the number of nodes regarding the final output:50)
  '''
  def __init__(self):
    super().__init__()
    self.layer1 = nn.Sequential(
        nn.Conv2d(3, 64, kernel_size=7, stride = 2, padding=3),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
    )

    self.layer2 = nn.Sequential(
        nn.Conv2d(64, 64, kernel_size=3, stride = 1, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, stride = 1, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU()
    )

    self.layer3 = nn.Sequential(
        nn.Conv2d(64, 128, kernel_size=3, stride = 2, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, stride = 1, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU()
    )

    self.layer4= nn.Sequential(
        nn.Conv2d(128, 256, kernel_size=3, stride = 2, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.Conv2d(256, 256, kernel_size=3, stride = 1, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU()
    )

    self.layer5 = nn.Sequential(
        nn.Conv2d(256, 512, kernel_size=3, stride = 2, padding=1),
        nn.BatchNorm2d(512),
        nn.ReLU(),
        nn.Conv2d(512, 512, kernel_size=3, stride = 1, padding=1),
        nn.BatchNorm2d(512),
        nn.ReLU()
    )

    self.layer6 = nn.Sequential(
        nn.AvgPool2d(kernel_size=7, stride=1),
        nn.Flatten(),
        nn.Linear(512, 50)
    )

  def resBlock(self, input, layers):
    '''
    - Residual block
    - Takes the original input, and the layers to put in the block.
    - Matches the size of the tensor if the input tensor does not match the output from the layers.
    '''
    identity = input
    output = layers(input)

    if identity.shape != output.shape:
      identity = nn.Conv2d(in_channels=identity.size(1), out_channels=output.size(1), kernel_size=1, stride=2, padding=0).to(device)(identity)
    output = identity + layers(input)

    output = nn.ReLU()(output)
    return output


  def forward(self, x):
    x = self.layer1(x)
    x = self.resBlock(x, self.layer2)
    x = self.resBlock(x, self.layer3)
    x = self.resBlock(x, self.layer4)
    x = self.resBlock(x, self.layer5)
    x = self.layer6(x)
    return x
  

## For training model
trainDataloader = DataLoader(trainDataset_original, batch_size=128, shuffle = True)
valDataloader = DataLoader(valDataset, batch_size = 128, shuffle = False)
device  = "cuda" if torch.cuda.is_available() else "cpu"
model = ResNet18()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)

trainAccuracyList, trainLossList, valAccuracyList, valLossList = epochLoop(trainDataloader, valDataloader, model, loss_fn, optimizer, epochs = 30)


# Trying out weighted loss
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN_8layer()
loss_fn = nn.CrossEntropyLoss(weight = weights_perClass)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay = 5e-4)

trainAccuracyList, trainLossList, valAccuracyList, valLossList = epochLoop(trainDataloader, valDataloader, model, loss_fn, optimizer, epochs = 30)


# Training on augmentated dataset
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomApply([transforms.ColorJitter(brightness=0.2, contrast=0.2)], p=0.5),
    transforms.RandomChoice([transforms.RandomAdjustSharpness(2,p=0.5),
                             transforms.RandomAdjustSharpness(3,p=0.5),
                             transforms.RandomAdjustSharpness(0.5,p=0.5)],p=[0.5,0.25,0.25]),
    transforms.RandomGrayscale(p=0.2),
    transforms.RandomApply([transforms.RandomCrop(224,padding = 30)],p=0.3),
])

trainDataset_augmented = OversampleDataset(trainData, labelCount_dict, 500, transform)

trainDataloader = DataLoader(trainDataset_augmented, batch_size=128, shuffle=True)
valDataloader = DataLoader(valDataset, batch_size=128, shuffle=False)

# CNN_8layer
device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNN_8layer()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay = 5e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='max',
    factor=0.1,
    patience=8,
    min_lr=1e-6,
)

trainAccuracyList, trainLossList, valAccuracyList, valLossList = epochLoop(trainDataloader, valDataloader, model, loss_fn, optimizer, scheduler=scheduler, epochs = 20)

# Ensemble models

def ensembleValidation(valDataloader, modelsList:list, loss_fn):
  '''
  - Takes the validation dataloader, the list of models already trained and loss function
  - Adds the logits of each model and choose the prediction class as the largest value.  
  - Averages the loss of the models
  - Returns the accuracy and the averaged loss along the models
  '''
  correctSamples = 0
  loss = 0

  modelsList = [model.to(device) for model in modelsList]
  modelsList = [model.eval() for model in modelsList]

  with torch.no_grad():
    for batch, (img, label) in enumerate(valDataloader):
      img = img.to(device)
      label = label.to(device)

      modelLogit = torch.zeros((len(img), 50)).to(device)
      for model in modelsList:
        logit = model(img)
        modelLogit += logit

      batchLoss = loss_fn(modelLogit, label)
      batchLoss = batchLoss.item()
      loss += batchLoss

      pred = modelLogit.argmax(dim=1)
      batchCorrect = (pred == label).sum().item()
      correctSamples += batchCorrect

    accuracy = correctSamples / len(valDataloader.dataset)  * 100
    loss = loss / len(valDataloader)

    return accuracy, loss
  

def submissionEnsemble(dataloader, modelsList : list, submissionName):
  '''
  - Function for submitting using model ensemble
  - Takes test dataloader, list of models trained, and the desired name for csv file
  - Adds the logits of each models and predicts the class with the largest value
  '''
  testCSV = pd.read_csv(filesPath + "/data/test.csv")

  with torch.no_grad():
    modelsList = [model.to(device) for model in modelsList]
    modelsList = [model.eval() for model in modelsList]

    pred = []

    for batch, img in enumerate(dataloader):
      img = img.to(device)

      modelLogit = torch.zeros((len(img), 50)).to(device)
      for model in modelsList:
        logit = model(img)
        modelLogit += logit

      batchPred = modelLogit.argmax(dim=1)

      batchPred = [i.item() for i in list(batchPred)]
      pred.append(batchPred)


    finalPred = []
    for batch in pred:
      for i in batch:
        finalPred.append(i)

    finalPred = [label_map_IntStr[i] for i in finalPred]
    print(len(finalPred))

    testCSV.insert(loc = 1, column ='artist', value=finalPred)
    testCSV.to_csv(filesPath + f"/data/submission/{submissionName}.csv", index = False)

    return testCSV
  

# Ensembling 6 models
model1 = CNN_8layer()
model1.load_state_dict(torch.load(filesPath+"/models/CNN_8layer_original_Adam.pt"))
model2 = CNN_8layer()
model2.load_state_dict(torch.load(filesPath+"/models/CNN_8layer_augmented.pt"))
model3 = AlexNet()
model3.load_state_dict(torch.load(filesPath+"/models/AlexNet_original_Adam.pt"))
model4 = AlexNet()
model4.load_state_dict(torch.load(filesPath+"/models/AlexNet_augmented.pt"))
model5 = VGG16()
model5.load_state_dict(torch.load(filesPath+"/models/VGG16_original_SGD.pt"))
model6 = VGG16()
model6.load_state_dict(torch.load(filesPath+"/models/VGG16_augmented.pt"))

models = [model1, model2, model3, model4, model5, model6]

accuracy, loss = ensembleValidation(valDataloader, models, loss_fn)
print(f"Validation accuracy: {accuracy:.2f}%")
print(f"Validation loss: {loss:.4f}")

submissionEnsemble(testDataloader, models, "test21_6ensemble")

# K-fold : Splits the data into k folds of same size
data1, data2, data3, data4, data5=torch.utils.data.random_split(trainData, [0.2, 0.2, 0.2, 0.2, 0.2])
foldData = [data1, data2, data3, data4, data5]
kFoldModels=[]

for fold in range(5):
  '''
  - Use the list storing the data split into k
  - Use one as the validation, and concatentate the others to use for training
  - The list kFoldModels stores the model trained on each loop for ensembling afterward
  '''
  fold_trainData = torch.utils.data.ConcatDataset([foldData[i] for i in range(5) if i != fold])
  fold_valData = foldData[fold]
  fold_trainDataset = CustomDataset(fold_trainData)
  fold_valDataset = CustomDataset(fold_valData)

  trainDataloader = DataLoader(fold_trainDataset, batch_size=128, shuffle=True)
  valDataloader = DataLoader(fold_valDataset, batch_size=128, shuffle=False)

  model = CNN_8layer()
  loss_fn = nn.CrossEntropyLoss()
  optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay = 5e-4)
  scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
      optimizer,
      mode='max',
      factor=0.1,
      patience=5,
      min_lr=1e-6,
  )
  print(f"---------- Fold {fold+1} / 5 ----------")
  epochLoop(trainDataloader, valDataloader, model, loss_fn, optimizer, scheduler, 25)

  kFoldModels.append(model)


accuracy, loss = ensembleValidation(valDataloader, models, loss_fn)
print(f"Validation accuracy: {accuracy:.2f}%")
print(f"Validation loss: {loss:.4f}")

submissionEnsemble(testDataloader, kFoldModels, "test19_kfold_CNN8")