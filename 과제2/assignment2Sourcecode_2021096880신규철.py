#Problem #1: Binary Classification via soft-margin SVM on CIFAR10

#a) Load CIFAR10 dataset as follows:
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms , datasets
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset

trainset = datasets . CIFAR10(root ='./data', train =True ,download =True ,transform = transforms.ToTensor())
testset = datasets . CIFAR10 (root ='./data', train =False ,download =True , transform = transforms. ToTensor())

#b) Visualize at least one image for each class. 

label_map = {0 : 'airplane',
 1: 'automobile',
 2: 'bird',
 3: 'cat',
 4: 'deer',
 5: 'dog',
 6: 'frog',
 7: 'horse',
 8: 'ship',
 9: 'truck'}

figure = plt.figure(figsize=(8, 8))
cols, rows = 4, 3

for i in range(10):
  idx = 0
  while i != trainset[idx][1]:
    idx += 1
  img, label = trainset[idx]

  figure.add_subplot(rows, cols, i + 1)
  plt.title(f"{label_map[label]}: {i}")
  plt.axis("off")
  img = img.permute(1,2,0)
  plt.imshow(img)

plt.show()

#c) Split the trainset into training set and validation set with 90% : 10% ratio. Implement dataloaders for CIFAR10.
train_data, val_data = torch.utils.data.random_split(trainset, [0.9, 0.1])

train_dataloader = DataLoader(train_data, batch_size=64, shuffle=True)
val_dataloader = DataLoader(val_data, batch_size=64, shuffle=False)
test_dataloader = DataLoader(testset, batch_size=64, shuffle=False)

#d) Choose any two classes. Then, make a SVM classifier (implement a loss function yourself. Do not use PyTorch implementations of loss functions.) and its training/validation/evaluation code to perform binary classification between those two classes.

#Choose two classes and convert the label into 1 and -1 using custom dataset
class BinaryDataset(Dataset):
  def __init__(self, origin, label1, label2):
    super().__init__()
    self.dataset = [(img, (1 if label == label1 else -1)) for (img, label) in origin if label == label1 or label == label2]
    self.label1 = label1
    self.label2 = label2

  def __len__(self):
    return len(self.dataset)

  def __getitem__(self, idx):
    img, label = self.dataset[idx]
    return (img, label)

#Choose class 0 and 1
traindata_01 = BinaryDataset(train_data, 0, 1)
valdata_01 = BinaryDataset(val_data, 0, 1)
testdata_01 = BinaryDataset(testset, 0, 1)

#Dataloader for converted binary data
binary_train_dataloader = DataLoader(traindata_01, batch_size = 64, shuffle = True)
binary_val_dataloader = DataLoader(valdata_01, batch_size = 64, shuffle = False)
binary_test_dataloader = DataLoader(testdata_01, batch_size = 64, shuffle = False)

#Implement Model and Loss function
class SVMclassifier(nn.Module):
  def __init__(self, input_features, gamma):
    super().__init__()
    self.hyperplane = nn.Linear(input_features, 1)
    self.gamma = torch.tensor(gamma)

  def forward(self, x):
    x = x.view(x.size(0), -1)
    f_X = self.hyperplane(x)
    return f_X

def hinge(f_x, y):
  hinge_loss = torch.where(1 - f_x * y > 0, 1 - f_x * y, torch.tensor(0.0))
  hinge_loss = torch.mean(hinge_loss)
  return hinge_loss

def SVM_loss(model, hinge):
  margin = (model.hyperplane.bias ** 2 + (model.hyperplane.weight**2).sum()) ** 0.5 / (2 * model.gamma) #scalar tensor
  return margin + hinge

#Train loop for binary dataset
def trainLoop(dataloader, model, loss_fn, optimizer):
  model.to(device)
  model.train()
  total_loss = 0
  total_correct_sample = 0
  total_samples = 0

  for batch, (image, label) in enumerate(dataloader):
    image = image.to(device)
    label = label.to(device)

    f_x = model.forward(image).squeeze()
    hinge_loss = hinge(f_x, label)
    loss = loss_fn(model, hinge_loss)
    pred = torch.where(f_x > 0, 1, -1)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    correct_pred = (pred == label).sum()
    total_correct_sample += correct_pred.item()
    total_samples += len(image)
    total_loss += loss.item()

  avg_loss = total_loss / len(dataloader)
  avg_accuracy = total_correct_sample / total_samples * 100
  
  return avg_loss, avg_accuracy

#Val loop for binary dataset
def valLoop(dataloader, model, loss_fn):
  model.to(device)
  model.eval()
  total_loss = 0
  total_correct_sample = 0
  total_samples = 0
  with torch.no_grad():
    for batch, (image, label) in enumerate(dataloader):
      image = image.to(device)
      label = label.to(device)

      f_x = model.forward(image).squeeze()
      hinge_loss = hinge(f_x, label)
      loss = loss_fn(model, hinge_loss)
      pred = torch.where(f_x > 0, 1, -1)

      correct_predictions = (pred == label).sum()
      total_correct_sample += correct_predictions.item()
      total_samples += len(image)

      total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    avg_accuracy = total_correct_sample / total_samples * 100

    return avg_loss, avg_accuracy

#e) Train for 10 epochs with batch size 64.

#Define Epoch Loop
def epochLoop_binary(num_epoch, model, trainLoop, valLoop, loss, optim, trainLoader, valLoader):
  train_loss_list = []
  val_loss_list = []

  train_accuracy_list = []
  val_accuracy_list = []

  for epoch in range(num_epoch):
    #Store the loss and accuray values for visualizing
    trainLoss0, trainAccuracy0 = trainLoop(trainLoader, model, loss, optim)
    train_loss_list.append(trainLoss0)
    train_accuracy_list.append(trainAccuracy0)

    valLoss0, valAccuracy0 = valLoop(valLoader, model, loss)  
    val_loss_list.append(valLoss0)
    val_accuracy_list.append(valAccuracy0)

    #Only print loss and accuracy of first and last epoch
    if epoch == 0 :
      print(f"Epoch {epoch+1} / {num_epoch}")
      print(f"Train loss: {trainLoss0:.3f} | Train Accuracy: {trainAccuracy0:.3f}%")
      print(f"Val   loss: {valLoss0:.3f} | Val   Accuracy: {valAccuracy0:.3f}%")

    elif epoch == (num_epoch-1) :
      print()
      print(f"Epoch {epoch+1} / {num_epoch}")
      print(f"Train loss: {trainLoss0:.3f} | Train Accuracy: {trainAccuracy0:.3f}%")
      print(f"Val   loss: {valLoss0:.3f} | Val   Accuracy: {valAccuracy0:.3f}%")

    else:
      print(".",end = ' ')
  
  #Visualize the loss and accuracy for each epoch
  figure = plt.figure(figsize = (12,4))
  figure.add_subplot(1,2,1)

  plt.plot(range(1, num_epoch+1), train_loss_list, label='Train Loss')
  plt.plot(range(1, num_epoch+1), val_loss_list, label='Validation Loss')
  plt.xlabel('Epoch')
  plt.ylabel('Loss')
  plt.legend()

  figure.add_subplot(1,2,2)

  plt.plot(range(1, num_epoch+1), train_accuracy_list, label='Train Accuracy')
  plt.plot(range(1, num_epoch+1), val_accuracy_list, label='Validation Accracy')
  plt.xlabel('Epoch')
  plt.ylabel('Acurracy')
  plt.legend()
  plt.show()

device = "cuda" if torch.cuda.is_available() else "cpu"

input_features = len(train_data[0][0].flatten()) #3072
num_epochs = 10
binarySVM = SVMclassifier(input_features, gamma = 0.5)
optimizer = torch.optim.SGD(binarySVM.parameters(), lr=1e-4)
loss_fn = SVM_loss

epochLoop_binary(num_epochs, binarySVM, trainLoop, valLoop, loss = loss_fn, optim = optimizer, trainLoader = binary_train_dataloader, valLoader = binary_val_dataloader)


#f) Perform data normalization.

#Calculate mean and std
train_mean = torch.zeros(3)
train_std = torch.zeros(3)
for image, label in train_dataloader:
  batch_mean = torch.mean(image, dim = (0, 2,3))
  batch_std = torch.std(image, dim = (0, 2, 3))
  train_mean += batch_mean * image.shape[0]
  train_std += batch_std * image.shape[0]

val_mean = torch.zeros(3)
val_std = torch.zeros(3)
for image, label in val_dataloader:
  batch_mean = torch.mean(image, dim = (0, 2,3))
  batch_std = torch.std(image, dim = (0, 2, 3))
  val_mean += batch_mean * image.shape[0]
  val_std += batch_std * image.shape[0]

test_mean = torch.zeros(3)
test_std = torch.zeros(3)
for image, label in test_dataloader:
  batch_mean = torch.mean(image, dim = (0, 2,3))
  batch_std = torch.std(image, dim = (0, 2, 3))
  test_mean += batch_mean * image.shape[0]
  test_std += batch_std * image.shape[0]

total_mean = (train_mean + val_mean + test_mean) / (len(train_data) + len(val_data) + len(testset))  #[0.4919, 0.4827, 0.4472]
total_std = (train_std + val_std + test_std) / (len(train_data) + len(val_data) + len(testset))      #[0.2463, 0.2427, 0.2607]

#Reload the dataset with normalize added
transformer = transforms.Compose([transforms.ToTensor(), transforms.Normalize(total_mean, total_std)])

trainset = datasets . CIFAR10(root ='./data', train =True ,download =False ,transform = transformer)
testset = datasets . CIFAR10 ( root ='./data', train =False ,download =False , transform = transformer)


#Split data again and prepare the data for training
train_data2, val_data2 = torch.utils.data.random_split(trainset, [0.9, 0.1])

traindata_01_norm = BinaryDataset(train_data2, 0, 1)
valdata_01_norm = BinaryDataset(val_data2, 0, 1)
testdata_01_norm = BinaryDataset(testset, 0, 1)

binary_train_dataloader2 = DataLoader(traindata_01_norm, batch_size =64, shuffle = True)
binary_val_dataloader2 = DataLoader(valdata_01_norm, batch_size = 64, shuffle = False)
binary_test_dataloader2 = DataLoader(testdata_01_norm, batch_size = 64, shuffle = False)


#g) Again, train for 10 epochs with batch size 64 after data normalization. Write down your observations.

#Epoch 10, SGD, lr = 1e-4, SGD, gamma = 0.5
num_epochs = 10
SVM_afterNorm = SVMclassifier(input_features, gamma = 0.5)
optimizer = torch.optim.SGD(SVM_afterNorm.parameters(), lr=1e-4)
loss_fn = SVM_loss

epochLoop_binary(num_epochs,
                     SVM_afterNorm,
                     trainLoop,
                     valLoop,
                     loss = loss_fn,
                     optim = optimizer,
                     trainLoader = binary_train_dataloader2,
                     valLoader = binary_val_dataloader2)

#i) Try to obtain find optimal hyperparameters.

#Hyperparameter search for optimizer SGD
learning_rates = [1e-3, 1e-4, 5e-5, 1e-5]
gamma = [0.1, 0.5, 1.0, 3.0]
num_epochs = 10

for lr in learning_rates:
  for g in gamma:
    print(f"Learning rate: {lr}, Gamma: {g}")
    SVM_SGD = SVMclassifier(input_features = 3072, gamma = g)
    optimizer = torch.optim.SGD(SVM_SGD.parameters(), lr=lr)

    loss_fn = SVM_loss
    epochLoop_binary(num_epoch = num_epochs,
                         model = SVM_SGD,
                         trainLoop = trainLoop,
                         valLoop = valLoop,
                         loss = loss_fn,
                         optim = optimizer,
                         trainLoader = binary_train_dataloader2,
                         valLoader = binary_val_dataloader2)
    print("="*70)

#Hyperparameter search for optimizer Adam
learning_rates = [1e-4, 5e-5, 1e-5, 5e-6]
gamma = [0.1, 0.5, 1.0, 3.0]
num_epochs = 10

for lr in learning_rates:
  for g in gamma:
    print(f"Learning rate: {lr}, Gamma: {g}")
    SVM_Adam = SVMclassifier(input_features = 3072, gamma = g)
    optimizer = torch.optim.Adam(SVM_Adam.parameters(), lr=lr)

    loss_fn = SVM_loss
    epochLoop_binary(num_epoch = num_epochs,
                         model = SVM_Adam,
                         trainLoop = trainLoop,
                         valLoop = valLoop,
                         loss = loss_fn,
                         optim = optimizer,
                         trainLoader = binary_train_dataloader2,
                         valLoader = binary_val_dataloader2)
    print("="*70)

#Hyperparameter search for optimizer RMSProp
learning_rates = [1e-4, 5e-5, 1e-5, 5e-6]
gamma = [0.1, 0.5, 1.0, 3.0]
num_epochs = 10

for lr in learning_rates:
  for g in gamma:
    print(f"Learning rate: {lr}, Gamma: {g}")
    SVM_RMS = SVMclassifier(input_features = 3072, gamma = g)
    optimizer = torch.optim.RMSprop(SVM_RMS.parameters(), lr=lr)

    loss_fn = SVM_loss
    epochLoop_binary(num_epoch = num_epochs,
                         model = SVM_RMS,
                         trainLoop = trainLoop,
                         valLoop = valLoop,
                         loss = loss_fn,
                         optim = optimizer,
                         trainLoader = binary_train_dataloader2,
                         valLoader = binary_val_dataloader2)
    print("="*70)

#Best hyperparameters:  Adam, lr = 5e-6, gamma = 0.5

#Train again for Epoch 20
num_epochs = 20
SVM_best = SVMclassifier(input_features = 3072, gamma = 0.5)
optimizer = torch.optim.Adam(SVM_best.parameters(), lr=5e-6)
loss_fn = SVM_loss
epochLoop_binary(num_epoch = num_epochs,
                    model = SVM_best,
                    trainLoop = trainLoop,
                    valLoop = valLoop,
                    loss = loss_fn,
                    optim = optimizer,
                    trainLoader = binary_train_dataloader2,
                    valLoader = binary_val_dataloader2)

#j) What is the final test accuracy

test_loss, test_accuracy = valLoop(binary_test_dataloader2, SVM_best, loss_fn)

print(f"Test Loss : {test_loss:.3f}")
print(f"Test Accuracy : {test_accuracy:.3f}%")

#####################################################################################################################

#Problem #2: Multiclass Classification via multiple one-vs-all soft-margin SVM on CIFAR10

#a) Perform multiclass classification using multiple one-vs-all soft-margin SVM, using your SVM implementation.

#Transform Labels == target(one) -> 1 rest -> -1
def transformIndexTarget(dataset, target):
  labels = []
  for idx, (_, label) in enumerate(dataset):
    if label == target:
      labels.append(1)
    else:
      labels.append(-1)
  return labels

#Store each transformed label in the list(target as the index)
trainLabelList = []
valLabelList = []

for t in range(10):
  trainLabelList.append(transformIndexTarget(train_data2, t))
  valLabelList.append(transformIndexTarget(val_data2, t))
  print(f"Dataset for CLASS {t} complete.")

trainLabelList = torch.tensor(trainLabelList)
valLabelList = torch.tensor(valLabelList)

#Create Custom dataset class that returns the converted labels(1, -1) as the image label
class OneVSallDataset(Dataset): 
  def __init__(self, dataset, target, transformedLabels):
    super().__init__()
    self.dataset = dataset
    self.label = transformedLabels[target]

  def __len__(self):
      return len(self.dataset)

  def __getitem__(self, index):
      img = self.dataset[index][0]
      targetLabel = self.label[index].item()
      return img, targetLabel

#Store the custom datasets/dataloaders in each list that uses target as index 
traindataList = []
valdataList = []

for t in range(10):
  traindataList.append(OneVSallDataset(train_data2, t, trainLabelList))
  valdataList.append(OneVSallDataset(val_data2, t, valLabelList))
  print(f"Dataset for CLASS {t} complete.")

print(len(traindataList[0]), len(valdataList[0]))

trainDataloaderList = []
valDataloaderList = []

for t in range(10):
  trainDataloaderList.append(DataLoader(traindataList[t], batch_size = 64, shuffle = True))
  valDataloaderList.append(DataLoader(valdataList[t], batch_size = 64, shuffle = False))
  print(f"Dataloader for CLASS {t} complete.")

testDataloader = DataLoader(testset, batch_size = 64, shuffle = False)

#Define Epoch loop
def epochLoop_oneVSall(num_epoch, model, trainLoop, valLoop, loss, optim, trainLoader, valLoader):
  train_loss_list = []
  val_loss_list = []

  train_accuracy_list = []
  val_accuracy_list = []

  for epoch in range(num_epoch):
    trainLoss, trainAccuracy = trainLoop(trainLoader, model, loss, optim)
    train_loss_list.append(trainLoss)
    train_accuracy_list.append(trainAccuracy)

    valLoss, valAccuracy = valLoop(model, valLoader, loss)
    val_loss_list.append(valLoss)
    val_accuracy_list.append(valAccuracy)

    if epoch == 0 :
      print(f"Epoch {epoch+1} / {num_epoch}")
      print(f"Train loss: {trainLoss:.3f} | Train Accuracy: {trainAccuracy:.3f}%")
      print(f"Val loss:   {valLoss:.3f} | Val Accuracy:   {valAccuracy:.3f}%")

    elif epoch == (num_epoch-1) :
      print()
      print(f"Epoch {epoch+1} / {num_epoch}")
      print(f"Train loss: {trainLoss:.3f} | Train Accuracy: {trainAccuracy:.3f}%")
      print(f"Val   loss: {valLoss:.3f} | Val   Accuracy: {valAccuracy:.3f}%")

    else:
      print(".",end = ' ')

  figure = plt.figure(figsize = (12,4))
  figure.add_subplot(1,2,1)
  figure.suptitle(f"Target = {target}, LearningRate = {optim.param_groups[0]['lr']}, Gamma = {model.gamma.item():0.1f}")

  plt.plot(range(1, num_epoch+1), train_loss_list, label='Train Loss')
  plt.plot(range(1, num_epoch+1), val_loss_list, label='Validation Loss')
  plt.xlabel('Epoch')
  plt.ylabel('Loss')
  plt.legend()

  figure.add_subplot(1,2,2)

  plt.plot(range(1, num_epoch+1), train_accuracy_list, label='Train Accuracy')
  plt.plot(range(1, num_epoch+1), val_accuracy_list, label='Validation Accracy')
  plt.xlabel('Epoch')
  plt.ylabel('Acurracy')
  plt.legend()
  plt.show()

target = 4

num_epochs = 10
SVM_temp = SVMclassifier(input_features = 3072, gamma = 0.5)
optimizer = torch.optim.Adam(SVM_temp.parameters(), lr=1e-7)
loss_fn = SVM_loss


epochLoop_oneVSall(num_epochs,
                      SVM_temp,
                      trainLoop,
                      valLoop,
                      loss_fn,
                      optimizer,
                      trainDataloaderList[target],
                      valDataloaderList[target]
                      )

#b) Perform hyperparameter search for each SVM separately. ->SVM 10개 만들어야함
def hyperparameterSearch(lrList, gammaList, num_epoch):
  for target in range(10):
    print("Target:", target)
    for lr in lrList:
      for g in gammaList:
        print(f"Learning rate: {lr}, Gamma: {g}")
        loss_fn = SVM_loss
        SVM_target = SVMclassifier(input_features = 3072, gamma = g)
        optimizer = torch.optim.Adam(SVM_target.parameters(), lr=lr)

        epochLoop_oneVSall(num_epoch,
                        SVM_target,
                        trainLoop,
                        valLoop,
                        loss_fn,
                        optimizer,
                        trainDataloaderList[target],
                        valDataloaderList[target],
                        )
        
        print('- '*35)
      print('= '*35)
    print("="*70)

learning_rates = [5e-5, 1e-5, 5e-6]
gamma = [0.5, 1.0, 3.0]
num_epochs = 5

hyperparameterSearch(learning_rates, gamma, num_epochs)

#Choose best hyperparmeters for models w.r.t each class for 20epoch
SVM_0 = SVMclassifier(input_features = 3072, gamma = 0.5)
optim_0 = torch.optim.Adam(SVM_0.parameters(), lr=5e-6)

SVM_1 = SVMclassifier(input_features = 3072, gamma = 0.5)
optim_1 = torch.optim.Adam(SVM_1.parameters(), lr=5e-6)

SVM_2 = SVMclassifier(input_features = 3072, gamma = 0.5)
optim_2 = torch.optim.Adam(SVM_2.parameters(), lr=5e-6)

SVM_3 = SVMclassifier(input_features = 3072, gamma = 1.0)
optim_3 = torch.optim.Adam(SVM_3.parameters(), lr=5e-6)

SVM_4 = SVMclassifier(input_features = 3072, gamma = 0.5)
optim_4 = torch.optim.Adam(SVM_4.parameters(), lr=5e-6)

SVM_5 = SVMclassifier(input_features = 3072, gamma = 1.0)
optim_5 = torch.optim.Adam(SVM_5.parameters(), lr=5e-6)

SVM_6 = SVMclassifier(input_features = 3072, gamma = 0.5)
optim_6 = torch.optim.Adam(SVM_6.parameters(), lr=5e-6)

SVM_7 = SVMclassifier(input_features = 3072, gamma = 1.0)
optim_7 = torch.optim.Adam(SVM_7.parameters(), lr=5e-6)

SVM_8 = SVMclassifier(input_features = 3072, gamma = 1.0)
optim_8 = torch.optim.Adam(SVM_8.parameters(), lr=5e-6)

SVM_9 = SVMclassifier(input_features = 3072, gamma = 1.0)
optim_9 = torch.optim.Adam(SVM_9.parameters(), lr=5e-6)

bestModelList = [SVM_0, SVM_1, SVM_2, SVM_3, SVM_4, SVM_5, SVM_6, SVM_7, SVM_8, SVM_9]
bestOptimizerList = [optim_0, optim_1, optim_2, optim_3, optim_4, optim_5, optim_6, optim_7, optim_8, optim_9]

num_epochs = 20
loss_fn = SVM_loss

for target, (model, optimizer) in enumerate(zip(bestModelList, bestOptimizerList)):
  print(f"Target",target)
  epochLoop_oneVSall(num_epochs,
                      model,
                      trainLoop,
                      epochLoop_binary,
                      loss_fn,
                      optimizer,
                      trainDataloaderList[target],
                      valDataloaderList[target],
                      target)

#c) What is the final test accuracy?

#Test Function for one vs all
def test_oneVSall(dataloader, modelList):
  total_correct_sample = 0
  total_wrong_sample = 0
  total_unknown_sample = 0

  with torch.no_grad():
    for batch, (image, label) in enumerate(dataloader):
      image = image.to(device)
      label = label.to(device)
      batch_distance = []

      for idx, model in enumerate(modelList):
        model.eval()
        f_x = model.forward(image).squeeze()
        batch_distance.append(f_x)
      batch_distance = torch.stack(batch_distance, dim = 1) 

      for i, dist_tensor in enumerate(batch_distance):
        max_value, max_model = torch.max(dist_tensor, dim=0)
        if max_value > 0:
          if max_model == label[i]:
            total_correct_sample += 1
          else:
            total_wrong_sample += 1
        else:
          total_unknown_sample += 1

  return total_correct_sample, total_wrong_sample, total_unknown_sample

correct, wrong, unknown = test_oneVSall(testDataloader, bestModelList)
total = correct + wrong + unknown
test_accuracy = correct / total * 100
unknown_proportion = unknown / total * 100
print(f"Test Accuracy : {test_accuracy:.3f}%")
print(f"Unknown       : {unknown_proportion:.3f}%")
print(f"Correct : {correct} / {total}")
print(f"Wrong :   {wrong} / {total}")
print(f"Unknown : {unknown} / {total}")

##################################################################################################

#Problem #3: Multiclass Classification via multinomial/multiclass logistic regression on CIFAR10

#a) Implement your own multinomial/multiclass logistic regression from scratch.

#Import neccessary modules and download normalized data
import torch
import torch.nn as nn
from torchvision import transforms , datasets
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset

transformer = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.4919, 0.4827, 0.4472], [0.2463, 0.2427, 0.2607])])
transformer = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.4919, 0.4827, 0.4472], [0.2463, 0.2427, 0.2607])])

trainset = datasets . CIFAR10(root ='./data', train =True ,download =True ,transform = transformer)
testset = datasets . CIFAR10 (root ='./data', train =False ,download =True , transform = transformer)

#Onehot encode the label and create custom dataset returns image, label, onehot label when indexed

def oneHotEncoding(dataset):
    onehotData = []
    for idx, (_, label) in enumerate(dataset):
      if idx % 1000 == 0:
        print(f"{idx}", end=" ")
      onehot = torch.zeros(10)
      onehot[label] = 1
      onehotData.append(onehot)
    return onehotData

class oneHotDataset(Dataset):
  def __init__(self, dataset, onehot):
    super().__init__()
    self.dataset = dataset
    self.onehot = onehot


  def __len__(self):
    return len(self.dataset)

  def __getitem__(self, index):
    img, label = self.dataset[index]
    onehotLabel = self.onehot[index]
    return img, label, onehotLabel

train_onehot = oneHotEncoding(trainset)
test_onehot = oneHotEncoding(testset)

traindata_onehot = oneHotDataset(trainset, train_onehot)
testdata_onehot = oneHotDataset(testset, test_onehot)

traindata_onehot, valdata_onehot = torch.utils.data.random_split(traindata_onehot, [0.9, 0.1])

trainonehot_dataloader = DataLoader(traindata_onehot, batch_size = 64, shuffle = True)
valonehot_dataloader = DataLoader(valdata_onehot, batch_size = 64, shuffle = False)
testonehot_dataloader = DataLoader(testdata_onehot, batch_size = 64, shuffle = False)

#Implement multinomial logistic regresion with softmax as activation
class multiNomialLogisticRegression(nn.Module):
  def __init__(self, input_features, num_labels):
    super().__init__()
    self.linear = nn.Linear(input_features, num_labels)

  def softmax(self, z):
    ez = torch.exp(z)
    ez_sum = torch.sum(ez, dim = 1, keepdim=True)
    return ez / ez_sum

  def forward(self, x):
    z = self.linear(x)
    y_hat = self.softmax(z)
    return y_hat

#Implement cross-entropy loss with softmax
def crossEntropyLoss(y_hat, onehot):
  loss = -torch.sum(onehot*torch.log(y_hat))
  return loss


#Trainloop
def trainLoop_logistic(dataloader, model, loss_fn, optimizer):
  model.to(device)
  model.train()

  total_loss = 0
  total_correct_sample = 0
  total_samples = 0

  for batch, (image, label, onehot) in enumerate(dataloader):
    image = image.to(device)
    label = label.to(device)
    image = image.view(image.size(0), -1)
    onehot = onehot.to(device)

    y_hat = model.forward(image)
    loss = loss_fn(y_hat, onehot) / len(image)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    pred = torch.argmax(y_hat, dim = 1)

    correct_pred = (pred == label).sum()
    total_correct_sample += correct_pred.item()
    total_samples += len(image)

    total_loss += loss.item()

  avg_loss = total_loss / len(dataloader) 
  avg_accuracy = total_correct_sample / total_samples * 100
  return avg_loss, avg_accuracy

#Val loop
def valLoop_logistic(dataloader, model, loss_fn):
  model.to(device)
  model.eval()

  total_loss = 0
  total_correct_sample = 0
  total_samples = 0
  with torch.no_grad():

    for batch, (image, label, onehot) in enumerate(dataloader):
      image = image.to(device)
      label = label.to(device)
      image = image.view(image.size(0), -1)
      onehot = onehot.to(device)

      y_hat = model.forward(image)
      loss = loss_fn(y_hat, onehot) / len(image)
      pred = torch.argmax(y_hat, dim = 1)

      correct_pred = (pred == label).sum()
      total_correct_sample += correct_pred.item()
      total_samples += len(image)
      total_loss += loss.item()

    avg_loss = total_loss / len(dataloader) 
    avg_accuracy = total_correct_sample / total_samples * 100
  return avg_loss, avg_accuracy


def epochLoop_log(num_epoch, model, trainLoop, valLoop, loss, optim, trainLoader, valLoader):
  train_loss_list = []
  val_loss_list = []

  train_accuracy_list = []
  val_accuracy_list = []

  for epoch in range(num_epoch):
    trainLoss, trainAccuracy = trainLoop(trainLoader, model,  loss, optim)
    train_loss_list.append(trainLoss)
    train_accuracy_list.append(trainAccuracy)

    valLoss, valAccuracy = valLoop(valLoader, model, loss)
    val_loss_list.append(valLoss)
    val_accuracy_list.append(valAccuracy)

    if epoch == 0 :
      print(f"Epoch {epoch+1} / {num_epoch}")
      print(f"Train loss: {trainLoss:.3f} | Train Accuracy: {trainAccuracy:.3f}%")
      print(f"Val   loss: {valLoss:.3f} | Val   Accuracy: {valAccuracy:.3f}%")

    elif epoch == (num_epoch-1) :
      print()
      print(f"Epoch {epoch+1} / {num_epoch}")
      print(f"Train loss: {trainLoss:.3f} | Train Accuracy: {trainAccuracy:.3f}%")
      print(f"Val   loss: {valLoss:.3f} | Val   Accuracy: {valAccuracy:.3f}%")

    else:
      print(".",end = ' ')

  figure = plt.figure(figsize = (12,4))
  figure.suptitle(f"LearningRate = {optim.param_groups[0]['lr']}")

  figure.add_subplot(1,2,1)

  plt.plot(range(1, num_epoch+1), train_loss_list, label='Train Loss')
  plt.plot(range(1, num_epoch+1), val_loss_list, label='Validation Loss')
  plt.xlabel('Epoch')
  plt.ylabel('Loss')
  plt.legend()

  figure.add_subplot(1,2,2)

  plt.plot(range(1, num_epoch+1), train_accuracy_list, label='Train Accuracy')
  plt.plot(range(1, num_epoch+1), val_accuracy_list, label='Validation Accracy')
  plt.xlabel('Epoch')
  plt.ylabel('Acurracy')
  plt.legend()
  plt.show()

device = "cuda" if torch.cuda.is_available() else "cpu"

model = multiNomialLogisticRegression(3072, 10)
loss_fn = crossEntropyLoss
optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
num_epochs = 5

epochLoop_log(num_epochs, model, trainLoop_logistic, valLoop_logistic, loss_fn, optimizer, trainonehot_dataloader, valonehot_dataloader)

#b) Perform hyperparameter search.

device = "cuda" if torch.cuda.is_available() else "cpu"

#SGD
lr_list = [1e-4, 5e-5, 1e-5]
num_epochs = 10

for lr in lr_list:
  print(f"Learning rate: {lr}")
  model = multiNomialLogisticRegression(3072, 10)
  loss_fn = crossEntropyLoss
  optimizer = torch.optim.SGD(model.parameters(), lr=lr)

  epochLoop_log(num_epochs, model, trainLoop_logistic, valLoop_logistic, loss_fn, optimizer, trainonehot_dataloader, valonehot_dataloader)

#Adam
lr_list = [1e-5, 5e-6, 1e-6]
num_epochs = 10

for lr in lr_list:
  print(f"Learning rate: {lr}")
  model = multiNomialLogisticRegression(3072, 10)
  loss_fn = crossEntropyLoss
  optimizer = torch.optim.Adam(model.parameters(), lr=lr)

  epochLoop_log(num_epochs, model, trainLoop_logistic, valLoop_logistic, loss_fn, optimizer, trainonehot_dataloader, valonehot_dataloader)

#Train model with best results for 15epochs
model = multiNomialLogisticRegression(3072, 10)
loss_fn = crossEntropyLoss
optimizer = torch.optim.Adam(model.parameters(), lr=5e-6)
num_epochs = 15

epochLoop_log(num_epochs, model, trainLoop_logistic, valLoop_logistic, loss_fn, optimizer, trainonehot_dataloader, valonehot_dataloader)

#c) What is the final test accuracy?
loss, accuracy = valLoop_logistic(testonehot_dataloader, model, loss_fn)

print(f"Test Accuracy : {accuracy:.3f}%")
print(f"Test Loss     : {loss:.3f}")

#d) Compare against a model implemented using functions from PyTorch libraries.

class usingLibrarymodel(nn.Module):
  def __init__(self, input_features, num_labels):
    super().__init__()
    self.linear = nn.Linear(input_features, num_labels)
    self.softmax = nn.Softmax(dim = 1)

  def forward(self, x):
    logit = self.linear(x)
    return logit

#Train Loop
def trainLoop_torch(dataloader, model, loss_fn, optimizer):
  model.to(device)
  model.train()

  total_loss = 0
  total_correct_sample = 0
  total_samples = 0

  for batch, (image, label, onehot) in enumerate(dataloader):
    image = image.to(device)
    label = label.to(device)
    image = image.view(image.size(0), -1)
    onehot = onehot.to(device)

    logit = model.forward(image)
    loss = loss_fn(logit, label)
    pred = torch.argmax(logit, dim = 1)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    correct_pred = (pred == label).sum()
    total_correct_sample += correct_pred.item()
    total_samples += len(image)
    total_loss += loss.item()

  avg_loss = total_loss / len(dataloader)
  avg_accuracy = total_correct_sample / total_samples * 100
  return avg_loss, avg_accuracy

#Val Loop
def valLoop_torch(dataloader, model, loss_fn):
  model.to(device)
  model.eval()

  total_loss = 0
  total_correct_sample = 0
  total_samples = 0
  with torch.no_grad():

    for batch, (image, label, onehot) in enumerate(dataloader):
      image = image.to(device)
      label = label.to(device)
      image = image.view(image.size(0), -1)
      onehot = onehot.to(device)

      logit = model.forward(image)
      loss = loss_fn(logit, label)
      pred = torch.argmax(logit, dim = 1)

      correct_pred = (pred == label).sum()
      total_correct_sample += correct_pred.item()
      total_samples += len(image)
      total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    avg_accuracy = total_correct_sample / total_samples * 100
  return avg_loss, avg_accuracy

#Train with the same parameters as before: Adam, lr = 5e-6, epoch 15
model2 = usingLibrarymodel(3072, 10)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model2.parameters(), lr=5e-6)

num_epochs = 15

epochLoop_log(num_epochs, model2, trainLoop_torch, valLoop_torch, loss_fn, optimizer, trainonehot_dataloader, valonehot_dataloader)

test_loss, test_accuracy = valLoop_torch(testonehot_dataloader, model2, loss_fn)

print(f"Test Accuracy : {test_accuracy:.3f}%")
print(f"Test Loss     : {test_accuracy:.3f}")