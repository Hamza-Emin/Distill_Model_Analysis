import torch
import torch.nn as nn
import torch.nn.functional as F
import sklearn
import pandas 
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

random_seed = 42
epochs = 50
lr = 0.03
loss_fn = nn.BCEWithLogitsLoss()


x,y = make_moons(n_samples=500000 , noise=0.3)

x_train , x_test , y_train , y_test = train_test_split(x,y , train_size=0.85 , test_size= 0.15)
x_train.shape[1]

x_train = torch.tensor(x_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)

x_test = torch.tensor(x_test, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)



class BigModel(nn.Module):
    def __init__(self, in_size):
        super().__init__()
        self.linear1 = nn.Linear(in_size, 20)
        self.linear2 = nn.Linear(20, 10)
        self.linear3 = nn.Linear(10, 4)
        self.linear4 = nn.Linear(4, 1)

    def forward(self, x):
        x = F.leaky_relu(self.linear1(x))
        x = F.leaky_relu(self.linear2(x))
        x = F.leaky_relu(self.linear3(x))
        x = self.linear4(x)
        return x  

teacher = BigModel(in_size=2)
optimizer = torch.optim.Adam(teacher.parameters(), lr=lr)



for epoch in range(epochs):
    teacher.train()
    logits = teacher(x_train)
    loss = loss_fn(logits, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        with torch.no_grad():
            preds = (torch.sigmoid(teacher(x_test)) > 0.5).float()
            acc = (preds == y_test).float().mean().item()
            print(f"[Teacher] Epoch {epoch+1}, Acc: {acc:.4f}")

torch.save(teacher.state_dict(), "big_model.pth")
        
class SmallModel(nn.Module):
    def __init__(self, in_size):
        super().__init__()
        self.linear1 = nn.Linear(in_size, 10)
        self.linear2 = nn.Linear(10, 4)
        self.linear3 = nn.Linear(4, 1)

    def forward(self, x):
        x = F.leaky_relu(self.linear1(x))
        x = F.leaky_relu(self.linear2(x))
        x = self.linear3(x)
        return x  


student = SmallModel(2)
optimizer = torch.optim.Adam(student.parameters(), lr=lr)


for epoch in range(epochs):
    student.train()
    logits = student(x_train)
    loss = loss_fn(logits, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        with torch.no_grad():
            preds = (torch.sigmoid(student(x_test)) > 0.5).float()
            acc = (preds == y_test).float().mean().item()
            print(f"[Student] Epoch {epoch+1}, Acc: {acc:.4f}")
torch.save(student.state_dict(), "small_model.pth")


teacher = BigModel(in_size=2)
teacher.load_state_dict(torch.load("big_model.pth"))
teacher.eval()


student = SmallModel(in_size=2)


optimizer = torch.optim.Adam(student.parameters(), lr=lr)

def distillation_loss(student_logits, teacher_logits, y_true, alpha=0.5, T=2.0):
   
    hard_loss = F.binary_cross_entropy_with_logits(student_logits, y_true)
    teacher_soft = torch.sigmoid(teacher_logits / T)
    student_soft = torch.sigmoid(student_logits / T)
    kd_loss = F.mse_loss(student_soft, teacher_soft) * (T * T)

    return alpha * hard_loss + (1 - alpha) * kd_loss





for epoch in range(epochs):
    student.train()
    teacher.eval()


    with torch.no_grad():
        teacher_logits = teacher(x_train)


    student_logits = student(x_train)

    # Compute KD loss
    loss = distillation_loss(student_logits, teacher_logits, y_train, alpha=0.5, T=2.0)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Evaluate
    if (epoch + 1) % 2 == 0:
        with torch.no_grad():
            preds = (torch.sigmoid(student(x_test)) > 0.5).float()
            acc = (preds == y_test).float().mean().item()
            print(f"Epoch {epoch+1} Distill Acc: {acc:.4f}")


torch.save(student.state_dict(), "student_distilled.pth")



student = SmallModel(in_size=2)
student.load_state_dict(torch.load("small_model.pth"))
optimizer = torch.optim.Adam(student.parameters(), lr=lr)



def distillation_loss(student_logits, teacher_logits, y_true, alpha=0.5, T=2.0):
   
    hard_loss = F.binary_cross_entropy_with_logits(student_logits, y_true)
    teacher_soft = torch.sigmoid(teacher_logits / T)
    student_soft = torch.sigmoid(student_logits / T)
    kd_loss = F.mse_loss(student_soft, teacher_soft) * (T * T)

    return alpha * hard_loss + (1 - alpha) * kd_loss





for epoch in range(epochs):
    student.train()
    teacher.eval()

    # Teacher logits
    with torch.no_grad():
        teacher_logits = teacher(x_train)

    # Student logits
    student_logits = student(x_train)

    # Compute KD loss
    loss = distillation_loss(student_logits, teacher_logits, y_train, alpha=0.5, T=2.0)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Evaluate
    if (epoch + 1) % 2 == 0:
        with torch.no_grad():
            preds = (torch.sigmoid(student(x_test)) > 0.5).float()
            acc = (preds == y_test).float().mean().item()
            print(f"Epoch {epoch+1} Fine Tune Distill Acc: {acc:.4f}")


torch.save(student.state_dict(), "student_distilled_fine_tune.pth")
