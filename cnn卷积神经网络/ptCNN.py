# 1. 导入所需库
import torch
from torch import nn
import torchvision
from tqdm import tqdm

# 2. 配置超参数
BATCH_SIZE = 100  # 批次大小
EPOCHS = 10  # 训练轮次
learning_rate = 1e-4  # 学习率
keep_prob_rate = 0.7  # Dropout层保留神经元的比例

# 3. 选择训练设备
device = "cuda:0"
print(f"当前使用的训练设备：{device}")

# 4. 数据预处理与加载（MNIST数据集）
transform = torchvision.transforms.Compose([
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(mean=[0.5], std=[0.5])
])

# 数据集保存路径
data_path = './data/'

# 下载并加载训练集
train_data = torchvision.datasets.MNIST(
    root=data_path,
    train=True,
    transform=transform,
    download=True
)

# 下载并加载测试集
test_data = torchvision.datasets.MNIST(
    root=data_path,
    train=False,
    transform=transform,
    download=True
)

# 构建DataLoader
train_dataloader = torch.utils.data.DataLoader(
    dataset=train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)
test_dataloader = torch.utils.data.DataLoader(
    dataset=test_data,
    batch_size=BATCH_SIZE,
    shuffle=False 
)

# 5. 定义CNN模型结构（输入层→2个卷积块→全连接层→输出层）
class Net(torch.nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # Sequential封装网络层
        self.model = torch.nn.Sequential(
            # 卷积块1
            torch.nn.Conv2d(
                in_channels=1, 
                out_channels=32,  
                kernel_size=7,  
                padding=3, 
                stride=1  
            ),
            torch.nn.ReLU(),  
            torch.nn.MaxPool2d(kernel_size=2,stride=2),
            # 卷积块2
            torch.nn.Conv2d(
                in_channels=32, 
                out_channels=64,  
                kernel_size=5,  
                stride=1,
                padding=2 
            ),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2,stride=2),
            # 铺平层
            torch.nn.Flatten(),
            # 全连接层1
            torch.nn.Linear(in_features=7*7*64, out_features=1024),
            torch.nn.ReLU(),
            torch.nn.Dropout(1 - keep_prob_rate),
            # 全连接层2
            torch.nn.Linear(in_features=1024, out_features=10),
            torch.nn.Softmax(dim=1)
        )
    # 前向传播：定义数据在模型中的流动路径
    def forward(self, input):
        output = self.model(input)
        return output

# 6. 初始化模型、损失函数与优化器
net = Net()
net.to(device)
print("\nCNN模型结构：")
print(net)

# 损失函数
loss_function = torch.nn.CrossEntropyLoss()

# 优化器
optimizer = torch.optim.Adam(
    params=net.parameters(), 
    lr=learning_rate
)

# 7. 训练与测试流程
history = {'Test Loss': [], 'Test Accuracy': []}

print("\n开始训练...")
for epoch in range(1, EPOCHS + 1):
    net.train(True)
    process_bar = tqdm(train_dataloader, unit='step', desc=f"Epoch {epoch}/{EPOCHS}")
    
    for step, (train_imgs, labels) in enumerate(process_bar):
        train_imgs = train_imgs.to(device)
        labels = labels.to(device)
        outputs = net(train_imgs)
        loss = loss_function(outputs, labels)

        predictions = torch.argmax(outputs, dim=1)
        accuracy = torch.sum(predictions == labels) / labels.shape[0]
 
        loss.backward()

        optimizer.step()

        process_bar.set_description(f"Epoch [{epoch}/{EPOCHS}] | Step [{step+1}/{len(process_bar)}] | Train Loss: {loss.item():.4f} | Train Acc: {accuracy.item():.4f}")
    
    net.train(False)
    total_test_loss = 0.0
    total_correct = 0  
    total_samples = len(test_data)
    
    # 遍历测试集
    with torch.no_grad():
        for test_imgs, labels in test_dataloader:
            test_imgs = test_imgs.to(device)
            labels = labels.to(device)
            
            test_outputs = net(test_imgs)
  
            test_loss = loss_function(test_outputs, labels)
            total_test_loss += test_loss.item()

            test_predictions = torch.argmax(test_outputs, dim=1)
            total_correct += torch.sum(test_predictions == labels).item()
    
    # 计算测试集平均损失和准确率
    avg_test_loss = total_test_loss / len(test_dataloader)
    test_accuracy = total_correct / total_samples
    
    # 记录测试指标
    history['Test Loss'].append(avg_test_loss)
    history['Test Accuracy'].append(test_accuracy)
    
    # 打印本轮测试结果
    print(f"Epoch [{epoch}/{EPOCHS}] | Test Loss: {avg_test_loss:.4f} | Test Accuracy: {test_accuracy:.4f}\n")
    
    # 关闭进度条
    process_bar.close()

print("训练完成！")
print(f"最终测试准确率：{history['Test Accuracy'][-1]:.4f}")
print(f"各轮测试损失：{history['Test Loss']}")
print(f"各轮测试准确率：{history['Test Accuracy']}")