import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from torchvision.utils import save_image

# 1. 设置设备 (Mac MPS 加速)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"🚀 Running on {device}")

# 2. 图片加载与预处理
imsize = 512 if torch.backends.mps.is_available() else 128  # M芯片可以跑大图
loader = transforms.Compose(
    [
        transforms.Resize((imsize, imsize)),
        transforms.ToTensor(),
    ]
)


def image_loader(image_name):
    image = Image.open(image_name)
    image = loader(image).unsqueeze(0)  # 增加 batch 维度
    return image.to(device, torch.float)


# --- 这里替换成你自己的图片路径 ---
style_img = image_loader("ger.jpg")  # 例如：星空.jpg
content_img = image_loader("campus.jpg")  # 例如：你的学校风景.jpg
# -------------------------------

# 3. 定义 VGG 模型 (只用特征提取部分，不需要训练它)
# 这是一个预训练好的模型，我们只用它来当“裁判”
cnn = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(device).eval()


# 4. 核心数学部分：计算 Gram 矩阵 (用于衡量风格)
def gram_matrix(input):
    b, c, h, w = input.size()
    features = input.contiguous().view(b * c, h * w)
    G = torch.mm(features, features.t())  # 矩阵乘法
    return G.div(b * c * h * w)


# 5. 定义 Loss 类
class ContentLoss(nn.Module):
    def __init__(
        self,
        target,
    ):
        super(ContentLoss, self).__init__()
        self.target = target.detach()

    def forward(self, input):
        self.loss = torch.nn.functional.mse_loss(input, self.target)
        return input


class StyleLoss(nn.Module):
    def __init__(self, target_feature):
        super(StyleLoss, self).__init__()
        self.target = gram_matrix(target_feature).detach()

    def forward(self, input):
        G = gram_matrix(input)
        self.loss = torch.nn.functional.mse_loss(G, self.target)
        return input


# 6. 构建模型流水线
# 我们需要在 VGG 的特定层插入 Loss 计算
content_layers_default = ["conv_4"]
style_layers_default = ["conv_1", "conv_2", "conv_3", "conv_4", "conv_5"]


def get_style_model_and_losses(cnn, style_img, content_img):
    normalization_mean = torch.tensor([0.485, 0.456, 0.406]).to(device)
    normalization_std = torch.tensor([0.229, 0.224, 0.225]).to(device)

    content_losses = []
    style_losses = []

    model = nn.Sequential()

    # 这里的技巧是把 Normalization 作为一个层加进去
    class Normalization(nn.Module):
        def __init__(self, mean, std):
            super(Normalization, self).__init__()
            self.mean = mean.view(-1, 1, 1)
            self.std = std.view(-1, 1, 1)

        def forward(self, img):
            return (img - self.mean) / self.std

    model.add_module("norm", Normalization(normalization_mean, normalization_std))

    i = 0
    for layer in cnn.children():
        if isinstance(layer, nn.Conv2d):
            i += 1
            name = "conv_{}".format(i)
        elif isinstance(layer, nn.ReLU):
            name = "relu_{}".format(i)
            layer = nn.ReLU(inplace=False)
        elif isinstance(layer, nn.MaxPool2d):
            name = "pool_{}".format(i)
        elif isinstance(layer, nn.BatchNorm2d):
            name = "bn_{}".format(i)
        else:
            raise RuntimeError(
                "Unrecognized layer: {}".format(layer.__class__.__name__)
            )

        model.add_module(name, layer)

        if name in content_layers_default:
            target = model(content_img).detach()
            content_loss = ContentLoss(target)
            model.add_module("content_loss_{}".format(i), content_loss)
            content_losses.append(content_loss)

        if name in style_layers_default:
            target_feature = model(style_img).detach()
            style_loss = StyleLoss(target_feature)
            model.add_module("style_loss_{}".format(i), style_loss)
            style_losses.append(style_loss)

    # 剪掉后面的层，节省算力
    for i in range(len(model) - 1, -1, -1):
        if isinstance(model[i], ContentLoss) or isinstance(model[i], StyleLoss):
            break
    model = model[: (i + 1)]

    return model, style_losses, content_losses


# 7. 开始“训练” (其实是优化输入图片)
input_img = content_img.clone()
# input_img = torch.randn(content_img.data.size(), device=device)


def run_style_transfer(
    cnn,
    content_img,
    style_img,
    input_img,
    num_steps=500,
    style_weight=1000000,
    content_weight=1,
):
    print("Building the style transfer model..")
    model, style_losses, content_losses = get_style_model_and_losses(
        cnn, style_img, content_img
    )

    # 记得用 0.02 学习率防止梯度爆炸
    optimizer = optim.Adam([input_img.requires_grad_()], lr=0.005)

    print("Optimizing..")
    run = [0]
    history = []  # 用于存储中间图片

    while run[0] <= num_steps:
        with torch.no_grad():
            input_img.clamp_(0, 1)

        optimizer.zero_grad()
        model(input_img)

        style_score = 0
        content_score = 0

        for sl in style_losses:
            style_score += sl.loss
        for cl in content_losses:
            content_score += cl.loss

        style_score *= style_weight
        content_score *= content_weight

        loss = style_score + content_score
        loss.backward()
        optimizer.step()

        run[0] += 1

        # --- 新增功能：记录过程 ---
        if run[0] % 100 == 0 or run[0] == num_steps:
            print(
                "run {}: Style Loss : {:4f} Content Loss: {:4f}".format(
                    run[0], style_score.item(), content_score.item()
                )
            )

            # 1. 复制当前张量 (Clone) 并切断梯度 (Detach)
            # 2. 搬运到 CPU
            # 3. 限制范围 0-1
            snapshot = input_img.clone().detach().cpu().clamp(0, 1)

            # 4. 转换维度: (1, 3, H, W) -> (H, W, 3) 适配 Matplotlib
            snapshot = snapshot.squeeze(0).permute(1, 2, 0).numpy()

            history.append(snapshot)
        # ------------------------

    with torch.no_grad():
        input_img.clamp_(0, 1)

    return input_img, history  # 返回最终结果和历史记录


# 执行并保存
# 1. 运行迁移（注意这里接收两个返回值了）
output, history = run_style_transfer(
    cnn, content_img, style_img, input_img, num_steps=500
)

# 2. 保存最终结果
save_image(output, "output_art.jpg")
print("✅ 最终图片已保存为 output_art.jpg")

# 3. 使用 Matplotlib 绘制演变过程
print("📊 正在绘制训练过程对比图...")

# 根据保存的图片数量创建子图
num_images = len(history)
fig, axes = plt.subplots(1, num_images, figsize=(15, 5))  # 宽15高5的画布

# 如果只有一张图（防止报错）
if num_images == 1:
    axes = [axes]

for i, img in enumerate(history):
    axes[i].imshow(img)
    axes[i].set_title(f"Step {(i + 1) * 100}")  # 标题显示步数
    axes[i].axis("off")  # 关掉坐标轴刻度，只看图

plt.tight_layout()
plt.show()  # 这会弹出一个窗口显示对比图
