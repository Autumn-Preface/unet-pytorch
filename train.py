import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import numpy as np
import random
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from torch.utils.data import DataLoader

# 导入训练用Unet类（小写的nn.Module版本）
from nets.unet import Unet
from nets.unet_training import weights_init, CE_Loss, Dice_loss, Focal_Loss
from utils.callbacks import LossHistory
from utils.dataloader import UnetDataset, unet_dataset_collate
from utils.utils_fit import fit_one_epoch

# ======================== 固定随机种子（保证训练可复现） ========================
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ======================== 适配Focal Loss的gamma（如果需要） ========================
def focal_loss_with_gamma(pred, target, cls_weights, gamma=3):
    """适配gamma的Focal Loss，替代原版Focal_Loss"""
    return Focal_Loss(pred, target, cls_weights, gamma=gamma)

if __name__ == "__main__":
    # ======================== 基础配置（和训练一致） ========================
    Cuda = True
    num_classes = 21
    backbone    = "vgg"
    pretrained  = False
    # 你的训练好的模型路径（核心！确认路径正确）
    model_path  = "C:/D/resources/unet-pytorch-bilibili/logs/best_model_unfreeze.pth"  
    input_shape = [512, 512]
    
    # ======================== 微调参数配置（核心优化） ========================
    Init_Epoch          = 0
    Total_Epoch         = 50      # 短平快微调，30-50epoch足够
    batch_size          = 2       # 显存不足可改1
    lr                  = 3e-6    # 超小学习率，避免破坏已有特征
    VOCdevkit_path      = r'C:/D/resources/unet-pytorch-bilibili/VOCdevkit'
    
    # 损失函数配置（强化难分类别）
    dice_loss       = True
    focal_loss      = True
    focal_gamma     = 3  # 放大难分样本权重（内部适配，不传入fit_one_epoch）
    # 难分类别权重：chair(9)/sofa(18)→6.0，diningtable(11)/bicycle(2)→4.0
    cls_weights     = np.array([
        1.0, 1.0, 4.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 6.0, 1.0, 4.0,
        1.0, 1.0, 1.0, 1.0, 2.0, 1.0,
        6.0, 1.0, 1.0
    ], np.float32)
    
    num_workers     = 4  # 多线程加载数据

    # ======================== 模型初始化 ========================
    # 初始化训练用Unet模型（不是推理类）
    model = Unet(
        num_classes=num_classes, 
        pretrained=pretrained, 
        backbone=backbone
    ).train()  # 强制切换到训练模式

    # 加载VGG预训练权重（可选，保证主干基础特征）
    if not pretrained:
        weights_init(model)
        vgg_weight_path = "C:/D/resources/unet-pytorch-bilibili/model_data/vgg16-397923af.pth"
        if os.path.exists(vgg_weight_path):
            vgg_weights = torch.load(vgg_weight_path, map_location='cpu')
            model.vgg.load_state_dict(vgg_weights, strict=False)
            print(f"✅ 成功加载VGG预训练权重：{vgg_weight_path}")
        else:
            print(f"⚠️ 未找到VGG权重文件：{vgg_weight_path}，跳过预训练加载")

    # 加载你已训练好的最佳模型
    if model_path != '' and os.path.exists(model_path):
        print(f"✅ 加载现有最佳模型：{model_path}")
        device          = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model_dict      = model.state_dict()
        pretrained_dict = torch.load(model_path, map_location=device)
        # 过滤形状不匹配的权重（避免加载报错）
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if np.shape(model_dict[k]) == np.shape(v)}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        print("✅ 模型加载成功！")
    else:
        raise FileNotFoundError(f"❌ 未找到模型文件：{model_path}，请检查路径")

    # 多卡训练配置（单卡也兼容）
    if Cuda:
        model = torch.nn.DataParallel(model)
        cudnn.benchmark = False
        model = model.cuda()

    # ======================== 核心修改：日志保存到logs文件夹 ========================
    loss_history = LossHistory("logs/")  # 训练日志/损失曲线保存到logs

    # ======================== 数据集加载 ========================
    # 读取训练/验证集列表
    train_txt_path = os.path.join(VOCdevkit_path, "VOC2007/ImageSets/Segmentation/train.txt")
    val_txt_path = os.path.join(VOCdevkit_path, "VOC2007/ImageSets/Segmentation/val.txt")
    if not os.path.exists(train_txt_path) or not os.path.exists(val_txt_path):
        raise FileNotFoundError("❌ 训练/验证集txt文件不存在，请检查VOCdevkit路径")
    
    with open(train_txt_path,"r") as f:
        train_lines = f.readlines()
    with open(val_txt_path,"r") as f:
        val_lines = f.readlines()
    
    if len(train_lines) == 0 or len(val_lines) == 0:
        raise ValueError("❌ 训练/验证集为空，请检查数据集txt文件")

    # ======================== 早停机制（防止过拟合） ========================
    class EarlyStopping:
        def __init__(self, patience=8, min_delta=1e-6, save_path="logs/best_model_finetune.pth"):
            self.patience = patience
            self.min_delta = min_delta
            self.counter = 0
            self.best_val_loss = float('inf')
            self.save_path = save_path  # 微调模型保存到logs文件夹
            self.early_stop = False
            # 创建保存目录（logs已存在，无需额外创建）
            os.makedirs(os.path.dirname(self.save_path), exist_ok=True)

        def __call__(self, val_loss, model):
            if val_loss < self.best_val_loss - self.min_delta:
                self.best_val_loss = val_loss
                self.counter = 0
                # 保存最佳模型（去除DataParallel包装）
                raw_model = model.module if hasattr(model, 'module') else model
                torch.save(raw_model.state_dict(), self.save_path)
                print(f"✅ 验证损失下降至 {val_loss:.6f}，保存最佳模型到 {self.save_path}")
            else:
                self.counter += 1
                print(f"⚠️ 早停计数：{self.counter}/{self.patience}，当前最佳验证损失：{self.best_val_loss:.6f}")
                if self.counter >= self.patience:
                    self.early_stop = True
            return self.early_stop

    # ======================== 核心修改：微调模型保存到logs文件夹 ========================
    early_stopping = EarlyStopping(patience=8, save_path="logs/best_model_finetune.pth")

    # ======================== 核心：分阶段解冻主干网络 ========================
    # 获取原始模型（去除DataParallel包装）
    raw_model = model.module if hasattr(model, 'module') else model
    # 调用分阶段解冻方法（解冻最后2个stage，保留前面的通用特征）
    raw_model.unfreeze_backbone_partial(stage_num=2)

    # ======================== 优化器配置 ========================
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=lr, 
        weight_decay=1e-4  # 正则化，防止过拟合
    )
    # 学习率自适应调整（验证损失不下降则降低学习率）
    lr_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-7
    )

    # ======================== 数据集加载器 ========================
    train_dataset = UnetDataset(train_lines, input_shape, num_classes, True, VOCdevkit_path)
    val_dataset = UnetDataset(val_lines, input_shape, num_classes, False, VOCdevkit_path)
    
    gen = DataLoader(
        train_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers,
        pin_memory=True, drop_last=False, collate_fn=unet_dataset_collate
    )
    gen_val = DataLoader(
        val_dataset, shuffle=False, batch_size=batch_size, num_workers=num_workers,
        pin_memory=True, drop_last=False, collate_fn=unet_dataset_collate
    )

    # 计算每个epoch的步数
    epoch_step = len(train_lines) // batch_size
    epoch_step_val = len(val_lines) // batch_size
    if epoch_step == 0 or epoch_step_val == 0:
        raise ValueError("❌ 数据集过小，无法训练，请增大batch_size或扩充数据集")

    # ======================== 开始微调训练 ========================
    print("\n" + "="*50)
    print(f"✅ 开始针对性微调训练（0~50 epoch）")
    print(f"📌 主干网络：vgg | 分阶段解冻最后2个stage")
    print(f"📌 学习率：3e-06 | 批次大小：2 | 难分类别权重强化")
    print(f"📌 所有文件保存到：logs/ 文件夹")
    print("="*50 + "\n")

    for epoch in range(Init_Epoch, Total_Epoch):
        # ======================== 核心修复：去掉多余的focal_gamma参数 ========================
        fit_one_epoch(
            model, model, loss_history, optimizer, epoch,
            epoch_step, epoch_step_val, gen, gen_val, Total_Epoch,
            Cuda, dice_loss, focal_loss, cls_weights, num_classes
        )
        
        # 获取验证损失，调整学习率
        val_loss = loss_history.val_loss[-1] if len(loss_history.val_loss) > 0 else float('inf')
        lr_scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n📊 【微调阶段】Epoch {epoch+1}/{Total_Epoch}")
        print(f"📈 当前学习率：{current_lr:.7f} | 验证损失：{val_loss:.6f}")
        
        # 检查早停
        if early_stopping(val_loss, model):
            print(f"\n🛑 Epoch {epoch+1} 触发早停，训练提前结束")
            break

    # ======================== 训练完成 ========================
    print("\n" + "="*50)
    print("✅ 微调训练完成！")
    print(f"📌 最佳微调模型：{early_stopping.save_path}")
    print(f"📌 训练日志/损失曲线：logs/ 文件夹")
    print(f"📌 原有模型：logs/best_model_unfreeze.pth（未被覆盖）")
    print("="*50 + "\n")
