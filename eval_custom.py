import os
import sys
import argparse
import glob
import re

from PIL import Image
from tqdm import tqdm

from unet import Unet
from utils.utils_metrics import compute_mIoU, show_results

def extract_epoch_from_filename(filename):
    """从文件名中提取epoch数"""
    try:
        match = re.search(r'ep(\d+)', filename)
        return int(match.group(1)) if match else 0
    except:
        return 0

def extract_val_loss_from_filename(filename):
    """从文件名中提取val_loss值（更健壮的匹配）"""
    try:
        # 尝试匹配 val_loss后面跟着的数字（包括小数点）
        match = re.search(r'val_loss[_-]?(\d+\.\d+)', filename)
        if match:
            return float(match.group(1))
        
        # 如果上面的匹配失败，尝试更宽松的匹配
        match = re.search(r'val_loss[_-]?([\d.]+)', filename)
        if match:
            # 移除可能的多余点号
            val_str = match.group(1).rstrip('.')
            return float(val_str)
        
        return 0.0
    except (ValueError, AttributeError) as e:
        print(f"警告: 无法从文件名 '{filename}' 中提取val_loss: {e}")
        return 0.0

def evaluate_single_weight(model_path):
    """评估单个权重文件"""
    # 原有配置保持不变
    miou_mode = 0
    num_classes = 21
    name_classes = ["background","aeroplane", "bicycle", "bird", "boat", "bottle", 
                   "bus", "car", "cat", "chair", "cow", "diningtable", "dog", 
                   "horse", "motorbike", "person", "pottedplant", "sheep", 
                   "sofa", "train", "tvmonitor"]
    VOCdevkit_path = 'VOCdevkit'

    image_ids = open(os.path.join(VOCdevkit_path, "VOC2007/ImageSets/Segmentation/val.txt"), 'r').read().splitlines() 
    gt_dir = os.path.join(VOCdevkit_path, "VOC2007/SegmentationClass/")
    miou_out_path = "miou_out"
    pred_dir = os.path.join(miou_out_path, 'detection-results')

    # 清理旧的预测结果（避免混淆）
    if os.path.exists(pred_dir):
        for f in os.listdir(pred_dir):
            if f.endswith('.png'):
                os.remove(os.path.join(pred_dir, f))

    if miou_mode == 0 or miou_mode == 1:
        if not os.path.exists(pred_dir):
            os.makedirs(pred_dir)
            
        print(f"加载模型: {os.path.basename(model_path)}")
        try:
            unet = Unet(model_path=model_path)  # 使用传入的模型路径
            print("模型加载完成")
        except Exception as e:
            print(f"模型加载失败: {e}")
            return None

        print("开始预测...")
        try:
            for image_id in tqdm(image_ids, desc="预测进度"):
                image_path = os.path.join(VOCdevkit_path, "VOC2007/JPEGImages/"+image_id+".jpg")
                if not os.path.exists(image_path):
                    print(f"警告: 图片不存在 {image_path}")
                    continue
                    
                image = Image.open(image_path)
                image = unet.get_miou_png(image)
                image.save(os.path.join(pred_dir, image_id + ".png"))
            print("预测完成")
        except Exception as e:
            print(f"预测过程中出错: {e}")
            return None

    if miou_mode == 0 or miou_mode == 2:
        print("计算mIoU...")
        try:
            hist, IoUs, PA_Recall, Precision = compute_mIoU(gt_dir, pred_dir, image_ids, num_classes, name_classes)
            print("计算完成")
            
            # 显示详细结果
            print(f"\n最终结果:")
            print(f"  mIoU: {IoUs[-1]*100:.2f}%")
            print(f"  mPA: {PA_Recall[-1]*100:.2f}%") 
            print(f"  准确率: {Precision[-1]*100:.2f}%")
            
            return {
                'mIoU': IoUs[-1] * 100 if isinstance(IoUs, list) and IoUs else 0,
                'mPA': PA_Recall[-1] * 100 if isinstance(PA_Recall, list) and PA_Recall else 0,
                'accuracy': Precision[-1] * 100 if isinstance(Precision, list) and Precision else 0,
                'IoUs': IoUs,
                'PA_Recall': PA_Recall,
                'Precision': Precision
            }
        except Exception as e:
            print(f"计算mIoU时出错: {e}")
            return None

def batch_evaluate_weights():
    """批量评估logs文件夹中的所有权重"""
    print("正在查找logs文件夹中的权重文件...")
    weight_files = glob.glob("logs/*.pth")
    
    if not weight_files:
        print("未找到任何权重文件！")
        return []
    
    print(f"找到 {len(weight_files)} 个权重文件")
    
    # 按文件名中的轮次排序
    weight_files.sort(key=extract_epoch_from_filename)
    
    results = []
    
    # 评估所有权重或最后N个权重
    files_to_evaluate = weight_files  # 评估所有，或使用 weight_files[-10:] 评估最后10个
    
    print(f"\n将评估 {len(files_to_evaluate)} 个权重文件...")
    
    for weight_file in files_to_evaluate:
        filename = os.path.basename(weight_file)
        epoch_num = extract_epoch_from_filename(filename)
        val_loss = extract_val_loss_from_filename(filename)
        
        print(f"\n{'='*60}")
        print(f"评估: {filename}")
        print(f"轮次: Epoch {epoch_num}, val_loss: {val_loss:.4f}")
        print('='*60)
        
        try:
            result = evaluate_single_weight(weight_file)
            if result is not None:
                mIoU = result['mIoU']
                mPA = result['mPA']
                accuracy = result['accuracy']
                
                results.append({
                    'file': weight_file,
                    'filename': filename,
                    'epoch': epoch_num,
                    'mIoU': mIoU,
                    'mPA': mPA,
                    'accuracy': accuracy,
                    'val_loss': val_loss
                })
                
                print(f"Epoch {epoch_num}: mIoU = {mIoU:.2f}%, mPA = {mPA:.2f}%, 准确率 = {accuracy:.2f}%, val_loss = {val_loss:.4f}")
            else:
                print(f"Epoch {epoch_num}: 评估失败")
                
        except Exception as e:
            print(f"评估 {filename} 时出错: {e}")
            continue
    
    # 显示排行榜
    if results:
        print("\n" + "="*80)
        print("性能排行榜（按mIoU降序）:")
        print("="*80)
        print(f"{'排名':<4} {'文件名':<45} {'轮次':<6} {'mIoU(%)':<8} {'mPA(%)':<8} {'准确率(%)':<10} {'val_loss':<8}")
        print("-" * 80)
        
        results.sort(key=lambda x: x['mIoU'], reverse=True)
        
        for i, result in enumerate(results[:10]):  # 显示前10名
            print(f"{i+1:<4} {result['filename'][:43]:<45} "
                  f"{result['epoch']:<6} "
                  f"{result['mIoU']:<8.2f} "
                  f"{result['mPA']:<8.2f} "
                  f"{result['accuracy']:<10.2f} "
                  f"{result['val_loss']:<8.4f}")
        
        # 推荐最佳权重
        if results:
            best = results[0]
            print("\n" + "="*80)
            print(f"🏆 推荐最佳权重：")
            print(f"   文件：{best['filename']}")
            print(f"   轮次：Epoch {best['epoch']}")
            print(f"   mIoU：{best['mIoU']:.2f}%")
            print(f"   mPA：{best['mPA']:.2f}%")
            print(f"   准确率：{best['accuracy']:.2f}%")
            print(f"   val_loss：{best['val_loss']:.4f}")
            print("="*80)
            
            # 与预训练基准比较
            print(f"\n📊 性能对比:")
            print(f"   您的模型 (Epoch {best['epoch']}): {best['mIoU']:.2f}% mIoU")
            print(f"   预训练基准: 58.79% mIoU")
            
            if best['mIoU'] > 58.79:
                improvement = best['mIoU'] - 58.79
                print(f"   ✅ 您的模型超越了基准 {improvement:.2f}%！")
            else:
                gap = 58.79 - best['mIoU']
                print(f"   📈 距离基准还有 {gap:.2f}% 的差距")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='评估UNet模型性能')
    parser.add_argument('--model_path', type=str, 
                        default=None,
                        help='要评估的权重文件路径（如果不指定，则批量评估logs文件夹中的权重）')
    parser.add_argument('--batch', action='store_true',
                        help='批量评估logs文件夹中的所有权重')
    parser.add_argument('--last', type=int, default=0,
                        help='只评估最后N个权重文件，例如 --last 10')
    
    args = parser.parse_args()
    
    if args.batch or args.model_path is None:
        # 批量评估模式
        batch_evaluate_weights()
    else:
        # 单个权重评估模式
        print(f"评估单个权重: {args.model_path}")
        result = evaluate_single_weight(args.model_path)
        if result:
            print(f"\n评估完成:")
            print(f"  mIoU: {result['mIoU']:.2f}%")
            print(f"  mPA: {result['mPA']:.2f}%")
            print(f"  准确率: {result['accuracy']:.2f}%")

if __name__ == "__main__":
    main()