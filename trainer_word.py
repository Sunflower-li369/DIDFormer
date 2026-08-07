import os
import logging
import sys

import torch
import torch.nn as nn
import torch.optim as optim

from tqdm import tqdm
from datetime import datetime

from tensorboardX import SummaryWriter
from torch.nn.modules.loss import CrossEntropyLoss


from utils_word import (
    DiceLoss,
    inference_word_3d,
    save_detailed_results,
    plot_result_word,
    load_model_weights
)

def trainer_word(args, net, train_loader, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s.%(msecs)03d] %(message)s',
        datefmt='%H:%M:%S',
        handlers=[
            logging.FileHandler(os.path.join(output_dir, "log.txt")),
            logging.StreamHandler(sys.stdout)
        ]
    )

    logging.info(f"🚀 开始训练任务，参数: {str(args)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.to(device)

    if args.n_gpu > 1:
        net = nn.DataParallel(net, device_ids=[0, 1])  # gai 7.13


    ce_loss = CrossEntropyLoss()
    dice_loss = DiceLoss(args.num_classes)

    optimizer = optim.SGD(
        net.parameters(),
        lr=args.base_lr,
        momentum=0.9,
        weight_decay=0.0001
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.max_epochs,
        eta_min=1e-5
    )

    writer = SummaryWriter(os.path.join(output_dir, 'log'))

    best_performance = 0.0
    dice_history = []
    hd_history = []

    for epoch_num in range(args.max_epochs):
        net.train()
        epoch_loss = 0.0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch_num + 1}/{args.max_epochs}",
            ncols=100
        )


        for _, sampled_batch in enumerate(pbar):
            if isinstance(sampled_batch, dict):
                image_batch = sampled_batch['image']
                label_batch = sampled_batch['label']

            elif isinstance(sampled_batch, (list, tuple)):
                image_batch = sampled_batch[0]
                label_batch = sampled_batch[1]

            else:
                raise TypeError(f"Unsupported batch type: {type(sampled_batch)}")

            image_batch = image_batch.to(device, non_blocking=True).float()
            label_batch = label_batch.to(device, non_blocking=True).long()

            if image_batch.ndim == 3:
                image_batch = image_batch.unsqueeze(1)

            if label_batch.ndim == 4 and label_batch.size(1) == 1:
                label_batch = label_batch.squeeze(1)


            if np.random.rand() < 0.5:
                image_batch = torch.flip(image_batch, dims=[3])
                label_batch = torch.flip(label_batch, dims=[2])

            if np.random.rand() < 0.5:
                image_batch = torch.flip(image_batch, dims=[2])
                label_batch = torch.flip(label_batch, dims=[1])

            outputs = net(image_batch)

            loss_ce = ce_loss(outputs, label_batch.long())
            loss_dice = dice_loss(outputs, label_batch, softmax=True)

            loss = 0.6 * loss_ce + 0.4 * loss_dice

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.6f}"
            })

        avg_loss = epoch_loss / len(train_loader)

        logging.info(f"Epoch {epoch_num + 1}: Train Loss = {avg_loss:.6f}")

        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        logging.info(f"Epoch {epoch_num + 1}: LR = {current_lr:.6f}")

        if (epoch_num + 1) % args.eval_interval == 0:
            logging.info(f"Epoch {epoch_num + 1}: Starting 3D Validation...")

            mean_dice, mean_hd, organ_dices, organ_hds = inference_word_3d(
                args=args,
                model=net,
                root_dir=args.val_root_path,
                split_prefix="val_",
                test_save_path=None
            )

            print(
                f"[{datetime.now().strftime('%H:%M:%S.%f')[:-3]}] "
                f"Epoch {epoch_num + 1}: "
                f"3D验证 平均 Dice = {mean_dice:.4f}, 平均 HD95 = {mean_hd:.4f}"
            )

            if mean_dice > best_performance:
                best_performance = mean_dice
                save_mode_path = os.path.join(output_dir, 'best_model.pth')

                if isinstance(net, nn.DataParallel):
                    torch.save(net.module.state_dict(), save_mode_path)
                else:
                    torch.save(net.state_dict(), save_mode_path)

                logging.info(
                    f"✅ 保存最佳模型: {save_mode_path} "
                    f"(3D Val Dice: {best_performance:.4f})"
                )

            writer.add_scalar('train/loss', avg_loss, epoch_num + 1)
            writer.add_scalar('val_3d/mean_dice', mean_dice, epoch_num + 1)
            writer.add_scalar('val_3d/mean_hd95', mean_hd, epoch_num + 1)

            dice_history.append(mean_dice)
            hd_history.append(mean_hd)

            save_detailed_results(
                epoch_num + 1,
                mean_dice,
                mean_hd,
                organ_dices,
                organ_hds,
                output_dir
            )

    writer.close()
    plot_result_word(dice_history, hd_history, output_dir, args)

    logging.info(f"🎉 训练完成！最佳3D验证集 Dice: {best_performance:.4f}")

    final_model_path = os.path.join(output_dir, 'best_model.pth')

    if os.path.exists(final_model_path):
        logging.info(f"\n{'=' * 50}")
        logging.info("🚀 开始最终3D测试，使用验证集最佳模型...")
        logging.info(f"📊 测试集路径: {args.test_root_path}")

        try:
            target_net = net.module if isinstance(net, nn.DataParallel) else net

            load_model_weights(
                target_net,
                final_model_path,
                strict=True
            )

            net.eval()

            final_test_save_path = os.path.join(output_dir, "final_test_results_3d")

            logging.info(f"🖼️  3D case-level 可视化结果将保存在: {final_test_save_path}")

            mean_dice_test, mean_hd_test, dice_per_organ, hd_per_organ = inference_word_3d(
                args=args,
                model=net,
                root_dir=args.test_root_path,
                split_prefix="test_",
                test_save_path=final_test_save_path
            )

            save_detailed_results(
                "final_test_3d",
                mean_dice_test,
                mean_hd_test,
                dice_per_organ,
                hd_per_organ,
                output_dir
            )

            logging.info(f"🎉 最终真正测试集测试完成！平均 Dice: {mean_dice_test:.4f}")

        except Exception as e:
            logging.error(f"❌ 最终3D测试失败: {e}")
            logging.info(
                f"请检查测试路径 {args.test_root_path} 是否存在 test_*.npy，"
                f"或者预处理文件名是否正确。"
            )

    else:
        logging.warning("❌ 未找到 best_model.pth，跳过最终测试。")

    logging.info("👋 脚本执行完毕。")




