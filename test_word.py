import os
import argparse
import torch
from networks.DIDFormer import DIDFormer

from utils_word import (
    load_model_weights,
    inference_word_3d,
    save_detailed_results
)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--test_root_path", type=str, default="/data1/DIDFormer/data/WORD_preprocessed_test")
    parser.add_argument("--model_path", type=str, default="./model_out_word_DIDFormer/best_model.pth")
    parser.add_argument("--output_dir", type=str, default="./test_results_DIDFormer")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--num_classes", type=int, default=17)

    args=parser.parse_args()

    os.makedirs(
        args.output_dir,
        exist_ok=True
    )

    net=DIDFormer(num_classes=args.num_classes)

    net=net.cuda()

    load_model_weights(net, args.model_path, strict=True)
    net.eval()
    print("Loaded model:",args.model_path)

    save_path=os.path.join(args.output_dir,"visualization")

    mean_dice,mean_hd, organ_dice,\
    organ_hd = inference_word_3d(args,net,args.test_root_path,"test_",save_path)
    save_detailed_results("test",mean_dice,mean_hd,organ_dice,organ_hd,args.output_dir)

    print("="*50)
    print(f"Test Dice: {mean_dice:.4f}" )
    print(f"Test HD95: {mean_hd:.4f}")
    print("="*50)